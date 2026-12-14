import json
from pathlib import Path

EOS_TOKEN = "<|iquest_end|>"
EOS_ID = 0
THINK_END = "</think>"
THINK_END_ID = 25
PROBES = ("Hello, world!", "x = (a + b) / 2\n\n", "</think>\n\n")


def byte_decoder():
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    table, extra = {chr(b): b for b in keep}, 0
    for b in range(256):
        if b not in keep:
            table[chr(256 + extra)] = b
            extra += 1
    return table


class IQ1Tokenizer:
    def __init__(self, model_dir, tokenizer=None, raw=None):
        self.path = Path(model_dir) / "tokenizer.json" if model_dir else None
        self.raw = raw if raw is not None else json.loads(self.path.read_text("utf-8"))
        self.tok = tokenizer
        if self.tok is None and self.path is not None:
            from tokenizers import Tokenizer

            self.tok = Tokenizer.from_file(str(self.path))
            self.tok.no_truncation()
            self.tok.no_padding()
        self.vocab = dict(self.raw["model"]["vocab"])
        self.added = list(self.raw.get("added_tokens") or ())
        self.vocab_size = max(
            [max(self.vocab.values(), default=-1)] + [t["id"] for t in self.added]
        ) + 1
        self.special_ids = frozenset(t["id"] for t in self.added if t.get("special"))
        by_content = {t["content"]: t["id"] for t in self.added}
        self.eos_id = by_content.get(EOS_TOKEN, self.vocab.get(EOS_TOKEN, EOS_ID))
        think = by_content.get(THINK_END, self.vocab.get(THINK_END))
        self.think_end_id = THINK_END_ID if think is None else think
        self.think_end_known = think is not None
        self.scan_bytes = self._build_scan_bytes()
        self.byte_exact = None

    def _build_scan_bytes(self):
        table = byte_decoder()
        pieces = [b""] * self.vocab_size
        for text, tid in self.vocab.items():
            if 0 <= tid < self.vocab_size:
                try:
                    pieces[tid] = bytes(table[ch] for ch in text)
                except KeyError:
                    pieces[tid] = text.encode("utf-8")
        for tok in self.added:
            tid = tok["id"]
            if 0 <= tid < self.vocab_size:
                pieces[tid] = b"" if tok.get("special") else tok["content"].encode("utf-8")
        return pieces

    def verify_byte_stream(self, probes=PROBES):
        if self.tok is None:
            return None
        ok = True
        for text in probes:
            ids = self.encode(text)
            streamed = b"".join(self.scan_bytes[i] for i in ids if i < self.vocab_size)
            ok = ok and streamed == self.decode(ids).encode("utf-8")
        self.byte_exact = ok
        return ok

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=True)

    def describe(self):
        return {
            "vocab_size": self.vocab_size,
            "eos_id": self.eos_id,
            "think_end_id": self.think_end_id,
            "think_end_resolved": self.think_end_known,
            "special_tokens": len(self.special_ids),
            "byte_stream_exact": self.byte_exact,
        }
