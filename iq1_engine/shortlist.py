import re
from array import array

DEFAULT_SIZE = 49152
_CTRL = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_STEM_P0 = re.compile(rb"[\\${}]|^[ \t\n\r]*[0-9]+[ \t\n\r]*$")
_JUNK = re.compile(rb"^\t|[@#]|_[A-Za-z]{2,}|[A-Z]{6,}|[a-z][A-Z]")
WORD = re.compile(rb"[ \t\r\n]*[A-Za-z]{2,}[ \t\r\n]*")
COMMAND = re.compile(rb"\\[A-Za-z]*$")
PROSE_PUNCT = b""",.;'"?"""

STRICT_KEYWORDS = frozenset(b"""
box boxed mbox frac dfrac tfrac sqrt binom choose cdot times div sum prod int lim infty
floor ceil left right begin end pi theta alpha beta gamma sigma delta sin cos tan exp max
min log gcd lcm leq geq neq equiv approx cong not no nor never neither none nothing non
without cannot false true impossible invalid wrong zero one two three four five six seven
eight nine ten eleven twelve hundred thousand first second third half twice double triple
plus minus add subtract multiply difference product quotient ratio numerator denominator
square squared cube root power digit digits mod modulo congruent divisible divides divide
divisor remainder multiple factor factors prime primes coprime composite odd even parity
positive negative nonzero integer integers rational irrational real complex greater less
smaller larger equal equals unequal least most minimum maximum strictly unique consecutive
distinct same different wait hmm alternatively
""".split())


def multilingual_shortlist(tok, size):
    """Select a compact draft vocabulary in BPE merge-rank order (all bytes, specials, top merges)."""
    from iq1_engine.tokenizer import byte_decoder

    vocab = tok.vocab
    V = tok.vocab_size
    if size not in (32768, 49152, 65536) or size > V:
        raise ValueError("expected a compact draft size (32768, 49152, or 65536)")
    chosen = {vocab[ch] for ch in byte_decoder() if ch in vocab}
    for item in tok.added:
        tid = item["id"]
        if 0 <= tid < V:
            chosen.add(tid)
    for i in (tok.eos_id, tok.think_end_id):
        if 0 <= i < V:
            chosen.add(i)
    for pair in tok.raw["model"].get("merges") or ():
        if len(chosen) >= size:
            break
        left, right = pair.split(" ", 1) if isinstance(pair, str) else pair
        tid = vocab.get(left + right)
        if tid is not None and 0 <= tid < V:
            chosen.add(tid)
    if len(chosen) < size:
        for i in range(V):
            chosen.add(i)
            if len(chosen) >= size:
                break
    if len(chosen) != size:
        raise ValueError("incomplete multilingual shortlist")
    return sorted(chosen)


def _strict_token(piece):
    if not piece:
        return True
    if piece.isascii():
        w = piece.strip()
        if w.isalpha():
            return len(w) == 1 or w.lower() in STRICT_KEYWORDS
        return bool(w.strip(PROSE_PUNCT + b" \t\r\n"))
    try:
        s = piece.decode()
    except UnicodeDecodeError:
        return True
    return any(
        not (c.isalpha() or c.isspace())
        or "\u0370" <= c <= "\u03ff"
        or "\u1f00" <= c <= "\u1fff"
        or "\u2100" <= c <= "\u214f"
        or "\U0001d400" <= c <= "\U0001d7ff"
        for c in s
    )


def build_shortlist(tok, size=DEFAULT_SIZE, mode="multilingual"):
    """Build a compact sorted token-ID shortlist for the MTP draft LM head."""
    V = tok.vocab_size
    if size <= 0 or size > V:
        raise ValueError("invalid draft shortlist size")
    if mode == "prefix":
        return list(range(size))
    if mode == "multilingual":
        return multilingual_shortlist(tok, size)
    if mode != "permuted":
        raise ValueError("unsupported mtp_v_draft_mode (expected multilingual, permuted, or prefix)")

    merges, vocab = tok.raw["model"].get("merges") or (), tok.vocab
    id_rank = [len(merges) + 1 + i for i in range(V)]
    if merges:
        get = vocab.get
        pairs = (
            (m.replace(" ", "", 1) for m in merges)
            if isinstance(merges[0], str)
            else (a + b for a, b in merges)
        )
        for r, prod in enumerate(pairs):
            tid = get(prod)
            if tid is not None and tid < V and id_rank[tid] > r:
                id_rank[tid] = r

    chosen = {i for i in tok.special_ids if 0 <= i < V}
    chosen.update(t["id"] for t in tok.added if 0 <= t["id"] < V)
    chosen.update(i for i in (tok.eos_id, tok.think_end_id) if 0 <= i < V)
    p1, p2, strip_p = [], [], PROSE_PUNCT + b" \t\r\n"
    for i, p in enumerate(tok.scan_bytes):
        if i in chosen:
            continue
        lp = len(p)
        if lp <= 1:
            chosen.add(i)
            continue
        r = id_rank[i]
        if p.isascii():
            if _CTRL.search(p):
                p2.append((r, i))
                continue
            w = p.strip()
            if w and w.isalpha():
                if p[0] == 9:
                    p2.append((r, i))
                elif w.lower() in STRICT_KEYWORDS:
                    chosen.add(i)
                elif (len(w) >= 6 and w.isupper()) or not (w.islower() or w.istitle() or w.isupper()):
                    p2.append((r, i))
                else:
                    p1.append((r, i))
            elif _STEM_P0.search(p):
                chosen.add(i)
            elif _JUNK.search(p):
                p2.append((r, i))
            elif lp <= 3 and w.strip(strip_p):
                chosen.add(i)
            else:
                p1.append((r, i))
        else:
            o = 1 if p[0] == 32 else 0
            b0 = p[o]
            if (
                b0 in (0xC2, 0xC3, 0xCE, 0xCF)
                or (b0 == 0xE2 and (lp == o + 1 or p[o + 1] < 0xB0))
                or (b0 == 0xF0 and lp > o + 1 and p[o + 1] == 0x9D)
            ) and _strict_token(p):
                chosen.add(i)
            else:
                p2.append((r, i))

    if len(chosen) > size:
        must = set(tok.special_ids) | {tok.eos_id, tok.think_end_id}
        chosen = set(sorted(chosen, key=lambda i: (0 if i in must else 1, id_rank[i], i))[:size])
    for bucket in (p1, p2):
        if len(chosen) >= size:
            break
        bucket.sort()
        for _, tid in bucket:
            chosen.add(tid)
            if len(chosen) >= size:
                break
    if len(chosen) != size:
        raise ValueError("incomplete permuted shortlist")
    return sorted(chosen)


def shortlist_array(ids):
    return array("i", ids)


def prose_context(tok):
    """Per-token state flags tracking LaTeX commands and inline/display math delimiters."""
    result = bytearray(160000)
    for i, piece in enumerate(tok.scan_bytes):
        if i >= 160000:
            break
        code = int(bool(COMMAND.search(piece))) | (2 if piece.isalpha() else 0)
        if len(re.findall(rb"\$+", piece)) % 2:
            code |= 4
        for delimiter in re.findall(rb"\\[()\[\]]", piece):
            code = (code & 7) | (8 if delimiter[-1] in b"([" else 16)
        if piece in (b"(", b"["):
            code |= 32
        if piece in (b")", b"]"):
            code |= 64
        result[i] = code | (128 if WORD.fullmatch(piece) else 0)
    return bytes(result)


def build_strict_mask(tok):
    """Bitset marking tokens that must always pass exact greedy verification (1 = strict)."""
    pieces = tok.scan_bytes
    if len(pieces) > 160000:
        raise ValueError("vocabulary exceeds 160000 tokens")
    mask = bytearray(20000)
    for i, piece in enumerate(pieces):
        if i < 32 or i in tok.special_ids or _strict_token(piece):
            mask[i >> 3] |= 1 << (i & 7)
    return bytes(mask)
