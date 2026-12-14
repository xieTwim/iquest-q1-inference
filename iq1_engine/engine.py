import collections
import ctypes
import json
import os
import queue
import threading
import time
from pathlib import Path

from iq1_engine.shortlist import build_shortlist, build_strict_mask, prose_context, shortlist_array
from iq1_engine.tokenizer import IQ1Tokenizer

QUANT = {"fp8": 0, "w4": 1, "w4_hot7": 2, "w3": 3}
MTP_HEAD = {"shortlist": 0, "full": 1}
DRAFT_MODE = {0: 1, 32768: 0, 49152: 2, 65536: 3, 160000: 1}
DEFAULT_FFN_OUT_SCALE = 0.53881590608
WARMUP_PROMPT = "<|iquest_user|>Hello!<|iquest_end|><|iquest_assistant|><think>"

c_i32p = ctypes.POINTER(ctypes.c_int32)
c_u32p = ctypes.POINTER(ctypes.c_uint32)


def draft_mode(options):
    v = options.get("mtp_v_draft")
    if v is None:
        return MTP_HEAD[options.get("mtp_head", "full")]
    if v not in DRAFT_MODE:
        raise ValueError("unsupported draft size")
    return DRAFT_MODE[v]


def draft_ids(tok, options):
    if draft_mode(options) == 1:
        return []
    v = options.get("mtp_v_draft")
    mode = options.get("mtp_v_draft_mode") or "multilingual"
    if mode not in ("multilingual", "permuted", "prefix"):
        raise ValueError("unsupported mtp_v_draft_mode")
    if v in (32768, 49152, 65536):
        return build_shortlist(tok, v, mode=mode)
    if v is not None:
        raise ValueError("unsupported draft size")
    size = int(options.get("shortlist_size", 32768))
    return build_shortlist(tok, size, mode=mode)


class EngineConfig(ctypes.Structure):
    _fields_ = [
        ("world", ctypes.c_int),
        ("gpu_ids", ctypes.c_int * 8),
        ("max_batch", ctypes.c_int),
        ("max_ctx", ctypes.c_int),
        ("max_q", ctypes.c_int),
        ("swa_window", ctypes.c_int),
        ("quant", ctypes.c_int),
        ("mtp_head", ctypes.c_int),
        ("ffn_out_scale", ctypes.c_float),
        ("rms_eps", ctypes.c_float),
    ]


SYMBOLS = (
    ("apex_warmup_bd", ctypes.c_int, (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                      ctypes.c_int, ctypes.c_char_p), False),
    ("apex_create", ctypes.c_void_p, (ctypes.POINTER(EngineConfig),), True),
    ("apex_destroy", None, (ctypes.c_void_p,), True),
    ("apex_load_checkpoint", ctypes.c_int,
     (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, c_i32p), True),
    ("apex_set_decode_caps", ctypes.c_int, (ctypes.c_void_p, ctypes.c_int, ctypes.c_int), True),
    ("apex_set_decode_routing", ctypes.c_int,
     (ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int), True),
    ("apex_capture_graphs", ctypes.c_int, (ctypes.c_void_p,), True),
    ("apex_run_decode_while", ctypes.c_int,
     (ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_i32p, c_i32p, c_u32p), True),
    ("apex_bind_host_rings", ctypes.c_int,
     (ctypes.c_void_p, ctypes.POINTER(c_i32p), ctypes.POINTER(c_i32p),
      ctypes.POINTER(c_u32p), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)), True),
    ("apex_prefill_tokens", ctypes.c_int,
     (ctypes.c_void_p, ctypes.c_int, c_i32p, ctypes.c_int, ctypes.c_int), True),
    ("apex_release_slot", ctypes.c_int, (ctypes.c_void_p, ctypes.c_int), True),
    ("apex_set_knob", ctypes.c_int, (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double), False),
    ("apex_set_mask", ctypes.c_int,
     (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int64), False),
    ("apex_synchronize", ctypes.c_int, (ctypes.c_void_p,), False),
    ("apex_last_steps", ctypes.c_int, (ctypes.c_void_p,), False),
    ("apex_last_error", ctypes.c_char_p, (), False),
)


class EngineLib:
    def __init__(self, path=None):
        self.path = str(path or os.environ.get("IQ1_ENGINE_LIB", "/tmp/iq1_engine/libiq1_engine.so"))
        if not Path(self.path).is_file():
            raise FileNotFoundError(f"libiq1_engine.so not found at {self.path}; build it first")
        self.lib = ctypes.CDLL(self.path)
        self.missing, self.optional_missing = [], []
        for name, restype, argtypes, required in SYMBOLS:
            try:
                fn = getattr(self.lib, name)
            except AttributeError:
                (self.missing if required else self.optional_missing).append(name)
                setattr(self, name, None)
                continue
            fn.restype, fn.argtypes = restype, argtypes
            setattr(self, name, fn)
        if self.missing:
            raise RuntimeError(f"{self.path} is missing required symbols: {', '.join(self.missing)}")

    def has(self, name):
        return getattr(self, name, None) is not None

    def last_error(self):
        if not self.has("apex_last_error"):
            return ""
        raw = self.apex_last_error()
        return raw.decode("utf-8", "ignore") if raw else ""


class _Request:
    __slots__ = ("tokens", "max_tokens", "done", "text", "error", "finish_reason", "out_tok")

    def __init__(self, tokens, max_tokens):
        self.tokens, self.max_tokens = tokens, max_tokens
        self.done, self.text, self.error, self.finish_reason = threading.Event(), None, None, "stop"
        self.out_tok = 0


class _Slot:
    __slots__ = ("index", "request", "ids", "consumed", "finished")

    def __init__(self, index):
        self.index, self.request = index, None
        self.ids, self.consumed, self.finished = [], 0, False


class IQ1Engine:
    def __init__(self, model_path, rank=0, world_size=4, device=None,
                 max_context=65536, engine_options=None):
        options = dict(engine_options or {})
        self.model_dir = Path(model_path)
        self.rank, self.world = rank, int(options.get("world", world_size) or world_size)
        self.max_context = max_context
        self.max_slots = int(options.get("max_batch") or (2 if self.world >= 8 else 1))
        self.wave_steps = int(options.get("wave_steps", 1024))
        self.poll_seconds = float(options.get("poll_seconds", 0.00005))
        self.options = options
        self.stats = {"requests": 0, "tokens": 0, "ring_overflows": 0}
        self.config = json.loads((self.model_dir / "config.json").read_text("utf-8"))
        mtp_config = self.model_dir / "mtp" / "config.json"
        self.mtp_config = json.loads(mtp_config.read_text("utf-8")) if mtp_config.is_file() else None
        self.tokenizer = IQ1Tokenizer(self.model_dir)
        self.tokenizer.verify_byte_stream()
        self.shortlist = draft_ids(self.tokenizer, options)
        use_relax = (
            float(options.get("relaxed_delta") or 0.0) > 0.0
            or float(options.get("think_relaxed_delta") or 0.0) > 0.0
        )
        post = bool(options.get("relax_post_think_prose")) and use_relax
        if post and (
            self.tokenizer.vocab_size > 160000
            or not self.tokenizer.think_end_known
            or self.tokenizer.think_end_id != 25
            or self.tokenizer.eos_id != 0
        ):
            raise ValueError("relaxed prose verification requires compatible IQuest-Q1 tokenizer")
        options["relax_post_think_prose"] = post
        options["mtp_sa"] = self.config.get("first_layer_attn_out_scale", 1.0)
        options["mtp_sf"] = self.config.get("first_layer_ffn_out_scale", 1.0)
        self.strict_mask = build_strict_mask(self.tokenizer) if use_relax else None
        self.lib = EngineLib(options.get("lib"))
        self.handle = self._create(options)
        try:
            self._apply_knobs(options)
            if options.get("warmup_bd"):
                self.warmup_bd(0)
            self._load_checkpoint()
            self._check(self.lib.apex_capture_graphs(self.handle), "apex_capture_graphs")
            self._bind_rings()
        except BaseException:
            self.lib.apex_destroy(self.handle)
            self.handle = None
            raise
        self.slots = [_Slot(i) for i in range(self.max_slots)]
        self.inbox = queue.Queue()
        self.waiting = collections.deque()
        self.running = True
        self.lock = threading.Lock()
        self.drain_lock = threading.Lock()
        self.driver = threading.Thread(target=self._drive, name="iq1-driver", daemon=True)
        self.watcher = threading.Thread(target=self._watch, name="iq1-watcher", daemon=True)
        self.driver.start()
        self.watcher.start()
        if options.get("warmup", True):
            self.warmup()

    def set_verify_prefix_reuse(self, mode):
        self._check(self.lib.apex_set_knob(self.handle, b"c335_mode", mode), "set verify_prefix_reuse")
        self.options["c335_mode"] = mode

    def set_decode_caps(self, batch, req):
        self._check(self.lib.apex_set_decode_caps(self.handle, batch, req), "apex_set_decode_caps")
        self.options.update(batch_expert_cap=batch, per_req_expert_cap=req)

    def set_decode_routing(self, top_p, threshold, k_min):
        self._check(
            self.lib.apex_set_decode_routing(self.handle, 0, 0, top_p, threshold, k_min),
            "apex_set_decode_routing",
        )
        self.options.update(top_p_route=top_p, router_w_thresh=threshold, router_k_min=k_min)

    def warmup_bd(self, op, replica=None):
        if not self.lib.has("apex_warmup_bd"):
            raise RuntimeError("rebuild with GPTQ support")
        self._check(
            self.lib.apex_warmup_bd(
                self.handle, replica.handle if replica else None, op, 1, os.fsencode(self.model_dir)
            ),
            "apex_warmup_bd",
        )

    def calibrate_prefill(self, token_ids):
        tokens = (ctypes.c_int32 * len(token_ids))(*token_ids)
        self._check(
            self.lib.apex_prefill_tokens(self.handle, 0, ctypes.cast(tokens, c_i32p), len(token_ids), 1),
            "apex_prefill_tokens(calibrate)",
        )
        self._check(self.lib.apex_release_slot(self.handle, 0), "apex_release_slot(calibrate)")

    def _create(self, options):
        gpu_ids = list(options.get("gpu_ids") or range(self.world))
        if len(gpu_ids) != self.world:
            raise ValueError(f"world={self.world} needs {self.world} gpu ids, got {gpu_ids}")
        config = EngineConfig(
            world=self.world,
            gpu_ids=(ctypes.c_int * 8)(*(gpu_ids + [-1] * (8 - len(gpu_ids)))),
            max_batch=self.max_slots,
            max_ctx=self.max_context,
            max_q=int(options.get("max_q", 8)),
            swa_window=int(self.config.get("sliding_window", 4096)),
            quant=QUANT[str(options.get("quant", "w4_hot7"))],
            mtp_head=draft_mode(options),
            ffn_out_scale=float(self.config.get("ffn_out_scale", DEFAULT_FFN_OUT_SCALE)),
            rms_eps=float(self.config.get("rms_norm_eps", 1e-6)),
        )
        self.engine_config = config
        handle = self.lib.apex_create(ctypes.byref(config))
        if not handle:
            detail = self.lib.last_error()
            raise RuntimeError(f"engine create failed{': ' + detail if detail else ''}")
        return ctypes.c_void_p(handle)

    def _load_checkpoint(self):
        ids = shortlist_array(self.shortlist)
        pointer = ctypes.cast(ids.buffer_info()[0], c_i32p)
        mtp_dir = self.model_dir / "mtp"
        self._check(
            self.lib.apex_load_checkpoint(
                self.handle,
                None,
                str(self.model_dir).encode(),
                str(mtp_dir).encode() if mtp_dir.is_dir() else None,
                pointer,
            ),
            "apex_load_checkpoint",
        )
        self._shortlist_buffer = ids

    def _apply_knobs(self, options):
        if self.lib.has("apex_set_mask"):
            if self.strict_mask is not None:
                self._check(
                    self.lib.apex_set_mask(
                        self.handle, b"strict", self.strict_mask, len(self.strict_mask)
                    ),
                    "apex_set_mask(strict)",
                )
            if options.get("relax_post_think_prose"):
                ctx = prose_context(self.tokenizer)
                self._check(
                    self.lib.apex_set_mask(self.handle, b"prose_context", ctx, len(ctx)),
                    "apex_set_mask(prose_context)",
                )
            for key in ("skip_layers", "skip_moe_layers"):
                skip = options.get(key)
                if not skip:
                    continue
                layers = {int(x) for x in str(skip).replace(",", " ").split()}
                if not layers or not layers <= set(range(1, 88)):
                    raise ValueError(f"{key} requires layer indices 1..87")
                mask = bytes(i in layers for i in range(88))
                self._check(
                    self.lib.apex_set_mask(self.handle, key.encode(), mask, len(mask)),
                    f"apex_set_mask({key})",
                )
        if self.lib.has("apex_set_knob"):
            weights = (
                "mtp_hnorm_scale", "cache_w13_ram", "dense_qo_hyb", "dense_qo_cold80",
                "dense_qo_cold85", "dense_qo_gptq", "moe_bd", "hot_layers", "use_e1_moe",
                "e1_hadamard", "w2_had64", "target_head_w4", "target_head_fp8",
            )
            kernels = (
                "fused_g64_moe", "moe_splitk", "mtp_split_kv", "prefill_tile", "short_ctx",
                "use_nvls", "nvls_wire", "use_w22_post", "fuse_w2_scatter", "use_e3_head",
                "mtp_sa", "mtp_sf",
            )
            decode = (
                "relax_post_think_prose", "relaxed_delta", "think_relaxed_delta", "top_p_route",
                "router_w_thresh", "router_k_min", "c335_mode", "router_top_k",
                "batch_expert_cap", "per_req_expert_cap", "batch_expert_protect_top1",
                "accept_margin",
            )
            knobs = weights + kernels + decode
            if options.get("w13_w2"):
                knobs += ("w13_w2", "w2_down_start", "w2_down_stop")
            for name in knobs:
                if options.get(name) is not None:
                    self._check(
                        self.lib.apex_set_knob(self.handle, name.encode(), float(options[name])),
                        f"apex_set_knob({name})",
                    )

    def _bind_rings(self):
        ring, steps, flags = c_i32p(), c_i32p(), c_u32p()
        slots, stride = ctypes.c_int(), ctypes.c_int()
        self._check(
            self.lib.apex_bind_host_rings(
                self.handle,
                ctypes.byref(ring),
                ctypes.byref(steps),
                ctypes.byref(flags),
                ctypes.byref(slots),
                ctypes.byref(stride),
            ),
            "apex_bind_host_rings",
        )
        if slots.value < self.max_slots or stride.value <= 0:
            raise RuntimeError(f"host ring too small: slots={slots.value} stride={stride.value}")
        self.ring, self.steps, self.flags = ring, steps, flags
        self.ring_stride = stride.value

    def _check(self, code, what):
        if code != 0:
            detail = self.lib.last_error()
            raise RuntimeError(f"{what} returned {code}{': ' + detail if detail else ''}")

    def warmup(self):
        self.generate(WARMUP_PROMPT, 8)

    def synchronize(self):
        if self.lib.has("apex_synchronize"):
            self.lib.apex_synchronize(self.handle)

    def close(self):
        self.running = False
        if hasattr(self, "flags"):
            for index in range(self.max_slots + 1):
                self.flags[index] = 1
        if hasattr(self, "inbox"):
            self.inbox.put(None)
        for attr in ("driver", "watcher"):
            thread = getattr(self, attr, None)
            if thread is not None and thread.is_alive():
                thread.join(timeout=10)
        if getattr(self, "handle", None) is not None:
            self.lib.apex_destroy(self.handle)
            self.handle = None

    def generate(self, prompt, max_new_tokens):
        return self.generate_detailed(prompt, max_new_tokens)[0]

    def generate_detailed(self, prompt, max_new_tokens):
        return self.generate_with_usage(prompt, max_new_tokens)[:2]

    def generate_with_usage(self, prompt, max_new_tokens):
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("Prompt must be a non-empty string")
        tokens = self.tokenizer.encode(prompt)
        eff_max = min(max_new_tokens, self.max_context - len(tokens))
        if not tokens or eff_max < 1:
            raise ValueError("Prompt must be non-empty and fit within the context capacity")
        request = _Request(tokens, eff_max)
        with self.lock:
            self.stats["requests"] += 1
        self.inbox.put(request)
        if any(slot.request is None or slot.finished for slot in self.slots):
            self.flags[self.max_slots] = 1
        request.done.wait()
        if request.error is not None:
            raise request.error
        return request.text, request.finish_reason, len(tokens), request.out_tok

    def _drive(self):
        while self.running:
            self.flags[self.max_slots] = 0
            self._pull(block=not any(slot.request for slot in self.slots))
            busy = [slot for slot in self.slots if slot.request is not None]
            if not busy:
                continue
            try:
                self._check(
                    self.lib.apex_run_decode_while(
                        self.handle,
                        self.max_slots,
                        self.wave_steps,
                        self.steps,
                        self.ring,
                        self.flags,
                    ),
                    "apex_run_decode_while",
                )
                for slot in busy:
                    self._drain(slot)
            except Exception as error:
                for slot in busy:
                    self._fail(slot, error)
            for slot in busy:
                if slot.finished:
                    self._finish(slot)

    def _pull(self, block):
        while self.running:
            try:
                item = (
                    self.inbox.get(timeout=1.0)
                    if block and not self.waiting
                    else self.inbox.get_nowait()
                )
            except queue.Empty:
                break
            if item is None:
                self.running = False
                return
            self.waiting.append(item)
            block = False
        for slot in self.slots:
            if slot.request is None and self.waiting:
                try:
                    self._admit(slot, self.waiting.popleft())
                except Exception as error:
                    self._fail(slot, error)

    def _admit(self, slot, request):
        with self.drain_lock:
            slot.request, slot.ids, slot.consumed, slot.finished = request, [], 0, False
            self.flags[slot.index] = 0
            self.steps[slot.index] = 0
        tokens = (ctypes.c_int32 * len(request.tokens))(*request.tokens)
        self._check(
            self.lib.apex_prefill_tokens(
                self.handle, slot.index, ctypes.cast(tokens, c_i32p), len(tokens), request.max_tokens
            ),
            "apex_prefill_tokens",
        )

    def _drain(self, slot):
        with self.drain_lock:
            if slot.request is None or slot.finished:
                return
            produced = int(self.steps[slot.index])
            if produced - slot.consumed > self.ring_stride:
                self.stats["ring_overflows"] += 1
                slot.consumed = produced - self.ring_stride
            base = slot.index * self.ring_stride
            while slot.consumed < produced and not slot.finished:
                tid = int(self.ring[base + slot.consumed % self.ring_stride])
                slot.consumed += 1
                slot.ids.append(tid)
                reason = None
                if tid == self.tokenizer.eos_id:
                    reason = "stop"
                elif len(slot.ids) >= slot.request.max_tokens:
                    reason = "length"
                if reason is not None:
                    self.flags[slot.index] = 1
                    self.flags[self.max_slots] = 1
                    slot.finished = True
                    slot.request.finish_reason = reason
                    out_ids = slot.ids[:-1] if slot.ids and slot.ids[-1] == self.tokenizer.eos_id else slot.ids
                    keep = len(slot.ids)
                    self.stats["tokens"] += keep
                    slot.request.out_tok = keep
                    slot.request.text = self.tokenizer.decode(out_ids)
                    slot.request.done.set()

    def _finish(self, slot):
        self._drain(slot)
        with self.drain_lock:
            request, ids = slot.request, slot.ids
            slot.request, slot.ids, slot.finished = None, [], False
        if request is None:
            return
        self.lib.apex_release_slot(self.handle, slot.index)
        if not request.done.is_set():
            out_ids = ids[:-1] if ids and ids[-1] == self.tokenizer.eos_id else ids
            self.stats["tokens"] += len(ids)
            request.out_tok = len(ids)
            request.text = self.tokenizer.decode(out_ids)
            request.done.set()

    def _fail(self, slot, error):
        with self.drain_lock:
            request = slot.request
            slot.request, slot.ids, slot.finished = None, [], False
        if request is not None and not request.done.is_set():
            self.lib.apex_release_slot(self.handle, slot.index)
            request.error = error
            request.done.set()

    def _watch(self):
        while self.running:
            busy = False
            for slot in self.slots:
                if slot.request is not None:
                    busy = True
                    self._drain(slot)
            time.sleep(self.poll_seconds if busy else 0.002)
