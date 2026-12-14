import argparse
from concurrent.futures import Future
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib
import inspect
import json
import os
import queue
import secrets
import signal
import socket
import sys
import threading
import time
import traceback

MAX_NEW_TOKENS = 32768
MAX_CONTEXT = 65536
MAX_BODY_BYTES = 16 * 1024 * 1024
MODEL_NAME = "IQuest-Q1"
DEFAULT_ENGINE = "iq1_engine.engine:IQ1Engine"


def _validate_max_tokens(request, max_context):
    max_tokens = request.get("max_tokens", min(MAX_NEW_TOKENS, max_context - 1))
    if type(max_tokens) is not int or not 0 < max_tokens < max_context:
        raise ValueError("max_tokens must be an integer between 1 and max_context - 1")
    return max_tokens


def parse_request(body, max_context):
    try:
        request = json.loads(body)
    except Exception:
        raise ValueError("Request body must be valid JSON")
    if not isinstance(request, dict):
        raise ValueError("Request must be a JSON object")
    prompt = request.get("prompt")
    if not isinstance(prompt, str):
        raise ValueError("Prompt must be a string")
    return prompt, _validate_max_tokens(request, max_context)


def parse_chat_request(body, max_context):
    try:
        request = json.loads(body)
    except Exception:
        raise ValueError("Request body must be valid JSON")
    if not isinstance(request, dict):
        raise ValueError("Request must be a JSON object")
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    parts = []
    for item in messages:
        if not isinstance(item, dict):
            raise ValueError("Each message must be an object")
        role = item.get("role")
        content = item.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise ValueError("Invalid message role or content")
        parts.append(f"<|iquest_{role}|>{content}<|iquest_end|>")
    parts.append("<|iquest_assistant|><think>")
    return "".join(parts), _validate_max_tokens(request, max_context)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    disable_nagle_algorithm = True

    def __init__(self, address, max_context=MAX_CONTEXT, api_key=None):
        self.address_family = socket.getaddrinfo(*address, type=socket.SOCK_STREAM)[0][0]
        super().__init__(address, Handler)
        self.max_context = max_context
        self.api_key = api_key
        self.pending = queue.Queue()
        self.lock = threading.Lock()
        self.active_generations = 0
        self.ready = False
        self.errors = 0


class Handler(BaseHTTPRequestHandler):
    disable_nagle_algorithm = True
    protocol_version = "HTTP/1.1"
    server_version = "iq1-engine/1.0"
    sys_version = ""
    timeout = 900

    def log_message(self, fmt, *args):
        return

    def reply(self, status, value, headers=()):
        payload = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            for name, header_value in headers:
                self.send_header(name, header_value)
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_HEAD(self):
        if self.path != "/health":
            self.send_error(404)
            return
        with self.server.lock:
            ready = self.server.ready
        self.send_response(200 if ready else 503)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if self.path != "/health":
            self.send_error(404)
            return
        with self.server.lock:
            ready = self.server.ready
            idle = ready and self.server.active_generations == 0
        self.reply(
            200 if ready else 503,
            {"ready": ready},
            headers=(("X-Worker-Idle", "1" if idle else "0"),),
        )

    def _authorized(self):
        if not self.server.api_key:
            return True
        try:
            values = self.headers.get_all("Authorization", [])
            if len(values) != 1:
                return False
            presented = values[0].encode("latin1")
        except UnicodeEncodeError:
            return False
        return secrets.compare_digest(presented, f"Bearer {self.server.api_key}".encode("utf-8"))

    def do_POST(self):
        if self.path not in ("/v1/completions", "/v1/chat/completions"):
            self.send_error(404)
            return
        is_chat = self.path == "/v1/chat/completions"
        if not self._authorized():
            self.send_error(401, explain="Unauthorized")
            return
        try:
            length = int(self.headers["Content-Length"])
            if not 0 <= length <= MAX_BODY_BYTES:
                raise ValueError("Invalid request size")
            raw = self.rfile.read(length)
            prompt, max_tokens = (parse_chat_request if is_chat else parse_request)(
                raw, self.server.max_context
            )
        except (KeyError, TypeError, ValueError, RecursionError) as error:
            self.send_error(400, explain=str(error))
            return
        future = Future()
        with self.server.lock:
            if not self.server.ready:
                self.send_error(503, explain="Service not ready")
                return
            self.server.active_generations += 1
            self.server.pending.put((prompt, max_tokens, future))
        try:
            text, finish, nprompt, nout = future.result()
        except ValueError:
            self.send_error(400, explain="Prompt must be non-empty and fit the context")
            return
        except Exception:
            self.send_error(500, explain="Generation failed")
            return
        finally:
            with self.server.lock:
                self.server.active_generations -= 1
        now = int(time.time())
        usage = dict(prompt_tokens=nprompt, completion_tokens=nout, total_tokens=nprompt + nout)
        if is_chat:
            self.reply(
                200,
                {
                    "usage": usage,
                    "id": "chatcmpl-iq1",
                    "object": "chat.completion",
                    "created": now,
                    "model": MODEL_NAME,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": finish,
                        }
                    ],
                },
            )
        else:
            self.reply(
                200,
                {
                    "usage": usage,
                    "id": "cmpl-iq1",
                    "object": "text_completion",
                    "created": now,
                    "model": MODEL_NAME,
                    "choices": [
                        {
                            "index": 0,
                            "text": text,
                            "finish_reason": finish,
                            "logprobs": None,
                        }
                    ],
                },
            )


def _dispatch(server, engine):
    counted = getattr(engine, "generate_with_usage", None)
    detailed = getattr(engine, "generate_detailed", None)
    tok = getattr(engine, "tokenizer", None)
    while True:
        item = server.pending.get()
        if item is None:
            return
        prompt, max_tokens, future = item
        if not future.set_running_or_notify_cancel():
            continue
        try:
            if counted:
                text, finish, n, m = counted(prompt, max_tokens)
            else:
                text, finish = (
                    detailed(prompt, max_tokens)
                    if detailed
                    else (engine.generate(prompt, max_tokens), "stop")
                )
                if tok is None:
                    from iq1_engine.tokenizer import IQ1Tokenizer

                    tok = IQ1Tokenizer(server.model_dir)
                n, m = len(tok.encode(prompt)), len(tok.encode(text or ""))
            future.set_result((text or "", finish, int(n), int(m)))
        except ValueError as error:
            future.set_exception(error)
        except Exception as error:
            server.errors += 1
            sys.stderr.write(
                "iq1_engine: generation error %s\n%s"
                % (type(error).__name__, "".join(traceback.format_tb(error.__traceback__)))
            )
            future.set_exception(RuntimeError("generation failed"))


def _gpu_groups(tp, replicas):
    if tp == 8:
        return [list(range(8))]
    if replicas == 1:
        return [[0, 1, 2, 3]]
    return [[0, 1, 2, 3], [4, 5, 6, 7]]


def load_and_capture_engines(args, warmup=None):
    module, name = args.engine.split(":", 1)
    factory = getattr(importlib.import_module(module), name)
    groups = _gpu_groups(args.tp, args.replicas)
    engines = []
    for replica, gpu_ids in enumerate(groups):
        options = {
            "world": args.tp,
            "gpu_ids": gpu_ids,
            "replica": replica,
            "max_batch": args.slots if args.slots else (2 if args.tp == 8 else 1),
            "quant": args.quant,
            "hot_layers": args.hot_layers,
            "mtp_head": args.mtp_head,
            "max_q": args.max_q,
            "use_e1_moe": int(args.w4_moe_kernel),
            "e1_hadamard": int(args.hadamard),
            "mtp_v_draft": args.mtp_v_draft,
            "mtp_v_draft_mode": args.mtp_v_draft_mode,
            "mtp_split_kv": args.mtp_split_kv,
            "fused_g64_moe": int(args.fused_g64_moe),
            "moe_splitk": int(args.moe_splitk),
            "use_w22_post": int(args.fused_post_attn_router),
            "fuse_w2_scatter": int(args.fuse_w2_scatter),
            "use_nvls": int(args.lamport_ar),
            "nvls_wire": 0,
            "use_e3_head": int(args.l2_head),
            "target_head_w4": int(args.target_head_w4),
            "target_head_fp8": int(args.target_head_fp8),
            "shortlist_size": args.shortlist_size,
            "relax_post_think_prose": args.relax_post_think_prose,
            "relaxed_delta": args.relaxed_delta,
            "think_relaxed_delta": args.think_relaxed_delta,
            "top_p_route": args.top_p_route,
            "router_w_thresh": args.router_w_thresh,
            "router_k_min": args.router_k_min,
            "c335_mode": args.verify_prefix_reuse,
            "router_top_k": args.router_top_k,
            "batch_expert_cap": args.batch_expert_cap,
            "per_req_expert_cap": args.per_req_expert_cap,
            "batch_expert_protect_top1": args.batch_expert_protect_top1,
            "skip_layers": args.skip_layers,
            "skip_moe_layers": args.skip_moe_layers,
            "prefill_tile": args.prefill_tile,
            "short_ctx": int(args.short_ctx),
            "wave_steps": args.wave_steps,
            "warmup": False,
            "lib": args.lib,
            "mtp_hnorm_scale": args.mtp_hnorm_scale,
            "cache_w13_ram": args.cache_w13_ram,
            "warmup_bd": replica == 0 and args.calibrate_bd,
            "w2_had64": int(args.w2_had64),
        }
        if args.w13_w2:
            options["w13_w2"] = 1
            if args.w2_down_w2_range:
                options["w2_down_start"], options["w2_down_stop"] = args.w2_down_w2_range
        if args.dense_qo_w4:
            options.update(
                dense_qo_hyb=1 if args.dense_qo_kv == "fp8" else 2,
                dense_qo_cold80=args.dense_qo_layers == "cold80",
                dense_qo_cold85=args.dense_qo_layers == "cold85",
                dense_qo_gptq=args.dense_qo_gptq,
                moe_bd=args.gptq_bd,
            )
        if warmup is not None:
            from iq1_engine.calibration import uncapped_warmup

            warmup.enter_context(uncapped_warmup(options))
        kwargs = {
            "model_path": args.model,
            "rank": replica,
            "world_size": args.tp,
            "device": f"cuda:{gpu_ids[0]}",
            "max_context": args.max_context,
            "engine_options": options,
        }
        try:
            parameters = inspect.signature(factory).parameters
            if "engine_options" not in parameters and not any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
            ):
                kwargs.pop("engine_options")
        except (TypeError, ValueError):
            pass
        try:
            engines.append(factory(**kwargs))
        except BaseException:
            with ExitStack() as cleanup:
                for e in engines:
                    cleanup.callback(e.close)
            raise
    return engines


def build_engines(args):
    with ExitStack() as cleanup:
        restore = args.calibrate_bd and (
            args.batch_expert_cap
            or args.per_req_expert_cap
            or args.top_p_route
            or args.router_w_thresh
            or args.verify_prefix_reuse
        )
        with ExitStack() as warmup:
            engines = load_and_capture_engines(args, warmup if restore else None)
            for e in engines:
                cleanup.callback(e.close)
            if args.calibrate_bd:
                from iq1_engine.calibration import calibrate_gptq_bd

                calibrate_gptq_bd(engines)
        if restore:
            for e in engines:
                if args.top_p_route or args.router_w_thresh:
                    e.set_decode_routing(args.top_p_route, args.router_w_thresh, args.router_k_min)
                elif (args.batch_expert_cap or args.per_req_expert_cap) and hasattr(
                    e, "set_decode_caps"
                ):
                    e.set_decode_caps(args.batch_expert_cap, args.per_req_expert_cap)
                if args.verify_prefix_reuse:
                    e.set_verify_prefix_reuse(args.verify_prefix_reuse)
        cleanup.pop_all()
        return engines


def cache_default():
    setting = os.getenv("IQ1_BD_HOST_CACHE")
    if setting in ("0", "1"):
        return setting == "1"
    try:
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        return False
    for name in ("memory.max", "memory/memory.limit_in_bytes"):
        try:
            with open("/sys/fs/cgroup/" + name) as f:
                ram = min(ram, int(f.read()))
        except (OSError, ValueError):
            pass
    return ram >= (512 << 30)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Hopper (sm_90a) OpenAI-compatible inference server for IQuest-Q1"
    )
    add = parser.add_argument
    default_model = os.getenv("MODEL") or os.getenv("MODEL_DIR")
    add(
        "--model",
        default=default_model,
        required=default_model is None,
        help="Path to the original BF16 IQuest-Q1 checkpoint directory (with optional mtp/ subdir)",
    )
    add("--host", default="0.0.0.0")
    add("--port", default=8000, type=int)
    add("--max-context", default=MAX_CONTEXT, type=int)
    add(
        "--api-key",
        default=os.environ.get("API_KEY"),
        help="Optional Bearer API key for POST endpoints",
    )
    add("--engine", default=DEFAULT_ENGINE)
    add("--lib", default=None, help="Path to libiq1_engine.so (default $IQ1_ENGINE_LIB)")

    # Parallelism & topology
    add("--tp", default=int(os.environ.get("IQ1_TP", 4)), type=int, choices=(4, 8),
        help="Tensor-parallel world size per replica (4 or 8; default 4)")
    add("--replicas", default=2, type=int, choices=(1, 2),
        help="Number of TP4 replicas on 8 GPUs (default 2; ignored when --tp 8)")
    add("--slots", default=0, type=int,
        help="Concurrent sequence slots per replica (0 = 1 for TP4, 2 for TP8)")

    # Online quantization & GPTQ calibration
    add("--quant", default="w4_hot7", choices=("fp8", "w4", "w4_hot7", "w3"),
        help="MoE quantization mode (default w4_hot7: W4A16 with trailing FP8 layers)")
    add("--hot-layers", type=int, choices=(0, 2, 7), default=2,
        help="Number of trailing MoE layers kept in FP8 under w4_hot7 (default 2)")
    add("--w4-moe-kernel", default=True, action=argparse.BooleanOptionalAction,
        help="Use fused W4A16 Hopper MoE decode/prefill kernels (default on)")
    add("--hadamard", default=True, action=argparse.BooleanOptionalAction,
        help="Apply Hadamard-128 rotation to W4 MoE inputs, routers, and gate/up weights (default on)")
    add("--gptq-bd", action=argparse.BooleanOptionalAction, default=None,
        help="Run online block-diagonal GPTQ calibration on startup (default on for W4 MoE)")
    add("--w2-had64", default=False, action=argparse.BooleanOptionalAction,
        help="Apply group-64 Hadamard rotation to MoE down projections (default off)")
    add("--w13-w2", default=False, action=argparse.BooleanOptionalAction,
        help="Experimental 2-bit gate/up quantization with Hadamard-128 and GPTQ on L1..80")
    add("--w2-down-w2-range", default="", metavar="START,STOP",
        help="With --w13-w2, apply 2-bit down quantization on [START,STOP), e.g. 16,56")
    add("--dense-qo-w4", action=argparse.BooleanOptionalAction, default=True,
        help="Use W4A16 decode kernels for dense Q and O projections (default on)")
    add("--dense-qo-kv", choices=("fp8", "bf16"), default="fp8",
        help="KV projection format when --dense-qo-w4 is enabled (default fp8)")
    add("--dense-qo-layers", choices=("all", "cold80", "cold85"), default="cold85",
        help="Layers using W4 Q/O decode projections (default cold85)")
    add("--dense-qo-gptq", action=argparse.BooleanOptionalAction, default=None,
        help="Apply online 128-col GPTQ to W4 Q/O projections (default follows --gptq-bd)")
    add("--cache-w13-ram", action=argparse.BooleanOptionalAction, default=cache_default(),
        help="Cache BF16 MoE weights in host RAM during TP4 GPTQ repack (IQ1_BD_HOST_CACHE=0 disables)")

    # LM Head
    add("--l2-head", default=True, action=argparse.BooleanOptionalAction,
        help="Enable L2-persistent Hopper MMA LM head (default on)")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--target-head-fp8", action=argparse.BooleanOptionalAction,
                        help="Per-row FP8 target LM head (default on; disable for BF16)")
    target.add_argument("--target-head-w4", action="store_true",
                        help="Pack target 160K LM head to W4")

    # MTP speculative decoding & optional relaxed verification
    add("--max-q", default=8, type=int,
        help="Verification width per speculative step (8 = chain draft K=7; 1 disables MTP)")
    add("--mtp-head", choices=("shortlist", "full"),
        help="MTP draft vocabulary mode (overridden by --mtp-v-draft)")
    add("--mtp-v-draft", type=int, choices=(0, 32768, 49152, 65536, 160000), default=49152,
        help="Compact MTP draft vocabulary size (0 or 160000 = full vocab; default 49152)")
    add("--mtp-v-draft-mode", choices=("multilingual", "permuted", "prefix"), default="multilingual",
        help="Compact draft shortlist strategy when V_draft < 160000 (default multilingual)")
    add("--shortlist-size", default=49152, type=int)
    add("--mtp-split-kv", type=int, default=1, choices=(1, 2, 4),
        help="Draft SWA KV split factor for batch=1")
    add("--mtp-hnorm-scale", type=float, default=1.0,
        help="Optional MTP hnorm scale multiplier (default 1.0)")
    add("--relaxed-delta", default=0.0, type=float,
        help="Optional relaxed speculative verification logit-loss tolerance (default 0.0 = exact greedy)")
    add("--relax-think-delta", dest="think_relaxed_delta", default=0.0, type=float,
        help="Optional relaxed verification tolerance inside <think> (default 0.0 = exact greedy)")
    add("--relax-post-think-prose", action=argparse.BooleanOptionalAction, default=True,
        help="Restrict relaxed verification to non-math prose tokens after </think> when delta > 0")

    # Communication, routing, attention & graph execution
    add("--lamport-ar", default=True, action=argparse.BooleanOptionalAction,
        help="Enable Lamport P2P push AllReduce fused with RMSNorm (default on)")
    add("--fused-post-attn-router", default=True, action=argparse.BooleanOptionalAction,
        help="Fuse post-attention Lamport AllReduce with MoE routing on TP4/TP8 (default on)")
    add("--fuse-w2-scatter", default=False, action=argparse.BooleanOptionalAction,
        help="Fuse W4 down-projection scatter directly into Lamport peer buffers on TP4")
    add("--fused-g64-moe", action=argparse.BooleanOptionalAction, default=False,
        help="Single-launch group-64 W4 MoE kernel (without W2 Hadamard)")
    add("--moe-splitk", action=argparse.BooleanOptionalAction, default=False,
        help="Split-K W4 MoE decode kernel (without W2 Hadamard)")
    add("--router-top-k", default=8, type=int, choices=(4, 5, 6, 7, 8),
        help="Active MoE experts per token (default 8)")
    add("--top-p-route", default=0.0, type=float,
        help="Dynamic cumulative-probability MoE expert pruning threshold (0 disables)")
    add("--router-w-thresh", default=0.0, type=float,
        help="Dynamic minimum-weight MoE expert pruning threshold (0 disables)")
    add("--router-k-min", default=4, type=int, choices=(4, 5),
        help="Minimum experts kept under dynamic routing pruning")
    add("--verify-prefix-reuse", type=int, choices=(0, 1, 2), default=0,
        help="Adaptive verify-width expert pruning for TP4 Q8 verification (0=off, 1=aggressive, 2=mild)")
    add("--batch-expert-cap", type=int, default=0,
        help="Optional batch-level decode expert pool cap (0 disables, or 8..256)")
    add("--per-req-expert-cap", type=int, choices=(0, 14, 16, 24), default=0,
        help="Optional per-request decode expert pool cap (overrides --batch-expert-cap)")
    add("--batch-expert-protect-top1", action="store_true",
        help="Always retain each token's top-1 expert when expert capping is active")
    add("--skip-layers", default=None, help="Optional comma-separated layer indices (1..87) to skip")
    add("--skip-moe-layers", default=None, help="Optional comma-separated MoE layer indices (1..87) to skip")
    add("--prefill-tile", type=int, choices=(24, *range(32, 257, 32)), default=256,
        help="Prefill tile size in tokens (default 256)")
    add("--short-ctx", action=argparse.BooleanOptionalAction, default=True,
        help="Use specialized short-context BF16 GQA kernel up to 2048 KV tokens (default on)")
    add("--wave-steps", default=1024, type=int,
        help="Maximum device-side decode steps per CUDA Graph while-loop launch")

    args = parser.parse_args(argv)
    if not 0.25 <= args.mtp_hnorm_scale <= 4.0:
        parser.error("invalid --mtp-hnorm-scale")
    w4 = args.quant in ("w4", "w4_hot7")
    if args.mtp_v_draft is not None or args.mtp_head == "full":
        args.mtp_v_draft = args.mtp_v_draft or 160000
        args.mtp_head = "full" if args.mtp_v_draft == 160000 else "shortlist"
        if args.mtp_head == "shortlist":
            args.shortlist_size = args.mtp_v_draft
    args.fused_g64_moe = args.fused_g64_moe and w4 and args.w4_moe_kernel and not args.w2_had64
    args.moe_splitk = (
        args.moe_splitk
        and w4
        and args.w4_moe_kernel
        and not args.w2_had64
        and not args.fused_g64_moe
    )
    rotate = w4 and args.w4_moe_kernel and args.hadamard
    if args.gptq_bd is None:
        args.gptq_bd = w4 and args.w4_moe_kernel
    if args.w13_w2 and (args.quant != "w4_hot7" or not rotate or args.w2_had64 or not args.gptq_bd):
        parser.error("--w13-w2 requires w4_hot7, --w4-moe-kernel, --hadamard, --gptq-bd, and --no-w2-had64")
    if args.w2_down_w2_range:
        try:
            first, stop = map(int, args.w2_down_w2_range.split(","))
        except ValueError:
            parser.error("--w2-down-w2-range expects START,STOP")
        if not args.w13_w2 or not 1 <= first < stop <= 81 or stop - first > 40:
            parser.error("--w2-down-w2-range needs --w13-w2 and 1..40 layers within 1..80")
        args.w2_down_w2_range = (first, stop)
    if args.dense_qo_gptq is None:
        args.dense_qo_gptq = args.gptq_bd
    args.calibrate_bd = args.gptq_bd or (args.dense_qo_w4 and args.dense_qo_gptq)
    if args.gptq_bd and not w4:
        parser.error("--gptq-bd requires W4 quantization")
    if args.w2_had64 and not rotate:
        parser.error("--w2-had64 requires W4, --w4-moe-kernel, and --hadamard")
    if not 0.0 <= args.relaxed_delta <= 3.4028234663852886e38:
        parser.error("invalid --relaxed-delta")
    if not 0.0 <= args.think_relaxed_delta <= 3.4028234663852886e38:
        parser.error("invalid --relax-think-delta")
    args.fused_post_attn_router = (
        args.fused_post_attn_router and args.lamport_ar and args.w4_moe_kernel and args.tp in (4, 8)
    )
    args.fuse_w2_scatter = (
        args.fuse_w2_scatter and args.tp == 4 and args.fused_post_attn_router and w4
    )
    if args.target_head_fp8 is None:
        args.target_head_fp8 = not args.target_head_w4
    if args.batch_expert_cap or args.per_req_expert_cap:
        args.batch_expert_protect_top1 = True
    if args.batch_expert_cap and not 8 <= args.batch_expert_cap <= 256:
        parser.error("--batch-expert-cap must be 0 or 8..256")
    if not 0.0 <= args.top_p_route <= 1.0 or not 0.0 <= args.router_w_thresh <= 3.4028234663852886e38:
        parser.error("invalid routing threshold")
    if args.top_p_route or args.router_w_thresh:
        if not (w4 and args.fused_post_attn_router and args.router_top_k in (7, 8)):
            parser.error("dynamic routing requires W4 MoE, --fused-post-attn-router, and top-k 7 or 8")
        if args.batch_expert_cap or args.per_req_expert_cap:
            parser.error("expert caps cannot be combined with dynamic routing pruning")
    if args.max_context < 2:
        raise ValueError("max_context must be at least 2")
    return args


def main(argv=None):
    args = parse_args(argv)
    stop = threading.Event()
    received = {}

    def handle_signal(signum, _frame):
        received["signum"] = signum
        stop.set()

    for name in ("SIGTERM", "SIGINT"):
        signal.signal(getattr(signal, name), handle_signal)

    server = Server((args.host, args.port), args.max_context, args.api_key or None)
    server.model_dir = args.model
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True).start()
    engines, workers = [], []
    try:
        engines = build_engines(args)
        from iq1_engine.engine import WARMUP_PROMPT

        for engine in engines:
            engine.generate(WARMUP_PROMPT, 8)
        for engine in engines:
            for _ in range(max(1, getattr(engine, "max_slots", 1))):
                worker = threading.Thread(target=_dispatch, args=(server, engine), daemon=True)
                worker.start()
                workers.append(worker)
        with server.lock:
            server.ready = True
        print(
            f"iq1_engine: serving on {args.host}:{args.port} tp={args.tp} replicas={len(engines)} "
            f"slots={len(workers)} quant={args.quant} hot_layers={args.hot_layers} "
            f"hadamard={int(args.hadamard)} gptq_bd={int(args.gptq_bd)} dense_qo_w4={int(args.dense_qo_w4)} "
            f"mtp_q={args.max_q} mtp_v_draft={args.mtp_v_draft} mode={args.mtp_v_draft_mode} "
            f"lamport={int(args.lamport_ar)} fused_router={int(args.fused_post_attn_router)} "
            f"top_k={args.router_top_k} relaxed_delta={args.relaxed_delta}",
            flush=True,
        )
        stop.wait()
    finally:
        with server.lock:
            server.ready = False
        for _ in workers:
            server.pending.put(None)
        server.shutdown()
        server.server_close()
        for engine in engines:
            try:
                engine.close()
            except Exception as error:
                sys.stderr.write("iq1_engine: close error %s\n" % type(error).__name__)
    signum = received.get("signum")
    return 128 + signum if signum else 0


if __name__ == "__main__":
    sys.exit(main())
