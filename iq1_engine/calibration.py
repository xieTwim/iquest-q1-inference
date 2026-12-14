"""Domain-general startup calibration for online block-diagonal GPTQ."""

from contextlib import contextmanager
from time import monotonic

CALIBRATION_TOKENS = 1024

CALIBRATION_PROMPTS = (
    "<|iquest_user|>Explain how cache-oblivious matrix transposition achieves optimal memory "
    "transfers across a multi-level cache hierarchy, and compare it with explicit tiled "
    "implementations.<|iquest_end|><|iquest_assistant|><think>A cache-oblivious algorithm "
    "recursively splits the matrix along its larger dimension until subproblems fit in cache, "
    "avoiding explicit block-size parameters while matching asymptotic transfer complexity. "
    "In practice, explicit tiling with hardware-tuned shared memory strides often outperforms "
    "recursion because it eliminates call overhead and enables coalesced vector loads.</think>"
    "Recursive divide-and-conquer partitioning minimizes cache misses across all levels without "
    "knowing cache sizes, whereas explicit tiling maximizes throughput on GPUs by matching "
    "warp-level coalescing and shared-memory bank layout.",
    "<|iquest_user|>Write a concise Python implementation of Dijkstra's shortest-path algorithm "
    "using a binary heap and analyze its time complexity on sparse graphs.<|iquest_end|>"
    "<|iquest_assistant|><think>We represent the directed weighted graph as an adjacency list "
    "mapping each vertex u to pairs (v, weight). Using heapq, each edge relaxation pushes a "
    "candidate distance, giving O((V + E) log V) time and O(V + E) memory.</think>"
    "```python\nimport heapq\n\ndef dijkstra(graph, src):\n    dist = {src: 0}\n    pq = [(0, src)]\n"
    "    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')):\n"
    "            continue\n        for v, w in graph.get(u, ()):\n            nd = d + w\n"
    "            if nd < dist.get(v, float('inf')):\n                dist[v] = nd\n"
    "                heapq.heappush(pq, (nd, v))\n    return dist\n```",
    "<|iquest_user|>Let A be a real symmetric positive-definite matrix of dimension n. Show why "
    "the Cholesky factorization A = L L^T exists and is unique when the diagonal entries of L "
    "are constrained to be positive.<|iquest_end|><|iquest_assistant|><think>Proceed by induction "
    "on n. Partition A into its leading scalar a_11 > 0, off-diagonal vector v, and trailing "
    "(n-1)x(n-1) block B. Setting l_11 = sqrt(a_11) and l_21 = v / l_11 leaves the Schur "
    "complement S = B - v v^T / a_11, which remains symmetric positive-definite because for "
    "any nonzero y, choosing x = [-v^T y / a_11; y] yields y^T S y = x^T A x > 0.</think>"
    "By induction on dimension using the Schur complement, every symmetric positive-definite "
    "matrix admits a unique lower-triangular Cholesky factor with strictly positive diagonal.",
    "<|iquest_user|>Summarize the tradeoffs between tensor parallelism and pipeline parallelism "
    "when serving Mixture-of-Experts language models under low-concurrency latency targets."
    "<|iquest_end|><|iquest_assistant|><think>Under low concurrency, pipeline bubbles dominate "
    "step latency because there are too few active microbatches to keep every stage busy. "
    "Tensor parallelism partitions each layer across all GPUs on the NVLink domain, turning "
    "memory bandwidth into lower per-token latency at the cost of small all-reduce collectives "
    "twice per layer.</think>At small batch sizes, tensor parallelism minimizes time-per-output-"
    "token by pooling HBM bandwidth across GPUs, while pipeline parallelism suffers from stage "
    "bubbles unless enough concurrent requests are in flight.",
    "<|iquest_user|>Prove that for any prime p and integer a not divisible by p, the map "
    "x -> a * x mod p is a bijection on {1, 2, ..., p - 1}, and deduce Fermat's little theorem."
    "<|iquest_end|><|iquest_assistant|><think>If a*x == a*y (mod p), then p divides a*(x - y). "
    "Since gcd(a, p) = 1, p divides x - y, so x = y in {1, ..., p-1}. An injective map on a "
    "finite set is bijective. Multiplying all elements on both sides gives a^(p-1) * (p-1)! == "
    "(p-1)! (mod p), and canceling (p-1)! yields a^(p-1) == 1 (mod p).</think>"
    "Because multiplication by a permutes the nonzero residues modulo p, equating the products "
    "of both sides and canceling (p - 1)! gives a^(p - 1) = 1 (mod p).",
    "<|iquest_user|>What causes false sharing in multithreaded C++ programs, and how can data "
    "structures be laid out to prevent it?<|iquest_end|><|iquest_assistant|><think>False sharing "
    "occurs when threads on different cores modify independent variables residing on the same "
    "64-byte cache line, triggering repeated coherency invalidations. Aligning per-thread "
    "counters to std::hardware_destructive_interference_size or separating read-only fields "
    "from frequently mutated fields removes the contention.</think>Padding or aligning hot "
    "per-thread fields to distinct cache lines eliminates unnecessary MESI coherency traffic.",
    "<|iquest_user|>Derive the closed-form solution for the linear recurrence x_n = 5 x_{n-1} "
    "- 6 x_{n-2} with initial conditions x_0 = 2 and x_1 = 5.<|iquest_end|><|iquest_assistant|>"
    "<think>The characteristic polynomial is r^2 - 5r + 6 = (r - 2)(r - 3) = 0, giving roots "
    "r = 2 and r = 3. Thus x_n = c_1 * 2^n + c_2 * 3^n. From c_1 + c_2 = 2 and 2 c_1 + 3 c_2 = 5, "
    "we obtain c_2 = 1 and c_1 = 1, so x_n = 2^n + 3^n.</think>The characteristic roots are 2 "
    "and 3, yielding the closed form x_n = 2^n + 3^n.",
    "<|iquest_user|>Explain how Sliding Window Attention reduces KV-cache memory growth while "
    "preserving long-range context when interleaved with full-attention layers.<|iquest_end|>"
    "<|iquest_assistant|><think>In a hybrid architecture, local sliding-window layers cap KV "
    "storage to a fixed ring buffer of length W, keeping attention FLOPs and bandwidth constant "
    "per token. Periodic full-attention layers aggregate global state across the full sequence, "
    "bounding memory usage without sacrificing distant dependencies.</think>Interleaving fixed-"
    "window ring-buffer attention layers with periodic full-attention layers lowers KV memory "
    "and decode bandwidth while retaining global context.",
)


@contextmanager
def uncapped_warmup(options):
    keys = ("batch_expert_cap", "per_req_expert_cap", "top_p_route", "router_w_thresh", "c335_mode")
    saved = {k: options[k] for k in keys if k in options}
    options.update({k: 0.0 if k in keys[2:] else 0 for k in saved})
    try:
        yield
    finally:
        options.update(saved)


def calibrate_gptq_bd(engines):
    """Run startup prefill over 1,024 general calibration tokens and repack W4 weights with GPTQ."""
    first = engines[0]
    tok = first.tokenizer
    start = monotonic()
    first.warmup_bd(1)
    try:
        left = CALIBRATION_TOKENS
        idx = 0
        while left > 0:
            text = CALIBRATION_PROMPTS[idx % len(CALIBRATION_PROMPTS)]
            idx += 1
            ids = tok.encode(text)[: min(left, first.max_context - 1)]
            if not ids:
                raise RuntimeError("calibration tokenizer produced empty sequence")
            first.calibrate_prefill(ids)
            left -= len(ids)
        repack = monotonic()
        first.warmup_bd(2, engines[1] if len(engines) > 1 else None)
    except BaseException:
        first.warmup_bd(3)
        raise
    end = monotonic()
    print(
        f"iq1_engine: online GPTQ calibration applied (tokens={CALIBRATION_TOKENS}, "
        f"repack_s={end - repack:.2f}, total_s={end - start:.2f})",
        flush=True,
    )
