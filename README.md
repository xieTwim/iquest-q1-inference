# A Scratch-Built Hopper Inference Engine for IQuest-Q1

[中文版](README.zh-CN.md)

This repo shares the inference engine we built from scratch for [IQuest-Q1](https://huggingface.co/IQuestLab/IQuest-Q1) (a 320B MoE model with 88 layers, 256 experts, and a companion recursive MTP head) on a single 8×H200 node. The constraints were at most 2 concurrent requests, a 1 MB source limit, and cold start straight from the original BF16 weights with no pre-quantized checkpoints.

The codebase is under 600 KB of C++20, Hopper (`sm_90a`) CUDA, and a thin Python wrapper, with no PyTorch at runtime. Running all 88 layers on 8×H200 (`2×TP4`) with `K=7` MTP drafting, we measured **5.91 ms/step** and **1,602 tok/s** across both replicas (`τ = 4.97`). Adding position-decayed verify routing and streaming MoE loads later reduced full 88-layer step latency to **5.51 ms/step** (median prefill under 20 ms).

## Architecture: zero-PyTorch 2×TP4

We wrote the engine from scratch instead of modifying vLLM or SGLang. A general framework does not fit in 1 MB; concurrency capped at 2 makes single-request latency the main bottleneck; and writing our own C++20/CUDA runtime made it straightforward to fuse communication with MoE routing and run the decode loop on GPU.

Splitting the 8 GPUs into two independent `TP=4` replicas outperformed a single `TP=8` instance. Each replica runs in one process with four pinned GPU threads serving one request at a time, so the two active requests prefill, speculate, and finish independently. To remove per-step host scheduling overhead, we capture the whole decode cycle (drafting, target verification, KV compaction, and cross-rank stop consensus) in a CUDA Graph conditional `WHILE` loop and stream accepted tokens back through a mapped host ring buffer.

## Quantization and startup GPTQ

At `B=1`, decode is limited by HBM bandwidth, and the 87 MoE layers account for almost all weight reads:

- **MoE experts (layers 1–85)**: W4A16 with an online 128-point Hadamard rotation to suppress activation outliers; 4-bit weights unpack in registers directly into BF16 tensor cores.
- **Last two MoE layers (layers 86–87)**: kept in FP8 to preserve accuracy on the most sensitive layers.
- **Attention**: Q and O projections on layers 1–85 use W4A16; K/V projections use FP8; the KV cache stays BF16.
- **Target LM head**: per-row FP8 across the 160K vocabulary, cutting head bandwidth in half.

Pre-quantized checkpoints were disallowed, and plain 4-bit rounding hurts reasoning accuracy. Right after loading BF16 safetensors, one replica forwards 1,024 general tokens, runs block-diagonal GPTQ calibration and in-place repacking on GPU in a few seconds, and copies the repacked weights to the second replica over NVLink.

## Kernels and communication

- **Attention**: QKV projection, QK-Norm, partial RoPE, and KV-cache writes run in a single fused kernel. BF16 GQA splits into a short-context kernel and a split-KV long-context kernel, both supporting sliding windows and attention sinks.
- **Communication and routing**: Instead of NCCL, we use a Lamport P2P push AllReduce (adapted from TensorRT-LLM and vLLM) fused with residual add and RMSNorm. After attention, one kernel runs the AllReduce, RMSNorm, Hadamard transform, MoE router, and job planning together, overlapped with O-projection via Hopper PDL.
- **L2 cache preservation**: Cold MoE expert weights are fetched with streaming cache hints so they do not evict the L2-resident LM head.

## MTP speculative decoding

Using the official MTP layer, each step drafts a chain of `K=7` tokens. Once MoE latency dropped, scoring all 160K vocabulary rows seven times per step became a major bottleneck. We quantized the draft head to W4 and reduced its vocabulary to 49,152 tokens so the whole draft head stays resident in Hopper's L2 cache. Taking a naive prefix (`0..49151`) dropped high-ID tokens and reduced `τ` by ~6%; selecting the shortlist by BPE merge priority restored `τ` while keeping the speedup.

Inside the 8-token verification chain, later positions are discarded much more often than early ones. Keeping the full expert count on early positions and tapering active experts toward the tail cut ~0.4 ms/step across all 88 layers (`5.91 ms → 5.51 ms`) with zero skipped layers.

We also added relaxed verification for prose: digits, operators, LaTeX commands, and logic words stay strictly greedy, while ordinary prose tokens can accept a draft within a small logit margin, raising `τ` close to 5.

## What we tried and dropped

- **Skipping 14 MoE layers**: reached `5.34 ms/step` and `1,765 tok/s`, but lost ~3.7 percentage points in accuracy, so we kept all 88 layers.
- **Uniform `top-p` expert pruning**: cost ~4.7 percentage points across all 87 MoE layers, worse than tapering only along the speculative tail.
- **Prefix draft shortlist (`0..49151`)**: faster per step, but lowered `τ` until replaced by BPE merge-rank ordering.

## Code layout

`csrc/` holds the Hopper `sm_90a` CUDA kernels, C++20 runtime, and BF16 safetensors loader; `iq1_engine/` holds the thin Python wrapper and startup calibration code. Licensed under [Apache License 2.0](LICENSE); third-party attributions are in [NOTICE](NOTICE).
