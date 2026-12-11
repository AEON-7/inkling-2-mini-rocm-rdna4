---
license: apache-2.0
tags:
- rocm
- rdna4
- gfx1201
- vllm
- inkling
- inkling-2-mini
- dspark
- speculative-decoding
- recipe
- benchmark
pretty_name: Inkling-2-Mini on 2x Radeon AI PRO R9700 (ROCm RDNA4) verified r7 recipe
---

# Inkling-2-Mini on 2x Radeon AI PRO R9700 (gfx1201): verified r7 recipe

**Mirrors:** [GitHub: AEON-7/inkling-2-mini-rocm-rdna4](https://github.com/AEON-7/inkling-2-mini-rocm-rdna4) ·
[Hugging Face dataset: AEON-7/inkling-2-mini-rocm-rdna4-recipe](https://huggingface.co/datasets/AEON-7/inkling-2-mini-rocm-rdna4-recipe)

This package contains the recipe, launch script, engine packaging diff and benchmark data only. It contains **no model
weights** and **no container image**. Get the weights from [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
and build the engine as described below.

Best verified serving recipe for **Inkling-2-Mini** (Thinking Machines; looped multimodal MoE, 26B total / 3.5B active,
with the vision tower and the bundled DSpark drafter) on **two AMD Radeon AI PRO R9700** cards, using the **r7** engine:
upstream vLLM plus open PR [vllm-project/vllm#70848](https://github.com/vllm-project/vllm/pull/70848)
"[ROCm][Model] Inkling 2 mini".

Measured 2026-12-10. Raw data is in [`data/`](data/), the launch script is [`serve_r7_inkling_tp2.sh`](serve_r7_inkling_tp2.sh),
and the benchmark clients are in [`bench/`](bench/).

## Winning configuration

| Setting | Value |
|---|---|
| Layout | one server, tensor parallel 2 (`--tensor-parallel-size 2`) |
| Speculative decoding | DSpark, `--speculative-config '{"method":"dspark","num_speculative_tokens":4,"draft_sample_method":"probabilistic"}'` (depth 4) |
| GPU memory utilization | 0.90 |
| Context | `--max-model-len 131072` |
| Batch | `--max-num-seqs 8` |
| Prefix caching | on (`--enable-prefix-caching`) |
| Graphs | HIP graphs on (no `--enforce-eager`) |
| `VLLM_INKLING2_ROCM_ACT_QUANT` | unset (same as 0) |
| Vision | on, `--limit-mm-per-prompt '{"image":4}'` |
| Other | `--disable-custom-all-reduce`, `NCCL_P2P_DISABLE=1`, `VLLM_ROCM_USE_AITER=0`, `HSA_ENABLE_SDMA=0`, `GPU_MAX_HW_QUEUES=1`, expandable_segments off |
| Parsers | `--reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice` |

Memory: about 27.3 GB of 32.6 GB used per card at util 0.90 with the vision tower loaded, leaving about 5.4 GB free per card.

## Hardware and software

- 2x AMD Radeon AI PRO R9700, gfx1201 (RDNA4), 32 GB each (31.9 GiB reported by rocm-smi). Host RAM 122 GiB.
- Engine image: `aeon-local/aeon-vllm-ultimate-rocm:inkling2-r7-pr70848-dev-2026-12-07`
  (image id `c4568d15fda9`), vLLM `0.35.0rc1.dev462+g0cb50bb38`, torch `2.14.0+rocm10.1.0`, TheRock ROCm 10.1.0, Python 3.14.
- Baseline engine "r6": `inkling2-r6` (vLLM `0.34.0rc1.dev1237+g6ebfebae4`, ROCm 10.0.0 stack), run with prefix caching off
  and no speculative decoding, util 0.80.

## Launch

```bash
MODEL_DIR=/path/to/Inkling-2-Mini HOST=127.0.0.1 PORT=8000 bash serve_r7_inkling_tp2.sh
```

All paths, the bind address, port, served name and API key are parameters (see the script header). The defaults are the
verified configuration above. Equivalent docker command:

```bash
docker run -d --name inkling-r7 --network host \
  --device /dev/kfd --device /dev/dri --group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g /dev/dri/renderD128)" \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined --ipc=host --shm-size 16g \
  -e HIP_VISIBLE_DEVICES=0,1 -e ROCR_VISIBLE_DEVICES=0,1 \
  -e VLLM_ROCM_USE_AITER=0 -e HSA_ENABLE_SDMA=0 -e GPU_MAX_HW_QUEUES=1 -e NCCL_P2P_DISABLE=1 -e VLLM_NO_USAGE_STATS=1 \
  -v "$MODEL_DIR":/model:ro -v "$PWD/.triton-cache":/root/.cache/triton \
  aeon-local/aeon-vllm-ultimate-rocm:inkling2-r7-pr70848-dev-2026-12-07 \
  /model --served-model-name Inkling-2-Mini --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 2 --max-model-len 131072 --max-num-seqs 8 --gpu-memory-utilization 0.90 \
  --max-logprobs 1000 --enable-prefix-caching --disable-custom-all-reduce \
  --limit-mm-per-prompt '{"image":4}' --override-generation-config '{"max_new_tokens": 8192}' \
  --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling \
  --speculative-config '{"method":"dspark","num_speculative_tokens":4,"draft_sample_method":"probabilistic"}'
```

The first start compiles Triton kernels; later starts reuse the cache directory.

## What a reader needs to rebuild the engine

The r7 image exists only on our build host. It was never pushed to a registry. It does **not** depend on unpublished
model patches: it is PR #70848 as-is plus one packaging commit.

- Source: vLLM PR #70848 head `1d001add440472dbbaf3c78b5a5a5f6dba168cd6` (PR branch merged with upstream main `ea1e6f65f`).
- Plus packaging commit `0cb50bb38` (build/packaging only, no model code changes): gfx1201-only build,
  AITER JIT prebuild off, an `aeon-inkling` Docker stage with `/opt/aeon/entrypoint.sh` that unsets
  `PYTORCH_*_ALLOC_CONF` (so expandable_segments cannot be enabled), and env
  `VLLM_ROCM_USE_AITER=0 HSA_ENABLE_SDMA=0 GPU_MAX_HW_QUEUES=1`. Full diff: [`image/r7-packaging.diff`](image/r7-packaging.diff) (180 lines).
- Build: `docker buildx bake -f docker/docker-bake-rocm.hcl aeon` from a **standalone clone** (a git worktree fails in the
  version-calc stage because its `.git` file points outside the build context). Expect several hours from a cold cache.
- Our earlier in-house patches (research hooks, gfx12 decode kernels, batch-invariant MoE, etc.) are **not** in r7.
- The PR is still open and has moved since `1d001add4` (later commits changed the `VLLM_INKLING2_ROCM_ACT_QUANT` handling),
  so pin `1d001add4` to reproduce these numbers.
- Weights: `thinkingmachines/Inkling-2-Mini` from Hugging Face. The DSpark drafter ships inside the checkpoint
  (`mtp.safetensors`, block size 8), so no separate drafter download is needed. On ROCm the depth must be 1..7.

## Tuning results

Throughput sweep: temperature 0.6, 384 output tokens, `ignore_eos`, single stream = 8 sequential requests,
concurrency 8 = 16 requests. "tok/s" is net output tokens per second (aggregate for concurrency 8).
Acceptance rate = accepted draft tokens / drafted tokens, single stream. Prompt categories: **math** (GSM8K chain-of-thought),
**code**, **judge** (rubric scoring that returns JSON), **chat** (creative writing).

### Stock Inkling-2-Mini, TP=2, by DSpark depth

| depth | math 1 / 8 | code 1 / 8 | judge 1 / 8 | chat 1 / 8 | acceptance math / code / judge / chat |
|---|---|---|---|---|---|
| 0 (no spec) | 64.3 / 275.3 | 63.0 / 264.7 | 64.4 / 270.9 | 64.4 / 284.2 | – |
| 3 | 53.3 / 336.1 | 48.8 / 351.7 | 50.0 / 315.6 | 39.1 / 320.6 | 0.61 / 0.52 / 0.51 / 0.31 |
| 3 (warm rerun) | 57.3 / 473.7 | 50.2 / 391.2 | 50.0 / 305.9 | 39.0 / 314.5 | 0.61 / 0.52 / 0.51 / 0.31 |
| **4 (chosen)** | **131.7 / 485.4** | **111.9 / 390.9** | **115.5 / 341.8** | **76.7 / 305.6** | **0.59 / 0.46 / 0.48 / 0.23** |
| 5 | 132.5 / 432.0 | 109.1 / 378.9 | 110.6 / 326.7 | 76.2 / 286.3 | 0.50 / 0.38 / 0.39 / 0.20 |
| 6 | 129.2 / 489.2 | 116.0 / 385.7 | 102.5 / 343.1 | 75.2 / 277.9 | 0.43 / 0.37 / 0.30 / 0.17 |
| 7 | 138.1 / 485.2 | 103.5 / 362.8 | 97.1 / 313.4 | 72.8 / 258.9 | 0.41 / 0.28 / 0.25 / 0.15 |

Depth 4 vs no speculation, single stream: math 2.05x, code 1.78x, judge 1.79x, chat 1.19x.
At concurrency 8: math 1.76x, code 1.48x, judge 1.26x, chat 1.08x.

Depth 4 was chosen because the judge category (the production workload) is best at single stream (115.5 tok/s) and
tied for best at concurrency 8 (341.8 vs 343.1 for depth 6). It is also best for chat and for code at concurrency 8.
Depths 5-7 win math at single stream only slightly (132-138 vs 131.7).

### Depth 4 with the deployed judge checkpoint

The live server runs a locally modified Inkling-2-Mini checkpoint (same architecture, vision tower intact). Same config:

| | math 1 / 8 | code 1 / 8 | judge 1 / 8 | chat 1 / 8 | acceptance math / code / judge / chat |
|---|---|---|---|---|---|
| TP=2, depth 4 | 119.9 / 389.3 | 108.1 / 379.2 | 103.5 / 325.4 | 80.3 / 304.7 | 0.50 / 0.43 / 0.40 / 0.25 |

Live server counters after verification traffic: acceptance 0.498, 2.99 accepted tokens per step.

### Other levers at TP=2, depth 4 (stock weights)

| variant | math 1 / 8 | code 1 / 8 | judge 1 / 8 | chat 1 / 8 |
|---|---|---|---|---|
| baseline (depth 4) | 131.7 / 485.4 | 111.9 / 390.9 | 115.5 / 341.8 | 76.7 / 305.6 |
| ACT_QUANT=0 | 131.9 / 485.7 | 111.9 / 393.5 | 115.4 / 380.6 | 76.6 / 299.4 |
| ACT_QUANT=1 | 111.8 / 511.1 | 111.6 / 405.7 | 107.5 / 370.1 | 80.5 / 321.6 |
| prefix caching off | 132.1 / 479.0 | 112.0 / 395.9 | 94.7 / 328.3 | 76.7 / 303.2 |
| RCCL `NCCL_MIN_NCHANNELS=4` | 132.2 / 487.1 | 112.2 / 392.5 | 115.8 / 389.2 | 76.9 / 300.0 |
| eager (no graphs) | 63.1 / 402.3 | 53.4 / 371.2 | 55.1 / 341.4 | 36.4 / 260.9 |

Concurrency-8 numbers vary by roughly 10% between repeats of the same config (for example judge concurrency 8:
341.8 baseline vs 380.6 with ACT_QUANT=0, which is otherwise identical), so small differences at concurrency 8 are noise.

### Two TP=1 replicas (one per card, round-robin), stock weights

| depth | math 1 / 8 | code 1 / 8 | judge 1 / 8 | chat 1 / 8 |
|---|---|---|---|---|
| 0 | 52.7 / 108.2 | 53.1 / 100.0 | 53.0 / 103.5 | 53.2 / 106.6 |
| 4 | 92.0 / 404.8 | 81.9 / 331.4 | 69.7 / 297.8 | 56.2 / 254.4 |
| 5 | 96.9 / 414.1 | 79.2 / 332.7 | 67.8 / 294.5 | 53.9 / 245.7 |

Two replicas lose to one TP=2 server at both single stream and concurrency 8 in every category.

### Versus r6

- GSM8K-300 wall time on the deployed judge checkpoint: r7 441 s vs r6 1258 s, **2.85x faster**, at equal or better accuracy.
- r6 ran without prefix caching and without speculative decoding. No per-category throughput sweep was run on r6.

## Quality checks

GSM8K, first 300 test items, gsm8k_cot_llama-style prompt, temperature 1.0, concurrency 8. PR #70848 target: 92.33 flexible / 91.67 strict.

| run | flexible | strict | wall |
|---|---|---|---|
| r6, deployed judge checkpoint, live | 97.00 | 96.67 | 1258 s |
| **r7 TP=2 depth 4, deployed judge checkpoint, live** | **97.67** | **97.00** | **441 s** |
| r7 TP=2 depth 4, deployed judge checkpoint, bench server | 95.67 | 95.00 | 465 s |
| r7 TP=2 depth 3, stock | 96.33 | 96.00 | 451 s |
| r7 TP=2 depth 4 ACT_QUANT=1, stock | 97.33 | 96.67 | 455 s |

- Rubric parity, 20 grading prompts, temperature 0, r7 vs r6 on the deployed checkpoint: live 16/20 identical scores,
  20/20 within 1 point, mean absolute difference 0.20 (bench server: 15/20 identical, 20/20 within 1 point, mean 0.25).
- Functional checks on the live r7 server: text PASS, image input PASS (described a red circle), tool call PASS
  (`get_weather` with `{"city":"Tokyo"}`, finish `tool_calls`), reasoning PASS (separate reasoning field, no think tags in content),
  logprobs (top_logprobs=20) with speculative decoding PASS. See [`bench/verify_live_r7.txt`](bench/verify_live_r7.txt).
- Coherence: 4/4 prompts sane on each quality run.

## What did not work

- **DSpark depth 3** (the PR's own recipe): single-stream speed near eager mode (about 50 tok/s, below the 64 tok/s of no
  speculation), cold and warm, with unchanged acceptance. It appears to miss HIP-graph capture on this build.
- **Two TP=1 replicas**: slower than one TP=2 server everywhere, and it needs a load-balancing proxy.
- **`VLLM_INKLING2_ROCM_ACT_QUANT=1`**: changes outputs (acceptance shifts), no clear speed win.
- **Eager mode**: about half the single-stream speed of graphs. HIP graphs are stable and essential on gfx1201.
- **Prefix caching off**: no gain, and judge-category acceptance drops (0.48 to 0.35).
- Depths 8 and above are rejected: DSpark on ROCm allows 1..7.

## Files

- `LICENSE`: Apache-2.0.
- `serve_r7_inkling_tp2.sh`: sanitized launch script (parameterized paths, host, port, key file).
- `image/r7-packaging.diff`: the packaging commit on top of PR head `1d001add4`.
- `bench/sweep.py`: throughput client (categories math/code/judge/chat, single stream and concurrency 8, spec metrics).
- `bench/evalq.py`: GSM8K-300, rubric parity, logprobs checks. Needs the GSM8K test split (first 300 items) as `./gsm8k_test_first300.jsonl`.
- `bench/test_judge_vision.py`: text, image, tool-call and reasoning checks.
- `bench/verify_live_r7.txt`: live verification output.
- `data/sweep_*.json`: raw sweep results per configuration. Runs on the deployed judge checkpoint use the `judgeckpt` suffix.
- `data/sweep_summary.csv`: all sweep cells in one table.
- `data/q_*/`, `data/r6_live/`, `data/final_live/`: GSM8K per-item results, rubric scores, coherence outputs.
- `data/gsm8k_summary.csv`: GSM8K summary per run.

Sanitization: host addresses, internal served-model names and local paths were replaced; timestamps that carried a zone
abbreviation now carry the UTC offset. No keys are included.

## License

Apache-2.0 (see [`LICENSE`](LICENSE)). The packaging diff applies to vLLM, which is Apache-2.0.
