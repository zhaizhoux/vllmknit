# vllmknit

**Zero-dependency vLLM production serving config linter (`VM001`–`VM010`) and GPU/workload launch-command optimizer.**

Single Go binary. Catches exposed unauthenticated vLLM endpoints, unpinned `--trust-remote-code`, OOM-prone `--gpu-memory-utilization`, disabled prefix caching, broken tool-calling flags, and invalid tensor-parallel sizes before you deploy to expensive GPUs.

## Why vllmknit?

A single misconfigured `vllm serve` flag wastes GPU hours or crashes production pods under load:

| Production Footgun | Failure Mode | `vllmknit` Rule |
|---|---|---|
| Missing `--api-key` on `0.0.0.0:8000` | Unauthenticated GPU bill hijacking | `VM001 NO_API_KEY` (`HIGH`) |
| Literal `--api-key` in shell/YAML | Credential leaked into Git/CI logs | `VM002 HARDCODED_API_KEY` (`HIGH`) |
| `--trust-remote-code` without `--revision` | Unpinned remote Python execution | `VM003 TRUST_REMOTE_UNPINNED` (`HIGH`) |
| `--gpu-memory-utilization 0.98` | Peak KV-cache CUDA OOM crash | `VM004 DANGEROUS_GPU_MEM` (`HIGH`) |
| Missing `--enable-prefix-caching` | 50%–80% slower TTFT on multi-turn agents | `VM005 NO_PREFIX_CACHING` (`MEDIUM`) |
| Missing `--max-model-len` / odd `--tp` / half-set tool parser | Startup crash or head divisibility error | `VM006`, `VM007`, `VM008` |

## Quick Start

```bash
go install github.com/zhaizhoux/vllmknit/cmd/vllmknit@latest

# 1) Try the 100% offline lint -> tune -> self-verify demo
vllmknit demo

# 2) Audit a launch script, Docker Compose, or K8s YAML in CI
vllmknit lint ./deploy/vllm-serve.sh --fail-on high

# 3) Generate a hardened, 100/100 production vllm serve command
vllmknit tune --model Qwen/Qwen2.5-Coder-32B-Instruct --gpu h100-80 --gpus 2 --workload agent
```

## Real Demo Output (`vllmknit demo`)

```text
=== 1) Auditing Unhardened Production vLLM Script (`vllmknit lint`) ===
vllmknit — vLLM Production Serving Config Linter & Optimizer
============================================================
Source       : demo/serve-broken.sh | model=Qwen/Qwen2.5-Coder-32B-Instruct
Health Score : 0/100 (Grade F) | HIGH=3 MEDIUM=4 LOW=1

Findings
------------------------------------------------------------
  [HIGH  ] VM001 NO_API_KEY              (--api-key)
          vLLM OpenAI endpoint is exposed without `--api-key` or `VLLM_API_KEY` authentication.
          Fix: Pass `--api-key "${VLLM_API_KEY}"` or bind `--host 127.0.0.1` behind an authenticated gateway.
  [HIGH  ] VM003 TRUST_REMOTE_UNPINNED   (--trust-remote-code)
          `--trust-remote-code` executes Python from Hugging Face without a pinned `--revision <commit-sha>`.
          Fix: Pin an immutable commit SHA with `--revision <40-char-sha>` or disable `--trust-remote-code`.
  [HIGH  ] VM004 DANGEROUS_GPU_MEM       (--gpu-memory-utilization)
          `--gpu-memory-utilization 0.98` leaves <6% CUDA headroom and risks OOM crashes under peak KV-cache load.
          Fix: Use `0.88`-`0.92` for stable production serving.
  [MEDIUM] VM005 NO_PREFIX_CACHING       (--enable-prefix-caching)
          Automatic Prefix Caching is disabled; multi-turn agent & RAG workloads recompute shared system prefixes every turn.
          Fix: Add `--enable-prefix-caching` for 50%-80% lower TTFT on repeated prefixes.
  [MEDIUM] VM006 UNSET_MAX_MODEL_LEN     (--max-model-len)
          `--max-model-len` is unset; 128K-context models frequently OOM KV-cache allocation at startup.
          Fix: Explicitly cap `--max-model-len` (e.g. `16384` or `32768`) to match your VRAM budget.
  [MEDIUM] VM007 INVALID_TP_SIZE         (--tensor-parallel-size)
          `--tensor-parallel-size 3` is not a power of 2; standard GQA attention head counts fail divisibility.
          Fix: Use a power-of-2 tensor parallel size (1, 2, 4, or 8).
  [MEDIUM] VM008 INCOMPLETE_TOOL_CALLING (--tool-call-parser)
          `--enable-auto-tool-choice` is set without `--tool-call-parser` (vLLM refuses to start).
          Fix: Add `--tool-call-parser hermes` (Qwen) or `--tool-call-parser llama3_json` (Llama 3).
  [LOW   ] VM009 SWAP_SPACE_BLOAT        (--swap-space)
          `--swap-space 32` GB causes severe PCIe preemption stalls instead of fast backpressure.
          Fix: Keep `--swap-space` at `4`-`8` GB and cap `--max-num-seqs`.

=== 2) Generating Hardened Launch Command (`vllmknit tune`) ===
vllmknit — Recommended Production Launch Command
============================================================
Target : Qwen/Qwen2.5-Coder-32B-Instruct | 2x h100-80 (160 GB VRAM) | workload=agent

vllm serve Qwen/Qwen2.5-Coder-32B-Instruct \
  --host 0.0.0.0 --port 8000 \
  --api-key "${VLLM_API_KEY}" \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 65536 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --enable-auto-tool-choice \
  --tool-call-parser hermes

=== 3) Self-Verifying Tuned Command (`vllmknit lint`) ===
vllmknit — vLLM Production Serving Config Linter & Optimizer
============================================================
Source       : demo/serve-tuned.sh | model=Qwen/Qwen2.5-Coder-32B-Instruct
Health Score : 100/100 (Grade A) | HIGH=0 MEDIUM=0 LOW=0

PASS — vLLM serving command is hardened and optimized for production.
```

## Development

```bash
go test -count=1 -race -cover ./...
./scripts/smoke.sh
```

## License

MIT — see [LICENSE](LICENSE).
