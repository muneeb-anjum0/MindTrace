# Local benchmark observations

Measured 2026-12-12 on Intel Core 5 210H, NVIDIA RTX 5050 Laptop GPU (8,151 MiB), driver 620.73.04, Fedora Linux kernel 7.3.7, Python 3.12.16. The sample is small and the CPU and CUDA builds differ, so these results are only a record of these local runs. The runs used `scripts/benchmark.py`, three measured samples after one warm-up, and local Qwen3VL-4B-Instruct Q4_K_M (2,497,281,664 bytes). The prompt asked for the Red Planet; context 1,024, maximum 16 tokens, temperature 0, top-p 1, seed 2026. The script used the completion endpoint rather than the chat template.

| Measurement | CPU | CUDA |
| --- | ---: | ---: |
| Runtime build | b1-64812a7 | b1-1579b02 |
| Requested GPU layers | 0 | 99 |
| Cold server startup (one observation) | 2.321 s | 3.073 s |
| Warm request latency, median (range) | 1.650 s (1.612–1.658) | 0.211 s (0.211–0.212) |
| Completion tokens / full request time, median | 8.49 tokens/s | 75.70 tokens/s |

The throughput includes prompt processing and HTTP request overhead; it is **not decode-only throughput**. Startup includes server launch and model loading, and is not included in the warm request latency. The two runtime builds differ, so this is not an isolated GPU speedup comparison. In a separate CUDA smoke with the same model and requested offload, `nvidia-smi` attributed 2,746 MiB GPU memory to the owned server process. A requested GPU layer count alone does not prove offload.

The same CPU run's synthetic application fixture used four queued tasks and no model inference for application timing. Median in-process `/health/live` latency was 1.028 ms; four-task planning 0.893 ms; queue claim 1.965 ms; statistics aggregation 0.544 ms; JSON export 3.020 ms. Evaluation throughput was 53,019 evaluations/s over 12 calls to one simple case. These figures are fixture-specific, not network or production workload results. Queue enqueue was one observation (7.276 ms). 

Reproduce from the repository with the appropriate local server path and model path:

```bash
MINDTRACE_LLAMA_SERVER_BINARY=/path/to/llama-server uv run python scripts/benchmark.py \
  --samples 3 --warmups 1 --context-size 1024 --max-tokens 16 \
  --model /path/to/model.gguf --backend cpu --output benchmark.json
```

For CUDA use `--backend cuda --gpu-layers 99` and configure the runtime's shared-library search path. Confirm GPU use independently. No model or driver was installed or changed for these measurements.

## Persistence and lease recovery

On the same machine on 2026-12-12, the synthetic fixture was extended to time
the SQLite response, telemetry and runtime-configuration persistence transaction
and the transaction that recovers and reclaims an expired task lease. Five
measured samples followed one warm-up. Median persistence time was **1.073 ms**
(range 0.976–1.113 ms); median expired-lease recovery and claim was **2.766 ms**
(range 2.681–3.298 ms). The fixture used one-case experiments, synthetic
responses, and deliberately set lease expiry in the database; fixture creation
and simulated expiry were outside the measured intervals. This is not an
end-to-end process-crash recovery benchmark and does not include inference.

```bash
uv run python scripts/benchmark.py --samples 5 --warmups 1 --output benchmark.json
```
