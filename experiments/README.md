# Experiments on Apple M4 (macOS 26.6.2 / 25G83)

Converting with coremltools, compiling with `xcrun coremlcompiler`, then passing the
`.mlmodelc` text `model.mil` and `weights/weight.bin` to ane-native. Accuracy is the cosine
against PyTorch FP32 on the CPU unless stated otherwise. Measured 2026-12-02.

```sh
CC=/usr/bin/clang CXX=/usr/bin/clang++ cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
uv run --script loop_transformer.py   # or yolo.py (needs build/yolo11n.pt), llm.py, train_mlp.py
```

| File | What it does |
|---|---|
| `ane_run.cpp` | Run any compiled model; median of write + evaluate + read |
| `ane_loop.cpp` | Apply one block N times: host round trip vs linked ping-pong |
| `ane_ctypes.py` | Python binding to the C API (open / write / evaluate / linked / read) |
| `harness.py` | Convert a PyTorch module; compare torch CPU/MPS, Core ML CPU and CPU+ANE, ane-native |

## Results (median latency)

| Workload | torch CPU | torch MPS | Core ML CPU+ANE | ane-native | accuracy |
|---|---|---|---|---|---|
| MobileNetV2 (official benchmark) | – | – | 0.732 ms | 0.551 ms | validated by the benchmark |
| Looped transformer, 12 loops unrolled (d=512, S=128) | 29.7 ms | 18.6 ms | 2.43 ms | 2.29 ms | 1.00000 |
| Same, one block x12, host round trip | | | | 3.67 ms | 1.00000 |
| Same, one block x12, linked | | | | 3.33 ms | 1.00000 |
| YOLO11n 640x640, no NMS | 95.6 ms | 22.9 ms | 2.21 ms | 2.26 ms | 0.99998 |
| SmolLM2-135M-Instruct, per token | 25.3 ms (KV cache) | 107.7 ms (KV cache) | – | 9.37 ms (full 128 window) | 0.99963 vs HF; greedy answer identical |
| MNIST MLP training step (batch 128, SGD) | 0.58–0.74 ms | 0.95 ms | – | 0.43–0.73 ms | test 96.13% vs 96.47% (FP32) after 2 epochs |

## Findings

- ane-native is at most ~25% faster than Core ML CPU+ANE (MobileNetV2) and equal on YOLO11n
  and the unrolled transformer. The upstream "43%" did not reproduce on this macOS build.
- Looping a weight-shared block costs ~0.1–0.2 ms per call; unrolling is 1.45x faster than
  looping 12 times. Linked evaluation removes only ~10% of that. Dynamic loop counts (early
  exit) are possible but not free.
- An LLM runs without a KV cache by recomputing a fixed window; 135M parameters fit the
  256 MiB weight limit once the embedding / LM head stay on the CPU. Compile takes ~10 s.
- Training works: forward, hand-written backward and SGD in one FP16 graph, weights passed
  between two sessions by links. Gradients match autograd (1.5e-8 max weight difference).
- The 4096-per-axis limit applies to the graph builder only; MIL I/O with W=8400 worked.
