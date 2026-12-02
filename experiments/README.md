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

Core ML is timed through Python `MLModel.predict`; ane-native through the ctypes binding
(write + evaluate + read), so both carry the same Python overhead. The MobileNetV2 row comes
from the upstream native benchmark. Run-to-run noise is about +/-10%.

| Workload | torch CPU | torch MPS | Core ML CPU+ANE | ane-native | accuracy |
|---|---|---|---|---|---|
| MobileNetV2 (upstream benchmark) | – | – | 0.732 ms | 0.551 ms | validated by the benchmark |
| Looped transformer, 12 loops unrolled (d=512, S=128) | 33.1 ms | 18.0 ms | 2.44 ms | 2.12 ms | 1.00000 |
| Same, one block | 3.22 ms | 2.41 ms | 0.337 ms | 0.305 ms | 1.00000 |
| One block x12 in C++, host round trip / linked | | | | 3.08 / 3.47 ms | 1.00000 |
| One block x24 in C++, host round trip / linked | | | | 7.24 / 6.51 ms | |
| YOLO11n 640x640, no NMS | 101 ms | 22.6 ms | 2.08 ms | 2.00 ms | 0.99998 |
| SmolLM2-135M-Instruct, per token (48 tokens) | 30.4 ms (KV cache) | 76.7 ms (KV cache) | – | 9.69 ms (full 128 window) | 0.99963 vs HF; greedy answer identical up to EOS |
| SmolLM2-135M with KV cache, CONTEXT 128: host / linked cache | | | | 8.82 / 8.44 ms | 64 greedy tokens identical to torch |
| Same, CONTEXT 512: host / linked cache | | | | 15.15 / 11.95 ms | 64 greedy tokens identical to torch |
| MNIST MLP training step (batch 128, SGD) | 0.58–0.74 ms | 0.95 ms | – | 0.43–0.73 ms | test 96.13% vs 96.47% (FP32) after 2 epochs |

## Findings

- Core ML / ane-native: MobileNetV2 1.33x (upstream reports 1.45x on macOS 26.7.1, outside
  this machine's 26.6.2), the looped transformer 1.10–1.15x, YOLO11n 1.04x.
- Looping a weight-shared block costs ~0.1–0.2 ms per call; unrolling 12 loops is ~1.45x
  faster. Linked evaluation shows no reliable gain over the host round trip (within noise).
- An LLM runs without a KV cache by recomputing a fixed window, so cost grows with the square
  of the window. 135M parameters fit the 256 MiB weight limit once the embedding / LM head stay
  on the CPU. Compile takes ~10 s. torch MPS is slow here because of per-token overhead of
  `generate` on a tiny model, not the GPU itself.
- KV cache: all layers' keys / values in one [1, 30, 192, CONTEXT] input (32-input limit),
  updated in the graph with a one-hot blend. Concatenating the new key onto the cache fails
  ANE compilation. At CONTEXT 128 it is only ~10% faster than recomputing the window (the
  single-token step is matrix-vector bound); at 512 linked evaluation saves ~20% by keeping
  the 2 x 30 x 192 x 512 cache off the host.
- Training works only as far as tested: a hand-written backward for a small MLP in one FP16
  graph, weights passed between two sessions by links. Gradients match autograd (1.5e-8).
- The 4096-per-axis limit applies to the graph builder only; MIL I/O with W=8400 worked.
- ane-native reads the text `model.mil` of a compiled `.mlmodelc`, not the `.mlpackage`.
