# Experiments on Apple M4

Converting with coremltools, compiling with `coremltools.utils.compile_model`, then passing the
`.mlmodelc` text `model.mil` and `weights/weight.bin` to ane-native. Accuracy is the cosine
against PyTorch FP32 on the CPU unless stated otherwise. Measured 2026-12-02.

```sh
CC=/usr/bin/clang CXX=/usr/bin/clang++ cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
uv run --script loop_transformer.py   # also yolo.py (needs build/yolo11n.pt), llm.py, llm_kv.py,
                                      # train_mlp.py, train_cnn.py, train_transformer.py
```

| File | What it does |
|---|---|
| `ane_run.cpp` | Run any compiled model; median of write + evaluate + read |
| `ane_loop.cpp` | Apply one block N times: host round trip vs linked ping-pong |
| `ane_ctypes.py` | Python binding to the C API (open / write / evaluate / linked / read) |
| `harness.py` | Convert a PyTorch module; compare torch CPU/MPS, Core ML CPU and CPU+ANE, ane-native |
| `ane_train.py` | Trace forward + backward + SGD with make_fx and train on the ANE (`AneConv2d`, `AneLayerNorm`) |

## Results (median latency)

Two machines: **MacBook** = M4, 24 GB, macOS 26.6.2 (25G83); **mini** = Mac mini M4, 16 GB,
macOS 26.7 (25G229). Core ML is timed through Python `MLModel.predict`, ane-native through the
ctypes binding (write + evaluate + read), so both carry the same Python overhead. The
MobileNetV2 row comes from the upstream native benchmark. Run-to-run noise is about +/-10%.

### Inference

| Workload | machine | torch CPU | torch MPS | Core ML CPU+ANE | ane-native | accuracy |
|---|---|---|---|---|---|---|
| MobileNetV2 (upstream benchmark) | MacBook | – | – | 0.732 ms | 0.551 ms | validated by the benchmark |
| | mini | – | – | 0.566 ms | 0.406 ms | |
| Looped transformer, 12 loops unrolled (d=512, S=128) | MacBook | 33.1 ms | 18.0 ms | 2.44 ms | 2.12 ms | 1.00000 |
| | mini | 17.8 ms | 9.38 ms | 1.52 ms | 1.51 ms | 1.00000 |
| One block x12 in C++, host round trip / linked | MacBook | | | | 3.08 / 3.47 ms | 1.00000 |
| | mini | | | | 2.56 / 2.44 ms | 1.00000 |
| YOLO11n 640x640, no NMS | MacBook | 101 ms | 22.6 ms | 2.08 ms | 2.00 ms | 0.99998 |
| | mini | 47.8 ms | 10.1 ms | 1.44 ms | 1.45 ms | 0.99998 |
| SmolLM2-135M, per token, full 128 window, no KV cache | MacBook | 30.4 ms (KV cache) | 76.7 ms (KV cache) | – | 9.69 ms | 0.99963 vs HF; answer identical up to EOS |
| | mini | 12.8 ms (KV cache) | 25.4 ms (KV cache) | – | 6.18 ms | same |
| SmolLM2-135M with KV cache, CONTEXT 128: host / linked cache | MacBook | | | | 8.82 / 8.44 ms | 64 greedy tokens identical to torch |
| | mini | | | | 6.32 / 5.96 ms | same |
| Same, CONTEXT 512: host / linked cache | MacBook | | | | 15.15 / 11.95 ms | same |
| | mini | | | | 9.18 / 7.89 ms | same |

### Larger models in one session (library cap raised with ANE_MAX_BYTES)

Full 128-token window, no KV cache, per token. "ANE weights" is the compiled weight.bin.

| Model | machine | ANE weights | compile | torch CPU | torch MPS | ane-native | answer |
|---|---|---|---|---|---|---|---|
| SmolLM2-360M-Instruct | MacBook | 601 MB | 39 s | 39.3 ms | 34.1 ms | 14.6 ms | identical to torch up to EOS |
| Qwen2.5-0.5B-Instruct | mini | 683 MB | 11 s | 35.4 ms | 26.3 ms | 20.6 ms | identical |
| SmolLM2-1.7B-Instruct | mini | 3.0 GB | 86 s | 108.7 ms | 77.7 ms | 133.7 ms | identical |

With a KV cache (`llm_kv.py`, CONTEXT 256, mini). torch MPS is the Hugging Face KV-cache
generate from the table above.

| Model | host cache | linked cache | torch MPS | answer |
|---|---|---|---|---|
| SmolLM2-135M-Instruct (CONTEXT 512) | 9.36 ms | 7.90 ms | 25.35 ms | identical |
| SmolLM2-360M-Instruct | 15.99 ms | 14.71 ms | 34.1 ms (MacBook) | identical |
| SmolLM2-1.7B-Instruct | 131.45 ms | 125.75 ms | 77.7 ms | same first 2 lines, then differs (FP16) |

### Vision-language model (SmolVLM-256M-Instruct, one 512 x 512 view, MacBook)

| Part | torch CPU | torch MPS | Core ML CPU+ANE | ane-native | accuracy |
|---|---|---|---|---|---|
| SigLIP encoder + connector (64 image tokens) | 345 ms | 148 ms | 52.8 ms | 53.4 ms | 0.99995 |
| Language model with KV cache, per token | | | | 7.95 ms | answer identical to HF FP32 |

With image splitting (Hugging Face default, mini): 16 tiles + 1 global view = 17 views,
1088 image tokens, prompt 1140 tokens, CONTEXT 1280. Encoding all 17 views on the ANE takes
3.06 s (cosine 0.99993 vs HF); prefill + answer 15.7 s, 15.53 ms per answer token. The answer
differs from HF FP32 in wording ("there is" vs "we can see") but describes the same scene.

### Power (mini, `power_bench.py`)

SoC power from IOReport "Energy Model" (`build/ane_power`, no root): CPU + GPU + ANE + DRAM +
fabric. Not wall power (no fan, SSD, power supply). Each row is a 10 s window of repeated work.

| Workload | rate | CPU | GPU | ANE | DRAM | SoC total | energy |
|---|---|---|---|---|---|---|---|
| idle | | 1.23 W | 0.07 W | 0.00 W | 0.17 W | 1.78 W | |
| YOLO11n ane-native | 713 image/s | 1.66 W | 0.07 W | 4.23 W | 0.65 W | 7.78 W | 10.9 mJ/image |
| YOLO11n torch MPS | 97.6 image/s | 7.20 W | 7.39 W | 0 | 1.19 W | 17.47 W | 179 mJ/image |
| YOLO11n torch CPU | 20.6 image/s | 7.88 W | 0.07 W | 0 | 0.66 W | 9.68 W | 470 mJ/image |
| SmolLM2-135M ane-native (linked KV, 512) | 88.0 token/s | 1.62 W | 0.07 W | 1.22 W | 1.67 W | 6.63 W | 75 mJ/token |
| SmolLM2-135M torch MPS | 38.9 token/s | 6.93 W | 0.73 W | 0 | 1.04 W | 10.16 W | 261 mJ/token |
| SmolLM2-135M torch CPU | 88.6 token/s | 5.26 W | 0.07 W | 0 | 1.69 W | 9.25 W | 104 mJ/token |

The ane-native LLM rate counts generated tokens only, but its time includes feeding the
~30 prompt tokens one by one, so it understates the decode rate.

### Training (time per step)

| Workload | machine | torch CPU | torch MPS | ane-native | result |
|---|---|---|---|---|---|
| MNIST MLP, hand-written backward, batch 128, 2 epochs | MacBook | 0.58–0.74 ms | 0.95 ms | 0.43–0.73 ms | test 96.13% (torch FP32 96.47%) |
| | mini | 0.26–0.28 ms | 0.48 ms | 0.21 ms | same |
| MNIST CNN (2 conv + linear), autograd step, batch 64, 2 epochs | MacBook | 9.7 ms | 2.70 ms | 1.76 ms | test 97.25% (torch FP32 97.73%) |
| | mini | 4.59 ms | 1.78 ms | 0.97 ms | same |
| Char GPT (2 layers, d=128, 0.42M params), batch 16 x 64, 3000 steps, all FP16 | MacBook | | | 3.97 ms | **diverges** (validation loss 6.18) |
| Same, FP32 master weights on the host | MacBook | 18.7 ms | 8.47 ms | 4.95 ms | validation loss 2.008 (torch 1.988 / 2.024) |
| | mini | 10.2 ms | 6.88 ms | 2.69 ms | same |
| Same, Adam (lr 3e-3) on FP32 host weights | MacBook | 11.0 ms (Adam) | 11.1 ms (Adam) | 4.31 ms | validation loss 1.731 (torch 1.728 / 1.749) |

## Findings

- Inference: ane-native beats Core ML CPU+ANE clearly only on MobileNetV2 (1.33x MacBook,
  1.39x mini; upstream reports 1.45x on macOS 26.7.1). On YOLO11n and the transformer the two
  are within noise. The ANE itself is what is fast: 7–20x torch MPS on these models.
- Looping a weight-shared block costs ~0.1–0.2 ms per call; unrolling 12 loops is ~1.45x
  (MacBook) / ~1.7x (mini) faster. Linked evaluation gains little over a host round trip.
- LLM: 135M parameters fit the 256 MiB weight limit once the embedding / LM head stay on the
  CPU. KV cache: all layers' keys / values in one [1, 30, 192, CONTEXT] input (32-input
  limit), updated in the graph with a one-hot blend; concatenating onto the cache fails ANE
  compilation. At CONTEXT 512 linked evaluation saves 14–21% by keeping the cache on the ANE
  side, the clearest case for ane-native's links.
- Training is where ane-native adds something Core ML cannot do (Core ML has no training
  path for these models). What it takes:
  - the ANE rejects rank-0 tensors: seed the backward with a [1, 1] cotangent (vjp) and keep
    the loss rank 2;
  - the ANE rejects conv / conv_transpose with non-constant weights, and Core ML cannot
    convert convolution_backward: AneConv2d does forward and backward as im2col matmuls
    (per-tap matmuls with K = 1 crash the ANE compiler);
  - Core ML's layer_norm needs a constant gamma: AneLayerNorm spells it out;
  - all-FP16 SGD diverges on the transformer because FP16 parameters cannot absorb small
    updates; FP32 master weights on the host with a loss scale of 1024 fix it at ~25% cost.
- The 256 MiB cap is the library's own constant, not the ANE's. Raised to 4 GiB, one
  session held 3.0 GB of weights (SmolLM2-1.7B); compile time grows to 86 s. Beyond 2 GiB
  the staging write also needed chunking (macOS write() rejects counts above INT_MAX).
  At 1.7B the ANE is slower than MPS per token, and a KV cache barely helps
  (133.7 -> 125.8 ms), so streaming 3 GB of weights per token is the limit, not
  the attention window.
- VLM: SmolVLM-256M runs end to end (image encoder session + cached language model) with
  the same answer as Hugging Face FP32. The encoder is as fast on Core ML as on ane-native.
- Adam runs on the host next to the FP32 master weights; its second moment would underflow
  in FP16 on the ANE.
- The 4096-per-axis limit applies to the graph builder only; MIL I/O with W=8400 worked.
- ane-native reads the text `model.mil` of a compiled `.mlmodelc`, not the `.mlpackage`.
