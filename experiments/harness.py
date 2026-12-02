"""Convert a PyTorch module to MIL, run it on ane-native, and compare with Core ML and PyTorch.

All inputs and outputs must be rank-4 [1, C, H, W] tensors (ane-native's planar I/O rule).
"""

import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

EXPERIMENTS = Path(__file__).resolve().parent
ANE_RUN = EXPERIMENTS / "build" / "ane_run"
MODELS = EXPERIMENTS / "build" / "models"
WARMUP_ITERATIONS = 5


@dataclass(frozen=True)
class Result:
    backend: str
    median_ms: float
    outputs: dict


def convert(name, module, example_inputs, output_names):
    """Trace and convert to an FP16 ML program; returns the .mlpackage path."""
    package = MODELS / f"{name}.mlpackage"
    if package.exists():
        return package
    traced = torch.jit.trace(module.eval(), tuple(example_inputs.values()), check_trace=False)
    program = ct.convert(
        traced,
        inputs=[ct.TensorType(name=key, shape=value.shape, dtype=np.float32)
                for key, value in example_inputs.items()],
        outputs=[ct.TensorType(name=key, dtype=np.float32) for key in output_names],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        skip_model_load=True,
    )
    MODELS.mkdir(parents=True, exist_ok=True)
    program.save(str(package))
    return package


def compiled_directory(package):
    """Compile .mlpackage to .mlmodelc once; ane-native reads its text model.mil."""
    compiled = package.with_suffix(".mlmodelc")
    if not compiled.exists():
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(package), str(package.parent)],
                       check=True, capture_output=True)
    return compiled


def run_ane_native(package, inputs, output_shapes, iterations):
    io_directory = package.with_suffix(".io")
    io_directory.mkdir(exist_ok=True)
    for key, value in inputs.items():
        value.astype(np.float32).tofile(io_directory / f"in_{key}.f32")
    completed = subprocess.run(
        [str(ANE_RUN), str(compiled_directory(package)), str(io_directory), str(iterations)],
        capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip())
    print(completed.stdout.strip())
    median_line = next(line for line in completed.stdout.splitlines() if line.startswith("median"))
    outputs = {key: np.fromfile(io_directory / f"out_{key}.f32", dtype=np.float32).reshape(shape)
               for key, shape in output_shapes.items()}
    return Result("ane-native", float(median_line.split()[1]), outputs)


def time_calls(call, iterations):
    for _ in range(WARMUP_ITERATIONS):
        result = call()
    latencies = []
    for _ in range(iterations):
        start = time.perf_counter()
        result = call()
        latencies.append((time.perf_counter() - start) * 1000)
    return statistics.median(latencies), result


def run_coreml(package, inputs, compute_units, label, iterations):
    model = ct.models.MLModel(str(package), compute_units=compute_units)
    median, outputs = time_calls(lambda: model.predict(inputs), iterations)
    return Result(label, median, {key: np.asarray(value) for key, value in outputs.items()})


def run_torch(module, inputs, output_names, device, iterations):
    module = module.to(device).eval()
    tensors = [torch.from_numpy(value).to(device) for value in inputs.values()]

    def call():
        with torch.inference_mode():
            result = module(*tensors)
        if device == "mps":
            torch.mps.synchronize()
        return result if isinstance(result, tuple) else (result,)

    median, outputs = time_calls(call, iterations)
    module.to("cpu")
    return Result(f"torch {device}", median,
                  {key: value.float().cpu().numpy() for key, value in zip(output_names, outputs)})


def cosine(first, second):
    first, second = first.ravel().astype(np.float64), second.ravel().astype(np.float64)
    return float(first @ second / (np.linalg.norm(first) * np.linalg.norm(second) + 1e-30))


def compare(name, module, example_inputs, output_names, iterations=50, include_mps=True):
    """Benchmark every backend; accuracy is measured against PyTorch FP32 on the CPU."""
    package = convert(name, module, example_inputs, output_names)
    inputs = {key: value.numpy() for key, value in example_inputs.items()}
    reference = run_torch(module, inputs, output_names, "cpu", iterations)
    output_shapes = {key: value.shape for key, value in reference.outputs.items()}
    results = [reference]
    if include_mps and torch.backends.mps.is_available():
        results.append(run_torch(module, inputs, output_names, "mps", iterations))
    results.append(run_coreml(package, inputs, ct.ComputeUnit.CPU_ONLY, "Core ML CPU", iterations))
    results.append(run_coreml(package, inputs, ct.ComputeUnit.CPU_AND_NE, "Core ML CPU+ANE",
                              iterations))
    results.append(run_ane_native(package, inputs, output_shapes, iterations))
    print(f"\n== {name} ==")
    for result in results:
        accuracy = min(cosine(result.outputs[key].reshape(output_shapes[key]),
                              reference.outputs[key]) for key in output_names)
        print(f"{result.backend:16s} {result.median_ms:8.3f} ms   cosine vs fp32 {accuracy:.5f}")
    return results
