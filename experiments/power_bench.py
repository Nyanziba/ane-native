# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["torch==2.7.0", "torchvision==0.22.0", "coremltools==9.0", "numpy==2.2.6",
#                 "ultralytics==8.3.150", "transformers==4.52.4", "safetensors==0.5.3",
#                 "huggingface_hub==0.33.0"]
# ///
"""Power and energy per inference: ANE (ane-native) vs torch MPS / CPU on the same work.

Power comes from build/ane_power (IOReport "Energy Model", SoC only: no fan, SSD or power
supply losses). Each workload repeats for WINDOW_SECONDS while ane_power samples.

usage: uv run --script power_bench.py   (after the cmake build and yolo.py / llm_kv.py once)
"""

import subprocess
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from ultralytics import YOLO

import ane_ctypes
import harness
import llm_kv
from yolo import RawDetections

WINDOW_SECONDS = 10
WARMUP_SECONDS = 2
POWER_TOOL = harness.EXPERIMENTS / "build" / "ane_power"
# Channels that are parts of a larger channel (per core, per cluster, GPU inside GPU Energy).
SUMMED_ELSEWHERE = ("DTL", "ECPU", "PCPU", "ECPM", "PCPM", "GPU SRAM")


def read_power(output):
    watts = {}
    for line in output.splitlines():
        name, value, _unit = line.rsplit(maxsplit=2)
        watts[name.strip()] = float(value)
    total = sum(value for name, value in watts.items()
                if name != "GPU" and not name.startswith(SUMMED_ELSEWHERE))
    return {"CPU": watts.get("CPU Energy", 0.0), "GPU": watts.get("GPU Energy", 0.0),
            "ANE": watts.get("ANE", 0.0), "DRAM": watts.get("DRAM", 0.0), "SoC total": total}


def measure(label, step, unit):
    """Run step() repeatedly (each returns how many units it did) while power is sampled."""
    deadline = time.perf_counter() + WARMUP_SECONDS
    while time.perf_counter() < deadline:
        step()
    sampler = subprocess.Popen([str(POWER_TOOL), str(WINDOW_SECONDS)], stdout=subprocess.PIPE,
                               text=True)
    count, start = 0, time.perf_counter()
    while sampler.poll() is None:
        count += step()
    elapsed = time.perf_counter() - start
    output, _ = sampler.communicate()
    if sampler.returncode != 0:
        raise RuntimeError(f"ane_power failed with {sampler.returncode}")
    power = read_power(output)
    per_unit = power["SoC total"] * elapsed / count
    parts = "  ".join(f"{name} {value:5.2f}" for name, value in power.items())
    print(f"{label:28s} {count / elapsed:7.1f} {unit}/s  {parts} W  "
          f"{per_unit * 1000:7.2f} mJ/{unit}")


def yolo_workloads():
    detection_model = YOLO(str(harness.MODELS.parent / "yolo11n.pt")).model.float().eval()
    module = RawDetections(detection_model).eval()
    image = torch.rand(1, 3, 640, 640)
    package = harness.convert("yolo11n", module, {"image": image}, ["detections"])
    with ane_ctypes.Session(harness.compiled_directory(package)) as session:
        pixels = image.numpy()

        def ane_step():
            session.write("image", pixels)
            session.evaluate()
            session.read("detections")
            return 1

        measure("YOLO11n ane-native", ane_step, "image")
    for device in ("mps", "cpu"):
        on_device = module.to(device)
        device_image = image.to(device)

        def torch_step():
            with torch.inference_mode():
                on_device(device_image).cpu()
            return 1

        measure(f"YOLO11n torch {device}", torch_step, "image")


def llm_workloads():
    tokenizer = AutoTokenizer.from_pretrained(llm_kv.MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(llm_kv.MODEL_ID, torch_dtype=torch.float32)
    model = model.eval()
    config = model.config
    embedding = model.model.embed_tokens.weight.detach().numpy()
    head = model.lm_head.weight.detach().numpy()
    kv_channels = config.num_key_value_heads * (config.hidden_size // config.num_attention_heads)
    cache_shape = (1, config.num_hidden_layers, kv_channels, llm_kv.CONTEXT)
    messages = [{"role": "user", "content": "Write a short poem about the ocean."}]
    prompt_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    slug = llm_kv.MODEL_ID.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    with (ane_ctypes.Session(llm_kv.convert(model, f"{slug}_kv_a")) as session_a,
          ane_ctypes.Session(llm_kv.convert(model, f"{slug}_kv_b", "_b")) as session_b):
        sessions = [(session_a, ""), (session_b, "_b")]

        def ane_step():  # prompt tokens are fed one by one too; count only generated ones
            tokens, _ = llm_kv.decode(sessions, config, embedding, head, prompt_ids, None,
                                      cache_shape, linked=True)
            return len(tokens) - len(prompt_ids)

        measure(f"{slug} ane-native", ane_step, "token")
    prompt = torch.tensor([prompt_ids])
    for device in ("mps", "cpu"):
        on_device = model.to(device)

        def torch_step():
            with torch.inference_mode():
                output = on_device.generate(prompt.to(device),
                                            attention_mask=torch.ones_like(prompt).to(device),
                                            max_new_tokens=llm_kv.NEW_TOKENS, do_sample=False)
            return output.shape[1] - len(prompt_ids)

        measure(f"{slug} torch {device}", torch_step, "token")


def main():
    if not POWER_TOOL.exists():
        raise SystemExit(f"{POWER_TOOL} missing: run the cmake build first")
    measure("idle (sleep)", lambda: time.sleep(0.1) or 1, "nap")
    yolo_workloads()
    llm_workloads()


if __name__ == "__main__":
    main()
