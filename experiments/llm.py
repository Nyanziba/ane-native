# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["torch==2.7.0", "coremltools==9.0", "numpy==2.2.6", "transformers==4.52.4",
#                 "safetensors==0.5.3", "huggingface_hub==0.33.0"]
# ///
"""SmolLM2-135M-Instruct: 30 decoder layers on the ANE, embedding and LM head on the CPU.

The ANE needs fixed shapes, so each generated token re-runs the full CONTEXT window with a
causal mask (no KV cache). Compared with Hugging Face generate (KV cache) on CPU and MPS.
"""

import os
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

import ane_ctypes
import harness

MODEL_ID = os.environ.get("ANE_LLM_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")
CONTEXT = 128
NEW_TOKENS = 48
WARMUP_GENERATIONS = 2
MASK_VALUE = -1e4  # large negative that stays finite in FP16


class RmsNorm(nn.Module):
    """RMSNorm over the channel axis of [1, C, 1, S]."""

    def __init__(self, weight, epsilon):
        super().__init__()
        self.weight = nn.Parameter(weight.reshape(1, -1, 1, 1).clone())
        self.epsilon = epsilon

    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(dim=1, keepdim=True) + self.epsilon) * self.weight


def conv_from_linear(linear):
    conv = nn.Conv2d(linear.in_features, linear.out_features, 1, bias=linear.bias is not None)
    conv.weight.data = linear.weight.data.reshape(*linear.weight.shape, 1, 1).clone()
    if linear.bias is not None:
        conv.bias.data = linear.bias.data.clone()
    return conv


def rotate_half(x):
    half = x.shape[1] // 2
    return torch.cat((-x[:, half:], x[:, :half]), dim=1)


class DecoderLayer(nn.Module):
    def __init__(self, layer, config):
        super().__init__()
        attention, mlp = layer.self_attn, layer.mlp
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dimension = config.hidden_size // self.heads
        self.input_norm = RmsNorm(layer.input_layernorm.weight.data, config.rms_norm_eps)
        self.post_norm = RmsNorm(layer.post_attention_layernorm.weight.data, config.rms_norm_eps)
        self.query = conv_from_linear(attention.q_proj)
        self.key = conv_from_linear(attention.k_proj)
        self.value = conv_from_linear(attention.v_proj)
        self.output = conv_from_linear(attention.o_proj)
        self.gate = conv_from_linear(mlp.gate_proj)
        self.up = conv_from_linear(mlp.up_proj)
        self.down = conv_from_linear(mlp.down_proj)

    def attention(self, x, cos, sin, mask):
        sequence = x.shape[-1]
        query = self.query(x).view(self.heads, self.head_dimension, sequence)
        key = self.key(x).view(self.kv_heads, self.head_dimension, sequence)
        value = self.value(x).view(self.kv_heads, self.head_dimension, sequence)
        query = query * cos + rotate_half(query) * sin
        key = key * cos + rotate_half(key) * sin
        repeat = self.heads // self.kv_heads
        key = key.repeat_interleave(repeat, dim=0)
        value = value.repeat_interleave(repeat, dim=0)
        scores = torch.matmul(query.transpose(1, 2), key) * self.head_dimension ** -0.5 + mask
        mixed = torch.matmul(value, torch.softmax(scores, dim=-1).transpose(1, 2))
        return self.output(mixed.reshape(1, -1, 1, sequence))

    def forward(self, x, cos, sin, mask):
        x = x + self.attention(self.input_norm(x), cos, sin, mask)
        normed = self.post_norm(x)
        return x + self.down(nn.functional.silu(self.gate(normed)) * self.up(normed))


class Decoder(nn.Module):
    """Embedded tokens [1, hidden, 1, CONTEXT] -> final normed hidden states, same shape."""

    def __init__(self, hugging_face_model):
        super().__init__()
        config = hugging_face_model.config
        inner = hugging_face_model.model
        self.layers = nn.ModuleList(DecoderLayer(layer, config) for layer in inner.layers)
        self.norm = RmsNorm(inner.norm.weight.data, config.rms_norm_eps)
        head_dimension = config.hidden_size // config.num_attention_heads
        positions = torch.arange(CONTEXT, dtype=torch.float32)
        frequencies = config.rope_theta ** (-torch.arange(0, head_dimension, 2) / head_dimension)
        angles = torch.outer(frequencies, positions)  # [head_dimension / 2, CONTEXT]
        angles = torch.cat((angles, angles), dim=0).unsqueeze(0)
        self.register_buffer("cos", angles.cos())
        self.register_buffer("sin", angles.sin())
        mask = torch.triu(torch.full((CONTEXT, CONTEXT), MASK_VALUE), diagonal=1)
        self.register_buffer("mask", mask.unsqueeze(0))

    def forward(self, hidden):
        for layer in self.layers:
            hidden = layer(hidden, self.cos, self.sin, self.mask)
        return self.norm(hidden)


def generate_with_ane(session, embedding, prompt_ids, end_token=None):
    """Greedy decoding, stopping at end_token if given; returns ids and median ms per token."""
    tokens = list(prompt_ids)
    latencies = []
    for _ in range(NEW_TOKENS):
        if len(tokens) >= CONTEXT:
            break
        start = time.perf_counter()
        window = np.zeros((CONTEXT, embedding.shape[1]), dtype=np.float32)
        window[:len(tokens)] = embedding[tokens]
        session.write("hidden", window.T)
        session.evaluate()
        last_hidden = session.read("final")[:, 0, len(tokens) - 1]
        tokens.append(int(np.argmax(embedding @ last_hidden)))
        latencies.append((time.perf_counter() - start) * 1000)
        if tokens[-1] == end_token:
            break
    return tokens, float(np.median(latencies))


def generate_with_torch(model, prompt_ids, device, stop_at_end):
    """Greedy generate with a KV cache. stop_at_end=False forces NEW_TOKENS for timing."""
    model = model.to(device)
    input_ids = torch.tensor([prompt_ids], device=device)
    attention_mask = torch.ones_like(input_ids)
    length = {} if stop_at_end else {"min_new_tokens": NEW_TOKENS}
    for _ in range(WARMUP_GENERATIONS):
        model.generate(input_ids, attention_mask=attention_mask, max_new_tokens=NEW_TOKENS,
                       do_sample=False, **length)
    start = time.perf_counter()
    output = model.generate(input_ids, attention_mask=attention_mask, max_new_tokens=NEW_TOKENS,
                            do_sample=False, **length)
    elapsed = (time.perf_counter() - start) * 1000
    model.to("cpu")
    generated = output.shape[1] - len(prompt_ids)
    return output[0].tolist(), elapsed / generated


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).eval()
    decoder = Decoder(model).eval()

    # Accuracy of the rewritten decoder (PyTorch FP32) against Hugging Face, then on the ANE.
    messages = [{"role": "user", "content": "What is the capital of Japan? Answer briefly."}]
    prompt_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    embedding = model.model.embed_tokens.weight.detach().numpy()
    window = torch.zeros(1, CONTEXT, embedding.shape[1])
    window[0, :len(prompt_ids)] = torch.from_numpy(embedding[prompt_ids])
    with torch.inference_mode():
        reference = model.model(torch.tensor([prompt_ids])).last_hidden_state[0].numpy()
        rewritten = decoder(window.transpose(1, 2).unsqueeze(2))[0, :, 0, :len(prompt_ids)].T.numpy()
    print(f"rewritten decoder vs HF: cosine {harness.cosine(rewritten, reference):.6f}")

    slug = MODEL_ID.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    package = harness.convert(slug, decoder,
                              {"hidden": window.transpose(1, 2).unsqueeze(2)}, ["final"])
    with ane_ctypes.Session(harness.compiled_directory(package)) as session:
        print(f"ANE compile {session.setup_times.compile_ns / 1e6:.0f} ms")
        session.write("hidden", window[0].numpy().T)
        session.evaluate()
        on_ane = session.read("final")[:, 0, :len(prompt_ids)].T
        print(f"ANE decoder vs HF: cosine {harness.cosine(on_ane, reference):.6f}")
        end_token = tokenizer.eos_token_id
        ane_answer, _ = generate_with_ane(session, embedding, prompt_ids, end_token)
        _, ane_ms = generate_with_ane(session, embedding, prompt_ids)  # fixed length for timing

    torch_answer, _ = generate_with_torch(model, prompt_ids, "cpu", stop_at_end=True)
    print(f"\nANE  : {tokenizer.decode(ane_answer[len(prompt_ids):])!r}")
    print(f"torch: {tokenizer.decode(torch_answer[len(prompt_ids):])!r}")
    print(f"greedy answers identical up to EOS: {ane_answer == torch_answer}")
    timings = {device: generate_with_torch(model, prompt_ids, device, stop_at_end=False)[1]
               for device in ("cpu", "mps")}
    print(f"per token over {NEW_TOKENS} tokens: ane-native {ane_ms:.2f} ms (full {CONTEXT}-token "
          f"window, no KV cache), torch CPU {timings['cpu']:.2f} ms, "
          f"torch MPS {timings['mps']:.2f} ms (KV cache)")


if __name__ == "__main__":
    main()
