# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["torch==2.7.0", "coremltools==9.0", "numpy==2.2.6", "transformers==4.52.4",
#                 "safetensors==0.5.3", "huggingface_hub==0.33.0"]
# ///
"""A Llama-style decoder (SmolLM2-135M-Instruct by default, ANE_LLM_MODEL) decoding one token at a time with a KV cache on the ANE.

All 30 layers' keys (and values) live in one tensor [1, layers, kv_channels, CONTEXT], because
ane-native allows at most 32 inputs. The graph writes this token's keys/values into the cache
with a one-hot blend and returns the full cache. Two ways to carry the cache to the next token:
  host   - read the cache to the CPU and write it back every token.
  linked - two sessions ping-pong the cache with linked evaluation; it never leaves the ANE side.
(Concatenating the new key onto the cache instead fails ANE compilation on macOS 26.6.2.)
"""

import gc
import os
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

import ane_ctypes
import harness
from llm import MASK_VALUE, MODEL_ID, DecoderLayer, RmsNorm, rotate_half

CONTEXT = int(os.environ.get("ANE_KV_CONTEXT", "512"))
# "host,linked" by default. linked opens a second copy of the weights, so large models may
# want "linked" only (host mode also copies the whole cache through the CPU every token).
MODES = os.environ.get("ANE_KV_MODES", "host,linked").split(",")
NEW_TOKENS = 64


class CachedDecoder(nn.Module):
    """One token in, final hidden state out. Ports are rank-4 [1, C, H, W]."""

    def __init__(self, hugging_face_model):
        super().__init__()
        config = hugging_face_model.config
        inner = hugging_face_model.model
        self.layers = nn.ModuleList(DecoderLayer(layer, config) for layer in inner.layers)
        self.norm = RmsNorm(inner.norm.weight.data, config.rms_norm_eps)

    def attend(self, layer, x, cos, sin, mask, position, key_cache, value_cache):
        heads, kv_heads, head_dimension = layer.heads, layer.kv_heads, layer.head_dimension
        query = layer.query(x).view(heads, head_dimension, 1)
        query = query * cos + rotate_half(query) * sin
        key = layer.key(x).view(kv_heads, head_dimension, 1)
        key = key * cos + rotate_half(key) * sin
        value = layer.value(x).view(kv_heads, head_dimension, 1)
        # position is one-hot over CONTEXT; blend this token into its slot.
        keys = key_cache * (1 - position) + key * position
        values = value_cache * (1 - position) + value * position
        repeat = heads // kv_heads
        scores = torch.matmul(query.transpose(1, 2), keys.repeat_interleave(repeat, dim=0))
        weights = torch.softmax(scores * head_dimension ** -0.5 + mask, dim=-1)
        mixed = torch.matmul(values.repeat_interleave(repeat, dim=0), weights.transpose(1, 2))
        return layer.output(mixed.reshape(1, -1, 1, 1)), keys, values

    def forward(self, hidden, cos, sin, mask, position, key_caches, value_caches):
        kv_heads, head_dimension = self.layers[0].kv_heads, self.layers[0].head_dimension
        cos, sin, mask, position = cos[0], sin[0], mask[0], position[0]
        new_keys, new_values = [], []
        for index, layer in enumerate(self.layers):
            key_cache = key_caches[0, index].view(kv_heads, head_dimension, -1)
            value_cache = value_caches[0, index].view(kv_heads, head_dimension, -1)
            attended, key, value = self.attend(layer, layer.input_norm(hidden), cos, sin, mask,
                                               position, key_cache, value_cache)
            hidden = hidden + attended
            normed = layer.post_norm(hidden)
            hidden = hidden + layer.down(nn.functional.silu(layer.gate(normed)) * layer.up(normed))
            new_keys.append(key.reshape(1, kv_heads * head_dimension, -1))
            new_values.append(value.reshape(1, kv_heads * head_dimension, -1))
        return self.norm(hidden), torch.stack(new_keys, 1), torch.stack(new_values, 1)


def rope(config, position):
    head_dimension = config.hidden_size // config.num_attention_heads
    frequencies = config.rope_theta ** (-torch.arange(0, head_dimension, 2) / head_dimension)
    angles = torch.cat((frequencies, frequencies)) * position
    return angles.cos().reshape(1, 1, head_dimension, 1), angles.sin().reshape(1, 1, head_dimension, 1)


def step_inputs(config, embedding, token, position):
    """Per-token inputs; the mask admits cache slots [0, position]."""
    cos, sin = rope(config, position)
    mask = np.full((1, 1, 1, CONTEXT), MASK_VALUE, dtype=np.float32)
    mask[..., :position + 1] = 0
    one_hot = np.zeros((1, 1, 1, CONTEXT), dtype=np.float32)
    one_hot[..., position] = 1
    return {"hidden": embedding[token].reshape(1, -1, 1, 1), "cos": cos.numpy(),
            "sin": sin.numpy(), "mask": mask, "position": one_hot}


def decode(sessions, config, embedding, head, prompt_ids, end_token, cache_shape, linked):
    """Greedy decoding; the prompt is fed token by token too. Returns ids, median ms/token."""
    zeros = np.zeros(cache_shape, np.float32)
    key_cache, value_cache = zeros, zeros
    tokens, latencies, previous = list(prompt_ids), [], None
    for position in range(min(CONTEXT, len(prompt_ids) + NEW_TOKENS - 1)):
        start = time.perf_counter()
        session, suffix = sessions[position % 2] if linked else sessions[0]
        for name, value in step_inputs(config, embedding, tokens[position], position).items():
            session.write(name + suffix, value)
        if linked and previous is not None:
            source, source_suffix = previous
            session.evaluate([("key_caches" + suffix, source, "new_keys" + source_suffix),
                              ("value_caches" + suffix, source, "new_values" + source_suffix)])
        else:
            session.write("key_caches" + suffix, key_cache)
            session.write("value_caches" + suffix, value_cache)
            session.evaluate()
            if not linked:
                key_cache = session.read("new_keys" + suffix)[None]
                value_cache = session.read("new_values" + suffix)[None]
        previous = (session, suffix)
        if position == len(tokens) - 1:
            tokens.append(int(np.argmax(head @ session.read("final" + suffix).ravel())))
            latencies.append((time.perf_counter() - start) * 1000)
            if tokens[-1] == end_token:
                break
    return tokens, float(np.median(latencies))


def convert(model, name, suffix=""):
    config = model.config
    head_dimension = config.hidden_size // config.num_attention_heads
    kv_channels = config.num_key_value_heads * head_dimension
    inputs = {
        "hidden": torch.zeros(1, config.hidden_size, 1, 1),
        "cos": torch.zeros(1, 1, head_dimension, 1), "sin": torch.zeros(1, 1, head_dimension, 1),
        "mask": torch.zeros(1, 1, 1, CONTEXT), "position": torch.zeros(1, 1, 1, CONTEXT),
        "key_caches": torch.zeros(1, config.num_hidden_layers, kv_channels, CONTEXT),
        "value_caches": torch.zeros(1, config.num_hidden_layers, kv_channels, CONTEXT),
    }
    package = harness.convert(f"{name}_{CONTEXT}", CachedDecoder(model).eval(),
                              {key + suffix: value for key, value in inputs.items()},
                              [key + suffix for key in ("final", "new_keys", "new_values")])
    return harness.compiled_directory(package)


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).eval()
    config = model.config
    embedding = model.model.embed_tokens.weight.detach().numpy()
    head = model.lm_head.weight.detach().numpy()  # same array as embedding when tied
    kv_channels = config.num_key_value_heads * (config.hidden_size // config.num_attention_heads)
    cache_shape = (1, config.num_hidden_layers, kv_channels, CONTEXT)
    messages = [{"role": "user", "content": "Write a short poem about the ocean."}]
    prompt_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    end_token = tokenizer.eos_token_id

    prompt = torch.tensor([prompt_ids])
    with torch.inference_mode():
        reference = model.generate(prompt, attention_mask=torch.ones_like(prompt),
                                   max_new_tokens=NEW_TOKENS, do_sample=False)[0].tolist()
    print(f"torch: {tokenizer.decode(reference[len(prompt_ids):])!r}\n")

    slug = MODEL_ID.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    directories = {"host": convert(model, f"{slug}_kv_a")}
    if "linked" in MODES:
        directories["linked"] = convert(model, f"{slug}_kv_b", "_b")
    del model  # the FP32 torch copy is no longer needed; large models need the memory
    gc.collect()

    with ane_ctypes.Session(directories["host"]) as session_a:
        sessions = [(session_a, "")]
        if "linked" in MODES:
            sessions.append((ane_ctypes.Session(directories["linked"]), "_b"))
        try:
            for mode in MODES:
                linked = mode == "linked"
                tokens, milliseconds = decode(sessions, config, embedding, head, prompt_ids,
                                              end_token, cache_shape, linked)
                print(f"{mode:6s} {milliseconds:.2f} ms/token, "
                      f"identical to torch: {tokens == reference}")
                print(f"       {tokenizer.decode(tokens[len(prompt_ids):])!r}")
        finally:
            for session, _ in sessions[1:]:
                session.close()


if __name__ == "__main__":
    main()
