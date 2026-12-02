# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["torch==2.7.0", "coremltools==9.0", "numpy==2.2.6", "transformers==4.52.4",
#                 "safetensors==0.5.3", "huggingface_hub==0.33.0", "pillow==11.2.1",
#                 "num2words==0.5.14"]
# ///
"""SmolVLM-256M-Instruct on the ANE: image encoder in one session, language model with a KV cache.

By default the image is split the way Hugging Face does it (up to 4 x 4 tiles of 512 x 512 plus
one global view, 64 image tokens each); ANE_VLM_SPLIT=0 keeps only the global view. Every view
goes through the same encoder session. Image features replace the <image> token embeddings, then
the prompt is prefilled token by token through the cached decoder from llm_kv.py, whose CONTEXT
is sized to the prompt.

usage: uv run --script vlm.py [image] [question]
"""

import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch import nn
from transformers import AutoModelForVision2Seq, AutoProcessor

import ane_ctypes
import harness
import llm_kv
from llm import MASK_VALUE

MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
NEW_TOKENS = 64
SPLIT_IMAGE = os.environ.get("ANE_VLM_SPLIT", "1") != "0"
CONTEXT_STEP = 128  # CONTEXT is rounded up to this so similar prompts share a compiled model


class ImageEncoder(nn.Module):
    """One 512 x 512 view (a tile or the global view) -> [1, text_hidden, 1, image_tokens].

    Position ids are the identity for an unpadded full-size view, so the bucketize step in the
    Hugging Face embeddings (which does not convert) is skipped. The processor resizes images to
    multiples of 512 before splitting, so every view is full-size.
    """

    def __init__(self, vlm):
        super().__init__()
        vision = vlm.model.vision_model
        self.patch_embedding = vision.embeddings.patch_embedding
        self.position_embedding = vision.embeddings.position_embedding.weight
        self.encoder, self.post_layernorm = vision.encoder, vision.post_layernorm
        self.connector = vlm.model.connector

    def forward(self, pixels):
        patches = self.patch_embedding(pixels).flatten(2).transpose(1, 2)  # [1, 1024, 768]
        hidden = patches + self.position_embedding
        hidden = self.encoder(inputs_embeds=hidden).last_hidden_state
        features = self.connector(self.post_layernorm(hidden))  # [1, 64, text_hidden]
        return features.transpose(1, 2).unsqueeze(2)


def text_model_shim(vlm):
    """The attribute layout CachedDecoder expects (config, model.layers, model.norm)."""
    text = vlm.model.text_model
    return SimpleNamespace(config=vlm.config.text_config, model=text)


def prompt_embeddings(vlm, processor, image, question):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    batch = processor(text=prompt, images=[image], return_tensors="pt")
    return batch, batch["input_ids"][0].tolist()


def decode(session, config, embedding_rows, head, end_token):
    """Greedy KV-cache decoding from precomputed prompt embeddings (rows of hidden states)."""
    cache_shape = (1, config.num_hidden_layers,
                   config.num_key_value_heads * config.head_dim, llm_kv.CONTEXT)
    key_cache = np.zeros(cache_shape, np.float32)
    value_cache = np.zeros(cache_shape, np.float32)
    rows = list(embedding_rows)
    generated, latencies = [], []
    for position in range(min(llm_kv.CONTEXT, len(embedding_rows) + NEW_TOKENS - 1)):
        start = time.perf_counter()
        cos, sin = llm_kv.rope(config, position)
        mask = np.full((1, 1, 1, llm_kv.CONTEXT), MASK_VALUE, dtype=np.float32)
        mask[..., :position + 1] = 0
        one_hot = np.zeros((1, 1, 1, llm_kv.CONTEXT), dtype=np.float32)
        one_hot[..., position] = 1
        session.write("hidden", rows[position].reshape(1, -1, 1, 1))
        for name, value in (("cos", cos.numpy()), ("sin", sin.numpy()), ("mask", mask),
                            ("position", one_hot), ("key_caches", key_cache),
                            ("value_caches", value_cache)):
            session.write(name, value)
        session.evaluate()
        key_cache = session.read("new_keys")[None]
        value_cache = session.read("new_values")[None]
        if position == len(rows) - 1:
            token = int(np.argmax(head["weight"] @ session.read("final").ravel()))
            generated.append(token)
            latencies.append((time.perf_counter() - start) * 1000)
            if token == end_token:
                break
            rows.append(head["embedding"][token])
    return generated, float(np.median(latencies)) if latencies else float("nan")


def encode_views(compiled_directory, views):
    """Every view through one encoder session -> [views * image_tokens, text_hidden]."""
    with ane_ctypes.Session(compiled_directory) as session:
        features = []
        for view in views:
            session.write("pixels", view[None].numpy())
            session.evaluate()
            features.append(session.read("features")[:, 0].T)  # [image_tokens, text_hidden]
        return np.concatenate(features)


def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else str(
        harness.EXPERIMENTS.parent / "build/benchmark/assets/dog.jpg")
    question = sys.argv[2] if len(sys.argv) > 2 else "Describe this image briefly."
    image = Image.open(image_path).convert("RGB")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.image_processor.do_image_splitting = SPLIT_IMAGE
    vlm = AutoModelForVision2Seq.from_pretrained(MODEL_ID, torch_dtype=torch.float32).eval()
    batch, input_ids = prompt_embeddings(vlm, processor, image, question)
    end_token = processor.tokenizer.convert_tokens_to_ids("<end_of_utterance>")
    # The cached decoder reads its window length from this module global.
    llm_kv.CONTEXT = math.ceil((len(input_ids) + NEW_TOKENS) / CONTEXT_STEP) * CONTEXT_STEP

    with torch.inference_mode():
        start = time.perf_counter()
        reference = vlm.generate(**batch, max_new_tokens=NEW_TOKENS, do_sample=False)
        torch_seconds = time.perf_counter() - start
    reference_new = reference[0, len(input_ids):].tolist()
    print(f"torch : {processor.tokenizer.decode(reference_new)!r} ({torch_seconds:.1f} s on CPU)")

    views = batch["pixel_values"][0]  # [views, 3, 512, 512]
    encoder = ImageEncoder(vlm).eval()
    with torch.inference_mode():
        hf_features = vlm.model.get_image_features(batch["pixel_values"],
                                                   batch["pixel_attention_mask"])
    hf_features = hf_features.reshape(-1, hf_features.shape[-1]).numpy()

    # One view: torch CPU / MPS, Core ML CPU+ANE and ane-native, same timing method.
    harness.compare("smolvlm_256m_vision", encoder, {"pixels": views[:1]}, ["features"],
                    iterations=20)
    package = harness.convert("smolvlm_256m_vision", encoder, {"pixels": views[:1]},
                              ["features"])
    start = time.perf_counter()
    features = encode_views(harness.compiled_directory(package), views)
    encode_milliseconds = (time.perf_counter() - start) * 1000
    print(f"{len(views)} views encoded on the ANE in {encode_milliseconds:.0f} ms, "
          f"cosine vs HF {harness.cosine(features, hf_features):.6f}")

    text = vlm.model.text_model
    embedding = text.embed_tokens.weight.detach().numpy()
    rows = [embedding[token] for token in input_ids]
    image_positions = [index for index, token in enumerate(input_ids)
                       if token == vlm.config.image_token_id]
    if len(image_positions) != len(features):
        raise RuntimeError(f"{len(image_positions)} image tokens but {len(features)} features")
    for row, position in enumerate(image_positions):
        rows[position] = features[row]
    print(f"prompt {len(rows)} tokens ({len(image_positions)} image), "
          f"CONTEXT {llm_kv.CONTEXT}")

    shim = text_model_shim(vlm)
    with ane_ctypes.Session(llm_kv.convert(shim, "smolvlm_256m_text")) as text_session:
        head = {"weight": vlm.lm_head.weight.detach().numpy(), "embedding": embedding}
        start = time.perf_counter()
        generated, milliseconds = decode(text_session, shim.config, rows, head, end_token)
        total_seconds = time.perf_counter() - start
    print(f"ANE   : {processor.tokenizer.decode(generated)!r}")
    print(f"identical to torch: {generated == reference_new}, {milliseconds:.2f} ms/token, "
          f"prefill + answer {total_seconds:.1f} s")


if __name__ == "__main__":
    main()
