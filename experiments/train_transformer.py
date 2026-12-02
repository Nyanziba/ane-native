# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["torch==2.7.0", "coremltools==9.0", "numpy==2.2.6"]
# ///
"""Train a small character-level GPT on Tiny Shakespeare on the ANE (ane_train.py).

Tokens enter as one-hot rows and the embedding is a matmul, because embedding_dense_backward
lowers to scatter ops. Everything else is ordinary PyTorch; the backward comes from autograd.
"""

import copy
import urllib.request

import torch
from torch import nn

import ane_train
import harness
from ane_train import AneLayerNorm

TEXT_URL = ("https://raw.githubusercontent.com/karpathy/char-rnn/"
            "6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt")
DIMENSION, HEADS, LAYERS, SEQUENCE = 128, 4, 2, 64
BATCH, LEARNING_RATE, ADAM_LEARNING_RATE, STEPS = 16, 0.3, 3e-3, 3000
MASK_VALUE = -1e4  # finite in FP16


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention_norm = AneLayerNorm(DIMENSION)
        self.query_key_value = nn.Linear(DIMENSION, 3 * DIMENSION)
        self.projection = nn.Linear(DIMENSION, DIMENSION)
        self.ffn_norm = AneLayerNorm(DIMENSION)
        self.expand = nn.Linear(DIMENSION, 4 * DIMENSION)
        self.contract = nn.Linear(4 * DIMENSION, DIMENSION)
        mask = torch.triu(torch.full((SEQUENCE, SEQUENCE), MASK_VALUE), diagonal=1)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        batch, sequence, _ = x.shape
        head_dimension = DIMENSION // HEADS
        query, key, value = self.query_key_value(self.attention_norm(x)).split(DIMENSION, -1)
        split = lambda t: t.reshape(batch, sequence, HEADS, head_dimension).transpose(1, 2)
        query, key, value = split(query), split(key), split(value)
        scores = query @ key.transpose(-1, -2) * head_dimension ** -0.5 + self.mask
        mixed = (torch.softmax(scores, -1) @ value).transpose(1, 2).reshape(batch, sequence, -1)
        x = x + self.projection(mixed)
        return x + self.contract(nn.functional.gelu(self.expand(self.ffn_norm(x))))


class CharacterGpt(nn.Module):
    def __init__(self, vocabulary):
        super().__init__()
        self.token_embedding = nn.Linear(vocabulary, DIMENSION, bias=False)  # one-hot input
        self.position_embedding = nn.Parameter(torch.randn(SEQUENCE, DIMENSION) * 0.02)
        self.blocks = nn.Sequential(*[Block() for _ in range(LAYERS)])
        self.norm = AneLayerNorm(DIMENSION)
        self.head = nn.Linear(DIMENSION, vocabulary)

    def forward(self, one_hot_tokens):
        x = self.token_embedding(one_hot_tokens) + self.position_embedding
        return self.head(self.norm(self.blocks(x)))


def cross_entropy(forward, one_hot_tokens, one_hot_targets):
    log_probabilities = torch.log_softmax(forward(one_hot_tokens), -1)
    # keepdim: the ANE rejects rank-0 tensors (see AneTrainer).
    total = -(one_hot_targets * log_probabilities).sum(dim=(0, 1, 2), keepdim=True)
    return total.reshape(1, 1) / (one_hot_tokens.shape[0] * one_hot_tokens.shape[1])


def load_text():
    path = harness.MODELS.parent / "tinyshakespeare.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(TEXT_URL, timeout=60) as response:
            path.write_bytes(response.read())
    text = path.read_text()
    characters = sorted(set(text))
    index = {character: position for position, character in enumerate(characters)}
    return torch.tensor([index[character] for character in text]), characters


def windows(source, vocabulary, count, seed):
    """count batches of random windows as one-hot (tokens, next tokens)."""
    generator = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(source) - SEQUENCE - 1, (count, BATCH), generator=generator)
    for batch_starts in starts:
        rows = torch.stack([source[start:start + SEQUENCE + 1] for start in batch_starts])
        yield (nn.functional.one_hot(rows[:, :-1], vocabulary).float(),
               nn.functional.one_hot(rows[:, 1:], vocabulary).float())


def sample(model, state, characters, prompt="ROMEO:", length=200):
    model = copy.deepcopy(model)
    model.load_state_dict(state)
    vocabulary = len(characters)
    tokens = [characters.index(character) for character in prompt]
    generator = torch.Generator().manual_seed(0)
    with torch.inference_mode():
        for _ in range(length):
            window = tokens[-SEQUENCE:]
            padded = window + [0] * (SEQUENCE - len(window))
            logits = model(nn.functional.one_hot(torch.tensor([padded]), vocabulary).float())
            probabilities = torch.softmax(logits[0, len(window) - 1], -1)
            tokens.append(int(torch.multinomial(probabilities, 1, generator=generator)))
    return "".join(characters[token] for token in tokens)


def main():
    data, characters = load_text()
    vocabulary = len(characters)
    split = int(len(data) * 0.9)
    train_data, validation_data = data[:split], data[split:]

    validation = list(windows(validation_data, vocabulary, 20, seed=2))

    torch.manual_seed(0)
    model = CharacterGpt(vocabulary)

    def evaluate(state):
        evaluated = copy.deepcopy(model)
        evaluated.load_state_dict(state)
        with torch.inference_mode():
            loss = sum(float(cross_entropy(evaluated, tokens, targets))
                       for tokens, targets in validation) / len(validation)
        return f"validation loss {loss:.3f}"

    print(f"vocabulary {vocabulary}, parameters {sum(p.numel() for p in model.parameters())}, "
          f"initial {evaluate(model.state_dict())}")
    example_tokens, example_targets = next(windows(train_data, vocabulary, 1, seed=0))
    runs = (("all FP16 on ANE, SGD", False, "sgd", LEARNING_RATE),
            ("FP32 master weights on the host, SGD", True, "sgd", LEARNING_RATE),
            ("FP32 master weights on the host, Adam", True, "adam", ADAM_LEARNING_RATE))
    for label, host_master_weights, optimizer, learning_rate in runs:
        print(f"--- ANE, {label}")
        trainer = ane_train.AneTrainer("char_gpt_step", model, cross_entropy, example_tokens,
                                       example_targets, learning_rate, host_master_weights,
                                       optimizer=optimizer)
        try:
            ane_train.train_epochs(trainer, lambda: windows(train_data, vocabulary, STEPS, seed=1),
                                   1, evaluate, log_every=500)
            print(sample(model, trainer.parameters(), characters))
        finally:
            trainer.close()
    for device in ("cpu", "mps"):
        for optimizer, learning_rate in (("sgd", LEARNING_RATE), ("adam", ADAM_LEARNING_RATE)):
            torch.manual_seed(0)
            ane_train.train_epochs_torch(CharacterGpt(vocabulary), cross_entropy,
                                         lambda: windows(train_data, vocabulary, STEPS, seed=1),
                                         1, learning_rate, evaluate, device, optimizer)

if __name__ == "__main__":
    main()
