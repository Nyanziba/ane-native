# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["torch==2.7.0", "torchvision==0.22.0", "coremltools==9.0", "numpy==2.2.6"]
# ///
"""Train a small CNN on MNIST on the ANE with the autograd-derived step (ane_train.py)."""

import copy

import torch
from torch import nn

import ane_train
from ane_train import AneConv2d
from train_mlp import load_mnist

BATCH, LEARNING_RATE, EPOCHS = 64, 0.05, 2


def build_model(convolution=AneConv2d):
    """AneConv2d for the ANE; PyTorch's own nn.Conv2d for the torch baselines."""
    torch.manual_seed(0)
    return nn.Sequential(
        convolution(1, 16, 3, 2, 1), nn.ReLU(),
        convolution(16, 32, 3, 2, 1), nn.ReLU(),
        nn.Flatten(), nn.Linear(32 * 7 * 7, 10))


def cross_entropy(forward, images, one_hot_targets):
    log_probabilities = torch.log_softmax(forward(images), dim=-1)
    # keepdim: the ANE rejects rank-0 tensors (see AneTrainer).
    return -(one_hot_targets * log_probabilities).sum(dim=(0, 1), keepdim=True) / images.shape[0]


def main():
    (train_images, train_targets), (test_images, test_targets) = load_mnist()
    train_images = train_images.reshape(-1, 1, 28, 28)
    test_images = test_images.reshape(-1, 1, 28, 28)
    one_hot = nn.functional.one_hot(train_targets, 10).float()
    order = torch.randperm(len(train_images), generator=torch.Generator().manual_seed(1))

    def batches():
        for start in range(0, len(order) - BATCH + 1, BATCH):
            rows = order[start:start + BATCH]
            yield train_images[rows], one_hot[rows]

    model = build_model()

    def evaluate(state):
        evaluated = copy.deepcopy(model)
        evaluated.load_state_dict(state)
        with torch.inference_mode():
            accuracy = (evaluated(test_images).argmax(1) == test_targets).float().mean()
        return f"test accuracy {float(accuracy):.4f}"

    trainer = ane_train.AneTrainer("mnist_cnn_step", model, cross_entropy,
                                   train_images[:BATCH], one_hot[:BATCH], LEARNING_RATE)
    try:
        ane_train.train_epochs(trainer, batches, EPOCHS, evaluate)
    finally:
        trainer.close()
    for device in ("cpu", "mps"):
        ane_train.train_epochs_torch(build_model(nn.Conv2d), cross_entropy, batches, EPOCHS,
                                     LEARNING_RATE, evaluate, device)


if __name__ == "__main__":
    main()
