# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["torch==2.7.0", "torchvision==0.22.0", "coremltools==9.0", "numpy==2.2.6"]
# ///
"""Train an MNIST MLP on the ANE: forward, hand-written backward and SGD in one FP16 graph.

Weights are graph inputs and the updated weights are graph outputs. Two copies of the step
(A and B, different port names) ping-pong the weights with linked evaluation, so they never
return to the host between steps; only the image batch and labels are written each step.
"""

import time

import numpy as np
import torch
from torch import nn
from torchvision import datasets

import ane_ctypes
import harness

INPUT, HIDDEN, CLASSES = 784, 256, 10
BATCH, LEARNING_RATE, EPOCHS = 128, 0.1, 2
PARAMETERS = ("w1", "b1", "w2", "b2")


def initial_weights(seed=0):
    generator = torch.Generator().manual_seed(seed)
    return {
        "w1": torch.randn(INPUT, HIDDEN, generator=generator) * (2 / INPUT) ** 0.5,
        "b1": torch.zeros(1, HIDDEN),
        "w2": torch.randn(HIDDEN, CLASSES, generator=generator) * (2 / HIDDEN) ** 0.5,
        "b2": torch.zeros(1, CLASSES),
    }


class TrainStep(nn.Module):
    """One SGD step. Every tensor is rank-4 [1, 1, rows, columns] for ane-native's planar I/O."""

    def forward(self, images, labels, w1, b1, w2, b2):
        x, y = images[0, 0], labels[0, 0]
        hidden_linear = x @ w1[0, 0] + b1[0, 0]
        hidden = torch.relu(hidden_linear)
        logits = hidden @ w2[0, 0] + b2[0, 0]
        probabilities = torch.softmax(logits, dim=-1)
        loss = -(y * torch.log(probabilities + 1e-4)).sum() / BATCH

        logits_gradient = (probabilities - y) / BATCH
        w2_gradient = hidden.transpose(0, 1) @ logits_gradient
        b2_gradient = logits_gradient.sum(dim=0, keepdim=True)
        hidden_gradient = (logits_gradient @ w2[0, 0].transpose(0, 1)) * (hidden_linear > 0).float()
        w1_gradient = x.transpose(0, 1) @ hidden_gradient
        b1_gradient = hidden_gradient.sum(dim=0, keepdim=True)

        updated = [parameter[0, 0] - LEARNING_RATE * gradient for parameter, gradient in
                   ((w1, w1_gradient), (b1, b1_gradient), (w2, w2_gradient), (b2, b2_gradient))]
        return tuple(value[None, None] for value in updated) + (loss.reshape(1, 1, 1, 1),)


class RenamedStep(nn.Module):
    """Same computation; distinct argument names give distinct compiled port names."""

    def forward(self, images_b, labels_b, w1_b, b1_b, w2_b, b2_b):
        return TrainStep()(images_b, labels_b, w1_b, b1_b, w2_b, b2_b)


def load_mnist():
    root = harness.MODELS.parent / "mnist"
    train = datasets.MNIST(root, train=True, download=True)
    test = datasets.MNIST(root, train=False, download=True)
    convert = lambda dataset: ((dataset.data.float().reshape(-1, INPUT) / 255 - 0.1307) / 0.3081,
                               dataset.targets)
    return convert(train), convert(test)


def accuracy(weights, images, targets):
    hidden = torch.relu(images @ weights["w1"] + weights["b1"])
    return float(((hidden @ weights["w2"] + weights["b2"]).argmax(1) == targets).float().mean())


def one_hot(targets):
    return nn.functional.one_hot(targets, CLASSES).float()


def check_gradients(weights, images, targets):
    """One step of the hand-written graph vs PyTorch autograd, both FP32 on the CPU."""
    leaves = {key: value.clone().requires_grad_() for key, value in weights.items()}
    hidden = torch.relu(images @ leaves["w1"] + leaves["b1"])
    loss = nn.functional.cross_entropy(hidden @ leaves["w2"] + leaves["b2"], targets)
    loss.backward()
    stepped = TrainStep()(images[None, None], one_hot(targets)[None, None],
                          *(weights[key][None, None] for key in PARAMETERS))
    worst = max(float((stepped[index][0, 0] - (weights[key] - LEARNING_RATE * leaves[key].grad))
                      .abs().max()) for index, key in enumerate(PARAMETERS))
    print(f"hand-written step vs autograd: max weight difference {worst:.2e}")


def train_on_ane(step_a, step_b, weights, images, targets):
    """Ping-pong A/B. Weights move between sessions by links; only data is written."""
    for key in PARAMETERS:
        step_a.write(key, weights[key].numpy())
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(1))
    batches = len(images) // BATCH
    latest, other = step_a, step_b
    losses = []
    start = time.perf_counter()
    for index in range(batches):
        rows = order[index * BATCH:(index + 1) * BATCH]
        session = step_a if index % 2 == 0 else step_b
        suffix = "" if session is step_a else "_b"
        session.write("images" + suffix, images[rows].numpy())
        session.write("labels" + suffix, one_hot(targets[rows]).numpy())
        if index == 0:
            session.evaluate()
        else:
            session.evaluate([(key + suffix, latest, f"new_{key}{'' if latest is step_a else '_b'}")
                              for key in PARAMETERS])
        latest = session
        if index % 100 == 0:
            losses.append(float(session.read("loss" + suffix).ravel()[0]))
    elapsed = time.perf_counter() - start
    suffix = "" if latest is step_a else "_b"
    trained = {key: torch.from_numpy(latest.read(f"new_{key}{suffix}")[0]) for key in PARAMETERS}
    return trained, elapsed / batches * 1000, losses


def train_with_torch(weights, images, targets, device):
    leaves = {key: value.clone().to(device).requires_grad_() for key, value in weights.items()}
    optimizer = torch.optim.SGD(leaves.values(), lr=LEARNING_RATE)
    images, targets = images.to(device), targets.to(device)
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(1)).to(device)
    batches = len(images) // BATCH
    start = time.perf_counter()
    for index in range(batches):
        rows = order[index * BATCH:(index + 1) * BATCH]
        hidden = torch.relu(images[rows] @ leaves["w1"] + leaves["b1"])
        loss = nn.functional.cross_entropy(hidden @ leaves["w2"] + leaves["b2"], targets[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if device == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - start
    return {key: value.detach().cpu() for key, value in leaves.items()}, elapsed / batches * 1000


def main():
    (train_images, train_targets), (test_images, test_targets) = load_mnist()
    weights = initial_weights()
    check_gradients(weights, train_images[:BATCH], train_targets[:BATCH])

    example = {"images": torch.zeros(1, 1, BATCH, INPUT), "labels": torch.zeros(1, 1, BATCH, CLASSES)}
    example.update({key: value[None, None] for key, value in weights.items()})
    outputs = [f"new_{key}" for key in PARAMETERS] + ["loss"]
    package_a = harness.convert("mnist_step", TrainStep(), example, outputs)
    package_b = harness.convert("mnist_step_b", RenamedStep(),
                                {key + "_b": value for key, value in example.items()},
                                [name + "_b" for name in outputs])

    with (ane_ctypes.Session(harness.compiled_directory(package_a)) as step_a,
          ane_ctypes.Session(harness.compiled_directory(package_b)) as step_b):
        ane_weights = weights
        for epoch in range(EPOCHS):
            ane_weights, step_ms, losses = train_on_ane(step_a, step_b, ane_weights,
                                                        train_images, train_targets)
            print(f"ANE   epoch {epoch + 1}: {step_ms:.3f} ms/step, loss "
                  f"{' '.join(f'{loss:.3f}' for loss in losses)}, "
                  f"test accuracy {accuracy(ane_weights, test_images, test_targets):.4f}")

    for device in ("cpu", "mps"):
        torch_weights = weights
        for epoch in range(EPOCHS):
            torch_weights, step_ms = train_with_torch(torch_weights, train_images, train_targets,
                                                      device)
            print(f"torch {device} epoch {epoch + 1}: {step_ms:.3f} ms/step, test accuracy "
                  f"{accuracy(torch_weights, test_images, test_targets):.4f}")


if __name__ == "__main__":
    main()
