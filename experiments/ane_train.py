"""Compile a PyTorch training step (forward, backward, SGD) into one ANE graph and run it.

The backward pass comes from autograd: torch.func traces forward + gradients, make_fx records
them as aten ops, and core ATen decompositions lower the backward ops to plain ones. The one
ops that do not fit are convolutions: Core ML cannot convert convolution_backward, and the ANE
rejects conv / conv_transpose with non-constant weights. AneConv2d therefore writes both the
forward and the backward by hand from slices, matrix products, cat and pad. Core ML's
layer_norm also needs a constant gamma, so AneLayerNorm spells it out with mean and rsqrt.

Every port is planar [1, 1, rows, last_dimension] for ane-native; the graph reshapes inside.
Two sessions (A and B) ping-pong the parameters with linked evaluation, so only the batch is
written each step.
"""

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch._decomp import core_aten_decompositions
from torch.fx.experimental.proxy_tensor import make_fx
from torch.func import functional_call, vjp

import ane_ctypes
import harness


def _columns(padded, kernel, stride, output_height, output_width):
    """im2col without an im2col op: [kernel * kernel * C, batch * out_h * out_w], tap-major."""
    patches = []
    for row in range(kernel):
        for column in range(kernel):
            patch = padded[:, :, row:row + stride * (output_height - 1) + 1:stride,
                           column:column + stride * (output_width - 1) + 1:stride]
            patches.append(patch.reshape(padded.shape[0], -1))
    return torch.cat(patches, 0)


def _spread(values, stride):
    """Insert stride - 1 zeros between neighbours on the last two axes (no scatter op)."""
    if stride == 1:
        return values
    *leading, height, width = values.shape
    zeros = values.new_zeros(*leading, height, width, stride - 1)
    values = torch.cat((values.unsqueeze(-1), zeros), -1).reshape(*leading, height, width * stride)
    zeros = values.new_zeros(*leading, height, stride - 1, width * stride)
    values = torch.cat((values.unsqueeze(-2), zeros), -2).reshape(*leading, height * stride,
                                                                  width * stride)
    return values[..., :(height - 1) * stride + 1, :(width - 1) * stride + 1]


class _Convolution(torch.autograd.Function):
    """conv2d (square kernel, same stride/padding on both axes, groups=1) as matrix products.

    The ANE rejects conv and conv_transpose whose weights are not constants, and training
    feeds the weights as inputs, so forward and backward use only slices, matmul, cat and pad.
    """

    @staticmethod
    def forward(inputs, weight, bias, stride, padding):
        kernel = weight.shape[-1]
        batch, _, height, width = inputs.shape
        output_height = (height + 2 * padding - kernel) // stride + 1
        output_width = (width + 2 * padding - kernel) // stride + 1
        padded = F.pad(inputs.transpose(0, 1), (padding,) * 4)  # [C, B, H + 2p, W + 2p]
        columns = _columns(padded, kernel, stride, output_height, output_width)
        # One matmul: separate per-tap products with C = 1 have K = 1, which the ANE
        # compiler fuses into a convolution and then fails on.
        output = _weight_matrix(weight) @ columns + bias.reshape(-1, 1)
        return output.reshape(-1, batch, output_height, output_width).transpose(0, 1)

    @staticmethod
    def setup_context(context, arguments, output):
        inputs, weight, _, stride, padding = arguments
        context.save_for_backward(inputs, weight)
        context.stride, context.padding = stride, padding

    @staticmethod
    def backward(context, output_gradient):
        inputs, weight = context.saved_tensors
        stride, padding, kernel = context.stride, context.padding, weight.shape[-1]
        batch, channels, height, width = inputs.shape
        output_height, output_width = output_gradient.shape[-2:]
        gradient_rows = output_gradient.transpose(0, 1).reshape(output_gradient.shape[1], -1)
        padded = F.pad(inputs.transpose(0, 1), (padding,) * 4)
        columns = _columns(padded, kernel, stride, output_height, output_width)
        weight_gradient = (gradient_rows @ columns.T).reshape(
            weight.shape[0], kernel, kernel, channels).permute(0, 3, 1, 2)
        input_gradient = None
        if context.needs_input_grad[0]:
            column_gradient = _weight_matrix(weight).T @ gradient_rows  # [k * k * C, N]
            padded_height, padded_width = padded.shape[-2:]
            for tap in range(kernel * kernel):
                row, column = divmod(tap, kernel)
                spread = _spread(column_gradient[tap * channels:(tap + 1) * channels]
                                 .reshape(channels, batch, output_height, output_width), stride)
                placed = F.pad(spread, (column, padded_width - column - spread.shape[-1],
                                        row, padded_height - row - spread.shape[-2]))
                input_gradient = placed if input_gradient is None else input_gradient + placed
            input_gradient = input_gradient[:, :, padding:padding + height,
                                            padding:padding + width].transpose(0, 1)
        return input_gradient, weight_gradient, output_gradient.sum((0, 2, 3)), None, None


def _weight_matrix(weight):
    """[O, C, k, k] -> [O, k * k * C], matching the tap-major rows of _columns."""
    return weight.permute(0, 2, 3, 1).reshape(weight.shape[0], -1)


class AneConv2d(nn.Conv2d):
    """Drop-in nn.Conv2d whose backward converts to Core ML."""

    def forward(self, inputs):
        return _Convolution.apply(inputs, self.weight, self.bias, self.stride[0],
                                  self.padding[0])


class AneLayerNorm(nn.LayerNorm):
    """Drop-in nn.LayerNorm over the last axis; Core ML's layer_norm needs a constant gamma."""

    def forward(self, inputs):
        centered = inputs - inputs.mean(-1, keepdim=True)
        variance = (centered * centered).mean(-1, keepdim=True)
        return centered * torch.rsqrt(variance + self.eps) * self.weight + self.bias


def planar_shape(shape):
    shape = tuple(shape) or (1,)
    last = shape[-1]
    return (1, 1, int(np.prod(shape)) // last, last)


class _PlanarStep(nn.Module):
    """Wraps the traced step so every input and output is planar."""

    def __init__(self, graph, input_shapes, output_shapes):
        super().__init__()
        self.step_graph, self.input_shapes, self.output_shapes = graph, input_shapes, output_shapes

    def forward(self, *planar_inputs):
        inputs = [value.reshape(shape) for value, shape in zip(planar_inputs, self.input_shapes)]
        outputs = self.step_graph(*inputs)
        return tuple(value.reshape(planar_shape(shape))
                     for value, shape in zip(outputs, self.output_shapes))


class AneTrainer:
    """SGD on the ANE. loss_function(model, inputs, targets) -> loss of shape [1, 1].

    The loss must stay rank 2 (sum with keepdim=True): the ANE rejects rank-0 tensors.

    host_master_weights=False: the whole SGD step runs in FP16 on the ANE and two sessions
        ping-pong the parameters by links. Fast, but an FP16 parameter cannot absorb an
        update below ~1e-3 of its size, which stalls or destabilises deeper models.
    host_master_weights=True: the ANE returns gradients of loss * loss_scale; the host keeps
        FP32 parameters and applies the update (mixed precision). Parameters are written
        every step. optimizer="adam" (AdamW-style, no weight decay) is available only here:
        its second moment (gradient squared) underflows in FP16.
    """

    def __init__(self, name, model, loss_function, example_inputs, example_targets,
                 learning_rate, host_master_weights=False, loss_scale=1024.0, optimizer="sgd",
                 betas=(0.9, 0.999), epsilon=1e-8):
        if optimizer not in ("sgd", "adam"):
            raise ValueError(f"unknown optimizer {optimizer!r}")
        if optimizer == "adam" and not host_master_weights:
            raise ValueError("adam needs host_master_weights=True (FP16 moments underflow)")
        self.optimizer, self.betas, self.epsilon = optimizer, betas, epsilon
        self.model = model
        self.learning_rate, self.loss_scale = learning_rate, loss_scale
        self.host_master_weights = host_master_weights
        self.parameter_names = [key for key, _ in model.named_parameters()]
        parameters = [value.detach() for _, value in model.named_parameters()]

        def step(inputs, targets, *values):
            def loss_of(values):
                parameters_by_name = dict(zip(self.parameter_names, values))
                return loss_function(lambda batch: functional_call(model, parameters_by_name,
                                                                   (batch,)), inputs, targets)

            # vjp with an explicit [1, 1] seed: grad() would seed with a rank-0 fill_like,
            # and the ANE rejects rank-0 tensors.
            loss, pullback = vjp(loss_of, values)
            if host_master_weights:
                (gradients,) = pullback(torch.full((1, 1), loss_scale))
                return tuple(gradients) + (loss,)
            (gradients,) = pullback(torch.ones(1, 1))
            return tuple(value - learning_rate * gradient
                         for value, gradient in zip(values, gradients)) + (loss,)

        examples = (example_inputs, example_targets, *parameters)
        graph = make_fx(step, decomposition_table=core_aten_decompositions())(*examples)
        self.input_shapes = [tuple(value.shape) for value in examples]
        output_shapes = [tuple(value.shape) for value in parameters] + [(1, 1)]
        planar = _PlanarStep(graph, self.input_shapes, output_shapes).eval()
        planar_examples = {f"input_{index}": value.reshape(planar_shape(value.shape))
                           for index, value in enumerate(examples)}
        count = len(parameters)
        self.sessions = []
        suffixes = ("",) if host_master_weights else ("", "_b")
        mode = "_grad" if host_master_weights else ""
        for suffix in suffixes:
            package = harness.convert(
                f"{name}{mode}{suffix}", planar,
                {key + suffix: value for key, value in planar_examples.items()},
                [f"output_{index}{suffix}" for index in range(count)] + [f"loss{suffix}"])
            self.sessions.append((ane_ctypes.Session(harness.compiled_directory(package)), suffix))
        self.parameter_count = count
        self.load_parameters(parameters)

    def load_parameters(self, parameters):
        self.master = [value.numpy().astype(np.float32).copy() for value in parameters]
        self.first_moments = [np.zeros_like(value) for value in self.master]
        self.second_moments = [np.zeros_like(value) for value in self.master]
        session, suffix = self.sessions[0]
        for index, value in enumerate(self.master):
            session.write(f"input_{index + 2}{suffix}", value)
        self.latest, self.steps = None, 0

    def step(self, inputs, targets):
        """One SGD step; read the loss with last_loss only when needed (it syncs)."""
        if self.host_master_weights:
            self._step_on_host(inputs, targets)
            return
        session, suffix = self.sessions[self.steps % 2]
        session.write(f"input_0{suffix}", inputs.numpy())
        session.write(f"input_1{suffix}", targets.numpy())
        if self.latest is None:
            session.evaluate()
        else:
            source, source_suffix = self.latest
            session.evaluate([(f"input_{index + 2}{suffix}", source,
                               f"output_{index}{source_suffix}")
                              for index in range(self.parameter_count)])
        self.latest = (session, suffix)
        self.steps += 1

    def _step_on_host(self, inputs, targets):
        session, _ = self.sessions[0]
        session.write("input_0", inputs.numpy())
        session.write("input_1", targets.numpy())
        if self.steps > 0:  # the first step uses the parameters written by load_parameters
            for index, value in enumerate(self.master):
                session.write(f"input_{index + 2}", value)
        session.evaluate()
        self.steps += 1
        for index, value in enumerate(self.master):
            gradient = session.read(f"output_{index}").reshape(value.shape) / self.loss_scale
            if self.optimizer == "sgd":
                value -= self.learning_rate * gradient
                continue
            beta1, beta2 = self.betas
            first, second = self.first_moments[index], self.second_moments[index]
            first *= beta1
            first += (1 - beta1) * gradient
            second *= beta2
            second += (1 - beta2) * gradient * gradient
            corrected_first = first / (1 - beta1 ** self.steps)
            corrected_second = second / (1 - beta2 ** self.steps)
            value -= self.learning_rate * corrected_first / (np.sqrt(corrected_second) + self.epsilon)
        self.latest = self.sessions[0]

    def last_loss(self):
        session, suffix = self.latest
        return float(session.read(f"loss{suffix}").ravel()[0])

    def parameters(self):
        """Trained parameters as a state dict for the original model."""
        shapes = self.input_shapes[2:]
        if self.host_master_weights:
            return {name: torch.from_numpy(value.copy())
                    for name, value in zip(self.parameter_names, self.master)}
        session, suffix = self.latest
        return {name: torch.from_numpy(session.read(f"output_{index}{suffix}").reshape(shape))
                for index, (name, shape) in enumerate(zip(self.parameter_names, shapes))}

    def close(self):
        for session, _ in self.sessions:
            session.close()


def train_epochs(trainer, batches, epochs, evaluate, log_every=100):
    """batches() yields (inputs, targets); evaluate(state_dict) returns a metric string."""
    for epoch in range(epochs):
        losses, count = [], 0
        start = time.perf_counter()
        for index, (inputs, targets) in enumerate(batches()):
            trainer.step(inputs, targets)
            count += 1
            if index % log_every == 0:
                losses.append(trainer.last_loss())
        milliseconds = (time.perf_counter() - start) * 1000 / count
        print(f"ANE   epoch {epoch + 1}: {milliseconds:.3f} ms/step, loss "
              f"{' '.join(f'{loss:.3f}' for loss in losses)}, "
              f"{evaluate(trainer.parameters())}")


def train_epochs_torch(model, loss_function, batches, epochs, learning_rate, evaluate, device,
                       optimizer="sgd"):
    model = model.to(device)
    optimizer_class = {"sgd": torch.optim.SGD, "adam": torch.optim.Adam}[optimizer]
    optimizer = optimizer_class(model.parameters(), lr=learning_rate)
    for epoch in range(epochs):
        count = 0
        start = time.perf_counter()
        for inputs, targets in batches():
            loss = loss_function(model, inputs.to(device), targets.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            count += 1
        if device == "mps":
            torch.mps.synchronize()
        milliseconds = (time.perf_counter() - start) * 1000 / count
        state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        print(f"torch {device} {optimizer.__class__.__name__} epoch {epoch + 1}: "
              f"{milliseconds:.3f} ms/step, {evaluate(state)}")
    model.to("cpu")
