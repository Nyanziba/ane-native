"""Minimal ctypes binding to ane-native's C API (open a compiled model, write, evaluate, read)."""

import ctypes
from pathlib import Path

import numpy as np

LIBRARY = ctypes.CDLL(str(Path(__file__).resolve().parent / "build" / "libane_native_shared.dylib"))
ANE_OK, ANE_INPUT, ANE_OUTPUT = 0, 0, 1


class Error(ctypes.Structure):
    _fields_ = [("message", ctypes.c_char * 512)]


class Weight(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("data", ctypes.c_void_p), ("bytes", ctypes.c_size_t)]


class Program(ctypes.Structure):
    _fields_ = [("mil", ctypes.c_char_p), ("bytes", ctypes.c_size_t),
                ("weights", ctypes.POINTER(Weight)), ("weight_count", ctypes.c_size_t)]


class Tensor(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char * 128), ("dtype", ctypes.c_int),
                ("channels", ctypes.c_size_t), ("height", ctypes.c_size_t),
                ("width", ctypes.c_size_t), ("elements", ctypes.c_size_t),
                ("row_bytes", ctypes.c_size_t), ("plane_bytes", ctypes.c_size_t),
                ("batch_bytes", ctypes.c_size_t)]


class SetupTimes(ctypes.Structure):
    _fields_ = [("compile_ns", ctypes.c_uint64), ("load_ns", ctypes.c_uint64)]


class Link(ctypes.Structure):
    _fields_ = [("destination_input", ctypes.c_size_t), ("source", ctypes.c_void_p),
                ("source_procedure", ctypes.c_size_t), ("source_output", ctypes.c_size_t)]


FLOAT_POINTER = ctypes.POINTER(ctypes.c_float)
LIBRARY.ane_open.argtypes = [ctypes.POINTER(Program), ctypes.POINTER(ctypes.c_void_p),
                             ctypes.POINTER(SetupTimes), ctypes.POINTER(Error)]
LIBRARY.ane_count.argtypes = [ctypes.c_void_p, ctypes.c_int]
LIBRARY.ane_count.restype = ctypes.c_size_t
LIBRARY.ane_info.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
LIBRARY.ane_info.restype = ctypes.POINTER(Tensor)
LIBRARY.ane_write.argtypes = [ctypes.c_void_p, ctypes.c_size_t, FLOAT_POINTER, ctypes.c_size_t,
                              ctypes.POINTER(Error)]
LIBRARY.ane_read.argtypes = LIBRARY.ane_write.argtypes
LIBRARY.ane_evaluate.argtypes = [ctypes.c_void_p, ctypes.POINTER(Error)]
LIBRARY.ane_evaluate_linked.argtypes = [ctypes.c_void_p, ctypes.POINTER(Link), ctypes.c_size_t,
                                        ctypes.POINTER(Error)]
LIBRARY.ane_close.argtypes = [ctypes.c_void_p, ctypes.POINTER(Error)]


class AneError(RuntimeError):
    pass


def _check(status, error):
    if status != ANE_OK:
        raise AneError(f"status {status}: {error.message.decode(errors='replace')}")


class Session:
    """One compiled model. Ports are addressed by their declared name (before any '@')."""

    def __init__(self, compiled_directory):
        directory = Path(compiled_directory)
        mil = (directory / "model.mil").read_bytes()
        weight_path = directory / "weights" / "weight.bin"
        weight_bytes = weight_path.read_bytes() if weight_path.exists() else b""
        weight_buffer = ctypes.create_string_buffer(weight_bytes, len(weight_bytes))
        weight = Weight(b"weight.bin", ctypes.cast(weight_buffer, ctypes.c_void_p), len(weight_bytes))
        program = Program(mil, len(mil), ctypes.pointer(weight) if weight_bytes else None,
                          1 if weight_bytes else 0)
        self.handle = ctypes.c_void_p()
        self.setup_times = SetupTimes()
        error = Error()
        _check(LIBRARY.ane_open(ctypes.byref(program), ctypes.byref(self.handle),
                                ctypes.byref(self.setup_times), ctypes.byref(error)), error)
        self.inputs = self._ports(ANE_INPUT)
        self.outputs = self._ports(ANE_OUTPUT)

    def _ports(self, direction):
        ports = {}
        for slot in range(LIBRARY.ane_count(self.handle, direction)):
            tensor = LIBRARY.ane_info(self.handle, direction, slot).contents
            name = tensor.name.decode().split("@")[0]
            ports[name] = (slot, (tensor.channels, tensor.height, tensor.width))
        return ports

    def write(self, name, values):
        slot, shape = self.inputs[name]
        values = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
        if values.size != np.prod(shape):
            raise ValueError(f"{name}: expected {shape}, got {values.size} values")
        error = Error()
        _check(LIBRARY.ane_write(self.handle, slot, values.ctypes.data_as(FLOAT_POINTER),
                                 values.size, ctypes.byref(error)), error)

    def evaluate(self, links=()):
        """links: (destination_input_name, source_session, source_output_name) tuples."""
        error = Error()
        if not links:
            _check(LIBRARY.ane_evaluate(self.handle, ctypes.byref(error)), error)
            return
        array = (Link * len(links))(*[
            Link(self.inputs[destination][0], source.handle, 0, source.outputs[output][0])
            for destination, source, output in links])
        _check(LIBRARY.ane_evaluate_linked(self.handle, array, len(links), ctypes.byref(error)),
               error)

    def read(self, name):
        slot, shape = self.outputs[name]
        values = np.empty(shape, dtype=np.float32)
        error = Error()
        _check(LIBRARY.ane_read(self.handle, slot, values.ctypes.data_as(FLOAT_POINTER),
                                values.size, ctypes.byref(error)), error)
        return values

    def close(self):
        if self.handle:
            error = Error()
            status = LIBRARY.ane_close(self.handle, ctypes.byref(error))
            self.handle = ctypes.c_void_p()
            _check(status, error)

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()
