# Sessions and tensors

A session owns one compiled model. Its selected function, called a *procedure*, determines which input and output slots you can access. Opening, evaluating, and closing are synchronous. Use one caller at a time per session, and reuse the session for repeated evaluations of the same model.

## Open a MIL program

Pass UTF-8 MIL text to `ane_open`, or construct `ane::session` with an `ane_program`. This C++ example opens a ReLU function and checks a negative input and a positive input:

```cpp
#include <ane/ane.hpp>
#include <array>
#include <cstdio>

int main() try {
    constexpr char mil[] = R"(program(1.3) {
        func main<ios18>(tensor<fp16, [1,16,1,16]> x) {
            tensor<fp16, [1,16,1,16]> y = relu(x=x)[name=string("clip")];
        } -> (y);
    })";
    ane::session s(ane_program{mil, sizeof(mil) - 1, nullptr, 0});
    std::array<float, 256> values{};
    values[0] = -3;
    values[1] = 2;
    s.write(s.tensor_index(ANE_INPUT, "x"), values.data(), values.size());
    s.evaluate();
    s.read(0, values.data(), values.size());
    std::printf("ReLU(-3, 2) = (%g, %g)\n", values[0], values[1]);
    return !(values[0] == 0 && values[1] == 2);
} catch (const ane::error &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
```

For a weighted program, pass an array of `ane_weight` entries and set `weight_count`. Each entry supplies a basename, file bytes, and byte count. A weight named `kernel.bin` is referenced from MIL as `@model_path/weights/kernel.bin`. The program and weight buffers need remain valid only until open returns.

| Program input | Accepted form |
|---|---|
| `mil`, `bytes` | UTF-8 MIL text, up to 16 MiB; exclude the terminating NUL. |
| `weights`, `weight_count` | Zero to 32 canonical MILBlob v2 files, up to 256 MiB total. FP16, FP32, and signed INT8 weight records are accepted. Use `NULL, 0` for no weights. |
| Weight basename | 1–100 ASCII letters, digits, `.`, `_`, or `-`; no leading dot. Names must be unique ignoring case. |

`ane_preflight` checks this input format without opening the model. A successful preflight does not validate MIL semantics or resolve its weight references. Use trusted programs; the installed framework determines which operators compile. Pass an optional `ane_setup_times` to either open function to measure compile and load time separately, in nanoseconds.

## Multiply matrices without writing MIL

Use `ane_open_matmul` or `ane::session(ane_matmul{m,n,k,tx,ty})` for `C[M,N] = op(lhs)[M,K] × op(rhs)[K,N]`. Both operands are row-major, writable FP16 tensors; the only output is slot `0`.

| Flag | Supplied shape when `0` | Supplied shape when `1` |
|---|---|---|
| `transpose_lhs` | `M × K` | `K × M` |
| `transpose_rhs` | `K × N` | `N × K` |

Dimensions must be in `1..4096` and `M × N × K` must be at most `2^28`. These are input checks, not a guarantee that every shape compiles. Resolve `lhs` and `rhs` once, then reuse the slots. See the complete [C](../examples/matmul.c) and [C++](../examples/matmul.cpp) examples.

## Select a procedure and resolve slots

Procedure ID 0 is selected at open. Use `ane_find_procedure` or `s.procedure_index("name")` to get its **enumeration index**, then pass that index to `ane_select_procedure` or `s.select_procedure(index)`. For discovery, iterate `ane_procedure_count` and `ane_procedure_info`. Do not use the descriptor’s `id` as an enumeration index.

Resolve an input or output by its **compiled** name with `ane_find_tensor` or `s.tensor_index(direction, name)`. Lookups are case-sensitive and scoped to the selected procedure and direction. To discover the names, iterate `ane_count` and `ane_info` for that direction. The framework can return names such as `product@output`; do not assume MIL text order or strip a name suffix. Descriptors returned by the C API are borrowed until session close. The SDK accepts up to 32 procedures and up to 32 inputs and 32 outputs per procedure.

## Write, evaluate, and read

1. Write each ordinary input at least once, using its slot and exactly `ane_tensor.elements` values. Use a dense channel–row–column array (`C,H,W`) with no padding. `row_bytes`, `plane_bytes`, and `batch_bytes` describe internal storage, **not** the caller’s buffer.
2. Call `ane_evaluate` or `s.evaluate()`. The call returns after evaluation; there is no library timeout or CPU fallback.
3. Read the outputs. A new input write invalidates that procedure’s previous result. You can overwrite just one input and evaluate again; the others keep their values. Switching procedures preserves each procedure’s inputs and result state.

`ane_write` and `ane_read` accept host `float` for both FP16 and FP32 tensors. For FP16 tensors, use `ane_write_f16` and `ane_read_f16` with `uint16_t` binary16 words to avoid host conversion. I/O must be fixed-shape, planar, with unit batch and depth; the SDK caps total declared surface storage at 256 MiB per session.

## Forward a result to another procedure

Use a link when one function consumes another function’s result and the host does not need the intermediate. Suppose `main` and `square` each have one input and one output with matching layouts:

```cpp
const auto producer = s.procedure_index("main");
const auto consumer = s.procedure_index("square");
s.select_procedure(producer);
s.write(0, input.data(), input.size());
s.evaluate();
s.select_procedure(consumer);
s.evaluate({s.output_to(producer, 0, 0)});  // source procedure, output slot, destination slot
s.read(0, output.data(), output.size());
```

For different sessions, create the link with `source.output_to(...)` and pass it to `destination.evaluate({...})`. In C, pass `ane_link` entries to `ane_evaluate_linked`. The source must have a current result. Shape, dtype, and pitches must match; each destination input can appear only once and cannot link to the executing procedure itself. A link applies only to that call and does not replace the destination’s stored input. Keep all participating sessions alive and serialize their use until the call returns.

## Status and recovery

In C, check each `ane_status` against `ANE_OK`. Pass an optional `ane_error` and read `error.message` on failure. `ane_close` consumes the handle even if unload fails; do not retry close on that pointer. Closing `NULL` is valid. In C++, failed status-returning calls throw `ane::error` with a `code` and a message from `what()`; `info` and `procedure_info` throw `std::out_of_range` for invalid indices. The destructor closes automatically. Call `close()` explicitly to observe unload errors.

| Status | What to check |
|---|---|
| `ANE_ARGUMENT` | Check names, slots, element counts, and weight format. A failed name lookup sets the supplied index to `SIZE_MAX`. |
| `ANE_STATE` | `missing input`: write or link every input. `no current result`: evaluate after the most recent write. |
| `ANE_STAGE` | Only one open of an identical model can be active. Close or reuse that session. An interrupted process can also leave its temporary directory; the library will not overwrite it. |
| `ANE_UNAVAILABLE`, `ANE_ABI` | Check device availability with `ane_probe` and the [verified configuration](../README.md). A changed framework interface may require an SDK update. |
| `ANE_COMPILE`, `ANE_LOAD`, `ANE_EVALUATE` | Inspect `error.message` for the failing framework operation and underlying reason. `ANE_LOAD` also covers unload failure. |
| `ANE_LAYOUT`, `ANE_IO` | Check supported dtypes and layouts, especially both ends of a link. `ANE_IO` reports surface or request failures. |
| `ANE_INTERNAL` | Unexpected runtime failure; retain the message, OS build, and a reproducing input. |

For device inventory, `ane_probe_topology` returns architecture, engine count, and core count. `ane_inspect_request` inspects the selected procedure’s ordinary request; it does not return an evaluation duration. See the [C header](../include/ane/ane.h) for fields and signatures.
