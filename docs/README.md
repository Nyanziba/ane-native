# ane-native SDK documentation

Start with the [first inference](../README.md#run-your-first-inference) to check your local build. Then choose the guide for your task:

| Task | Guide |
|---|---|
| Install the SDK and link an application | [Getting started](getting-started.md) |
| Open your own model, prepare tensors, or reuse results | [Sessions and tensors](api-guide.md) |
| Diagnose a failed call | [Status and recovery](api-guide.md#status-and-recovery) |
| Build the library, run tests, or check an installation | [Development](development.md) |
| Check a candidate on a physical Mac or publish a version | [Release checks](development.md#check-a-release-candidate) · [Publish a source release](development.md#publish-a-source-release) |

## Run individual operators

After the [quick-start build](../README.md#run-your-first-inference), run `./build/sdk/ane_<operator>_c` or `./build/sdk/ane_<operator>_cpp`. For example, `./build/sdk/ane_max_pool_c` runs max pooling in C. Both versions check every output against the expected values and exit nonzero on a mismatch.

| Operator | What to look for | Output from the example | Source |
|---|---|---|---|
| `matmul` | Multiply two 2×2 matrices. C++ also reruns with the identity matrix. | `A x B = [19 22; 43 50]` | [C](../examples/matmul.c) · [C++](../examples/matmul.cpp) |
| `relu` | Clamp negative entries to zero without changing the positives. | `ReLU([-2, -1, 0, 3]) = [0, 0, 0, 3]` | [C](../examples/relu.c) · [C++](../examples/relu.cpp) |
| `add` | Write `[1, 2, 3, 4]` and `[4, -2, 0, 1]` to separate inputs and add matching entries. | `A + B = [5, 0, 3, 5]` | [C](../examples/add.c) · [C++](../examples/add.cpp) |
| `reduce_sum` | Sum the four values along the last axis; read one value back. | `sum([1, -2, 3, 4]) = 6` | [C](../examples/reduce_sum.c) · [C++](../examples/reduce_sum.cpp) |
| `max_pool` | Take one maximum per 2×2 window of a 4×4 input, without overlap or padding. The top-right window contains only negatives. | `max_pool(2x2, stride 2) = [9 -2; 8 10]` | [C](../examples/max_pool.c) · [C++](../examples/max_pool.cpp) |

The [C header](../include/ane/ane.h) defines session handles, descriptors, and status codes. The [C++17 wrapper](../include/ane/ane.hpp) adds automatic session cleanup and exceptions.
