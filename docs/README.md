# ane-native SDK documentation

Start with the [first inference](../README.md#run-your-first-inference) to check your local build. Then choose the guide for your task:

| Task | Guide |
|---|---|
| Install the SDK and link an application | [Getting started](getting-started.md) |
| Compose operations and pack weights without writing MIL | [Graph builder](api-guide.md#build-a-graph-without-writing-mil) |
| Run your own MIL text and optional weights | [Open a MIL program](api-guide.md#open-a-mil-program) |
| Prepare inputs and read results with either approach | [Write, evaluate, and read](api-guide.md#write-evaluate-and-read) |
| Diagnose a failed call | [Status and recovery](api-guide.md#status-and-recovery) |
| Build the library, run tests, or check an installation | [Development](development.md) |
| Check a candidate on a physical Mac or publish a version | [Release checks](development.md#check-a-release-candidate) · [Publish a source release](development.md#publish-a-source-release) |

## Run individual operators

After the [quick-start build](../README.md#run-your-first-inference), run `./build/sdk/ane_<operator>_c` or `./build/sdk/ane_<operator>_cpp`. Start with `add` to compare the same computation with and without handwritten MIL. Each executable checks its output and exits nonzero on a mismatch.

| Operator | Without writing MIL ([graph](../examples/graph/)) | Handwritten [MIL](../examples/mil/) | Expected result |
|---|---|---|---|
| `add` | [C](../examples/graph/add.c) | [C++](../examples/mil/add.cpp) | `[5, 0, 3, 5]` in both versions |
| `matmul` | [C](../examples/graph/matmul.c) · [C++](../examples/graph/matmul.cpp) | — | `[19 22; 43 50]`; C++ then reuses the left input to compute `A × I` |
| `relu` | [C++: `relu(XW + bias)`](../examples/graph/relu.cpp) | [C: `relu(x)`](../examples/mil/relu.c) | `[0 4; 3 0]` for the weighted graph; `[0, 0, 0, 3]` for ReLU alone |
| `reduce_sum` | — | [C](../examples/mil/reduce_sum.c) · [C++](../examples/mil/reduce_sum.cpp) | `sum([1, -2, 3, 4]) = 6` |
| `max_pool` | — | [C](../examples/mil/max_pool.c) · [C++](../examples/mil/max_pool.cpp) | `max_pool(2x2, stride 2) = [9 -2; 8 10]` |

The [C header](../include/ane/ane.h) defines session handles, descriptors, and status codes. The [C++17 wrapper](../include/ane/ane.hpp) adds automatic session cleanup and exceptions.
