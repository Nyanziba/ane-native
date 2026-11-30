# ane-native SDK documentation

Start with the [first inference](../README.md#run-your-first-inference) to check your local build. Then choose the guide for your task:

| Task | Guide |
|---|---|
| Install the SDK and link an application | [Getting started](getting-started.md) |
| Open your own model, prepare tensors, or reuse results | [Sessions and tensors](api-guide.md) |
| Diagnose a failed call | [Status and recovery](api-guide.md#status-and-recovery) |
| Build the library, run tests, or check an installation | [Development](development.md) |

## API and examples

| Language | Interface | Runnable example |
|---|---|---|
| C | [`<ane/ane.h>`](../include/ane/ane.h): handles, descriptors, and status codes | [Multiply two matrices](../examples/matmul.c) |
| C++17 | [`<ane/ane.hpp>`](../include/ane/ane.hpp): session ownership and exceptions | [Reuse a session with a new operand](../examples/matmul.cpp) |
