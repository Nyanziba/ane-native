# Install and link ane-native

This guide builds a standalone application against the installed SDK. You need an Apple silicon Mac, Apple Command Line Tools, and CMake 3.21 or newer. The C interface works with a C-only application; the C++ wrapper requires C++17. No Objective-C sources or private framework headers are needed in your project.

## 1. Install to a local prefix

Run from the SDK source directory. Keep `sdk_prefix` set in this shell for the next steps.

```sh
sdk_prefix="$PWD/build/sdk-prefix"
CC=/usr/bin/clang CXX=/usr/bin/clang++ cmake -S . -B build/sdk -DCMAKE_BUILD_TYPE=Release
cmake --build build/sdk
cmake --install build/sdk --prefix "$sdk_prefix"
```

This installs the library, headers, and CMake package under `sdk_prefix`. The default build produces a static library. To install a dylib instead, configure a separate build directory with `-DBUILD_SHARED_LIBS=ON` and install to a different prefix.

## 2. Create a C application

In your application directory, use a copy of [`examples/graph/matmul.c`](../examples/graph/matmul.c) as `main.c`. Place this `CMakeLists.txt` beside it:

```cmake
cmake_minimum_required(VERSION 3.21)
project(matrix_app LANGUAGES C)
find_package(ane-native 0.1 CONFIG REQUIRED)
add_executable(matrix_app main.c)
target_link_libraries(matrix_app PRIVATE ane::ane_native)
```

From the application directory, run:

```sh
CC=/usr/bin/clang cmake -S . -B build -DCMAKE_PREFIX_PATH="$sdk_prefix"
cmake --build build
./build/matrix_app
```

```text
A x B = [19 22; 43 50]
```

For a C++ application, use [`examples/graph/matmul.cpp`](../examples/graph/matmul.cpp) as `main.cpp`, change `LANGUAGES C` to `LANGUAGES CXX`, and change `main.c` to `main.cpp`. Configure a fresh build directory with `CXX=/usr/bin/clang++`. The target supplies the C++17 requirement and link dependencies.

If CMake cannot find `ane-native`, check that `CMAKE_PREFIX_PATH` names the **installation prefix**, not the SDK source or build directory. You can alternatively use the source as a subdirectory of a C/C++ project: `add_subdirectory(path/to/ane-native)` defines the same `ane::ane_native` target without `find_package`.

## 3. Change the computation

In the C example, `shape = {.m = 2, .n = 2, .k = 2}` requests a row-major `[2,2]` product. `lhs` and `rhs` identify writable inputs; slot `0` is the only output. The SDK converts the dense `float` arrays to and from the model’s FP16 tensors.

The C++ example runs a second evaluation with the identity matrix as `rhs`. Only the new right operand is written. The second output, `A x I = [1 2; 3 4]`, shows that the session retained `lhs` without recompiling. To add a bias and activation to a product without writing MIL, [build a graph](api-guide.md#build-a-graph-without-writing-mil). If you prefer to write the program yourself, [open your own MIL text](api-guide.md#open-a-mil-program). Writing inputs and reading results works the same way.
