# ane-native

ane-native is a C and C++17 SDK for synchronous inference on the Apple Neural Engine. Open a matrix multiplication session or supply a model as MIL text and weights. The session compiles the model once; subsequent calls can change individual inputs and reuse the rest. C callers use an opaque handle and status codes. C++ callers use a move-only `ane::session` with automatic cleanup.

## Run your first inference

From the repository root on an Apple silicon Mac with Apple Command Line Tools and CMake 3.21 or later:

```sh
CC=/usr/bin/clang CXX=/usr/bin/clang++ cmake -S . -B build/sdk -DCMAKE_BUILD_TYPE=Release
cmake --build build/sdk
./build/sdk/ane_matmul_cpp
```

```text
A x B = [19 22; 43 50]
A x I = [1 2; 3 4]
```

The [C++ example](examples/matmul.cpp) writes `A` once, multiplies by `B`, then replaces `B` with the identity matrix and evaluates again. For the same first product in C, run `./build/sdk/ane_matmul_c` ([source](examples/matmul.c)). Neither example requires a model file.

## Run a single ReLU operation

The ReLU example ([C](examples/relu.c), [C++](examples/relu.cpp)) defines one operation in MIL: `max(x, 0)` for each of four FP16 values. It needs no weights. After building as above, run either version:

```sh
./build/sdk/ane_relu_c
./build/sdk/ane_relu_cpp
```

Each prints:

```text
ReLU([-2, -1, 0, 3]) = [0, 0, 0, 3]
```

For elementwise addition, reduction, and 2×2 max pooling, see [Run individual operators](docs/README.md#run-individual-operators) for the inputs, verified outputs, and both source versions.

For a full trained classifier, see the [latest MobileNetV2 benchmark results](benchmarks/README.md) or [run the benchmark](docs/development.md#benchmark-one-image-classification) on your Mac.

## Use it in your project

Choose a version from [Releases](https://github.com/paoloanzn/ane-native/releases) and copy its `FetchContent` snippet into your `CMakeLists.txt` after you define your application target. Replace `my_app` with your target name. CMake verifies the source archive against the release’s SHA-256 and builds the SDK with your application. No separate installation is needed.

If you prefer a local installation, build the SDK [as shown above](#run-your-first-inference), then install it:

```sh
cmake --install build/sdk --prefix "$PWD/build/sdk-prefix"
```

Configure your application with that directory in `CMAKE_PREFIX_PATH`, then link the same target in C or C++:

```cmake
find_package(ane-native 0.1 CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE ane::ane_native)
```

[Getting started](docs/getting-started.md) walks through a complete consumer project. The [API guide](docs/api-guide.md) covers custom models, tensor layout, linked procedures, and error handling. See the [documentation index](docs/README.md) for headers and build options.

The runtime uses macOS’s private `AppleNeuralEngine.framework`. The verified configuration is M4, macOS 26.7.1 (25G241), and Apple clang 21.0.0.
