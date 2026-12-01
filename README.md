# ane-native

ane-native runs inference on the Apple Neural Engine from C or C++17. Choose how you describe the computation:

- **Without writing MIL:** [build a graph in C or C++](examples/graph/) from operations such as matrix multiplication, addition, and ReLU. The SDK generates the MIL (Model Intermediate Language) and packs any weights for you.
- **With MIL:** [supply your own MIL text](examples/mil/) and any weights. Use this path if you already have a program or need an operation the graph builder doesn’t expose, such as max pooling.

Both paths use Apple’s compiler and return the same kind of session: write inputs, evaluate, and read outputs. Reuse the session to run new inputs without recompiling.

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

The [C++ example](examples/graph/matmul.cpp) writes `A` once and changes only the right-hand matrix for the second evaluation. The [C example](examples/graph/matmul.c) computes the first product. Neither requires you to write MIL.

## Try the same operation both ways

These examples add the same two vectors. One uses the [C graph builder](examples/graph/add.c); the other opens [handwritten MIL from C++](examples/mil/add.cpp). Both approaches work in either language.

```sh
./build/sdk/ane_add_c
./build/sdk/ane_add_cpp
```

Both print `A + B = [5, 0, 3, 5]`. For a larger graph, the [weighted C++ example](examples/graph/relu.cpp) computes `relu(XW + bias)` in one evaluation. Run `./build/sdk/ane_relu_cpp --mil` to print the generated MIL without running it. See the [example index](docs/README.md#run-individual-operators) for the full list.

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
