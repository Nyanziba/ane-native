# Build and test the SDK

The `ane_native` target builds the C ABI from [`src/ane.cpp`](../src/ane.cpp). The C++17 wrapper is [header-only](../include/ane/ane.hpp) and uses that same ABI. The build exports `ane::ane_native` both in-tree and from an installation.

## Build options

| CMake setting | Standalone default | Effect |
|---|---|---|
| `BUILD_SHARED_LIBS` | Off | Build a dylib instead of a static archive. |
| `ANE_BUILD_EXAMPLES` | On | Build both matrix examples. Defaults to off when included with `add_subdirectory`. |
| `BUILD_TESTING` | On | Register top-level SDK tests, including the examples when enabled. |
| `ANE_BUILD_DIAGNOSTICS` | Off | Build and register the extended on-device checks in a top-level test build. |

To build just the library, turn off `BUILD_TESTING` and `ANE_BUILD_EXAMPLES`. Installation does not include test or example executables.

## Run the tests

Run these commands from the source directory on the target Mac:

```sh
CC=/usr/bin/clang CXX=/usr/bin/clang++ cmake -S . -B build/check -DCMAKE_BUILD_TYPE=Release -DANE_BUILD_DIAGNOSTICS=ON
cmake --build build/check
ctest --test-dir build/check --output-on-failure
```

The default suite checks the C session and both runnable examples. The extended suite also exercises multi-procedure programs, linked tensors, changing weights, and numerical results. Some extended tests skip OS builds they do not recognize. CTest serializes use of model staging within a test run; finish one build tree’s tests before starting another’s.

## Check the installed package

The [consumer project](../tests/consumer/CMakeLists.txt) calls `find_package` just as an application would. Configure it once per language to catch missing transitive dependencies, including the C++ runtime when the application uses only C.

```sh
prefix="$PWD/build/check-prefix"
cmake --install build/check --prefix "$prefix"
CC=/usr/bin/clang cmake -S tests/consumer -B build/check-c -DANE_CLIENT_LANGUAGE=C -DCMAKE_PREFIX_PATH="$prefix"
cmake --build build/check-c
./build/check-c/installed_matmul
./build/check-c/external_client
CXX=/usr/bin/clang++ cmake -S tests/consumer -B build/check-cpp -DANE_CLIENT_LANGUAGE=CXX -DCMAKE_PREFIX_PATH="$prefix"
cmake --build build/check-cpp
./build/check-cpp/installed_matmul
```

Repeat with separate build and install directories for static and shared libraries. For an instrumented build, use `-DCMAKE_BUILD_TYPE=Debug` and set both `CMAKE_C_FLAGS` and `CMAKE_CXX_FLAGS` to `-fsanitize=address,undefined -fno-omit-frame-pointer`. Run `ctest` on that build; if linking a separate application to its static archive, enable the same sanitizer flags in the application.
