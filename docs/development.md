# Build and test the SDK

The `ane_native` target builds the C ABI from [`src/ane.cpp`](../src/ane.cpp). The C++17 wrapper is [header-only](../include/ane/ane.hpp) and uses that same ABI. The build exports `ane::ane_native` both in-tree and from an installation.

## Build options

| CMake setting | Standalone default | Effect |
|---|---|---|
| `BUILD_SHARED_LIBS` | Off | Build a dylib instead of a static archive. |
| `ANE_BUILD_EXAMPLES` | On | Build all [operator examples](README.md#run-individual-operators) in C and C++. Defaults to off when included with `add_subdirectory`. |
| `BUILD_TESTING` | On | Register top-level SDK tests, including the examples when enabled. |
| `ANE_BUILD_DIAGNOSTICS` | Off | Build the compiler and runtime diagnostic tools and register their regression cases in a top-level test build. |
| `ANE_BUILD_BENCHMARKS` | Off | Build the native [inference benchmark](#benchmark-one-image-classification). This does not fetch models or register a CTest. |

To build just the library, turn off `BUILD_TESTING` and `ANE_BUILD_EXAMPLES`. Installation does not include test or example executables.

## Run the tests

Run these commands from the source directory on the target Mac:

```sh
CC=/usr/bin/clang CXX=/usr/bin/clang++ cmake -S . -B build/check -DCMAKE_BUILD_TYPE=Release
cmake --build build/check
ctest --test-dir build/check --output-on-failure
```

To run one group, add the corresponding `-L` filter:

| Filter | What it checks |
|---|---|
| `-L unit` | [Preflight and graph construction](../tests/unit/preflight.c) check MIL text, weight records, shape errors, and builder lifetimes without accessing the ANE. |
| `-L integration` | The [C session lifecycle](../tests/integration/session.c), [tensor layout and transfers](../tests/integration/tensors.cpp), [procedure links](../tests/integration/procedures.cpp), and [matmul and composed graphs](../tests/integration/matmul.cpp) on the device. `integration.graph` checks weighted and row-partitioned graphs, named intermediate outputs, transposes, and broadcasting against CPU results. |
| `-L smoke` | Each [operator example](README.md#run-individual-operators) runs as a standalone C or C++ application and checks its output. Requires `ANE_BUILD_EXAMPLES=ON`. |

Each integration executable also runs directly, e.g. `./build/check/tests/ane_test_procedures`. CTest serializes on-device cases within a test run. Finish one build tree’s tests before starting another’s.

## Check a release candidate

Run this from a reviewed checkout on a physical Apple silicon Mac:

```sh
./release.sh --check
```

The script makes a fresh Release build, runs the unit, integration, and example tests, then installs the static SDK and builds and runs a separate application in each language against that installation. It compiles the benchmark harness without fetching models or measuring latency. A failure stops the check; success does not create a tag or publish a release.

[Packaging CI](../.github/workflows/ci.yml) runs `./release.sh --check-package` on a GitHub-hosted arm64 macOS runner for pull requests and pushes to `main`. It builds the same targets, runs the offline preflight and graph tests, and links both installed consumers. A green CI run verifies packaging, not inference. Keep the physical Mac off the public repository’s runner list: [GitHub’s self-hosted runner guidance](https://docs.github.com/en/actions/reference/security/secure-use#hardening-for-self-hosted-runners) explains why an untrusted pull request must not be able to schedule work there.

## Publish a source release

From the physical Mac, commit and push the reviewed changes to `main` first. Use the repository owner's Git credentials and point `origin` at `paoloanzn/ane-native`. With a clean checkout at the tip of `origin/main`, run:

```sh
./release.sh v0.1.0-alpha
```

The numeric part must match `project(VERSION)` in [`CMakeLists.txt`](../CMakeLists.txt). Use a suffix for a GitHub prerelease; omit it for a normal release. The script runs the [hardware checks](#check-a-release-candidate) against an archive of that exact commit. Only after they pass does it create an annotated tag recording the chip and macOS build and push **only that tag**. No GitHub runner is installed on the Mac; you can take it offline after the push.

The [Release workflow](../.github/workflows/release.yml) accepts new version tags pushed by the repository owner. A GitHub-hosted Mac rechecks the version and package; a separate publish job verifies the annotated tag and uploads a source archive. The release notes include its SHA-256, a `FetchContent` example, the hardware recorded by the maintainer, and the benchmark report at that tag. While the repo is private, downloading the asset requires repository access.

If the hardware tests fail, no tag is created. If pushing fails, inspect the retained local tag with `git show v0.1.0-alpha` before retrying the tag push. If hosted CI fails, the tag exists but no release is published. Rerun a transient failure in Actions; if the code needs a fix, use a new version or prerelease suffix rather than moving the tag.

## Benchmark one image classification

On an Apple silicon Mac with macOS 15 or newer, Apple Command Line Tools, CMake and [uv](https://docs.astral.sh/uv/), run:

```sh
./benchmarks/run.sh --setup  # Once: fetch and verify the trained weights and three photos, then export the model.
./benchmarks/run.sh          # Offline: print median latency for the same crops on each implementation.
```

Each successful run replaces the [benchmark results](../benchmarks/README.md) with the terminal output and a command to replay the same inputs. Setup and failed runs leave the previous report intact.

The [workload](../benchmarks/workload.py) draws distinct 224×224 crops and computes all 1,000 reference logits with the original FP32 PyTorch model. Python prepares inputs and reference answers outside the timing loop.

All three paths use the same FP16 MobileNetV2 export. **Core ML CPU** restricts Core ML to the CPU. **Core ML CPU + ANE** allows the CPU and Neural Engine but excludes the GPU (`MLComputeUnitsCPUAndNeuralEngine`); Core ML chooses where to run each operation, and the benchmark does not measure that placement. **ane-native** submits the graph directly to the Neural Engine.

The [native harness](../benchmarks/mobilenet_v2.mm) loads each model once, discards three warm-up predictions, and rotates which implementation runs first. The clock starts with a normalized host tensor and stops when the scores have been copied to the caller's buffer. Each score must be finite and within 0.25 of its reference, the root-mean-square error must be at most 0.05, and the predicted class must be within 0.1 of the reference's best logit. A failed implementation prints `INVALID` instead of a time and the command exits nonzero. This is inference latency, not ImageNet accuracy, camera-to-screen latency, or energy consumption.

## Run hardware and compiler diagnostics

Use the separate diagnostic build to check observations specific to the base Apple M4 and macOS build `25G241`. A different chip or OS build is reported as **skipped** (exit code `77`), not as an SDK regression.

```sh
cmake -S . -B build/diagnostics -DCMAKE_BUILD_TYPE=Release -DANE_BUILD_DIAGNOSTICS=ON
cmake --build build/diagnostics --target ane_compiler_plans ane_runtime_characterization
ctest --test-dir build/diagnostics -L diagnostic --output-on-failure
```

[`ane_compiler_plans`](../diagnostics/compiler_plans.cpp) compares offline compiler output and checks selected live programs. Live cases submit the original MIL, never a compiled binary. [`ane_runtime_characterization`](../diagnostics/runtime_characterization.cpp) checks numerical behavior such as quantization and accumulation. Timing and system-wide energy or traffic measurements are manual modes; they are not pass criteria for the SDK. Run either tool with `--help` for the available experiments. For example, `./build/diagnostics/ane_runtime_characterization accumulation` runs only the accumulation check.

`./build/diagnostics/ane_compiler_plans matmul-plans` compiles the same 768×768 FP16 matmul with two L2 budgets. On the verified build, the direct offline compiler emits different task streams. The in-memory descriptor route reports the same DRAM estimate for both budgets, and both sessions produce the correct results. Neither observation establishes a physical tile height. This diagnostic is separate from the SDK's [graph-level row partition](api-guide.md#partition-the-output-rows).

## Check the installed package

The [consumer project](../tests/consumer/CMakeLists.txt) calls `find_package` just as an application would. Configure it once per language to catch missing transitive dependencies, including the C++ runtime when the application uses only C.

```sh
prefix="$PWD/build/check-prefix"
cmake --install build/check --prefix "$prefix"
CC=/usr/bin/clang cmake -S tests/consumer -B build/check-c -DANE_CLIENT_LANGUAGE=C -DCMAKE_PREFIX_PATH="$prefix"
cmake --build build/check-c
ctest --test-dir build/check-c -L consumer --output-on-failure
CXX=/usr/bin/clang++ cmake -S tests/consumer -B build/check-cpp -DANE_CLIENT_LANGUAGE=CXX -DCMAKE_PREFIX_PATH="$prefix"
cmake --build build/check-cpp
ctest --test-dir build/check-cpp -L consumer --output-on-failure
```

Repeat with separate build and install directories for static and shared libraries. For an instrumented build, use `-DCMAKE_BUILD_TYPE=Debug` and set both `CMAKE_C_FLAGS` and `CMAKE_CXX_FLAGS` to `-fsanitize=address,undefined -fno-omit-frame-pointer`. Run `ctest` on that build; if linking a separate application to its static archive, enable the same sanitizer flags in the application.
