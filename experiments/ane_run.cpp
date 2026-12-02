// Run a Core ML package's MIL program on the ANE through ane-native.
//
// usage: ane_run <compiled_model_dir> <io_dir> [iterations]
//   <compiled_model_dir>: a compiled .mlmodelc directory holding the text model.mil and
//                       weights/ (xcrun coremlcompiler compile <pkg> <dir>).
//   <io_dir>: each input is read from <io_dir>/in_<name>.f32 (dense float32, C,H,W order);
//             each output is written to <io_dir>/out_<name>.f32.
// Prints compile/load time and the median latency of write + evaluate + read.
#include <ane/ane.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

namespace filesystem = std::filesystem;

std::vector<char> readFile(const filesystem::path &path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::runtime_error("cannot open " + path.string());
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

// Compiled names may carry a suffix such as "@output"; files use the declared part only.
std::string declaredName(const char *compiledName) {
    const std::string name(compiledName);
    return name.substr(0, name.find('@'));
}

struct Port {
    size_t slot;
    std::string name;
    std::vector<float> values;
};

std::vector<Port> loadInputs(const ane::session &session, const filesystem::path &ioDirectory) {
    std::vector<Port> inputs;
    for (size_t slot = 0; slot < session.count(ANE_INPUT); ++slot) {
        const auto &tensor = session.info(ANE_INPUT, slot);
        const auto name = declaredName(tensor.name);
        const auto bytes = readFile(ioDirectory / ("in_" + name + ".f32"));
        if (bytes.size() != tensor.elements * sizeof(float))
            throw std::runtime_error("input " + name + ": expected " +
                                     std::to_string(tensor.elements) + " floats");
        std::vector<float> values(tensor.elements);
        std::copy(bytes.begin(), bytes.end(), reinterpret_cast<char *>(values.data()));
        inputs.push_back({slot, name, std::move(values)});
    }
    return inputs;
}

std::vector<Port> allocateOutputs(const ane::session &session) {
    std::vector<Port> outputs;
    for (size_t slot = 0; slot < session.count(ANE_OUTPUT); ++slot) {
        const auto &tensor = session.info(ANE_OUTPUT, slot);
        outputs.push_back({slot, declaredName(tensor.name), std::vector<float>(tensor.elements)});
    }
    return outputs;
}

void printPorts(const ane::session &session, ane_direction direction, const char *label) {
    for (size_t slot = 0; slot < session.count(direction); ++slot) {
        const auto &tensor = session.info(direction, slot);
        std::printf("%s %-24s %s C=%zu H=%zu W=%zu\n", label, tensor.name,
                    tensor.dtype == ANE_FP16 ? "fp16" : "fp32", tensor.channels, tensor.height,
                    tensor.width);
    }
}

double runOnce(ane::session &session, std::vector<Port> &inputs, std::vector<Port> &outputs) {
    const auto start = std::chrono::steady_clock::now();
    for (const auto &input : inputs)
        session.write(input.slot, input.values.data(), input.values.size());
    session.evaluate();
    for (auto &output : outputs)
        session.read(output.slot, output.values.data(), output.values.size());
    const auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

} // namespace

int main(int argumentCount, char **arguments) try {
    if (argumentCount < 3) {
        std::fprintf(stderr, "usage: ane_run <compiled_model_dir> <io_dir> [iterations]\n");
        return 2;
    }
    const filesystem::path packageDirectory = arguments[1];
    const filesystem::path ioDirectory = arguments[2];
    const int iterations = argumentCount > 3 ? std::stoi(arguments[3]) : 50;
    constexpr int warmupIterations = 5;

    const auto mil = readFile(packageDirectory / "model.mil");
    const auto weightPath = packageDirectory / "weights" / "weight.bin";
    const bool hasWeights = filesystem::exists(weightPath);
    const auto weightBytes = hasWeights ? readFile(weightPath) : std::vector<char>{};
    const ane_weight weight{"weight.bin", weightBytes.data(), weightBytes.size()};
    const ane_program program{mil.data(), mil.size(), hasWeights ? &weight : nullptr,
                              hasWeights ? 1u : 0u};

    ane_setup_times setupTimes{};
    ane::session session(program, &setupTimes);
    std::printf("compile %.1f ms, load %.1f ms\n", setupTimes.compile_ns / 1e6,
                setupTimes.load_ns / 1e6);
    printPorts(session, ANE_INPUT, "in ");
    printPorts(session, ANE_OUTPUT, "out");

    auto inputs = loadInputs(session, ioDirectory);
    auto outputs = allocateOutputs(session);
    for (int i = 0; i < warmupIterations; ++i)
        runOnce(session, inputs, outputs);
    std::vector<double> latencies;
    for (int i = 0; i < iterations; ++i)
        latencies.push_back(runOnce(session, inputs, outputs));
    std::sort(latencies.begin(), latencies.end());
    std::printf("median %.3f ms (min %.3f, n=%d)\n", latencies[latencies.size() / 2],
                latencies.front(), iterations);

    for (const auto &output : outputs) {
        std::ofstream stream(ioDirectory / ("out_" + output.name + ".f32"), std::ios::binary);
        stream.write(reinterpret_cast<const char *>(output.values.data()),
                     static_cast<std::streamsize>(output.values.size() * sizeof(float)));
    }
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "ane_run: %s\n", error.what());
    return 1;
}
