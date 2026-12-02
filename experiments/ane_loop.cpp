// Apply one weight-shared block repeatedly (a looped transformer) on the ANE.
//
// usage: ane_loop <block_a.mlmodelc> <block_b.mlmodelc> <io_dir> <loops> [iterations]
//   block_a and block_b are the same block converted with different port names, because
//   ane-native forbids opening an identical model twice and forbids self-links.
//   Input:  <io_dir>/in_x.f32. Outputs: <io_dir>/out_host.f32, <io_dir>/out_linked.f32.
// Modes:
//   host   - read the output to the CPU and write it back as the next input every loop.
//   linked - ping-pong A -> B -> A ... with ane_evaluate_linked; no host round trip.
#include <ane/ane.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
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

// Keeps the MIL text and weights alive for the duration of the open call.
ane::session openPackage(const filesystem::path &directory) {
    const auto mil = readFile(directory / "model.mil");
    const auto weights = readFile(directory / "weights" / "weight.bin");
    const ane_weight weight{"weight.bin", weights.data(), weights.size()};
    return ane::session(ane_program{mil.data(), mil.size(), &weight, 1});
}

double medianMilliseconds(const std::function<void()> &call, int iterations) {
    constexpr int warmupIterations = 3;
    for (int i = 0; i < warmupIterations; ++i)
        call();
    std::vector<double> latencies;
    for (int i = 0; i < iterations; ++i) {
        const auto start = std::chrono::steady_clock::now();
        call();
        const auto end = std::chrono::steady_clock::now();
        latencies.push_back(std::chrono::duration<double, std::milli>(end - start).count());
    }
    std::sort(latencies.begin(), latencies.end());
    return latencies[latencies.size() / 2];
}

void writeFloats(const filesystem::path &path, const std::vector<float> &values) {
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char *>(values.data()),
                 static_cast<std::streamsize>(values.size() * sizeof(float)));
}

} // namespace

int main(int argumentCount, char **arguments) try {
    if (argumentCount < 5) {
        std::fprintf(stderr, "usage: ane_loop <block_a> <block_b> <io_dir> <loops> [iterations]\n");
        return 2;
    }
    const filesystem::path ioDirectory = arguments[3];
    const int loops = std::stoi(arguments[4]);
    const int iterations = argumentCount > 5 ? std::stoi(arguments[5]) : 30;
    if (loops < 1)
        throw std::runtime_error("loops must be at least 1");

    auto blockA = openPackage(arguments[1]);
    auto blockB = openPackage(arguments[2]);
    const size_t elements = blockA.info(ANE_INPUT, 0).elements;
    const auto bytes = readFile(ioDirectory / "in_x.f32");
    if (bytes.size() != elements * sizeof(float))
        throw std::runtime_error("in_x.f32 has the wrong size");
    std::vector<float> input(elements), hostOutput(elements), linkedOutput(elements);
    std::copy(bytes.begin(), bytes.end(), reinterpret_cast<char *>(input.data()));

    const auto runHost = [&] {
        std::vector<float> state = input;
        for (int loop = 0; loop < loops; ++loop) {
            blockA.write(0, state.data(), state.size());
            blockA.evaluate();
            blockA.read(0, state.data(), state.size());
        }
        hostOutput = state;
    };
    const auto runLinked = [&] {
        blockA.write(0, input.data(), input.size());
        blockA.evaluate();
        bool latestIsA = true;
        for (int loop = 1; loop < loops; ++loop) {
            if (latestIsA)
                blockB.evaluate({blockA.output_to(0, 0, 0)});
            else
                blockA.evaluate({blockB.output_to(0, 0, 0)});
            latestIsA = !latestIsA;
        }
        (latestIsA ? blockA : blockB).read(0, linkedOutput.data(), linkedOutput.size());
    };

    std::printf("loops=%d host   %.3f ms\n", loops, medianMilliseconds(runHost, iterations));
    std::printf("loops=%d linked %.3f ms\n", loops, medianMilliseconds(runLinked, iterations));
    writeFloats(ioDirectory / "out_host.f32", hostOutput);
    writeFloats(ioDirectory / "out_linked.f32", linkedOutput);
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "ane_loop: %s\n", error.what());
    return 1;
}
