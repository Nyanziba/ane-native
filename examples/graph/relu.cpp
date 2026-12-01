#include <ane/ane.hpp>
#include <array>
#include <cstdio>
#include <cstring>

int main(int argc, char **argv) try {
    ane::graph g;
    const auto x = g.input("x", {1, 2, 3}); // channels, rows, columns
    const auto w = g.constant({1, 3, 2}, {1, -1, 2, 1, -1, 2});
    const auto bias = g.constant({1, 1, 2}, {-2, 1});
    g.output("scores", g.relu(g.add(g.matmul(x, w), bias)));

    if (argc == 2 && std::strcmp(argv[1], "--mil") == 0) {
        const auto program = g.build(); // Offline: no staging or compilation.
        return std::fwrite(program.mil, 1, program.bytes, stdout) != program.bytes;
    }
    if (argc != 1) {
        std::fprintf(stderr, "usage: %s [--mil]\n", argv[0]);
        return 2;
    }
    auto session = g.open();
    const std::array<float, 6> input{1, -2, 3, 4, 0, -1};
    std::array<float, 4> scores{};
    session.write(session.tensor_index(ANE_INPUT, "x"), input.data(), input.size());
    session.evaluate();
    session.read(session.tensor_index(ANE_OUTPUT, "scores"), scores.data(), scores.size());
    std::printf("relu(XW + bias) = [%g %g; %g %g]\n", scores[0], scores[1], scores[2], scores[3]);
    return !(scores == std::array<float, 4>{0, 4, 3, 0});
} catch (const ane::error &error) {
    std::fprintf(stderr, "relu: %s\n", error.what());
    return 1;
}
