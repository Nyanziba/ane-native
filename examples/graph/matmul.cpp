#include <ane/ane.hpp>
#include <array>
#include <cstdio>

int main() try {
    using matrix = std::array<float, 4>;
    // Two one-row products in the graph; the caller still reads one 2×2 matrix.
    auto session = ane::session::matmul_by_rows(ane_matmul{2, 2, 2, 0, 0}, 1);
    const auto lhs = session.tensor_index(ANE_INPUT, "lhs");
    const auto rhs = session.tensor_index(ANE_INPUT, "rhs");
    const matrix a{1, 2, 3, 4};
    session.write(lhs, a.data(), a.size());

    // Reuse the compiled session and its unchanged left operand.
    auto multiply = [&](const matrix &b) {
        matrix result;
        session.write(rhs, b.data(), b.size());
        session.evaluate();
        session.read(0, result.data(), result.size());
        return result;
    };
    const auto ab = multiply({5, 6, 7, 8});
    const auto ai = multiply({1, 0, 0, 1});
    std::printf("A x B = [%g %g; %g %g]\n", ab[0], ab[1], ab[2], ab[3]);
    std::printf("A x I = [%g %g; %g %g]\n", ai[0], ai[1], ai[2], ai[3]);
    return !(ab == matrix{19, 22, 43, 50} && ai == a);
} catch (const ane::error &error) {
    std::fprintf(stderr, "matmul: %s\n", error.what());
    return 1;
}
