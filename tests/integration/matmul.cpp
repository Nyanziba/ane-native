#include <ane/ane.hpp>
#include <cstdio>
#include <vector>

namespace {
void insist(bool ok, const char *s) {
    if (!ok)
        throw std::runtime_error(s);
}
void check_transpose_and_operand_reuse() {
    constexpr size_t m = 17, k = 32, n = 48;
    for (int tx : {0, 1})
        for (int ty : {0, 1}) {
            ane::session s(ane_matmul{m, n, k, tx, ty});
            auto a = s.tensor_index(ANE_INPUT, "lhs"), b = s.tensor_index(ANE_INPUT, "rhs");
            std::vector<float> x(m * k), w(k * n), y(m * n);
            for (size_t step = 0; step < 6; ++step) {
                if (!step || step % 2 == 0) {
                    for (size_t i = 0; i < x.size(); ++i)
                        x[i] = float(int((i * 17 + i / 11 + step * 5) % 7) - 3);
                    s.write(a, x.data(), x.size());
                }
                if (!step || step % 2 == 1) {
                    for (size_t i = 0; i < w.size(); ++i)
                        w[i] = float(int((i * 11 + i / 7 + step * 3) % 9) - 4);
                    s.write(b, w.data(), w.size());
                }
                s.evaluate();
                s.read(0, y.data(), y.size());
                for (size_t r = 0; r < m; ++r)
                    for (size_t c = 0; c < n; ++c) {
                        int ref = 0;
                        for (size_t p = 0; p < k; ++p)
                            ref += int(tx ? x[p * m + r] : x[r * k + p]) *
                                   int(ty ? w[c * k + p] : w[p * n + c]);
                        insist(y[r * n + c] == ref, "dynamic matmul numerical mismatch");
                    }
            }
            printf("op(lhs) %zux%zu op(rhs) %zux%zu transpose %d/%d: %zu exact\n", m, k, k, n, tx,
                   ty, 6 * m * n);
        }
}
} // namespace

int main() try {
    check_transpose_and_operand_reuse();
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "matmul: %s\n", error.what());
    return 1;
}
