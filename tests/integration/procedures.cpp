#include <ane/ane.hpp>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
void insist(bool ok, const char *s) {
    if (!ok)
        throw std::runtime_error(s);
}
template <class F> void expect(ane_status code, F f) {
    try {
        f();
    } catch (const ane::error &e) {
        if (e.code != code)
            throw;
        return;
    }
    throw std::runtime_error("expected API failure did not occur");
}
void check_linked_procedures() {
    constexpr char source[] = R"(program(1.3) {
        func main<ios18>(tensor<fp16,[1,16,2,33]> sample) {
            tensor<fp16,[1,16,2,33]> clipped = relu(x=sample)[name=string("clip")];
        } -> (clipped);
        func square<ios18>(tensor<fp16,[1,16,2,33]> operand) {
            tensor<fp16,[1,16,2,33]> squared = mul(x=operand,y=operand)[name=string("square")];
        } -> (squared);
    })";
    constexpr char destination[] = R"(program(1.3) {
        func main<ios18>(tensor<fp16,[1,16,2,34]> sample) {
            tensor<fp16,[1,16,2,34]> u = relu(x=sample)[name=string("other_width")];
        } -> (u);
        func mix<ios18>(tensor<fp16,[1,16,2,33]> left, tensor<fp16,[1,16,2,33]> right) {
            tensor<fp16,[1,16,2,33]> delta = sub(x=left,y=right)[name=string("delta")];
        } -> (delta);
    })";
    ane::session s(ane_program{source, sizeof source - 1, nullptr, 0});
    ane::session dest(ane_program{destination, sizeof destination - 1, nullptr, 0});
    insist(s.procedure_count() == 2 && dest.procedure_count() == 2, "missing MIL function");
    size_t clip = s.procedure_index("main"), square = s.procedure_index("square"),
           mix = dest.procedure_index("mix");
    for (size_t i = 0; i < s.procedure_count(); ++i) {
        s.select_procedure(i);
        auto &q = s.procedure_info(i);
        printf("procedure %s id=%zu input=%s output=%s\n", q.name, q.id, s.info(ANE_INPUT, 0).name,
               s.info(ANE_OUTPUT, 0).name);
    }
    constexpr size_t n = 16 * 2 * 33;
    insist(s.info(ANE_OUTPUT, 0).elements == n, "unexpected procedure output size");
    std::vector<float> x(n), y(n), host(n), clipped(n), squared(n);
    std::vector<uint16_t> hop(n);
    s.select_procedure(square);
    expect(ANE_STATE, [&] { s.evaluate({s.output_to(clip, 0, 0)}); });
    expect(ANE_ARGUMENT, [&] { s.evaluate({s.output_to(square, 0, 0)}); });
    expect(ANE_ARGUMENT, [&] { s.select_procedure(s.procedure_count()); });
    dest.select_procedure(mix);
    const auto left = dest.tensor_index(ANE_INPUT, "left"),
               right = dest.tensor_index(ANE_INPUT, "right");
    for (int k = 0; k < 8; ++k) {
        for (size_t i = 0; i < n; ++i) {
            x[i] = float(int((i * 17 + k * 11) % 25) - 12);
            host[i] = float(int((i * 7 + k) % 13) - 6);
            clipped[i] = std::max(0.f, x[i]);
            squared[i] = clipped[i] * clipped[i];
        }
        s.select_procedure(clip);
        s.write(0, x.data(), n);
        expect(ANE_STATE, [&] { dest.evaluate({s.output_to(clip, 0, left)}); });
        s.evaluate();
        // No host map of either intermediate between its production and consumption.
        s.select_procedure(square);
        s.evaluate({s.output_to(clip, 0, 0)});
        dest.evaluate({s.output_to(square, 0, right), s.output_to(clip, 0, left)});
        dest.read(0, y.data(), n);
        for (size_t i = 0; i < n; ++i)
            insist(y[i] == clipped[i] - squared[i], "unmapped intermediate mismatch");
        s.select_procedure(clip);
        s.read(0, y.data(), n);
        insist(y == clipped, "procedure zero reference mismatch");
        s.select_procedure(square);
        // Ordinary and linked inputs are separate: using a link cannot clobber this input.
        s.write(0, host.data(), n);
        s.evaluate({s.output_to(clip, 0, 0)});
        s.evaluate();
        s.read(0, y.data(), n);
        for (size_t i = 0; i < n; ++i)
            insist(y[i] == host[i] * host[i], "local input changed after link");
        // Both handoff paths must give the same result.
        for (int pass = 0; pass < 2; ++pass) {
            bool direct = (k + pass) % 2;
            s.select_procedure(clip);
            s.evaluate(); // fresh producer completion immediately before either handoff
            if (!direct)
                s.read_f16(0, hop.data(), n);
            s.select_procedure(square);
            if (direct)
                s.evaluate({s.output_to(clip, 0, 0)});
            else {
                s.write_f16(0, hop.data(), n);
                s.evaluate();
            }
            s.read(0, y.data(), n);
            insist(y == squared, "forwarded square mismatch");
        }
        dest.select_procedure(dest.procedure_index("main"));
        expect(ANE_LAYOUT, [&] { dest.evaluate({s.output_to(clip, 0, 0)}); });
        dest.select_procedure(mix);
        auto lhs = s.output_to(clip, 0, left), rhs = s.output_to(square, 0, right);
        expect(ANE_ARGUMENT, [&] { dest.evaluate({lhs, lhs}); });
        if (!k)
            expect(ANE_STATE, [&] { dest.evaluate({lhs}); });
        dest.write(right, host.data(), n);
        dest.evaluate({rhs, lhs});
        dest.read(0, y.data(), n);
        for (size_t i = 0; i < n; ++i)
            insist(y[i] == clipped[i] - squared[i], "two-source join mismatch");
        dest.evaluate({lhs});
        dest.read(0, y.data(), n);
        for (size_t i = 0; i < n; ++i)
            insist(y[i] == clipped[i] - host[i], "mixed host/surface join mismatch");
    }
    puts("procedure-local inputs, linked outputs and cross-session joins matched CPU references");
}
} // namespace

int main() try {
    check_linked_procedures();
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "procedures: %s\n", error.what());
    return 1;
}
