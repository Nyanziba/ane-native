#include <ane/ane.hpp>
#include <array>
#include <cstdio>

int main() try {
    constexpr char mil[] = R"(program(1.3) {
        func main<ios18>(tensor<fp16, [1,1,1,4]> lhs, tensor<fp16, [1,1,1,4]> rhs) {
            tensor<fp16, [1,1,1,4]> sum = add(x=lhs, y=rhs)[name=string("sum")];
        } -> (sum);
    })";
    ane::session session(ane_program{mil, sizeof(mil) - 1, nullptr, 0});
    using vector4 = std::array<float, 4>;
    const vector4 a{1, 2, 3, 4}, b{4, -2, 0, 1};
    vector4 sum{};
    session.write(session.tensor_index(ANE_INPUT, "lhs"), a.data(), a.size());
    session.write(session.tensor_index(ANE_INPUT, "rhs"), b.data(), b.size());
    session.evaluate();
    session.read(0, sum.data(), sum.size());

    std::printf("A + B = [%g, %g, %g, %g]\n", sum[0], sum[1], sum[2], sum[3]);
    return !(sum == vector4{5, 0, 3, 5});
} catch (const ane::error &error) {
    std::fprintf(stderr, "add: %s\n", error.what());
    return 1;
}
