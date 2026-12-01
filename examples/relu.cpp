#include <ane/ane.hpp>
#include <array>
#include <cstdio>

int main() try {
    constexpr char mil[] = R"(program(1.3) {
        func main<ios18>(tensor<fp16, [1,1,1,4]> x) {
            tensor<fp16, [1,1,1,4]> y = relu(x=x)[name=string("relu")];
        } -> (y);
    })";
    ane::session session(ane_program{mil, sizeof(mil) - 1, nullptr, 0});
    const std::array<float, 4> input{-2, -1, 0, 3};
    std::array<float, 4> output{};
    session.write(session.tensor_index(ANE_INPUT, "x"), input.data(), input.size());
    session.evaluate();
    session.read(0, output.data(), output.size());

    std::printf("ReLU([%g, %g, %g, %g]) = [%g, %g, %g, %g]\n",
                input[0], input[1], input[2], input[3], output[0], output[1], output[2], output[3]);
    return !(output == std::array<float, 4>{0, 0, 0, 3});
} catch (const ane::error &error) {
    std::fprintf(stderr, "relu: %s\n", error.what());
    return 1;
}
