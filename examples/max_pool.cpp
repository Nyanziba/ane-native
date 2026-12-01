#include <ane/ane.hpp>
#include <array>
#include <cstdio>

int main() try {
    constexpr char mil[] = R"(program(1.3) {
        func main<ios18>(tensor<fp16, [1,1,4,4]> x) {
            tensor<int32, [2]> window = const()[name=string("window"), val=tensor<int32, [2]>([2,2])];
            string padding = const()[name=string("padding"), val=string("valid")];
            tensor<int32, [4]> zeros = const()[name=string("zeros"), val=tensor<int32, [4]>([0,0,0,0])];
            bool ceil = const()[name=string("ceil"), val=bool(false)];
            tensor<fp16, [1,1,2,2]> y = max_pool(x=x, kernel_sizes=window, strides=window,
                pad_type=padding, pad=zeros, ceil_mode=ceil)[name=string("pool")];
        } -> (y);
    })";
    ane::session session(ane_program{mil, sizeof(mil) - 1, nullptr, 0});
    const std::array<float, 16> input{1, 9, -4, -7,
                                      2, 3, -2, -5,
                                      8, 4,  6,  1,
                                      0, 7,  3, 10};
    std::array<float, 4> output{};
    session.write(session.tensor_index(ANE_INPUT, "x"), input.data(), input.size());
    session.evaluate();
    session.read(0, output.data(), output.size());

    std::printf("max_pool(2x2, stride 2) = [%g %g; %g %g]\n", output[0], output[1], output[2], output[3]);
    return !(output == std::array<float, 4>{9, -2, 8, 10});
} catch (const ane::error &error) {
    std::fprintf(stderr, "max_pool: %s\n", error.what());
    return 1;
}
