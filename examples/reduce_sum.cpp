#include <ane/ane.hpp>
#include <array>
#include <cstdio>

int main() try {
    constexpr char mil[] = R"(program(1.3) {
        func main<ios18>(tensor<fp16, [1,1,1,4]> x) {
            tensor<int32, [1]> axes = const()[name=string("axes"), val=tensor<int32, [1]>([3])];
            bool keep = const()[name=string("keep"), val=bool(true)];
            tensor<fp16, [1,1,1,1]> sum = reduce_sum(x=x, axes=axes, keep_dims=keep)[name=string("sum")];
        } -> (sum);
    })";
    ane::session session(ane_program{mil, sizeof(mil) - 1, nullptr, 0});
    const std::array<float, 4> input{1, -2, 3, 4};
    float sum;
    session.write(session.tensor_index(ANE_INPUT, "x"), input.data(), input.size());
    session.evaluate();
    session.read(0, &sum, 1);

    std::printf("sum([%g, %g, %g, %g]) = %g\n", input[0], input[1], input[2], input[3], sum);
    return !(sum == 6);
} catch (const ane::error &error) {
    std::fprintf(stderr, "reduce_sum: %s\n", error.what());
    return 1;
}
