#include <ane/ane.h>
#include <stdio.h>

int main(void) {
    const char mil[] =
        "program(1.3) { func main<ios18>(tensor<fp16, [1,1,4,4]> x) {\n"
        "  tensor<int32, [2]> window = const()[name=string(\"window\"), val=tensor<int32, [2]>([2,2])];\n"
        "  string padding = const()[name=string(\"padding\"), val=string(\"valid\")];\n"
        "  tensor<int32, [4]> zeros = const()[name=string(\"zeros\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
        "  bool ceil = const()[name=string(\"ceil\"), val=bool(false)];\n"
        "  tensor<fp16, [1,1,2,2]> y = max_pool(x=x, kernel_sizes=window, strides=window, "
        "pad_type=padding, pad=zeros, ceil_mode=ceil)[name=string(\"pool\")];\n"
        "} -> (y); }";
    const ane_program program = {.mil = mil, .bytes = sizeof(mil) - 1};
    const float input[] = {1, 9, -4, -7,
                           2, 3, -2, -5,
                           8, 4,  6,  1,
                           0, 7,  3, 10};
    float output[4];
    ane_session *session = NULL;
    ane_error error;
    size_t x;

    if (ane_open(&program, &session, NULL, &error) != ANE_OK ||
        ane_find_tensor(session, ANE_INPUT, "x", &x, &error) != ANE_OK ||
        ane_write(session, x, input, 16, &error) != ANE_OK ||
        ane_evaluate(session, &error) != ANE_OK ||
        ane_read(session, 0, output, 4, &error) != ANE_OK) {
        fprintf(stderr, "max_pool: %s\n", error.message);
        ane_close(session, NULL);
        return 1;
    }
    if (ane_close(session, &error) != ANE_OK) {
        fprintf(stderr, "close: %s\n", error.message);
        return 1;
    }
    printf("max_pool(2x2, stride 2) = [%g %g; %g %g]\n", output[0], output[1], output[2], output[3]);
    return !(output[0] == 9 && output[1] == -2 && output[2] == 8 && output[3] == 10);
}
