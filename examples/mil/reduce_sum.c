#include <ane/ane.h>
#include <stdio.h>

int main(void) {
    const char mil[] =
        "program(1.3) { func main<ios18>(tensor<fp16, [1,1,1,4]> x) {\n"
        "  tensor<int32, [1]> axes = const()[name=string(\"axes\"), val=tensor<int32, [1]>([3])];\n"
        "  bool keep = const()[name=string(\"keep\"), val=bool(true)];\n"
        "  tensor<fp16, [1,1,1,1]> sum = reduce_sum(x=x, axes=axes, keep_dims=keep)[name=string(\"sum\")];\n"
        "} -> (sum); }";
    const ane_program program = {.mil = mil, .bytes = sizeof(mil) - 1};
    const float input[] = {1, -2, 3, 4};
    float sum;
    ane_session *session = NULL;
    ane_error error;
    size_t x;

    if (ane_open(&program, &session, NULL, &error) != ANE_OK ||
        ane_find_tensor(session, ANE_INPUT, "x", &x, &error) != ANE_OK ||
        ane_write(session, x, input, 4, &error) != ANE_OK ||
        ane_evaluate(session, &error) != ANE_OK ||
        ane_read(session, 0, &sum, 1, &error) != ANE_OK) {
        fprintf(stderr, "reduce_sum: %s\n", error.message);
        ane_close(session, NULL);
        return 1;
    }
    if (ane_close(session, &error) != ANE_OK) {
        fprintf(stderr, "close: %s\n", error.message);
        return 1;
    }
    printf("sum([%g, %g, %g, %g]) = %g\n", input[0], input[1], input[2], input[3], sum);
    return !(sum == 6);
}
