#include <ane/ane.h>
#include <stdio.h>

int main(void) {
    const char mil[] =
        "program(1.3) { func main<ios18>(tensor<fp16, [1,1,1,4]> x) {\n"
        "  tensor<fp16, [1,1,1,4]> y = relu(x=x)[name=string(\"relu\")];\n"
        "} -> (y); }";
    const ane_program program = {.mil = mil, .bytes = sizeof(mil) - 1};
    const float input[] = {-2, -1, 0, 3};
    float output[4];
    ane_session *session = NULL;
    ane_error error;
    size_t x;

    if (ane_open(&program, &session, NULL, &error) != ANE_OK ||
        ane_find_tensor(session, ANE_INPUT, "x", &x, &error) != ANE_OK ||
        ane_write(session, x, input, 4, &error) != ANE_OK ||
        ane_evaluate(session, &error) != ANE_OK ||
        ane_read(session, 0, output, 4, &error) != ANE_OK) {
        fprintf(stderr, "relu: %s\n", error.message);
        ane_close(session, NULL);
        return 1;
    }
    if (ane_close(session, &error) != ANE_OK) {
        fprintf(stderr, "close: %s\n", error.message);
        return 1;
    }
    printf("ReLU([%g, %g, %g, %g]) = [%g, %g, %g, %g]\n",
           input[0], input[1], input[2], input[3], output[0], output[1], output[2], output[3]);
    return !(output[0] == 0 && output[1] == 0 && output[2] == 0 && output[3] == 3);
}
