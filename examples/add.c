#include <ane/ane.h>
#include <stdio.h>

int main(void) {
    const char mil[] =
        "program(1.3) { func main<ios18>(tensor<fp16, [1,1,1,4]> lhs, tensor<fp16, [1,1,1,4]> rhs) {\n"
        "  tensor<fp16, [1,1,1,4]> sum = add(x=lhs, y=rhs)[name=string(\"sum\")];\n"
        "} -> (sum); }";
    const ane_program program = {.mil = mil, .bytes = sizeof(mil) - 1};
    const float a[] = {1, 2, 3, 4}, b[] = {4, -2, 0, 1};
    float sum[4];
    ane_session *session = NULL;
    ane_error error;
    size_t lhs, rhs;

    if (ane_open(&program, &session, NULL, &error) != ANE_OK ||
        ane_find_tensor(session, ANE_INPUT, "lhs", &lhs, &error) != ANE_OK ||
        ane_find_tensor(session, ANE_INPUT, "rhs", &rhs, &error) != ANE_OK ||
        ane_write(session, lhs, a, 4, &error) != ANE_OK ||
        ane_write(session, rhs, b, 4, &error) != ANE_OK ||
        ane_evaluate(session, &error) != ANE_OK ||
        ane_read(session, 0, sum, 4, &error) != ANE_OK) {
        fprintf(stderr, "add: %s\n", error.message);
        ane_close(session, NULL);
        return 1;
    }
    if (ane_close(session, &error) != ANE_OK) {
        fprintf(stderr, "close: %s\n", error.message);
        return 1;
    }
    printf("A + B = [%g, %g, %g, %g]\n", sum[0], sum[1], sum[2], sum[3]);
    return !(sum[0] == 5 && sum[1] == 0 && sum[2] == 3 && sum[3] == 5);
}
