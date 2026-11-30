#include <ane/ane.h>
#include <stdio.h>

int main(void) {
    const ane_matmul shape = {.m = 2, .n = 2, .k = 2};
    const float a[] = {1, 2, 3, 4};
    const float b[] = {5, 6, 7, 8};
    float product[4];
    ane_session *session = NULL;
    ane_error error;
    size_t lhs, rhs;

    if (ane_open_matmul(&shape, &session, NULL, &error) != ANE_OK ||
        ane_find_tensor(session, ANE_INPUT, "lhs", &lhs, &error) != ANE_OK ||
        ane_find_tensor(session, ANE_INPUT, "rhs", &rhs, &error) != ANE_OK ||
        ane_write(session, lhs, a, 4, &error) != ANE_OK ||
        ane_write(session, rhs, b, 4, &error) != ANE_OK ||
        ane_evaluate(session, &error) != ANE_OK ||
        ane_read(session, 0, product, 4, &error) != ANE_OK) {
        fprintf(stderr, "matmul: %s\n", error.message);
        ane_close(session, NULL);
        return 1;
    }
    if (ane_close(session, &error) != ANE_OK) {
        fprintf(stderr, "close: %s\n", error.message);
        return 1;
    }
    printf("A x B = [%g %g; %g %g]\n", product[0], product[1], product[2], product[3]);
    return !(product[0] == 19 && product[1] == 22 && product[2] == 43 && product[3] == 50);
}
