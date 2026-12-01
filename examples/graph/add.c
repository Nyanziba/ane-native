#include <ane/ane.h>
#include <stdio.h>

int main(void) {
    const ane_shape shape = {1, 1, 4};
    ane_graph *graph = NULL;
    ane_value x, y, result;
    const float a[] = {1, 2, 3, 4}, b[] = {4, -2, 0, 1};
    float sum[4];
    ane_session *session = NULL;
    ane_error error;
    size_t lhs, rhs;

    if (ane_graph_create(&graph, &error) != ANE_OK ||
        ane_graph_input(graph, "lhs", shape, &x, &error) != ANE_OK ||
        ane_graph_input(graph, "rhs", shape, &y, &error) != ANE_OK ||
        ane_graph_add(graph, x, y, &result, &error) != ANE_OK ||
        ane_graph_output(graph, "sum", result, &error) != ANE_OK ||
        ane_graph_open(graph, &session, NULL, &error) != ANE_OK ||
        ane_find_tensor(session, ANE_INPUT, "lhs", &lhs, &error) != ANE_OK ||
        ane_find_tensor(session, ANE_INPUT, "rhs", &rhs, &error) != ANE_OK ||
        ane_write(session, lhs, a, 4, &error) != ANE_OK ||
        ane_write(session, rhs, b, 4, &error) != ANE_OK ||
        ane_evaluate(session, &error) != ANE_OK ||
        ane_read(session, 0, sum, 4, &error) != ANE_OK) {
        fprintf(stderr, "add: %s\n", error.message);
        ane_graph_destroy(graph);
        ane_close(session, NULL);
        return 1;
    }
    ane_graph_destroy(graph);
    if (ane_close(session, &error) != ANE_OK) {
        fprintf(stderr, "close: %s\n", error.message);
        return 1;
    }
    printf("A + B = [%g, %g, %g, %g]\n", sum[0], sum[1], sum[2], sum[3]);
    return !(sum[0] == 5 && sum[1] == 0 && sum[2] == 3 && sum[3] == 5);
}
