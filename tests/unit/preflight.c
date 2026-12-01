#include <ane/ane.h>
#include <stdio.h>
#include <string.h>

/* Exercise only the offline envelope parser, never the framework compiler. */
static int expect(const char *scenario, const ane_program *program, ane_status expected) {
    ane_error error = {0};
    const ane_status actual = ane_preflight(program, &error);
    if (actual == expected)
        return 0;
    fprintf(stderr, "%s: expected %d, got %d (%s)\n", scenario, expected, actual, error.message);
    return 1;
}

static int check_text(void) {
    const char mil[] = "program(1.3) {}";
    ane_program program = {.mil = mil, .bytes = sizeof mil - 1};
    int failures = expect("UTF-8 without a terminator", &program, ANE_OK);
    program.bytes = sizeof mil;
    failures += expect("length includes terminator", &program, ANE_ARGUMENT);
    program.mil = "\xff";
    program.bytes = 1;
    return failures + expect("invalid UTF-8", &program, ANE_ARGUMENT);
}

static int check_weights(void) {
    /* One v2 record: a 64-byte header, 64-byte descriptor and a short payload. */
    const unsigned char fp32[133] = {[0] = 1,     [4] = 2,  [64] = 0xef, [65] = 0xbe, [66] = 0xad,
                                     [67] = 0xde, [68] = 2, [72] = 4,    [80] = 128};
    const struct {
        const char *description;
        size_t bytes, field;
        unsigned char value;
        ane_status expected;
    } cases[] = {
        {"FP32 record", 132, 68, 2, ANE_OK},
        {"trailing byte", 133, 68, 2, ANE_ARGUMENT},
        {"truncated payload", 131, 68, 2, ANE_ARGUMENT},
        {"misaligned offset", 132, 80, 127, ANE_ARGUMENT},
        {"unknown dtype", 132, 68, 99, ANE_ARGUMENT},
        {"incorrect record count", 132, 0, 2, ANE_ARGUMENT},
        {"bad marker", 132, 64, 0xee, ANE_ARGUMENT},
    };
    unsigned char record[sizeof fp32];
    ane_weight weights[] = {{"weight.bin", record, 132}, {"WEIGHT.bin", record, 132}};
    ane_program program = {"test", 4, weights, 1};
    int failures = 0;
    for (size_t i = 0; i < sizeof cases / sizeof *cases; ++i) {
        memcpy(record, fp32, sizeof record);
        record[cases[i].field] = cases[i].value;
        weights[0].bytes = cases[i].bytes;
        failures += expect(cases[i].description, &program, cases[i].expected);
    }
    memcpy(record, fp32, sizeof record);
    program.weight_count = 2;
    failures += expect("case-insensitive duplicate", &program, ANE_ARGUMENT);
    program.weight_count = 1;
    weights[0].name = "../weight.bin";
    failures += expect("path instead of basename", &program, ANE_ARGUMENT);
    weights[0].name = "weight.bin";
    weights[0].bytes = 129;
    record[68] = 4;
    record[72] = 1;
    failures += expect("single signed byte", &program, ANE_OK);
    record[72] = 2;
    failures += expect("short signed payload", &program, ANE_ARGUMENT);
    record[72] = 1;
    record[68] = 3;
    return failures + expect("unsupported unsigned byte", &program, ANE_ARGUMENT);
}

/* Offline graph contract. No call here can reach the framework compiler. */
static int check_graph(void) {
    ane_graph *g = NULL, *other = NULL;
    ane_error err = {0};
    ane_value x, w, bias, product, y, tmp, foreign;
    ane_program p = {0}, again = {0};
    ane_shape matrix = {1, 2, 2}, row = {1, 1, 2}, inferred;
    float weights[] = {1.0001f, -2, 0, 3};
    uint16_t bits[] = {0x8000, 0x7e02}; /* Negative zero and a specific NaN payload. */
    int failed = 0;
#define CHECK(x)                                                                                   \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "%d: %s (%s)\n", __LINE__, #x, err.message);                           \
            failed = 1;                                                                            \
            goto done;                                                                             \
        }                                                                                          \
    } while (0)
    CHECK(ane_graph_create(&g, &err) == ANE_OK && ane_graph_create(&other, NULL) == ANE_OK);
    CHECK(ane_graph_build(g, &p, &err) == ANE_ARGUMENT && !p.mil && !p.bytes);
    CHECK(ane_graph_input(g, "features", matrix, &x, &err) == ANE_OK);
    const char *invalid[] = {NULL, "", "ane_v0", "two words", "x\"", "9x", "x@output", "features"};
    for (size_t i = 0; i < sizeof invalid / sizeof *invalid; ++i)
        CHECK(ane_graph_input(g, invalid[i], matrix, &tmp, &err) == ANE_ARGUMENT && !tmp.owner);
    CHECK(ane_graph_input(g, "bad", (ane_shape){1, SIZE_MAX, 2}, &tmp, &err) == ANE_ARGUMENT);
    CHECK(ane_graph_input(g, "bad", (ane_shape){1, 0, 2}, &tmp, &err) == ANE_ARGUMENT);
    CHECK(ane_graph_input(other, "features", matrix, &foreign, NULL) == ANE_OK);
    CHECK(ane_graph_add(g, x, foreign, &tmp, &err) == ANE_ARGUMENT && !tmp.owner);
    CHECK(ane_graph_shape(g, (ane_value){g, SIZE_MAX}, &inferred, &err) == ANE_ARGUMENT &&
          !inferred.width);
    CHECK(ane_graph_constant(g, matrix, weights, 3, &tmp, &err) == ANE_ARGUMENT);
    CHECK(ane_graph_constant(g, matrix, weights, 4, &w, &err) == ANE_OK);
    CHECK(ane_graph_constant_f16(g, row, bits, 2, &bias, &err) == ANE_OK);
    weights[0] = 9;
    bits[1] = 0;
    CHECK(ane_graph_matmul(g, x, bias, 0, 0, &tmp, &err) == ANE_ARGUMENT);
    CHECK(ane_graph_matmul(g, x, w, 2, 0, &tmp, &err) == ANE_ARGUMENT);
    CHECK(ane_graph_matmul(g, x, w, 0, 0, &product, &err) == ANE_OK);
    CHECK(ane_graph_output(g, "invalid", w, &err) == ANE_ARGUMENT);
    CHECK(ane_graph_output(g, "product", product, &err) == ANE_OK);
    CHECK(ane_graph_build(g, &p, &err) == ANE_ARGUMENT && !p.mil && strstr(err.message, "path"));
    CHECK(ane_graph_add(g, bias, product, &y, &err) == ANE_OK);
    CHECK(ane_graph_shape(g, y, &inferred, &err) == ANE_OK && inferred.channels == 1 &&
          inferred.height == 2 && inferred.width == 2);
    CHECK(ane_graph_output(g, "product", y, &err) == ANE_ARGUMENT);
    CHECK(ane_graph_output(g, "scores", y, &err) == ANE_OK);
    CHECK(ane_graph_output(g, "twice", y, &err) == ANE_ARGUMENT);
    CHECK(ane_graph_build(g, &p, &err) == ANE_OK && ane_preflight(&p, &err) == ANE_OK);
    CHECK(p.weight_count == 1 && p.weights[0].bytes == 260 &&
          !strcmp(p.weights[0].name, "graph.bin"));
    CHECK(strlen(p.mil) == p.bytes && strstr(p.mil, "offset=uint64(64)") &&
          strstr(p.mil, "offset=uint64(192)") && strstr(p.mil, "-> (product, scores)"));
    const unsigned char *blob = p.weights[0].data;
    const uint16_t expected_weights[] = {0x3c00, 0xc000, 0, 0x4200},
                   expected_bias[] = {0x8000, 0x7e02};
    CHECK(!memcmp(blob + 128, expected_weights, sizeof expected_weights));
    CHECK(!memcmp(blob + 256, expected_bias, sizeof expected_bias));
    CHECK(ane_graph_relu(g, y, &tmp, &err) == ANE_STATE && !tmp.owner);
    CHECK(ane_graph_build(g, &again, &err) == ANE_OK && p.mil == again.mil &&
          again.weights == p.weights);
    ane_session *session = (ane_session *)(uintptr_t)1;
    ane_setup_times times = {1, 1};
    CHECK(ane_graph_open(other, &session, &times, &err) == ANE_ARGUMENT && !session &&
          !times.compile_ns && !times.load_ns);
    CHECK(ane_graph_input(other, "bad_broadcast", (ane_shape){1, 2, 3}, &tmp, &err) == ANE_OK);
    CHECK(ane_graph_mul(other, foreign, tmp, &tmp, &err) == ANE_ARGUMENT && !tmp.owner);
    CHECK(ane_graph_input(other, "big", (ane_shape){1, 4096, 4096}, &tmp, &err) == ANE_OK);
    CHECK(ane_graph_matmul(other, tmp, tmp, 0, 0, &tmp, &err) == ANE_ARGUMENT);
done:
    ane_graph_destroy(g);
    ane_graph_destroy(other);
    ane_graph_destroy(NULL);
    return failed;
#undef CHECK
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "graph"))
        return check_graph();
    const int text_failures = check_text();
    return (text_failures + check_weights()) != 0;
}
