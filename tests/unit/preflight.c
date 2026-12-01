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

int main(void) {
    const int text_failures = check_text();
    return (text_failures + check_weights()) != 0;
}
