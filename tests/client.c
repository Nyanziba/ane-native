#include <ane/ane.h>
#include <stdio.h>
#include <string.h>
#define MUST(x)                                                                                    \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "line %d: %s: %s\n", __LINE__, #x, e.message);                         \
            goto failed;                                                                              \
        }                                                                                          \
    } while (0)
static ane_status close_session(ane_session **session, ane_error *error) {
    ane_session *owned = *session;
    *session = NULL;
    return ane_close(owned, error);
}
int main(void) {
    ane_session *s = NULL, *other = NULL;
    ane_error e = {0};
    ane_device device;
    MUST(ane_probe(&device, &e) == ANE_OK);
    printf("ANE cores: %u\n", device.cores);
    ane_topology topology;
    MUST(ane_probe_topology(NULL, &e) == ANE_ARGUMENT);
    MUST(ane_probe_topology(&topology, &e) == ANE_OK);
    MUST(topology.engines > 0 && topology.cores == device.cores && topology.architecture[0]);
    printf("framework topology: architecture %s, engines %u, cores %u\n", topology.architecture,
           topology.engines, topology.cores);
    static const char mil[] =
        "program(1.3) { func main<ios18>(tensor<fp16, [1, 16, 3, 65]> x) { tensor<fp16, [1, 16, 3, "
        "65]> y = relu(x = x)[name=string(\"c_relu\")]; } -> (y); }";
    ane_program p = {mil, sizeof(mil) - 1, NULL, 0};
    ane_setup_times times = {7, 11};
    ane_matmul bad_matrices[] = {{0, 1, 1, 0, 0},
                                 {1, SIZE_MAX, 1, 0, 0},
                                 {1024, 1024, 1024, 0, 0},
                                 {16, 16, 16, -1, 0},
                                 {16, 16, 16, 0, 2}};
    for (size_t i = 0; i < sizeof bad_matrices / sizeof bad_matrices[0]; ++i) {
        MUST(ane_open_matmul(&bad_matrices[i], &s, &times, &e) == ANE_ARGUMENT);
        MUST(s == NULL && times.compile_ns == 0 && times.load_ns == 0);
    }
    MUST(ane_open_matmul(NULL, &s, NULL, NULL) == ANE_ARGUMENT);
    MUST(ane_inspect_request(NULL, NULL, &e) == ANE_ARGUMENT);
    MUST(ane_open(&p, &s, &times, &e) == ANE_OK);
    MUST(s && times.compile_ns && times.load_ns);
    MUST(ane_procedure_count(s) == 1 && ane_procedure_info(s, 0)->id == 0);
    MUST(!strcmp(ane_procedure_info(s, 0)->name, "main") && !ane_procedure_info(s, 1));
    size_t index = SIZE_MAX;
    MUST(ane_find_procedure(s, "main", &index, &e) == ANE_OK && index == 0);
    MUST(ane_find_procedure(s, "Main", &index, &e) == ANE_ARGUMENT && index == SIZE_MAX);
    MUST(ane_find_tensor(s, ANE_INPUT, "x", &index, &e) == ANE_OK && index == 0);
    MUST(ane_find_tensor(s, ANE_OUTPUT, "x", &index, &e) == ANE_ARGUMENT && index == SIZE_MAX);
    const ane_tensor *output = ane_info(s, ANE_OUTPUT, 0);
    MUST(output && ane_find_tensor(s, ANE_OUTPUT, output->name, &index, &e) == ANE_OK && index == 0);
    MUST(ane_find_tensor(NULL, ANE_INPUT, "x", &index, &e) == ANE_ARGUMENT && index == SIZE_MAX);
    MUST(ane_find_tensor(s, ANE_INPUT, NULL, &index, &e) == ANE_ARGUMENT && index == SIZE_MAX);
    MUST(ane_find_procedure(s, "main", NULL, NULL) == ANE_ARGUMENT);
    MUST(ane_select_procedure(s, 1, &e) == ANE_ARGUMENT);
    MUST(ane_select_procedure(s, 0, &e) == ANE_OK);
    MUST(ane_evaluate_linked(s, NULL, 1, &e) == ANE_ARGUMENT);
    const ane_tensor *t = ane_info(s, ANE_INPUT, 0);
    MUST(t && t->elements == 16 * 3 * 65 && !ane_info(s, ANE_INPUT, 1));
    printf("%s %zux%zux%zu row=%zu plane=%zu batch=%zu\n", t->name, t->channels, t->height,
           t->width, t->row_bytes, t->plane_bytes, t->batch_bytes);
    enum { N = 16 * 3 * 65 };
    float x[N], y[N];
    MUST(ane_evaluate(s, &e) == ANE_STATE);
    MUST(ane_read(s, 0, y, N, &e) == ANE_STATE);
    MUST(ane_write(s, 0, x, N - 1, &e) == ANE_ARGUMENT);
    for (int epoch = 0; epoch < 12; epoch++) {
        for (int i = 0; i < N; i++)
            x[i] = (float)((i * 73 + epoch * 101) % 509 - 254) * 0.0625f;
        MUST(ane_write(s, 0, x, N, &e) == ANE_OK);
        MUST(ane_read(s, 0, y, N, &e) == ANE_STATE);
        MUST(ane_evaluate(s, &e) == ANE_OK);
        MUST(ane_read(s, 0, y, N, &e) == ANE_OK);
        for (int i = 0; i < N; i++)
            MUST(y[i] == (x[i] > 0 ? x[i] : 0));
    }
    uint16_t raw[N], out[N];
    for (int i = 0; i < N; i++)
        raw[i] = (uint16_t)((i % 3 ? 0 : 0x8000) | 0x3800 | (i % 1024));
    MUST(ane_write_f16(s, 0, raw, N, &e) == ANE_OK);
    MUST(ane_evaluate(s, &e) == ANE_OK);
    MUST(ane_read_f16(s, 0, out, N, &e) == ANE_OK);
    for (int i = 0; i < N; i++)
        MUST(out[i] == ((raw[i] & 0x8000) ? 0 : raw[i]));
    MUST(ane_open(&p, &other, NULL, &e) == ANE_STAGE && !other);
    MUST(close_session(&s, &e) == ANE_OK);
    MUST(ane_open(&p, &s, NULL, &e) == ANE_OK);
    MUST(close_session(&s, &e) == ANE_OK);
    MUST(ane_close(NULL, &e) == ANE_OK);
    ane_weight w = {"../not-a-weight", x, sizeof x};
    p.weights = &w;
    p.weight_count = 1;
    MUST(ane_open(&p, &s, NULL, &e) == ANE_ARGUMENT && !s);
    /* This portion exercises only the offline parser; no malformed input is submitted. */
    unsigned char record[133] = {0};
    record[0] = 1;
    record[4] = 2;
    uint32_t marker = 0xdeadbeef;
    memcpy(record + 64, &marker, 4);
    record[68] = 2;
    record[72] = 4;
    record[80] = 128;
    w = (ane_weight){"weight.bin", record, 132};
    MUST(ane_preflight(&p, &e) == ANE_OK);
    w.bytes++;
    MUST(ane_preflight(&p, &e) == ANE_ARGUMENT);
    w.bytes--;
    w.bytes--;
    MUST(ane_preflight(&p, &e) == ANE_ARGUMENT);
    w.bytes++;
    record[80]--;
    MUST(ane_preflight(&p, &e) == ANE_ARGUMENT);
    record[80]++;
    /* Signed int8 has one-byte elements, including the minimum legal record. */
    w.bytes = 129;
    record[68] = 4;
    record[72] = 1;
    MUST(ane_preflight(&p, &e) == ANE_OK);
    record[72] = 2;
    MUST(ane_preflight(&p, &e) == ANE_ARGUMENT);
    record[72] = 1;
    record[68] = 3; /* UInt8 isn't in the accepted subset. */
    MUST(ane_preflight(&p, &e) == ANE_ARGUMENT);
    w.bytes = 132;
    record[72] = 4;
    record[68] = 99;
    MUST(ane_preflight(&p, &e) == ANE_ARGUMENT);
    record[68] = 2;
    record[0]++;
    MUST(ane_preflight(&p, &e) == ANE_ARGUMENT);
    record[0]--;
    record[64] ^= 1;
    MUST(ane_preflight(&p, &e) == ANE_ARGUMENT);
    record[64] ^= 1;
    ane_weight same[] = {w, w};
    same[1].name = "WEIGHT.bin";
    p.weights = same;
    p.weight_count = 2;
    MUST(ane_preflight(&p, &e) == ANE_ARGUMENT);
    p.weights = NULL;
    p.weight_count = 0;
    p.bytes++;
    MUST(ane_preflight(&p, &e) == ANE_ARGUMENT);
    p.mil = "\xff";
    p.bytes = 1;
    MUST(ane_preflight(&p, &e) == ANE_ARGUMENT);
    puts("12 changed inputs: all 37440 values match");
    return 0;
failed:
    ane_close(other, NULL);
    ane_close(s, NULL);
    return 1;
}
