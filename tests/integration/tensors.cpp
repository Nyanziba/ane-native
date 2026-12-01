#include <ane/ane.hpp>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
void insist(bool ok, const char *s) {
    if (!ok)
        throw std::runtime_error(s);
}
void check_fp16_rows() {
    for (int w : {31, 32, 33, 63, 64, 65, 127, 128, 129}) {
        std::string ty = "tensor<fp16,[1,16,2," + std::to_string(w) + "]>";
        auto mil = "program(1.3) { func main<ios18>(" + ty + " x) { " + ty +
                   " y = relu(x=x)[name=string(\"stride_survey\")]; } -> (y); }";
        ane_program p{mil.data(), mil.size(), nullptr, 0};
        ane::session s(p);
        auto a = s.info(ANE_INPUT, 0), b = s.info(ANE_OUTPUT, 0);
        insist(a.width == size_t(w) && a.height == 2 && a.channels == 16 &&
                   b.elements == a.elements,
               "survey shape mismatch");
        std::vector<uint16_t> x(a.elements), out(b.elements);
        for (size_t i = 0; i < x.size(); i++)
            x[i] = uint16_t((i % 7 ? 0 : 0x8000) | 0x3400 | (i % 1024));
        s.write_f16(0, x.data(), x.size());
        s.evaluate();
        s.read_f16(0, out.data(), out.size());
        for (size_t i = 0; i < x.size(); i++)
            insist(out[i] == ((x[i] & 0x8000) ? 0 : x[i]), "survey reference mismatch");
        printf("width %3d payload %3d input/output row %zu/%zu exact %zu\n", w, w * 2, a.row_bytes,
               b.row_bytes, x.size());
    }
}
void check_fp32_transport() {
    const char *mil = R"(program(1.3) {
func main<ios18>(tensor<fp32,[1,16,2,33]> x) {
 string half = const()[name=string("half"),val=string("fp16")];
 string full = const()[name=string("full"),val=string("fp32")];
 tensor<fp16,[1,16,2,33]> h = cast(x=x,dtype=half)[name=string("narrow")];
 tensor<fp16,[1,16,2,33]> v = relu(x=h)[name=string("clip")];
 tensor<fp32,[1,16,2,33]> y = cast(x=v,dtype=full)[name=string("widen")];
} -> (y); })";
    ane_program p{mil, strlen(mil), nullptr, 0};
    ane::session s(p);
    auto a = s.info(ANE_INPUT, 0), b = s.info(ANE_OUTPUT, 0);
    insist(a.dtype == ANE_FP32 && b.dtype == ANE_FP32, "unexpected external dtype");
    std::vector<float> x(a.elements), y(b.elements);
    for (size_t i = 0; i < x.size(); i++)
        x[i] = float(int(i % 233) - 106) / 19.0f;
    s.write(0, x.data(), x.size());
    s.evaluate();
    s.read(0, y.data(), y.size());
    size_t rounded = 0;
    for (size_t i = 0; i < x.size(); i++) {
        float ref = std::max(0.f, float(static_cast<_Float16>(x[i])));
        insist(y[i] == ref, "fp32 transport mismatch");
        if (ref > 0 && ref != x[i])
            rounded++;
    }
    insist(rounded > 0, "test did not exercise fp16 rounding");
    printf("fp32 transport %zu exact including %zu rounded; row bytes %zu/%zu\n", x.size(), rounded,
           a.row_bytes, b.row_bytes);
}
// Two signed spatial taps and a separate, channel-dependent bias.
// Apple's MILBlob storage_header and blob_metadata are 64 bytes each; the MIL offset
// identifies metadata, not the first fp16 datum. Build synthetic bytes locally.
void check_weighted_convolution() {
    const char *mil = R"(program(1.3) {
func main<ios18>(tensor<fp16, [1,16,4,65]> x) {
 tensor<fp16,[16]> b = const()[name=string("b"),val=tensor<fp16,[16]>(BLOBFILE(path=string("@model_path/weights/kernel.bin"),offset=uint64(64)))];
 tensor<fp16,[16,16,2,2]> w = const()[name=string("w"),val=tensor<fp16,[16,16,2,2]>(BLOBFILE(path=string("@model_path/weights/kernel.bin"),offset=uint64(192)))];
 tensor<int32,[2]> st = const()[name=string("st"),val=tensor<int32,[2]>([1,1])];
 tensor<int32,[4]> pd = const()[name=string("pd"),val=tensor<int32,[4]>([0,0,0,0])];
 string pt = const()[name=string("pt"),val=string("valid")];
 int32 g = const()[name=string("g"),val=int32(1)];
 tensor<fp16,[1,16,3,64]> y = conv(x=x,weight=w,bias=b,strides=st,pad_type=pt,pad=pd,dilations=st,groups=g)[name=string("cross_layout")];
} -> (y); })";
    std::vector<unsigned char> blob(256 + 16 * 16 * 4 * 2, 0);
    auto store = [&](size_t i, auto v) { memcpy(blob.data() + i, &v, sizeof v); };
    store(0, uint32_t(2));
    store(4, uint32_t(2));
    auto record = [&](size_t m, uint64_t bytes) {
        store(m, uint32_t(0xdeadbeef));
        store(m + 4, uint32_t(1));
        store(m + 8, bytes);
        store(m + 16, uint64_t(m + 64));
    };
    record(64, 32);
    record(192, blob.size() - 256);
    auto tap = [&](size_t c, size_t i, size_t pos, uint16_t bits) {
        store(256 + 2 * ((c * 16 + i) * 4 + pos), bits);
    };
    for (size_t c = 0; c < 16; c++) {
        store(128 + c * 2, static_cast<_Float16>(int(c) - 8));
        tap(c, (c + 1) % 16, 0, 0x3c00);
        tap(c, (c + 5) % 16, 3, 0xbc00);
    }
    ane_weight weights{"kernel.bin", blob.data(), blob.size()};
    ane_program p{mil, strlen(mil), &weights, 1};
    ane::session s(p);
    auto a = s.info(ANE_INPUT, 0), b = s.info(ANE_OUTPUT, 0);
    insist(a.channels == 16 && a.height == 4 && a.width == 65 && b.channels == 16 &&
               b.height == 3 && b.width == 64,
           "wrong convolution shapes");
    std::vector<float> x(a.elements), y(b.elements);
    for (int k = 0; k < 4; k++) {
        for (size_t i = 0; i < x.size(); i++)
            x[i] = float(int((i * 71 + k * 47 + i * i) % 97) - 48);
        s.write(0, x.data(), x.size());
        s.evaluate();
        s.read(0, y.data(), y.size());
        for (size_t c = 0; c < 16; c++)
            for (size_t h = 0; h < 3; h++)
                for (size_t w = 0; w < 64; w++) {
                    float ref = x[(((c + 1) % 16) * 4 + h) * 65 + w] -
                                x[(((c + 5) % 16) * 4 + h + 1) * 65 + w + 1] + float(int(c) - 8);
                    insist(y[(c * 3 + h) * 64 + w] == ref, "spatial/channel convolution mismatch");
                }
    }
    printf("weighted conv: 12288 exact; input row/plane %zu/%zu -> output %zu/%zu bytes\n",
           a.row_bytes, a.plane_bytes, b.row_bytes, b.plane_bytes);
}
} // namespace

int main() try {
    check_fp16_rows();
    check_fp32_transport();
    check_weighted_convolution();
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "tensors: %s\n", error.what());
    return 1;
}
