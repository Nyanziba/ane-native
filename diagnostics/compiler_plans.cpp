// Compare offline compiler output; the separate live check submits only the original MIL.
#include <ane/ane.hpp>
#include <CoreFoundation/CoreFoundation.h>
#include <CommonCrypto/CommonDigest.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <mach-o/stab.h>
#include <chrono>
#include <thread>
#include <algorithm>
#include <array>
#include <map>
#include <optional>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <mach-o/nlist.h>
#include <set>
#include <sstream>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
void check(bool ok, const char *msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
template <class T> struct cf {
    T p;
    explicit cf(T v) : p(v) {}
    ~cf() {
        if (p)
            CFRelease(p);
    }
    cf(const cf &) = delete;
};
const char conv_params[] = R"(
 tensor<fp16,[32,32,1,1]> w = const()[name=string("w"),val=tensor<fp16,[32,32,1,1]>(BLOBFILE(path=string("@model_path/weights/w.bin"),offset=uint64(64)))];
 tensor<int32,[2]> st = const()[name=string("st"),val=tensor<int32,[2]>([1,1])];
 tensor<int32,[4]> pd = const()[name=string("pd"),val=tensor<int32,[4]>([0,0,0,0])];
 string pt = const()[name=string("pt"),val=string("valid")];
 int32 g = const()[name=string("g"),val=int32(1)];
)";
// Wide, low-channel activation to give the compiler an opportunity to slice the width.
const char sigmoid_mil[] = R"(program(1.3) { func main<ios18>(tensor<fp16,[1,4,1,4096]> x) {
 tensor<fp16,[1,4,1,4096]> y = sigmoid(x=x)[name=string("y")];
} -> (y); })";
enum class family { chain, wide_chain, sigmoid, plain, relu };
family graph_for(const std::string &mode) {
    if (mode.compare(0, 7, "sigmoid") == 0)
        return family::sigmoid;
    if (mode.compare(0, 6, "budget") == 0)
        return family::wide_chain;
    if (mode == "conv" || mode.compare(0, 11, "file-limit-") == 0)
        return family::plain;
    if (mode == "fusion" || mode == "fusion-off")
        return family::relu;
    return family::chain;
}
std::string model_text(family kind, unsigned height = 0, unsigned width = 64,
                       const std::string &mid = "a") {
    if (kind == family::sigmoid)
        return sigmoid_mil;
    if (!height)
        height = kind == family::chain ? 8 : 64;
    const auto tensor =
        "tensor<fp16,[1,32," + std::to_string(height) + "," + std::to_string(width) + "]>";
    const char *args = ",weight=w,strides=st,pad_type=pt,pad=pd,dilations=st,groups=g)";
    std::ostringstream graph;
    graph << "program(1.3) { func main<ios18>(" << tensor << " x) {" << conv_params;
    if (kind == family::plain) {
        graph << tensor << " y = conv(x=x" << args;
    } else {
        graph << tensor << ' ' << mid << " = conv(x=x" << args << "[name=string(\"" << mid
              << "\")];\n"
              << tensor << " y = ";
        if (kind == family::relu)
            graph << "relu(x=" << mid << ')';
        else
            graph << "conv(x=" << mid << args;
    }
    graph << "[name=string(\"y\")];\n} -> (y); }";
    return graph.str();
}
// Selector predictions from the pinned H16GALUEncoder, not from Apple's output.
struct alu_case {
    const char *op;
    uint8_t selector;
    int (*reference)(int, int);
};
const alu_case alu_cases[] = {
    {"add", 0x00, [](int a, int b) { return a + b; }},
    {"mul", 0x04, [](int a, int b) { return a * b; }},
    {"maximum", 0x08, [](int a, int b) { return std::max(a, b); }},
    {"minimum", 0x0c, [](int a, int b) { return std::min(a, b); }},
};
struct alu_geometry {
    unsigned side, task_bytes, offset;
};
constexpr alu_geometry alu_shapes[] = {{128, 304, 0xcc}, {256, 284, 0xb8}};
std::string alu_mode(alu_geometry g, const alu_case &op) {
    return "alu-" + std::to_string(g.side) + "-" + op.op;
}
std::string alu_text(alu_geometry g, const alu_case &op) {
    auto side = std::to_string(g.side);
    auto t = "tensor<fp16,[1,1," + side + "," + side + "]>";
    return "program(1.3) { func main<ios18>(" + t + " x, " + t + " z) { " + t + " y = " + op.op +
           "(x=x,y=z)[name=string(\"op\")]; } -> (y); }";
}
std::vector<uint8_t> weights_for(family kind) {
    if (kind == family::sigmoid)
        return {};
    std::vector<uint8_t> b(128 + 32 * 32 * 2);
    auto put = [&](size_t off, auto v) { memcpy(b.data() + off, &v, sizeof v); };
    put(0, uint32_t(1));
    put(4, uint32_t(2));
    put(64, uint32_t(0xdeadbeef));
    put(68, uint32_t(1));
    put(72, uint64_t(b.size() - 128));
    put(80, uint64_t(128));
    for (unsigned i = 0; i < 1024; ++i) {
        auto fraction = (i * 151 + 3) & (kind == family::chain ? 1023u : 1022u);
        put(128 + 2 * i, uint16_t(0x2000 | fraction | ((i % 3 == 0) ? 0x8000 : 0)));
    }
    return b;
}
// Natural-budget holdout: the same dense Walsh-Hadamard transform twice equals 32 I.
// Changing only the height changes the size of the single intermediate, not the math.
constexpr unsigned image_rows = 256, strip_rows = 32, image_width = 256;
std::string image_graph(unsigned rows) {
    return model_text(family::wide_chain, rows, image_width, "bridge");
}
std::vector<uint8_t> image_weights() {
    auto blob = weights_for(family::wide_chain);
    for (unsigned i = 0; i < 32; ++i)
        for (unsigned j = 0; j < 32; ++j) {
            uint16_t w = __builtin_parity(i & j) ? 0xbc00 : 0x3c00;
            memcpy(blob.data() + 128 + 2 * (32 * i + j), &w, sizeof w);
        }
    return blob;
}
std::string split_graph(unsigned rows) {
    auto tensor = [](unsigned h) { return "tensor<fp16,[1,32," + std::to_string(h) + ",256]>"; };
    auto image = tensor(rows), strip = tensor(rows / 8);
    std::ostringstream g;
    g << "program(1.3) { func main<ios18>(" << image << " x) {" << conv_params
      << "int32 axis = const()[name=string(\"axis\"), val=int32(2)];\n"
      << "int32 k = const()[name=string(\"k\"), val=int32(8)];\n"
      << "bool no = const()[name=string(\"no\"), val=bool(false)];\n";
    for (int i = 0; i < 8; ++i)
        g << (i ? ", " : "") << strip << " x" << i;
    g << " = split(x=x,axis=axis,num_splits=k)[name=string(\"split_rows\")];\n";
    auto conv = ",weight=w,strides=st,pad_type=pt,pad=pd,dilations=st,groups=g)";
    for (int i = 0; i < 8; ++i)
        g << strip << " bridge" << i << " = conv(x=x" << i << conv << "[name=string(\"bridge" << i
          << "\")];\n"
          << strip << " z" << i << " = conv(x=bridge" << i << conv << "[name=string(\"z" << i
          << "\")];\n";
    g << image << " y = concat(axis=axis,interleave=no,values=(";
    for (int i = 0; i < 8; ++i)
        g << (i ? "," : "") << 'z' << i;
    g << "))[name=string(\"y\")];\n} -> (y); }";
    return g.str();
}
const std::vector<std::string> spill_modes = {
    "budget-512", "budget-debug-512", "budget-64",   "budget-debug-64",
    "image",      "image-debug",      "image-split", "image-split-debug",
    "strip",      "strip-debug",      "strip-split", "strip-split-debug"};
constexpr int whole_cost = 12604260, tiled_cost = 8415388, gate = 10 * 1024 * 1024;
struct temp_dir {
    fs::path path;
    temp_dir() {
        auto pattern = (fs::temp_directory_path() / "ane-compile-XXXXXX").string();
        check(mkdtemp(pattern.data()), "cannot reserve private compiler directory");
        path = pattern;
    }
    ~temp_dir() {
        std::error_code e;
        fs::remove_all(path, e);
        if (e)
            fprintf(stderr, "cleanup %s: %s\n", path.c_str(), e.message().c_str());
    }
};
// The 85,560-byte limit bisects the two estimates from unrestricted offline compiles.
struct dram_case {
    const char *mode;
    int limit;
    bool disable_pack, refused;
};
constexpr dram_case dram_cases[] = {
    {"file-dram-low", 83000, false, true},
    {"file-dram-mid", 85560, false, false},
    {"file-dram-mid-unpacked", 85560, true, true},
    {"file-dram-roomy-unpacked", 88000, true, false},
};
int estimated_bytes(const dram_case &d) { return d.disable_pack ? 86316 : 84804; }
std::string dram_reason(const dram_case &d) {
    return "Dram required for the largest procedure (proc=main) is over the limit. (" +
           std::to_string(estimated_bytes(d)) + " > " + std::to_string(d.limit) + ")";
}
const dram_case *dram_for(const std::string &policy) {
    for (const auto &d : dram_cases)
        if (policy == d.mode)
            return &d;
    return nullptr;
}
bool expects_refusal(const std::string &policy) {
    auto d = dram_for(policy);
    return policy == "file-absent" || policy == "file-limit-tight-h16g" || (d && d->refused);
}
std::string options_xml(const std::string &policy) {
    if (auto d = dram_for(policy)) {
        std::ostringstream xml;
        xml << "<plist version=\"1.0\"><dict><key>h16g</key><dict><key>DRAMLimit</key><integer>"
            << d->limit << "</integer><key>DisableRegisterPacking</key>"
            << (d->disable_pack ? "<true/>" : "<false/>") << "</dict></dict></plist>";
        return xml.str();
    }
    const bool packing = policy.compare(0, 10, "file-pack-") == 0;
    const bool limit = policy.compare(0, 11, "file-limit-") == 0;
    const bool nested = limit || packing || policy == "file-H16G" || policy == "file-h16g";
    std::ostringstream plist;
    plist << "<plist version=\"1.0\"><dict>";
    if (nested)
        plist << "<key>" << policy.substr(policy.rfind('-') + 1) << "</key><dict>";
    if (limit)
        plist << "<key>BSSLimit</key><integer>"
              << (policy == "file-limit-roomy-h16g" ? 2097152 : 16384) << "</integer>";
    else if (packing)
        plist << "<key>DisableRegisterPacking</key><true/>";
    else
        plist << "<key>L2CacheMode</key><string>"
              << (policy == "file-plus-direct" ? "L2EnableResident" : "L2DisableResident")
              << "</string>";
    plist << (nested ? "</dict>" : "") << "</dict></plist>";
    return plist.str();
}
constexpr char schedule_mil[] = R"(program(1.3) { func main<ios18>(tensor<fp16,[1,768,768]> lhs, tensor<fp16,[1,768,768]> rhs) {
    bool no = const()[name=string("no"),val=bool(false)];
    tensor<fp16,[1,768,768]> product = matmul(x=lhs,y=rhs,transpose_x=no,transpose_y=no)[name=string("product")];
} -> (product); })";
const std::vector<std::string> matmul_modes = {"matmul-l2-128", "matmul-l2-512"};
std::string live_xml;
void worker(const std::string &policy) {
    alarm(45);
    umask(0077);
    // The absolute input and output paths are identical in every condition. Never reuse outputs.
    check(fs::create_directory("work"), "work directory must not exist");
    fs::current_path("work");
    auto path = fs::current_path();
    auto kind = graph_for(policy);
    auto graph = model_text(kind);
    auto blob = weights_for(kind);
    if (policy.rfind("image", 0) == 0 || policy.rfind("strip", 0) == 0) {
        unsigned rows = policy[0] == 's' ? strip_rows : image_rows;
        graph = policy.find("-split") == std::string::npos ? image_graph(rows) : split_graph(rows);
        blob = image_weights();
    }
    for (auto g : alu_shapes)
        for (const auto &op : alu_cases)
            if (policy == alu_mode(g, op)) {
                graph = alu_text(g, op);
                blob.clear();
            }
    if (policy.rfind("matmul-l2-", 0) == 0) {
        graph = schedule_mil;
        blob.clear();
    }
    const ane_weight weight{"w.bin", blob.data(), blob.size()};
    const ane_program program{graph.data(), graph.size(), blob.empty() ? nullptr : &weight,
                              size_t(!blob.empty())};
    ane_error error{};
    check(ane_preflight(&program, &error) == ANE_OK, error.message);
    if (!blob.empty()) {
        check(fs::create_directory("weights"), "create weights directory");
        std::ofstream file("weights/w.bin", std::ios::binary);
        file.write(reinterpret_cast<const char *>(blob.data()), blob.size());
        file.close();
        check(bool(file), "write weights");
    }
    auto source = path / "model.mil";
    std::ofstream f(source, std::ios::binary);
    f << graph;
    f.close();
    check(bool(f), "write MIL");
    void *lib = dlopen("/System/Library/PrivateFrameworks/ANECompiler.framework/ANECompiler",
                       RTLD_LOCAL | RTLD_NOW);
    check(lib, "ANECompiler unavailable");
    using make_input = CFDictionaryRef (*)(const char *);
    using callback = void (^)(int, CFDictionaryRef);
    using compile_fn = void (*)(CFDictionaryRef, CFDictionaryRef, callback);
    auto make = reinterpret_cast<make_input>(dlsym(lib, "ANECCreateCompilerInputDictionary"));
    auto compile = reinterpret_cast<compile_fn>(dlsym(lib, "ANECCompile"));
    check(make && compile, "compiler entry points unavailable");
    cf raw(make(source.c_str()));
    check(raw.p && CFGetTypeID(raw.p) == CFDictionaryGetTypeID(), "invalid compiler input");
    cf input(CFDictionaryCreateMutableCopy(nullptr, 0, raw.p));
    cf prefix(
        CFStringCreateWithCString(nullptr, (path.string() + "/").c_str(), kCFStringEncodingUTF8));
    check(input.p && prefix.p, "allocate compiler input");
    CFDictionarySetValue(input.p, CFSTR("OutputFileName"), CFSTR("program"));
    CFDictionarySetValue(input.p, CFSTR("OutputFilePath"), prefix.p);
    // ANECompilerService also passes OptionsFilePath. Test a flat typed plist
    // through that route without assuming it means the same thing as a direct key.
    const bool via_file = policy.compare(0, 5, "file-") == 0;
    cf file_path(via_file
                     ? CFStringCreateWithCString(nullptr, (path / "compiler_options.plist").c_str(),
                                                 kCFStringEncodingUTF8)
                     : nullptr);
    check(!via_file || file_path.p, "cannot allocate compiler options path");
    if (via_file && policy != "file-absent") {
        std::ofstream plist("compiler_options.plist");
        plist << options_xml(policy);
        plist.close();
        check(file_path.p && bool(plist), "cannot stage options plist");
    }
    cf options(CFDictionaryCreateMutable(nullptr, 0, &kCFTypeDictionaryKeyCallBacks,
                                         &kCFTypeDictionaryValueCallBacks));
    check(options.p, "allocate compiler options");
    auto set = [&](CFStringRef key, CFTypeRef value) {
        CFDictionarySetValue(options.p, key, value);
    };
    set(CFSTR("TargetArchitecture"), CFSTR("H16G"));
    set(CFSTR("GenerateStaticPerfAnalytics"), kCFBooleanTrue);
    if (via_file)
        set(CFSTR("OptionsFilePath"), file_path.p);
    if (policy == "resident")
        set(CFSTR("L2CacheMode"), CFSTR("L2EnableResident"));
    if (policy == "nonresident" || policy == "file-plus-direct")
        set(CFSTR("L2CacheMode"), CFSTR("L2DisableResident"));
    if (policy.find("-debug") != std::string::npos)
        set(CFSTR("CompileANEProgramForDebugging"), kCFBooleanTrue);
    if (policy.rfind("budget-", 0) == 0 || policy.rfind("matmul-l2-", 0) == 0) {
        int budget = std::stoi(policy.substr(policy.rfind('-') + 1));
        cf value(CFNumberCreate(nullptr, kCFNumberIntType, &budget));
        check(value.p, "allocate L2 budget");
        set(CFSTR("L2Size"), value.p);
    }
    if (policy == "direct-pack")
        set(CFSTR("DisableRegisterPacking"), kCFBooleanTrue);
    if (policy == "fusion-off")
        set(CFSTR("DisableMergeActivation"), kCFBooleanTrue);
    if (policy == "sigmoid-precision" || policy == "sigmoid-both")
        set(CFSTR("DisableHighPrecisionSigmoid"), kCFBooleanTrue);
    if (policy == "sigmoid-slicing" || policy == "sigmoid-both")
        set(CFSTR("DisableNEWidthSlicing"), kCFBooleanTrue);
    auto done = dispatch_semaphore_create(0);
    check(done, "allocate compiler semaphore");
    __block int status = -1;
    __block CFDictionaryRef details = nullptr;
    compile(input.p, options.p, ^(int code, CFDictionaryRef result) {
      status = code;
      if (result)
          details = static_cast<CFDictionaryRef>(CFRetain(result));
      dispatch_semaphore_signal(done);
    });
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    dispatch_release(done);
    cf reply(details);
    check(reply.p && CFGetTypeID(reply.p) == CFDictionaryGetTypeID(), "missing compiler response");
    if (expects_refusal(policy)) {
        if (auto d = dram_for(policy)) {
            auto usage = estimated_bytes(*d);
            auto message = "Compiler internal error: " + dram_reason(*d) + "\n\n";
            cf expected(CFStringCreateWithCString(nullptr, message.c_str(), kCFStringEncodingUTF8));
            auto list = static_cast<CFArrayRef>(CFDictionaryGetValue(reply.p, CFSTR("ErrorList")));
            check(status == 22 && !fs::exists("program") && expected.p && list &&
                      CFGetTypeID(list) == CFArrayGetTypeID() && CFArrayGetCount(list) == 1 &&
                      CFEqual(CFArrayGetValueAtIndex(list, 0), expected.p),
                  "missing DRAM limit refusal");
            printf("request=%s status=22 main exceeds DRAM limit (%d > %d); no HWX\n",
                   policy.c_str(), usage, d->limit);
            return;
        }
        auto expected = policy == "file-absent" ? CFSTR("InvalidCompilationParam")
                                                : CFSTR("CompilationFailure");
        auto errors = static_cast<CFArrayRef>(CFDictionaryGetValue(reply.p, CFSTR("ErrorList")));
        check(status == 1 && errors && CFGetTypeID(errors) == CFArrayGetTypeID() &&
                  CFArrayGetCount(errors) == 1 &&
                  CFEqual(CFArrayGetValueAtIndex(errors, 0), expected) && !fs::exists("program"),
              "expected a specific compiler refusal and no HWX");
        printf("request=%s status=1 %s; no HWX\n", policy.c_str(),
               policy == "file-absent" ? "InvalidCompilationParam" : "CompilationFailure");
        return;
    }
    if (status != 0) {
        CFShow(reply.p);
        throw std::runtime_error("ANECCompile status " + std::to_string(status));
    }
    auto dram = static_cast<CFNumberRef>(CFDictionaryGetValue(reply.p, CFSTR("ModelMaxDramUsage")));
    int64_t usage = -1;
    check(dram && CFGetTypeID(dram) == CFNumberGetTypeID() &&
              CFNumberGetValue(dram, kCFNumberSInt64Type, &usage) && usage >= 0,
          "missing compiler DRAM estimate");
    if (policy.rfind("image", 0) == 0)
        check(usage == (policy.rfind("image-split", 0) == 0 ? tiled_cost : whole_cost),
              "unexpected whole/tiled plan estimate");
    printf("request=%s ModelMaxDramUsage=%lld\n", policy.c_str(), static_cast<long long>(usage));
}
void run(const fs::path &self, const fs::path &root, const char *policy) {
    fflush(nullptr);
    auto pid = fork();
    check(pid >= 0, "fork");
    if (!pid) {
        alarm(45);
        if (chdir(root.c_str()) == 0)
            execl(self.c_str(), self.c_str(), "--compile", policy, nullptr);
        _exit(127);
    }
    int status;
    pid_t result;
    do {
        result = waitpid(pid, &status, 0);
    } while (result < 0 && errno == EINTR);
    check(result == pid, "wait for compiler");
    if (WIFSIGNALED(status))
        throw std::runtime_error("compiler terminated by signal " +
                                 std::to_string(WTERMSIG(status)));
    check(WIFEXITED(status) && WEXITSTATUS(status) == 0, "compiler worker failed");
}

using bytes = std::vector<uint8_t>;
bool extent(uint64_t offset, uint64_t length, uint64_t limit) {
    return offset <= limit && length <= limit - offset;
}
template <class T> T field(const bytes &b, size_t at, size_t end) {
    check(end <= b.size() && extent(at, sizeof(T), end), "truncated HWX field");
    T value;
    memcpy(&value, b.data() + at, sizeof value);
    return value;
}
std::string fixed_name(const char (&s)[16]) { return std::string(s, strnlen(s, 16)); }
using digest = std::array<unsigned char, CC_SHA256_DIGEST_LENGTH>;
struct observation {
    std::string recorded;
    std::set<std::string> flags;
    bytes text;
    // A section in a segment with no file payload has an extent, not bytes at offset 0.
    std::map<std::string, uint64_t> virtual_sections;
    // Section-defined symbols for the two-convolution budget graph, if present.
    std::map<std::string, std::pair<std::string, uint64_t>> named;
    // STABS local tensor descriptions are not section-defined (n_sect is zero).
    std::map<std::string, std::pair<uint64_t, std::string>> locals;
    std::map<std::string, digest> payloads;
};
observation inspect(const fs::path &p) {
    check(fs::is_regular_file(fs::symlink_status(p)), "missing regular HWX output");
    auto size = fs::file_size(p);
    check(size >= 32 && size <= 1024 * 1024, "unexpected HWX size for this fixture");
    bytes b(size);
    std::ifstream f(p, std::ios::binary);
    check(bool(f.read(reinterpret_cast<char *>(b.data()), size)), "cannot read HWX output");
    auto h = field<mach_header_64>(b, 0, b.size());
    check(h.magic == 0xbeefface && h.ncmds <= 256 && extent(sizeof h, h.sizeofcmds, size),
          "invalid HWX header");
    size_t at = sizeof h, end = at + h.sizeofcmds;
    observation result;
    std::map<std::string, unsigned> segment_counts;
    std::vector<std::pair<std::string, section_64>> sections;
    std::optional<symtab_command> symbols;
    for (unsigned i = 0; i < h.ncmds; ++i) {
        auto c = field<load_command>(b, at, end);
        check(c.cmdsize >= sizeof c && extent(at, c.cmdsize, end), "invalid HWX command extent");
        auto next = at + c.cmdsize;
        if (c.cmd == 8) {
            check(result.recorded.empty(), "duplicate compiler identification");
            std::istringstream tokens(std::string(
                reinterpret_cast<const char *>(b.data() + at + sizeof c), c.cmdsize - sizeof c));
            const std::string prefix = "--fl2-cache-mode=";
            for (std::string token; tokens >> token;) {
                if (token.rfind("--", 0) == 0)
                    result.flags.insert(token);
                if (token.compare(0, prefix.size(), prefix) == 0) {
                    check(result.recorded.empty(), "duplicate L2 token");
                    result.recorded = token.substr(prefix.size());
                }
            }
            check(result.recorded == "resident" || result.recorded == "nonresident",
                  "missing or unknown recorded L2 policy");
        } else if (c.cmd == LC_SEGMENT_64) {
            auto seg = field<segment_command_64>(b, at, next);
            check(seg.nsects <= 64 && c.cmdsize == sizeof seg + seg.nsects * sizeof(section_64) &&
                      extent(seg.fileoff, seg.filesize, size),
                  "invalid HWX segment");
            auto segment = fixed_name(seg.segname);
            // Distinct input/output mappings may legitimately repeat __FVMLIB,__const.
            auto instance = segment_counts[segment]++;
            if (instance)
                segment += "#" + std::to_string(instance);
            for (unsigned j = 0; j < seg.nsects; ++j) {
                auto sec = field<section_64>(b, at + sizeof seg + j * sizeof(section_64), next);
                check(fixed_name(sec.segname) == fixed_name(seg.segname) &&
                          sec.addr >= seg.vmaddr &&
                          extent(sec.addr - seg.vmaddr, sec.size, seg.vmsize),
                      "invalid HWX virtual section extent");
                auto key = segment + "," + fixed_name(sec.sectname);
                sections.emplace_back(key, sec);
                if (!seg.filesize) {
                    check(!sec.offset && result.virtual_sections.emplace(key, sec.size).second,
                          "invalid virtual-only section");
                } else {
                    check(sec.offset >= end && sec.offset >= seg.fileoff &&
                              extent(sec.offset - seg.fileoff, sec.size, seg.filesize),
                          "invalid HWX file section extent");
                    digest d{};
                    CC_SHA256(b.data() + sec.offset, static_cast<CC_LONG>(sec.size), d.data());
                    check(result.payloads.emplace(key, d).second, "duplicate file section");
                    if (key == "__TEXT,__text")
                        result.text.assign(b.begin() + sec.offset,
                                           b.begin() + sec.offset + sec.size);
                }
            }
        } else if (c.cmd == LC_SYMTAB) {
            check(!symbols && c.cmdsize == sizeof(symtab_command), "invalid symbol table command");
            symbols = field<symtab_command>(b, at, next);
        }
        at = next;
    }
    if (symbols) {
        auto &t = *symbols;
        check(extent(t.symoff, uint64_t(t.nsyms) * sizeof(nlist_64), size) &&
                  extent(t.stroff, t.strsize, size),
              "invalid symbol table extent");
        for (size_t i = 0; i < t.nsyms; ++i) {
            auto sym = field<nlist_64>(b, t.symoff + i * sizeof(nlist_64), size);
            auto ix = sym.n_un.n_strx;
            if (sym.n_type == N_LSYM) {
                check(ix < t.strsize, "invalid debug name index");
                auto start = reinterpret_cast<const char *>(b.data() + t.stroff + ix);
                auto stop = static_cast<const char *>(memchr(start, 0, t.strsize - ix));
                check(stop, "unterminated debug name");
                std::string description(start, stop);
                auto colon = description.find(":t");
                auto name = description.substr(0, colon);
                if (colon != std::string::npos && (name == "a" || name.rfind("bridge", 0) == 0))
                    check(!sym.n_sect &&
                              result.locals
                                  .emplace(name,
                                           std::make_pair(sym.n_value, description.substr(colon)))
                                  .second,
                          "unexpected local tensor record");
            }
            if ((sym.n_type & N_STAB) || (sym.n_type & N_TYPE) != N_SECT)
                continue;
            check(ix < t.strsize && sym.n_sect && sym.n_sect <= sections.size(),
                  "invalid section symbol");
            auto name = reinterpret_cast<const char *>(b.data() + t.stroff + ix);
            if (t.strsize - ix < 2 || name[1] != 0 ||
                (*name != 'a' && *name != 'x' && *name != 'y'))
                continue;
            auto &[key, sec] = sections[sym.n_sect - 1];
            check(sym.n_value >= sec.addr && sym.n_value - sec.addr < sec.size &&
                      result.named.emplace(name, std::make_pair(key, sym.n_value)).second,
                  "invalid named tensor symbol");
        }
    }
    check(at == end && !result.recorded.empty() && !result.text.empty(),
          "incomplete HWX command list");
    return result;
}
const std::vector<std::string> l2_modes = [] {
    std::vector<std::string> modes = {"default",          "resident",         "nonresident",
                                      "file-nonresident", "file-plus-direct", "file-H16G",
                                      "file-h16g",        "file-absent",      "direct-pack",
                                      "file-pack-H16G",   "file-pack-h16g"};
    for (const auto &d : dram_cases)
        modes.push_back(d.mode);
    return modes;
}();
const std::vector<std::string> plan_modes = [] {
    std::vector<std::string> modes = {"file-limit-roomy-h16g",
                                      "file-limit-tight-H16G",
                                      "file-limit-tight-h16g",
                                      "budget",
                                      "budget-512",
                                      "budget-64",
                                      "conv",
                                      "fusion",
                                      "fusion-off",
                                      "sigmoid",
                                      "sigmoid-slicing",
                                      "sigmoid-precision",
                                      "sigmoid-both"};
    for (auto g : alu_shapes)
        for (const auto &op : alu_cases)
            modes.push_back(alu_mode(g, op));
    return modes;
}();
bool same_sections(const observation &a, const observation &b) {
    return a.text == b.text && a.payloads == b.payloads && a.virtual_sections == b.virtual_sections;
}
void compare(const fs::path &self, bool plans) {
    temp_dir root;
    std::map<std::string, observation> samples;
    auto &modes = plans ? plan_modes : l2_modes;
    std::vector<std::string> order(modes);
    order.insert(order.end(), modes.rbegin(), modes.rend());
    for (const auto &name : order) {
        const char *policy = name.c_str();
        run(self, root.path, policy);
        if (expects_refusal(name)) {
            fs::remove_all(root.path / "work");
            continue;
        }
        auto sample = inspect(root.path / "work/program");
        const bool nonresident =
            !strcmp(policy, "nonresident") || !strcmp(policy, "file-plus-direct");
        check(sample.recorded == (nonresident ? "nonresident" : "resident"),
              "unexpected L2 token for this request route");
        auto scratch = sample.virtual_sections.find("__DATA,__bss");
        printf("recorded=%s task_bytes=%zu virtual_bss_bytes=%llu\n", sample.recorded.c_str(),
               sample.text.size(),
               static_cast<unsigned long long>(
                   scratch == sample.virtual_sections.end() ? 0 : scratch->second));
        auto [it, first] = samples.emplace(policy, sample);
        const auto &prior = it->second;
        if (!first)
            check(prior.recorded == sample.recorded && prior.named == sample.named &&
                      same_sections(prior, sample),
                  "sections not repeatable for fixed policy");
        fs::remove_all(root.path / "work");
    }
    if (plans) {
        for (auto g : alu_shapes) {
            const auto &add = samples.at(alu_mode(g, alu_cases[0])).text;
            check(add.size() == g.task_bytes && add.at(g.offset) == 0,
                  "unexpected add task layout");
            for (const auto &op : alu_cases) {
                auto predicted = add;
                predicted[g.offset] = op.selector;
                if (predicted != samples.at(alu_mode(g, op)).text)
                    throw std::runtime_error("incorrect ALU selector prediction: " +
                                             alu_mode(g, op));
            }
            printf("%u square: one selector byte at 0x%x predicts all four %u-byte tasks\n", g.side,
                   g.offset, g.task_bytes);
        }
        const auto &plain = samples.at("conv"), &relu = samples.at("fusion");
        // Independent prediction: H16GConvEncoder's FP16 conv.dtype_epilogue field.
        constexpr size_t offset = 0x174;
        check(plain.text.size() == 472 &&
                  field<uint32_t>(plain.text, offset, plain.text.size()) == 0x00103c00,
              "unexpected plain convolution epilogue");
        auto predicted = plain.text;
        predicted[offset + 2] ^= 1;
        check(predicted == relu.text, "ReLU did not produce exactly the predicted task bit");
        check(same_sections(relu, samples.at("fusion-off")),
              "merge switch affected the ReLU fixture");
        for (const char *name : {"sigmoid-slicing", "sigmoid-precision", "sigmoid-both"})
            check(same_sections(samples.at("sigmoid"), samples.at(name)),
                  "sigmoid sections changed");
        const auto &large = samples.at("budget-512"), &small = samples.at("budget-64");
        check(large.flags.count("--fl2-size=512") && small.flags.count("--fl2-size=64") &&
                  !large.virtual_sections.count("__DATA,__bss") &&
                  small.virtual_sections.at("__DATA,__bss") == 262144 && large.text != small.text,
              "L2 budget did not change tasks and scratch");
        for (const char *name : {"x", "y"}) {
            const auto &lo = small.named.at(name), &hi = large.named.at(name);
            check(lo.first == hi.first && hi.first.find("__FVMLIB") == 0 && lo.second > hi.second &&
                      lo.second - hi.second == 262144,
                  "unexpected budget-dependent I/O symbol layout");
            printf("L2 budget 512 -> 64: %s virtual address 0x%llx -> 0x%llx\n", name,
                   static_cast<unsigned long long>(hi.second),
                   static_cast<unsigned long long>(lo.second));
        }
        check(!large.named.count("a") && !small.named.count("a"),
              "intermediate now has a section symbol");
        check(samples.at("fusion-off").flags.count("--fno-merge-activation"),
              "missing activation merge flag");
        for (const char *mode :
             {"sigmoid", "sigmoid-slicing", "sigmoid-precision", "sigmoid-both"}) {
            const bool slicing = !strcmp(mode, "sigmoid-slicing") || !strcmp(mode, "sigmoid-both");
            const bool precision =
                !strcmp(mode, "sigmoid-precision") || !strcmp(mode, "sigmoid-both");
            auto &flags = samples.at(mode).flags;
            check(flags.count(slicing ? "--fdisable-ne-width-slicing=true"
                                      : "--fdisable-ne-width-slicing=false") &&
                      bool(flags.count("--disable-highprecision-sigmoid=true")) == precision,
                  "wrong recorded sigmoid options");
        }
        puts("ReLU changed only bit 16 of task word 0x174; all four sigmoid plans matched. No HWX "
             "was loaded.");
        return;
    }
    auto &d = samples.at("default"), &r = samples.at("resident"), &n = samples.at("nonresident");
    check(same_sections(d, samples.at("file-dram-mid")) &&
              same_sections(samples.at("direct-pack"), samples.at("file-dram-roomy-unpacked")),
          "admitted budgets did not retain the corresponding unrestricted sections");
    check(same_sections(n, samples.at("file-plus-direct")),
          "conflicting file changed direct nonresident plan");
    check(same_sections(samples.at("file-pack-h16g"), samples.at("direct-pack")) &&
              d.text != samples.at("direct-pack").text,
          "lowercase target file did not reproduce direct register packing policy");
    for (const auto *control : {&d, &samples.at("file-nonresident"), &samples.at("file-H16G"),
                                &samples.at("file-h16g"), &samples.at("file-pack-H16G")})
        check(control->recorded == "resident" && control->virtual_sections == r.virtual_sections &&
                  control->payloads == r.payloads && control->text == r.text,
              "default or flat-plist control did not reproduce resident sections");
    check(r.text != n.text && !r.virtual_sections.count("__DATA,__bss") &&
              n.virtual_sections.at("__DATA,__bss") == 32 * 1024,
          "expected L2 change in tasks and scratch declaration");
    r.payloads.erase("__TEXT,__text");
    n.payloads.erase("__TEXT,__text");
    check(r.payloads == n.payloads && r.payloads.count("__TEXT,__const") &&
              r.payloads.count("__KERN_0,__kern_0"),
          "unexpected non-task payload difference");
    puts("Direct L2 policy changed task bytes and virtual scratch. The lowercase h16g packing "
         "fixture reproduced the direct unpacked plan; its DRAM estimate crossed the predicted "
         "admission limit. No HWX was loaded.");
}
void spill_plans(const fs::path &self) {
    temp_dir root;
    auto order = spill_modes;
    order.insert(order.end(), spill_modes.rbegin(), spill_modes.rend());
    std::map<std::string, observation> obs;
    for (const auto &mode : order) {
        run(self, root.path, mode.c_str());
        auto o = inspect(root.path / "work/program");
        auto [p, fresh] = obs.emplace(mode, o);
        if (!fresh)
            check(o.locals == p->second.locals && same_sections(o, p->second),
                  "unstable spill plan");
        fs::remove_all(root.path / "work");
    }
    for (const auto &row :
         std::vector<std::pair<std::string, std::string>>{{"budget-512", "budget-debug-512"},
                                                          {"budget-64", "budget-debug-64"},
                                                          {"image", "image-debug"},
                                                          {"strip", "strip-debug"},
                                                          {"image-split", "image-split-debug"},
                                                          {"strip-split", "strip-split-debug"}}) {
        auto &plain = obs.at(row.first), &dbg = obs.at(row.second);
        bool old = row.first.rfind("budget", 0) == 0,
             tiled = row.first.find("-split") != std::string::npos;
        size_t scratch = row.first == "budget-64" ? 262144 : row.first == "image" ? 4194304 : 0;
        for (const auto *o : {&plain, &dbg}) {
            auto bss = o->virtual_sections.find("__DATA,__bss");
            check(scratch ? bss != o->virtual_sections.end() && bss->second == scratch
                          : bss == o->virtual_sections.end(),
                  "wrong predicted scratch");
        }
        check(plain.locals.empty() && dbg.locals.size() == (tiled ? 8u : 1u) &&
                  plain.text.size() == dbg.text.size() && plain.text != dbg.text &&
                  plain.payloads.at("__TEXT,__const") == dbg.payloads.at("__TEXT,__const") &&
                  plain.payloads.at("__KERN_0,__kern_0") == dbg.payloads.at("__KERN_0,__kern_0"),
              "debug compilation changed comparison controls");
        for (unsigned i = 0; i < dbg.locals.size(); ++i) {
            auto name = old ? "a" : tiled ? "bridge" + std::to_string(i) : "bridge";
            const auto &[value, layout] = dbg.locals.at(name);
            check(value == (scratch ? 0 : 0x10000000) &&
                      (scratch ? layout.find("=s" + std::to_string(scratch) + "n:") !=
                                         std::string::npos &&
                                     layout.find("=s2i:5") != std::string::npos
                               : layout.find("=s2w:5") != std::string::npos),
                  "wrong named intermediate value or layout");
            printf("%s: %s STABS=0x%llx, %zu virtual BSS bytes, %zu task bytes\n",
                   row.first.c_str(), name.c_str(), (unsigned long long)value, scratch,
                   plain.text.size());
        }
    }
}
// Always submits original MIL. The observer, when present, owns only a counter subscription.
void live_spill(unsigned rows, bool bench, bool meter) {
    const size_t n = 32 * rows * image_width;
    auto blob = image_weights();
    ane_weight w{"w.bin", blob.data(), blob.size()};
    auto open = [&](bool tiled, int cap) {
        auto mil = tiled ? split_graph(rows) : image_graph(rows);
        live_xml =
            cap ? "<plist "
                  "version=\"1.0\"><dict><key>h16g</key><dict><key>DRAMLimit</key><integer>" +
                      std::to_string(cap) + "</integer></dict></dict></plist>"
                : "";
        return ane::session(ane_program{mil.data(), mil.size(), &w, 1});
    };
    std::vector<float> x(n), y(n);
    auto fill = [&](int trial) {
        for (size_t i = 0; i < n; ++i)
            x[i] = int((i * 23 + i / 37 + trial * 7) % 19) - 9;
    };
    auto validate = [&](ane::session &s) {
        s.read(0, y.data(), n);
        for (size_t i = 0; i < n; ++i)
            check(y[i] == 32 * x[i], "live spill transform mismatch");
    };
    if (!bench && rows == image_rows) {
        auto reason = [](int cost, int cap) {
            return "Dram required for the largest procedure (proc=main) is over the limit. (" +
                   std::to_string(cost) + " > " + std::to_string(cap) + ")";
        };
        for (bool tiled : {false, true, true, false}) {
            const int cost = tiled ? tiled_cost : whole_cost;
            try {
                auto unexpected = open(tiled, cost - 1);
                throw std::runtime_error("admitted one byte below offline estimate");
            } catch (const ane::error &e) {
                if (e.code != ANE_COMPILE || !strstr(e.what(), reason(cost, cost - 1).c_str()))
                    throw;
            }
            try {
                auto s = open(tiled, gate);
                check(tiled, "whole image unexpectedly admitted at 10 MiB");
                fill(2);
                s.write(0, x.data(), n);
                s.evaluate();
                validate(s);
                s.close();
            } catch (const ane::error &e) {
                if (tiled || e.code != ANE_COMPILE ||
                    !strstr(e.what(), reason(whole_cost, gate).c_str()))
                    throw;
            }
        }
        puts("10 MiB gate: whole refused (12604260 > 10485760); tiled admitted and exact, twice "
             "each.");
    }
    auto full = open(false, 0), tiled = open(true, 0);
    for (auto *s : {&full, &tiled}) {
        check(s->count(ANE_INPUT) == 1 && s->count(ANE_OUTPUT) == 1,
              "unexpected spill fixture bindings");
        for (auto d : {ANE_INPUT, ANE_OUTPUT}) {
            auto &t = s->info(d, 0);
            check(t.elements == n && t.channels == 32 && t.height == rows &&
                      t.width == image_width && t.batch_bytes == 2 * n && t.dtype == ANE_FP16,
                  "unexpected spill shape");
        }
    }
    auto signal = [&](char tag) {
        if (!meter)
            return;
        char ack = 0;
        check(send(3, &tag, 1, 0) == 1 && recv(3, &ack, 1, 0) == 1 && ack == '+',
              "traffic observer disconnected");
    };
    unsigned reps = bench ? 80 : 1, trials = bench ? 6 : 3;
    for (unsigned trial = 0; trial < trials; ++trial) {
        fill(trial);
        full.write(0, x.data(), n);
        tiled.write(0, x.data(), n);
        for (unsigned step = 0; step < 3; ++step) {
            unsigned mode = (trial + step) % 3;
            if (!mode && !bench)
                continue;
            auto &s = mode == 1 ? full : tiled;
            if (mode)
                s.evaluate();
            if (bench)
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            signal("IWT"[mode]);
            auto start = std::chrono::steady_clock::now();
            if (mode)
                for (unsigned k = 0; k < reps; ++k)
                    s.evaluate();
            else
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            auto us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                    .count();
            signal('E');
            if (mode) {
                validate(s);
                printf("rows=%u trial=%u graph=%s evals=%u %.2f us/eval %zu exact\n", rows,
                       trial + 1, mode == 1 ? "whole" : "tiled", reps, us / reps, n);
            }
        }
    }
    full.close();
    tiled.close();
}
// This comparison starts from MIL, not the offline HWX. A numerical match is not a task trace.
void live_epilogue() {
    size_t exact = 0, clamped = 0;
    constexpr size_t plane = 64 * 64, cells = 32 * plane;
    for (auto kind : {family::plain, family::relu}) {
        auto mil = model_text(kind);
        auto blob = weights_for(kind);
        const ane_weight weight{"w.bin", blob.data(), blob.size()};
        ane::session s(ane_program{mil.data(), mil.size(), &weight, 1});
        std::vector<uint16_t> x(cells), y(cells);
        for (size_t trial = 0; trial < 4; ++trial) {
            std::fill(x.begin(), x.end(), 0);
            for (size_t p = 0; p < plane; ++p) {
                size_t selected = (p + trial * 7) % 32;
                x[selected * plane + p] = ((p / 32 + trial) % 2) ? 0xbc00 : 0x3c00;
            }
            s.write_f16(0, x.data(), cells);
            s.evaluate();
            s.read_f16(0, y.data(), cells);
            for (size_t c = 0; c < 32; ++c)
                for (size_t p = 0; p < plane; ++p) {
                    size_t src = (p + trial * 7) % 32;
                    uint16_t expected =
                        field<uint16_t>(blob, 128 + 2 * (32 * c + src), blob.size());
                    expected ^= x[src * plane + p] & 0x8000;
                    if (kind == family::relu && (expected & 0x8000)) {
                        expected = 0;
                        ++clamped;
                    }
                    check(y[c * plane + p] == expected,
                          "signed one-hot convolution/epilogue mismatch");
                    ++exact;
                }
        }
        s.close();
    }
    check(clamped == cells * 2, "missing positive/negative ReLU coverage");
    printf("Live MIL: %zu exact FP16 values; %zu negative results clamped by ReLU. No HWX "
           "submitted.\n",
           exact, clamped);
}
void live_alu() {
    for (auto g : alu_shapes) {
        size_t n = g.side * g.side, exact = 0, discriminating = 0;
        std::vector<float> x(n), z(n), y(n);
        for (const auto &op : alu_cases) {
            auto mil = alu_text(g, op);
            ane::session s(ane_program{mil.data(), mil.size(), nullptr, 0});
            check(s.count(ANE_INPUT) == 2 && s.count(ANE_OUTPUT) == 1 &&
                      s.info(ANE_INPUT, 0).elements == n && s.info(ANE_INPUT, 1).elements == n &&
                      s.info(ANE_OUTPUT, 0).elements == n,
                  "unexpected ALU shape");
            for (int trial = 0; trial < 4; ++trial) {
                for (size_t i = 0; i < n; ++i) {
                    x[i] = int((i + 3 * trial) % 17) - 8;
                    z[i] = int((i / 17 + 7 * trial) % 19) - 9;
                }
                s.write(0, x.data(), n);
                s.write(1, z.data(), n);
                s.evaluate();
                s.read(0, y.data(), n);
                for (size_t i = 0; i < n; ++i) {
                    check(y[i] == op.reference(int(x[i]), int(z[i])), "live ALU result mismatch");
                    // (3,-2) gives four distinct answers: 1, -6, 3, -2.
                    discriminating += x[i] == 3 && z[i] == -2;
                }
                exact += n;
            }
            s.close();
        }
        check(discriminating > 0, "missing discriminating ALU inputs");
        printf(
            "Live MIL: %u square, %zu exact values across four operations; %zu checks at (3,-2)\n",
            g.side, exact, discriminating);
    }
}
void live_limit() {
    std::vector<std::string> modes = {"file-limit-roomy-h16g", "file-limit-tight-H16G",
                                      "file-limit-tight-h16g"};
    for (const auto &d : dram_cases)
        modes.push_back(d.mode);
    auto order = modes;
    order.insert(order.end(), modes.rbegin(), modes.rend());
    for (const auto &mode : order) {
        auto d = dram_for(mode);
        auto kind = graph_for(mode);
        auto mil = model_text(kind);
        auto blob = weights_for(kind);
        const ane_weight w{"w.bin", blob.data(), blob.size()};
        const ane_program program{mil.data(), mil.size(), &w, 1};
        live_xml = options_xml(mode);
        std::optional<ane::session> s;
        try {
            s.emplace(program);
        } catch (const ane::error &e) {
            if (!expects_refusal(mode) || e.code != ANE_COMPILE)
                throw;
            std::string reason = d ? dram_reason(*d) : "CompilationFailure";
            if (!strstr(e.what(), reason.c_str()))
                throw;
            printf("%s: ANE_COMPILE: %s\n", mode.c_str(), reason.c_str());
            continue;
        }
        check(!expects_refusal(mode), "unexpected admission under memory limit");
        size_t plane = d ? 8 * 64 : 64 * 64, n = 32 * plane;
        check(s->info(ANE_INPUT, 0).elements == n && s->info(ANE_OUTPUT, 0).elements == n,
              "unexpected limit fixture shape");
        std::vector<uint16_t> x(n, 0), y(n, 0xffff);
        // The two-convolution packing fixture uses a zero-input control. The BSS fixture
        // selects a whole column of known weights via a single impulse.
        if (!d)
            x[0] = 0x3c00;
        s->write_f16(0, x.data(), n);
        s->evaluate();
        s->read_f16(0, y.data(), n);
        for (size_t i = 0; i < n; ++i) {
            uint16_t expected = !d && i % plane == 0
                                    ? field<uint16_t>(blob, 128 + 2 * (i / plane) * 32, blob.size())
                                    : 0;
            check(y[i] == expected, "admitted live model failed reference");
        }
        s->close();
        printf("%s: admitted, %zu exact\n", mode.c_str(), n);
    }
    live_xml.clear();
}
} // namespace
const char *descriptor_fixture() { return live_xml.empty() ? nullptr : live_xml.c_str(); }
namespace {
fs::path executable_path() {
    char exe[4096];
    uint32_t len = sizeof exe;
    check(_NSGetExecutablePath(exe, &len) == 0, "resolve compiler probe executable");
    return fs::canonical(exe);
}

// A changed task stream is not evidence that a particular physical tile height ran.
void matmul_plans() {
    temp_dir root;
    std::map<std::string, observation> plans;
    for (unsigned pass = 0; pass < 2; ++pass) {
        for (size_t i = 0; i < matmul_modes.size(); ++i) {
            const auto &mode = matmul_modes[pass ? matmul_modes.size() - 1 - i : i];
            run(executable_path(), root.path, mode.c_str());
            auto plan = inspect(root.path / "work/program");
            check(plan.flags.count("--fl2-size=" + mode.substr(mode.rfind('-') + 1)),
                  "matmul compiler did not record requested L2 budget");
            if (!pass)
                plans.emplace(mode, plan);
            else
                check(same_sections(plans.at(mode), plan), "matmul plan not repeatable");
            fs::remove_all(root.path / "work");
        }
    }
    const auto &small = plans.at("matmul-l2-128").text, &large = plans.at("matmul-l2-512").text;
    check(small != large, "L2 budget did not change the emitted matmul tasks");
    printf("offline: budget 128 / 512 -> %zu / %zu task bytes; physical tile rows unknown\n",
           small.size(), large.size());

    constexpr size_t n = 768;
    const ane_program model{schedule_mil, sizeof(schedule_mil) - 1, nullptr, 0};
    std::vector<float> a(n * n), b(n * n), y(n * n);
    for (int budget : {128, 512}) {
        auto options = [&](unsigned limit) {
            return "<plist version=\"1.0\"><dict><key>h16g</key><dict><key>L2Size</key><integer>" +
                   std::to_string(budget) + "</integer>" +
                   (limit ? "<key>DRAMLimit</key><integer>" + std::to_string(limit) + "</integer>"
                          : "") +
                   "</dict></dict></plist>";
        };
        // Force a compiler refusal to read the live DRAM estimate independently of outputs.
        live_xml = options(1);
        try {
            ane::session probe(model);
            throw std::runtime_error("unexpected admission at one byte");
        } catch (const ane::error &e) {
            if (e.code != ANE_COMPILE || !strstr(e.what(), "over the limit. (4736152 > 1)"))
                throw;
            printf("live: requested L2 budget %d, compiler DRAM estimate 4736152 bytes\n", budget);
        }
        live_xml = options(0);
        ane::session s(model);
        auto lhs = s.tensor_index(ANE_INPUT, "lhs"), rhs = s.tensor_index(ANE_INPUT, "rhs");
        for (size_t trial : {0u, 1u}) {
            // Right-multiply by a signed permutation: exact at FP16 precision, including
            // boundaries.
            std::fill(b.begin(), b.end(), 0);
            auto column = [=](size_t k) { return (k * 5 + trial * 127 + 1) % n; };
            for (size_t k = 0; k < n; ++k)
                b[k * n + column(k)] = (k + trial) % 2 ? -1 : 1;
            for (size_t j = 0; j < a.size(); ++j)
                a[j] = int((j * 17 + j / n * 13 + trial * 19) % 61) - 30;
            s.write(lhs, a.data(), a.size());
            s.write(rhs, b.data(), b.size());
            s.evaluate();
            s.read(0, y.data(), y.size());
            for (size_t row = 0; row < n; ++row)
                for (size_t k = 0; k < n; ++k)
                    check(y[row * n + column(k)] == a[row * n + k] * b[k * n + column(k)],
                          "matmul signed permutation mismatch");
        }
        s.close();
        printf("live: requested L2 budget %d, original MIL, %zu exact values (two inputs)\n",
               budget, 2 * n * n);
    }
    live_xml.clear();
}
void spill_series(bool bench, bool meter = false) {
    if (meter) {
        int yes = 1;
        check(!setsockopt(3, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof yes),
              "missing observer socket");
    }
    for (unsigned rows : {image_rows, strip_rows})
        live_spill(rows, bench, meter);
}

struct experiment {
    const char *name;
    void (*run)();
};
const experiment experiments[] = {
    {"l2-policy", [] { compare(executable_path(), false); }},
    {"task-plans", [] { compare(executable_path(), true); }},
    {"named-spill", [] { spill_plans(executable_path()); }},
    {"live-limit", live_limit},
    {"matmul-plans", matmul_plans},
    {"live-epilogue", live_epilogue},
    {"live-alu", live_alu},
    {"live-spill", [] { spill_series(false); }},
    {"bench-spill", [] { spill_series(true); }},
};

bool verified_host() {
    char chip[128]{}, build[64]{};
    size_t nc = sizeof chip, nb = sizeof build;
    check(!sysctlbyname("machdep.cpu.brand_string", chip, &nc, nullptr, 0) &&
              !sysctlbyname("kern.osversion", build, &nb, nullptr, 0),
          "cannot identify host");
    if (!strcmp(chip, "Apple M4") && !strcmp(build, "25G241"))
        return true;
    printf("skipped: compiler baselines are for Apple M4 / 25G241; found %s / %s\n", chip, build);
    return false;
}
} // namespace

int main(int argc, char **argv) try {
    // Private parent/worker protocol. Accept only fixtures defined in this binary.
    if (argc == 3 && !strcmp(argv[1], "--compile")) {
        auto known = [&](const auto &modes) {
            return std::find(modes.begin(), modes.end(), argv[2]) != modes.end();
        };
        check(known(spill_modes) || known(l2_modes) || known(plan_modes) || known(matmul_modes),
              "unknown compiler condition");
        if (!verified_host())
            return 77;
        worker(argv[2]);
        return 0;
    }
    if (argc == 2 && !strcmp(argv[1], "--meter-spill")) {
        if (!verified_host())
            return 77;
        spill_series(true, true);
        return 0;
    }
    for (const auto &experiment : experiments) {
        if (argc != 2 || strcmp(argv[1], experiment.name))
            continue;
        if (!verified_host())
            return 77;
        experiment.run();
        return 0;
    }
    const bool help = argc == 2 && !strcmp(argv[1], "--help");
    FILE *out = help ? stdout : stderr;
    fprintf(out, "usage: ane_compiler_plans <experiment>\n");
    for (const auto &experiment : experiments)
        fprintf(out, "  %s\n", experiment.name);
    return help ? 0 : 2;
} catch (const std::exception &error) {
    fprintf(stderr, "compiler plans: %s\n", error.what());
    return 1;
}
