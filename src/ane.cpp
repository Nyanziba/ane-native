#include <ane/ane.h>
#include <CoreFoundation/CoreFoundation.h>
#include <IOSurface/IOSurface.h>
#include <objc/runtime.h>
#include <objc/message.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/qos.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifdef ANE_DESCRIPTOR_PROBE
extern const char *descriptor_fixture();
#endif

namespace {
using Clock = std::chrono::steady_clock;
uint64_t elapsed(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count();
}
struct failure : std::runtime_error {
    ane_status code;
    failure(ane_status c, std::string s) : runtime_error(s), code(c) {}
};
void require(bool ok, ane_status code, const char *msg) {
    if (!ok)
        throw failure(code, msg);
}
template <class F> ane_status guard(ane_error *e, F f) noexcept {
    if (e)
        e->message[0] = 0;
    auto record = [&](ane_status c, const char *s) {
        if (e)
            std::snprintf(e->message, sizeof(e->message), "%s", s);
        return c;
    };
    try {
        f();
        return ANE_OK;
    } catch (const failure &x) {
        return record(x.code, x.what());
    } catch (const std::exception &x) {
        return record(ANE_INTERNAL, x.what());
    } catch (...) {
        return record(ANE_INTERNAL, "unexpected native exception");
    }
}
// The function type at every call site has fixed arguments (especially important on arm64).
template <class R = id, class... A> R send(id o, const char *s, A... a) {
    return reinterpret_cast<R (*)(id, SEL, A...)>(objc_msgSend)(o, sel_registerName(s), a...);
}
id cls(const char *s) { return reinterpret_cast<id>(objc_lookUpClass(s)); }
struct pool {
    id p = send(send(cls("NSAutoreleasePool"), "alloc"), "init");
    ~pool() { send<void>(p, "drain"); }
};
id str(const char *s) { return send(cls("NSString"), "stringWithUTF8String:", s); }
const char *utf(id v) { return v ? send<const char *>(v, "UTF8String") : nullptr; }
bool kind(id v, const char *s) { return v && send<bool>(v, "isKindOfClass:", cls(s)); }
id dict() { return send(cls("NSMutableDictionary"), "dictionary"); }
id arr() { return send(cls("NSMutableArray"), "array"); }
id num(size_t n) {
    return send(cls("NSNumber"), "numberWithUnsignedLongLong:", static_cast<unsigned long long>(n));
}
id data(const void *p, size_t n) { return send(cls("NSData"), "dataWithBytes:length:", p, n); }
void put(id d, id k, id v) { send<void>(d, "setObject:forKey:", v, k); }
void add(id a, id v) { send<void>(a, "addObject:", v); }
id get(id d, const char *k) {
    return kind(d, "NSDictionary") ? send(d, "objectForKey:", str(k)) : nullptr;
}
size_t count(id a) { return kind(a, "NSArray") ? send<size_t>(a, "count") : 0; }
id at(id a, size_t i) { return i < count(a) ? send(a, "objectAtIndex:", i) : nullptr; }
size_t number(id v) {
    require(kind(v, "NSNumber"), ANE_LAYOUT, "expected numeric layout field");
    auto n = send<long long>(v, "longLongValue");
    require(n >= 0, ANE_LAYOUT, "negative layout field");
    return size_t(n);
}
std::string text(id v) {
    require(kind(v, "NSString"), ANE_LAYOUT, "expected string layout field");
    const char *p = utf(v);
    require(p, ANE_LAYOUT, "invalid string");
    return p;
}
struct retained {
    id v = nullptr;
    void set(id o) { v = send(o, "retain"); }
    ~retained() { send<void>(v, "release"); }
    retained() = default;
    retained(const retained &) = delete;
};
constexpr const char *desc = "_ANEInMemoryModelDescriptor", *model = "_ANEInMemoryModel",
                     *device = "_ANEDeviceInfo", *surf = "_ANEIOSurfaceObject",
                     *req = "_ANERequest";
constexpr const char *mkdesc = "modelWithMILText:weights:optionsPlist:",
                     *mkmodel = "inMemoryModelWithDescriptor:",
                     *compile = "compileWithQoS:options:error:",
                     *load = "loadWithQoS:options:error:", *unload = "unloadWithQoS:error:",
                     *eval = "evaluateWithQoS:options:request:error:",
                     *mkreq =
                         "requestWithInputs:inputIndices:outputs:outputIndices:procedureIndex:";
constexpr unsigned qos = QOS_CLASS_DEFAULT;
void framework() {
    static void *h = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/"
                            "Versions/A/AppleNeuralEngine",
                            RTLD_LOCAL | RTLD_NOW);
    require(h, ANE_UNAVAILABLE, "AppleNeuralEngine unavailable");
}
void verify(const char *c, bool meta, const char *s, const char *type) {
    auto k = objc_lookUpClass(c);
    auto sel = sel_registerName(s);
    auto m = meta ? class_getClassMethod(k, sel) : class_getInstanceMethod(k, sel);
    if (!m || strcmp(method_getTypeEncoding(m), type))
        throw failure(ANE_ABI, std::string(c) + " " + s + ": missing or changed encoding");
}
void abi() {
    framework();
    static const bool checked = []() {
        verify(desc, true, mkdesc, "@40@0:8@16@24@32");
        verify(model, true, mkmodel, "@24@0:8@16");
        verify(model, false, "hexStringIdentifier", "@16@0:8");
        verify(model, false, "modelAttributes", "@16@0:8");
        verify(model, false, compile, "B36@0:8I16@20^@28");
        verify(model, false, load, "B36@0:8I16@20^@28");
        verify(model, false, unload, "B28@0:8I16^@20");
        verify(model, false, eval, "B44@0:8I16@20@28^@36");
        verify(surf, true, "objectWithIOSurface:", "@24@0:8^{__IOSurface=}16");
        verify(req, true, mkreq, "@56@0:8@16@24@32@40@48");
        return true;
    }();
    (void)checked;
}
void check_call(bool ok, id e, ane_status code, const char *stage) {
    if (ok)
        return;
    std::string msg(stage);
    for (int i = 0; e && i < 3; i++) {
        id v = send(e, "localizedDescription");
        const char *p = utf(v);
        if (p)
            msg += std::string(": ") + p;
        e = get(send(e, "userInfo"), "NSUnderlyingError");
    }
    throw failure(code, msg);
}
constexpr size_t max_bytes = 256u << 20;
size_t mul(size_t a, size_t b) {
    require(a && b && a <= max_bytes / b, ANE_LAYOUT, "zero or oversized tensor");
    return a * b;
}
// Canonical little-endian MILBlob v2 subset. Read fields individually: caller buffers
// need not be aligned, and no caller-supplied offset becomes a pointer before validation.
void validate_weight(const ane_weight &w) {
    auto *b = static_cast<const uint8_t *>(w.data);
    auto u32 = [&](size_t i) {
        uint32_t v;
        memcpy(&v, b + i, sizeof v);
        return v;
    };
    auto u64 = [&](size_t i) {
        uint64_t v;
        memcpy(&v, b + i, sizeof v);
        return v;
    };
    require(w.bytes >= 64 && u32(4) == 2, ANE_ARGUMENT, "expected MILBlob v2 weight header");
    size_t count = u32(0), end = 64;
    require(count && count <= (w.bytes - 64) / 65, ANE_ARGUMENT, "invalid MILBlob record count");
    for (size_t i = 0; i < count; ++i) {
        size_t m = (end + 63) & ~size_t(63); // w.bytes bounded by max_bytes at entry
        require(m <= w.bytes && w.bytes - m >= 64 && u32(m) == 0xdeadbeef, ANE_ARGUMENT,
                "invalid MILBlob metadata");
        auto type = u32(m + 4);
        const size_t element_bytes = type == 1 ? 2 : type == 2 ? 4 : type == 4 ? 1 : 0;
        require(element_bytes, ANE_ARGUMENT, "only FP16/FP32/Int8 MILBlob records supported");
        auto bytes = u64(m + 8);
        size_t data_start = m + 64;
        require(u64(m + 16) == data_start && bytes && bytes <= w.bytes - data_start &&
                    bytes % element_bytes == 0,
                ANE_ARGUMENT, "invalid MILBlob payload extent");
        end = data_start + size_t(bytes);
    }
    require(end == w.bytes, ANE_ARGUMENT, "unexpected trailing MILBlob bytes");
}
void validate_text(const ane_program &p) {
    for (size_t i = 0; i < p.bytes; ++i) {
        unsigned char c = p.mil[i];
        require((c >= 32 && c != 127) || c == '\n' || c == '\r' || c == '\t', ANE_ARGUMENT,
                "expected MIL text, not binary data");
    }
    auto v = CFStringCreateWithBytes(kCFAllocatorDefault, reinterpret_cast<const UInt8 *>(p.mil),
                                     p.bytes, kCFStringEncodingUTF8, false);
    require(v, ANE_ARGUMENT, "MIL text must be UTF-8");
    CFRelease(v);
}
bool allowed_name(const char *s) {
    if (!s || !*s || strlen(s) > 100 || *s == '.')
        return false;
    return strspn(s, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-") ==
           strlen(s);
}
void file(const std::filesystem::path &p, const void *bytes, size_t n) {
    int fd = open(p.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    require(fd >= 0, ANE_STAGE, "cannot create staging file");
    auto b = static_cast<const char *>(bytes);
    while (n) {
        ssize_t k = write(fd, b, n);
        if (k < 0 && errno == EINTR)
            continue;
        if (k <= 0) {
            close(fd);
            throw failure(ANE_STAGE, "staging write failed");
        }
        b += k;
        n -= size_t(k);
    }
    require(close(fd) == 0, ANE_STAGE, "staging close failed");
}
struct staged {
    std::filesystem::path dir;
    bool owned = false;
    ~staged() {
        if (owned) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
};
struct slot {
    ane_tensor t{};
    IOSurfaceRef s = nullptr;
    bool written = false;
    ~slot() {
        if (s)
            CFRelease(s);
    }
    slot() = default;
    slot(const slot &) = delete;
};
using slots = std::vector<std::unique_ptr<slot>>;
struct procedure {
    ane_procedure info{};
    slots ins, outs;
    // Retain the exact compiled index maps and wrapped surfaces for linked requests.
    retained inputs, input_indices, outputs, output_indices, request;
    bool ready = false;
};
} // namespace
struct ane_session {
    staged stage;
    retained mdl, opts;
    std::vector<std::unique_ptr<procedure>> procedures;
    size_t active = 0;
    procedure &current() const { return *procedures[active]; }
    bool loaded = false;
    ~ane_session() {
        if (loaded) {
            id e = nullptr;
            try {
                send<bool>(mdl.v, unload, qos, &e);
            } catch (...) {
            }
        }
    }
};
namespace {
void make_slots(slots &dest, id live, id symbols, id indices, id objects, id numbers,
                size_t &bytes_left) {
    size_t n = count(live);
    require(n && n <= 32 && count(indices) == n && count(symbols) >= n, ANE_LAYOUT,
            "unsupported tensor count or index map");
    for (size_t k = 0; k < n; k++) {
        size_t idx = number(at(indices, k));
        for (size_t j = 0; j < k; j++)
            require(number(at(indices, j)) != idx, ANE_LAYOUT, "duplicate request index");
        auto sym = at(symbols, idx);
        require(sym, ANE_LAYOUT, "missing symbol");
        id l = nullptr;
        for (size_t i = 0; i < n; i++) {
            auto v = at(live, i);
            if (send<bool>(get(v, "Symbol"), "isEqual:", sym)) {
                require(!l, ANE_LAYOUT, "ambiguous live symbol");
                l = v;
            }
        }
        require(l, ANE_LAYOUT, "live symbol not in procedure map");
        auto a = std::make_unique<slot>();
        auto &t = a->t;
        auto name = text(get(l, "Name"));
        require(!name.empty() && name.size() < sizeof(t.name), ANE_LAYOUT,
                "unsupported tensor name");
        std::memcpy(t.name, name.c_str(), name.size() + 1);
        auto ty = text(get(l, "Type"));
        if (ty == "Float16" || ty == "Float32")
            t.dtype = ty == "Float16" ? ANE_FP16 : ANE_FP32;
        else
            throw failure(ANE_LAYOUT, "unsupported tensor type: " + ty);
        auto field = [&](const char *key) { return number(get(l, key)); };
        t.channels = field("Channels");
        t.height = field("Height");
        t.width = field("Width");
        t.row_bytes = field("RowStride");
        t.plane_bytes = field("PlaneStride");
        t.batch_bytes = field("BatchStride");
        size_t elt = t.dtype == ANE_FP16 ? 2 : 4;
        require(field("Depth") == 1 && field("Batches") == 1 && field("Interleave") == 1 &&
                    field("PlaneCount") == t.channels,
                ANE_LAYOUT, "non-planar or non-unit batch/depth");
        t.elements = mul(mul(t.channels, t.height), t.width);
        require(t.row_bytes >= mul(t.width, elt) && t.plane_bytes >= mul(t.row_bytes, t.height) &&
                    t.batch_bytes >= mul(t.plane_bytes, t.channels) && t.batch_bytes <= max_bytes &&
                    t.row_bytes % elt == 0 && t.plane_bytes % elt == 0,
                ANE_LAYOUT, "inconsistent tensor strides");
        require(t.batch_bytes <= bytes_left, ANE_LAYOUT,
                "total surface size exceeds library limit");
        bytes_left -= t.batch_bytes;
        id props = dict();
        put(props, (id)kIOSurfaceWidth, num(t.batch_bytes));
        put(props, (id)kIOSurfaceHeight, num(1));
        put(props, (id)kIOSurfaceBytesPerElement, num(1));
        put(props, (id)kIOSurfaceBytesPerRow, num(t.batch_bytes));
        put(props, (id)kIOSurfaceAllocSize, num(t.batch_bytes));
        a->s = IOSurfaceCreate((CFDictionaryRef)props);
        require(a->s && IOSurfaceGetAllocSize(a->s) >= t.batch_bytes, ANE_IO,
                "IOSurface allocation failed");
        id wrapped = send(cls(surf), "objectWithIOSurface:", a->s);
        require(wrapped, ANE_IO, "cannot wrap IOSurface");
        add(objects, wrapped);
        add(numbers, num(idx));
        dest.push_back(std::move(a));
    }
}
void create_model(ane_session &s, const ane_program &p) {
    id weights = dict();
    for (size_t i = 0; i < p.weight_count; i++) {
        auto &w = p.weights[i];
        auto key = str((std::string("@model_path/weights/") + w.name).c_str());
        require(!send(weights, "objectForKey:", key), ANE_ARGUMENT, "duplicate weight name");
        auto entry = dict();
        put(entry, str("offset"), num(0));
        put(entry, str("data"), data(w.data, w.bytes));
        put(weights, key, entry);
    }
    id options_plist = nullptr;
#ifdef ANE_DESCRIPTOR_PROBE
    // Only the standalone research executable supplies a fixed descriptor fixture.
    if (auto xml = ::descriptor_fixture())
        options_plist = data(xml, strlen(xml));
#endif
    auto d = send(cls(desc), mkdesc, data(p.mil, p.bytes), weights, options_plist);
    require(d, ANE_COMPILE, "descriptor creation failed");
    s.mdl.set(send(cls(model), mkmodel, d));
    require(s.mdl.v, ANE_COMPILE, "model creation failed");
}
void stage_program(staged &stage, const ane_program &p, const std::string &key) {
    require(key.size() >= 32 && key.size() <= 240 &&
                key.find_first_not_of("0123456789abcdefABCDEF_") == std::string::npos,
            ANE_STAGE, "invalid model identifier");
    char tmp[4096];
    auto len = confstr(_CS_DARWIN_USER_TEMP_DIR, tmp, sizeof(tmp));
    require(len && len <= sizeof(tmp), ANE_STAGE, "no user temporary directory");
    stage.dir = std::filesystem::path(tmp) / key;
    require(mkdir(stage.dir.c_str(), 0700) == 0, ANE_STAGE,
            "cannot reserve model directory (identical active model or existing artifact); nothing "
            "overwritten");
    stage.owned = true;
    file(stage.dir / "model.mil", p.mil, p.bytes);
    if (p.weight_count) {
        require(mkdir((stage.dir / "weights").c_str(), 0700) == 0, ANE_STAGE,
                "cannot stage weights");
        for (size_t i = 0; i < p.weight_count; i++) {
            auto &w = p.weights[i];
            file(stage.dir / "weights" / w.name, w.data, w.bytes);
        }
    }
}
void compile_and_load(ane_session &s, ane_setup_times *times) {
    s.opts.set(dict());
    id err = nullptr;
    auto start = Clock::now();
    bool ok = send<bool>(s.mdl.v, compile, qos, s.opts.v, &err);
    if (times)
        times->compile_ns = elapsed(start);
    check_call(ok, err, ANE_COMPILE, "compile");
    err = nullptr;
    start = Clock::now();
    ok = send<bool>(s.mdl.v, load, qos, s.opts.v, &err);
    if (times)
        times->load_ns = elapsed(start);
    check_call(ok, err, ANE_LOAD, "load");
    s.loaded = true;
}
void bind_procedures(ane_session &s) {
    auto attrs = send(s.mdl.v, "modelAttributes");
    auto networks = get(attrs, "NetworkStatusList"), anef = get(attrs, "ANEFModelDescription"),
         procs = get(anef, "ANEFModelProcedures");
    id names = get(anef, "kANEFModelProcedureNameToIDMapKey");
    size_t n = count(procs), bytes_left = max_bytes;
    require(n && n <= 32 && count(networks) == n && kind(names, "NSDictionary") &&
                send<size_t>(names, "count") == n,
            ANE_LAYOUT, "incomplete procedure map");
    for (size_t i = 0; i < n; ++i) {
        id network = at(networks, i), key = get(network, "Name");
        auto name = text(key);
        auto q = std::make_unique<procedure>();
        require(!name.empty() && name.size() < sizeof(q->info.name), ANE_LAYOUT,
                "unsupported procedure name");
        memcpy(q->info.name, name.c_str(), name.size() + 1);
        q->info.id = number(send(names, "objectForKey:", key));
        for (auto &prev : s.procedures)
            require(prev->info.id != q->info.id, ANE_LAYOUT, "duplicate network procedure ID");
        id proc = nullptr;
        for (size_t j = 0; j < n; ++j) {
            id record = at(procs, j);
            if (number(get(record, "ANEFModelProcedureID")) == q->info.id) {
                require(!proc, ANE_LAYOUT, "ambiguous procedure ID");
                proc = record;
            }
        }
        require(proc, ANE_LAYOUT, "no procedure for network");
        id ins = arr(), ii = arr(), outs = arr(), oi = arr();
        make_slots(q->ins, get(network, "LiveInputList"),
                   get(anef, "kANEFModelInputSymbolsArrayKey"),
                   get(proc, "ANEFModelInputSymbolIndexArray"), ins, ii, bytes_left);
        make_slots(q->outs, get(network, "LiveOutputList"),
                   get(anef, "kANEFModelOutputSymbolsArrayKey"),
                   get(proc, "ANEFModelOutputSymbolIndexArray"), outs, oi, bytes_left);
        q->inputs.set(ins);
        q->input_indices.set(ii);
        q->outputs.set(outs);
        q->output_indices.set(oi);
        q->request.set(send(cls(req), mkreq, ins, ii, outs, oi, num(q->info.id)));
        require(q->request.v, ANE_IO, "request creation failed");
        s.procedures.push_back(std::move(q));
    }
    std::sort(s.procedures.begin(), s.procedures.end(),
              [](const auto &a, const auto &b) { return a->info.id < b->info.id; });
    require(s.current().info.id == 0, ANE_LAYOUT, "no default procedure zero");
}
template <class T> void transfer(slot &s, const T *src, T *dst) {
    bool reading = dst != nullptr;
    auto flags = reading ? kIOSurfaceLockReadOnly : 0u;
    auto &t = s.t;
    require(!IOSurfaceLock(s.s, flags, nullptr), ANE_IO, "IOSurfaceLock failed");
    auto *base = static_cast<unsigned char *>(IOSurfaceGetBaseAddress(s.s));
    if (base) {
        for (size_t c = 0; c < t.channels; c++)
            for (size_t y = 0; y < t.height; y++) {
                auto *row = base + c * t.plane_bytes + y * t.row_bytes;
                size_t i = (c * t.height + y) * t.width;
                if constexpr (std::is_same_v<T, uint16_t>) {
                    if (reading)
                        memcpy(dst + i, row, t.width * 2);
                    else
                        memcpy(row, src + i, t.width * 2);
                } else if (t.dtype == ANE_FP32) {
                    if (reading)
                        memcpy(dst + i, row, t.width * 4);
                    else
                        memcpy(row, src + i, t.width * 4);
                } else {
                    auto *h = reinterpret_cast<_Float16 *>(row);
                    if (reading)
                        for (size_t x = 0; x < t.width; x++)
                            dst[i + x] = h[x];
                    else
                        for (size_t x = 0; x < t.width; x++)
                            h[x] = static_cast<_Float16>(src[i + x]);
                }
            }
    }
    require(!IOSurfaceUnlock(s.s, flags, nullptr) && base, ANE_IO,
            "IOSurface mapping or unlock failed");
}
} // namespace
ane_status ane_probe(ane_device *d, ane_error *e) {
    return guard(e, [&] {
        require(d, ANE_ARGUMENT, "missing device output");
        *d = {};
        pool p;
        abi();
        verify(device, true, "hasANE", "B16@0:8");
        verify(device, true, "numANECores", "I16@0:8");
        require(send<bool>(cls(device), "hasANE"), ANE_UNAVAILABLE, "no ANE");
        d->cores = send<unsigned>(cls(device), "numANECores");
    });
}
ane_status ane_probe_topology(ane_topology *out, ane_error *e) {
    return guard(e, [&] {
        require(out, ANE_ARGUMENT, "missing topology output");
        *out = {};
        framework();
        pool p;
        verify(device, true, "hasANE", "B16@0:8");
        verify(device, true, "numANEs", "I16@0:8");
        verify(device, true, "numANECores", "I16@0:8");
        verify(device, true, "aneArchitectureType", "@16@0:8");
        auto dev = cls(device);
        require(send<bool>(dev, "hasANE"), ANE_UNAVAILABLE, "no ANE");
        auto arch = send(dev, "aneArchitectureType");
        require(kind(arch, "NSString"), ANE_ABI, "unexpected architecture type");
        auto name = text(arch);
        require(!name.empty() && name.size() < sizeof(out->architecture), ANE_ABI,
                "unexpected architecture name");
        ane_topology result{};
        result.engines = send<unsigned>(dev, "numANEs");
        result.cores = send<unsigned>(dev, "numANECores");
        memcpy(result.architecture, name.c_str(), name.size() + 1);
        *out = result;
    });
}
ane_status ane_preflight(const ane_program *p, ane_error *e) {
    return guard(e, [&] {
        require(p && p->mil && p->bytes && p->bytes <= (16u << 20) && p->weight_count <= 32 &&
                    (!p->weight_count || p->weights),
                ANE_ARGUMENT, "invalid program");
        validate_text(*p);
        size_t total = 0;
        for (size_t i = 0; i < p->weight_count; i++) {
            auto &w = p->weights[i];
            require(allowed_name(w.name) && w.data && w.bytes && w.bytes <= max_bytes - total,
                    ANE_ARGUMENT, "invalid weight name, size or buffer");
            for (size_t j = 0; j < i; ++j)
                require(strcasecmp(w.name, p->weights[j].name) != 0, ANE_ARGUMENT,
                        "duplicate weight basename (case-insensitive)");
            validate_weight(w);
            total += w.bytes;
        }
    });
}
ane_status ane_open(const ane_program *p, ane_session **out, ane_setup_times *t, ane_error *e) {
    if (out)
        *out = nullptr;
    if (t)
        *t = {};
    if (auto code = ane_preflight(p, e); code != ANE_OK)
        return code;
    return guard(e, [&] {
        require(out, ANE_ARGUMENT, "missing session output");
        pool pool_;
        auto s = std::make_unique<ane_session>();
        abi();
        create_model(*s, *p);
        stage_program(s->stage, *p, text(send(s->mdl.v, "hexStringIdentifier")));
        compile_and_load(*s, t);
        bind_procedures(*s);
        *out = s.release();
    });
}
ane_status ane_open_matmul(const ane_matmul *d, ane_session **out, ane_setup_times *t,
                           ane_error *e) {
    if (out)
        *out = nullptr;
    if (t)
        *t = {};
    return guard(e, [&] {
        require(d && out && d->m && d->k && d->n && d->m <= 4096 && d->k <= 4096 && d->n <= 4096 &&
                    d->m * d->n * d->k <= (1u << 28) &&
                    (d->transpose_lhs == 0 || d->transpose_lhs == 1) &&
                    (d->transpose_rhs == 0 || d->transpose_rhs == 1),
                ANE_ARGUMENT, "invalid matrix dimensions, operation count or transpose flag");
        size_t m = d->m, n = d->n, k = d->k;
        auto ty = [](size_t h, size_t w) {
            return "tensor<fp16,[1,1," + std::to_string(h) + "," + std::to_string(w) + "]>";
        };
        auto left = d->transpose_lhs ? ty(k, m) : ty(m, k);
        auto right = d->transpose_rhs ? ty(n, k) : ty(k, n);
        auto mil = "program(1.3) { func main<ios18>(" + left + " lhs, " + right +
                   " rhs) { "
                   "bool tx = const()[name=string(\"tx\"),val=bool(" +
                   (d->transpose_lhs ? "true" : "false") +
                   ")]; "
                   "bool ty = const()[name=string(\"ty\"),val=bool(" +
                   (d->transpose_rhs ? "true" : "false") + ")]; " + ty(m, n) +
                   " product = "
                   "matmul(x=lhs,y=rhs,transpose_x=tx,transpose_y=ty)[name=string(\"product\")]; } "
                   "-> (product); }";
        ane_program p{mil.data(), mil.size(), nullptr, 0};
        ane_error detail{};
        ane_session *raw = nullptr;
        auto status = ane_open(&p, &raw, t, &detail);
        if (status != ANE_OK)
            throw failure(status, detail.message);
        auto close = [](ane_session *s) { ane_close(s, nullptr); };
        std::unique_ptr<ane_session, decltype(close)> session(raw, close);
        auto matches = [](const ane_tensor *v, size_t rows, size_t cols) {
            return v && v->dtype == ANE_FP16 && v->channels == 1 && v->height == rows &&
                   v->width == cols;
        };
        bool lhs = false, rhs = false;
        for (size_t i = 0; i < ane_count(raw, ANE_INPUT); ++i) {
            const auto *v = ane_info(raw, ANE_INPUT, i);
            if (!strcmp(v->name, "lhs"))
                lhs = matches(v, d->transpose_lhs ? k : m, d->transpose_lhs ? m : k);
            if (!strcmp(v->name, "rhs"))
                rhs = matches(v, d->transpose_rhs ? n : k, d->transpose_rhs ? k : n);
        }
        require(ane_count(raw, ANE_INPUT) == 2 && lhs && rhs && ane_count(raw, ANE_OUTPUT) == 1 &&
                    matches(ane_info(raw, ANE_OUTPUT, 0), m, n),
                ANE_LAYOUT, "unexpected compiled matrix interface");
        *out = session.release();
    });
}
size_t ane_procedure_count(const ane_session *s) { return s ? s->procedures.size() : 0; }
const ane_procedure *ane_procedure_info(const ane_session *s, size_t i) {
    return i < ane_procedure_count(s) ? &s->procedures[i]->info : nullptr;
}
ane_status ane_select_procedure(ane_session *s, size_t i, ane_error *e) {
    return guard(e, [&] {
        require(i < ane_procedure_count(s), ANE_ARGUMENT, "invalid procedure index");
        s->active = i;
    });
}
size_t ane_count(const ane_session *s, ane_direction d) {
    return !s                ? 0
           : d == ANE_INPUT  ? s->current().ins.size()
           : d == ANE_OUTPUT ? s->current().outs.size()
                             : 0;
}
const ane_tensor *ane_info(const ane_session *s, ane_direction d, size_t i) {
    return i < ane_count(s, d) ? &(d == ANE_INPUT ? s->current().ins : s->current().outs)[i]->t
                               : nullptr;
}
namespace {
template <class NameAt>
ane_status find_index(const char *name, size_t count, NameAt name_at, size_t *out, ane_error *e) {
    if (out)
        *out = SIZE_MAX;
    return guard(e, [&] {
        require(out && name && *name, ANE_ARGUMENT, "expected a name and index destination");
        size_t match = SIZE_MAX;
        for (size_t i = 0; i < count; ++i) {
            if (strcmp(name_at(i), name) == 0) {
                require(match == SIZE_MAX, ANE_LAYOUT, "ambiguous compiled name");
                match = i;
            }
        }
        if (match == SIZE_MAX)
            throw failure(ANE_ARGUMENT, std::string("name not found: ") + name);
        *out = match;
    });
}
} // namespace
ane_status ane_find_procedure(const ane_session *s, const char *name, size_t *out, ane_error *e) {
    return find_index(name, ane_procedure_count(s),
                      [&](size_t i) { return ane_procedure_info(s, i)->name; }, out, e);
}
ane_status ane_find_tensor(const ane_session *s, ane_direction d, const char *name, size_t *out,
                           ane_error *e) {
    return find_index(name, ane_count(s, d), [&](size_t i) { return ane_info(s, d, i)->name; },
                      out, e);
}
template <class T>
static ane_status write_host(ane_session *s, size_t i, const T *p, size_t n, ane_error *e) {
    return guard(e, [&] {
        require(s && p && i < s->current().ins.size() && n == s->current().ins[i]->t.elements,
                ANE_ARGUMENT, "input index or element count mismatch");
        if constexpr (std::is_same_v<T, uint16_t>)
            require(s->current().ins[i]->t.dtype == ANE_FP16, ANE_ARGUMENT, "expected FP16 input");
        s->current().ready = false;
        s->current().ins[i]->written = false;
        transfer<T>(*s->current().ins[i], p, nullptr);
        s->current().ins[i]->written = true;
    });
}
ane_status ane_write(ane_session *s, size_t i, const float *p, size_t n, ane_error *e) {
    return write_host(s, i, p, n, e);
}
ane_status ane_write_f16(ane_session *s, size_t i, const uint16_t *p, size_t n, ane_error *e) {
    return write_host(s, i, p, n, e);
}
ane_status ane_evaluate_linked(ane_session *s, const ane_link *links, size_t n, ane_error *e) {
    return guard(e, [&] {
        require(s, ANE_ARGUMENT, "missing session");
        auto &q = s->current();
        require(n <= q.ins.size() && (!n || links), ANE_ARGUMENT, "invalid input link list");
        pool p;
        id replacements[32]{};
        for (size_t k = 0; k < n; ++k) {
            const auto &l = links[k];
            require(l.input < q.ins.size() && !replacements[l.input] &&
                        l.source_procedure < ane_procedure_count(l.source),
                    ANE_ARGUMENT, "invalid or duplicate input link");
            const auto &src = *l.source->procedures[l.source_procedure];
            require(&src != &q && l.output < src.outs.size(), ANE_ARGUMENT,
                    "self-link or invalid source output");
            const auto &a = src.outs[l.output]->t, &b = q.ins[l.input]->t;
            require(a.dtype == b.dtype && a.channels == b.channels && a.height == b.height &&
                        a.width == b.width && a.row_bytes == b.row_bytes &&
                        a.plane_bytes == b.plane_bytes && a.batch_bytes == b.batch_bytes,
                    ANE_LAYOUT, "incompatible linked tensor layout");
            require(src.ready, ANE_STATE, "linked source has no current result");
            replacements[l.input] = at(src.outputs.v, l.output);
        }
        id inputs = n ? arr() : nullptr;
        for (size_t i = 0; i < q.ins.size(); ++i) {
            require(replacements[i] || q.ins[i]->written, ANE_STATE, "missing input");
            if (n)
                add(inputs, replacements[i] ? replacements[i] : at(q.inputs.v, i));
        }
        id request = n ? send(cls(req), mkreq, inputs, q.input_indices.v, q.outputs.v,
                              q.output_indices.v, num(q.info.id))
                       : q.request.v;
        require(request, ANE_IO, "linked request creation failed");
        q.ready = false;
        id err = nullptr;
        bool ok = send<bool>(s->mdl.v, eval, qos, s->opts.v, request, &err);
        check_call(ok, err, ANE_EVALUATE, "evaluate");
        q.ready = true;
    });
}
ane_status ane_inspect_request(const ane_session *s, ane_request_diagnostics *out, ane_error *e) {
    if (out) *out = {};
    return guard(e, [&] {
        require(s && out, ANE_ARGUMENT, "missing session or diagnostics destination");
        pool p;
        verify(model, false, "perfStatsMask", "I16@0:8");
        verify(req, false, "perfStats", "@16@0:8");
        id stats = send(s->current().request.v, "perfStats");
        require(!stats || kind(stats, "_ANEPerformanceStats"), ANE_ABI,
                "unexpected perfStats object type");
        out->model_mask = send<unsigned>(s->mdl.v, "perfStatsMask");
        out->has_stats_object = stats != nullptr;
    });
}
ane_status ane_evaluate(ane_session *s, ane_error *e) {
    return ane_evaluate_linked(s, nullptr, 0, e);
}
template <class T>
static ane_status read_host(ane_session *s, size_t i, T *p, size_t n, ane_error *e) {
    return guard(e, [&] {
        require(s && p && i < s->current().outs.size() && n == s->current().outs[i]->t.elements,
                ANE_ARGUMENT, "output index or element count mismatch");
        if constexpr (std::is_same_v<T, uint16_t>)
            require(s->current().outs[i]->t.dtype == ANE_FP16, ANE_ARGUMENT,
                    "expected FP16 output");
        require(s->current().ready, ANE_STATE, "no current result");
        transfer<T>(*s->current().outs[i], nullptr, p);
    });
}
ane_status ane_read(ane_session *s, size_t i, float *p, size_t n, ane_error *e) {
    return read_host(s, i, p, n, e);
}
ane_status ane_read_f16(ane_session *s, size_t i, uint16_t *p, size_t n, ane_error *e) {
    return read_host(s, i, p, n, e);
}
ane_status ane_close(ane_session *s, ane_error *e) {
    return guard(e, [&] {
        if (!s)
            return;
        pool p;
        std::unique_ptr<ane_session> own(s);
        if (s->loaded) {
            s->loaded = false;
            id err = nullptr;
            bool ok = send<bool>(s->mdl.v, unload, qos, &err);
            check_call(ok, err, ANE_LOAD, "unload");
        }
    });
}
