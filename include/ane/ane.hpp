#pragma once
#include "ane.h"
#include <initializer_list>
#include <stdexcept>
#include <utility>
namespace ane {
class error : public std::runtime_error {
  public:
    ane_status code;
    error(ane_status c, const ane_error &e) : std::runtime_error(e.message), code(c) {}
};
class session {
    ane_session *p_{};
    template <class Fn, class... Args> static void call(Fn fn, Args... args) {
        ane_error e{};
        const auto status = fn(args..., &e);
        if (status != ANE_OK)
            throw error(status, e);
    }

  public:
    explicit session(const ane_program &p, ane_setup_times *t = nullptr) {
        call(ane_open, &p, &p_, t);
    }
    explicit session(const ane_matmul &p, ane_setup_times *t = nullptr) {
        call(ane_open_matmul, &p, &p_, t);
    }
    session(const session &) = delete;
    session &operator=(const session &) = delete;
    session(session &&o) noexcept : p_(std::exchange(o.p_, nullptr)) {}
    session &operator=(session &&o) noexcept {
        std::swap(p_, o.p_);
        return *this;
    }
    ~session() { ane_close(p_, nullptr); }
    void close() {
        call(ane_close, std::exchange(p_, nullptr));
    }
    size_t procedure_count() const { return ane_procedure_count(p_); }
    const ane_procedure &procedure_info(size_t i) const {
        auto p = ane_procedure_info(p_, i);
        if (!p)
            throw std::out_of_range("procedure index");
        return *p;
    }
    size_t procedure_index(const char *name) const {
        size_t index;
        call(ane_find_procedure, p_, name, &index);
        return index;
    }
    size_t tensor_index(ane_direction direction, const char *name) const {
        size_t index;
        call(ane_find_tensor, p_, direction, name, &index);
        return index;
    }
    void select_procedure(size_t i) {
        call(ane_select_procedure, p_, i);
    }
    size_t count(ane_direction d) const { return ane_count(p_, d); }
    const ane_tensor &info(ane_direction d, size_t i) const {
        auto t = ane_info(p_, d, i);
        if (!t)
            throw std::out_of_range("tensor index");
        return *t;
    }
    void write(size_t i, const float *v, size_t n) {
        call(ane_write, p_, i, v, n);
    }
    void write_f16(size_t i, const uint16_t *v, size_t n) {
        call(ane_write_f16, p_, i, v, n);
    }
    void read_f16(size_t i, uint16_t *v, size_t n) {
        call(ane_read_f16, p_, i, v, n);
    }
    ane_request_diagnostics inspect_request() const {
        ane_request_diagnostics d{};
        call(ane_inspect_request, p_, &d);
        return d;
    }
    void evaluate() {
        call(ane_evaluate, p_);
    }
    ane_link output_to(size_t procedure, size_t output, size_t destination_input) const {
        return {destination_input, p_, procedure, output};
    }
    void evaluate(std::initializer_list<ane_link> links) {
        call(ane_evaluate_linked, p_, links.begin(), links.size());
    }
    void read(size_t i, float *v, size_t n) {
        call(ane_read, p_, i, v, n);
    }
};
} // namespace ane
