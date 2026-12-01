#pragma once
#include "ane.h"
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#include <utility>
namespace ane {
class error : public std::runtime_error {
  public:
    ane_status code;
    error(ane_status c, const ane_error &e) : std::runtime_error(e.message), code(c) {}
};
namespace detail {
template <class Fn, class... Args> void call(Fn fn, Args... args) {
    ane_error e{};
    const auto status = fn(args..., &e);
    if (status != ANE_OK)
        throw error(status, e);
}
} // namespace detail
class session {
    friend class graph;
    ane_session *p_{};
    session() = default;

  public:
    explicit session(const ane_program &p, ane_setup_times *t = nullptr) {
        detail::call(ane_open, &p, &p_, t);
    }
    explicit session(const ane_matmul &p, ane_setup_times *t = nullptr) {
        detail::call(ane_open_matmul, &p, &p_, t);
    }
    static session matmul_by_rows(const ane_matmul &op, size_t rows_per_block,
                                  ane_setup_times *times = nullptr) {
        session s;
        detail::call(ane_open_matmul_by_rows, &op, rows_per_block, &s.p_, times);
        return s;
    }
    session(const session &) = delete;
    session &operator=(const session &) = delete;
    session(session &&o) noexcept : p_(std::exchange(o.p_, nullptr)) {}
    session &operator=(session &&o) noexcept {
        std::swap(p_, o.p_);
        return *this;
    }
    ~session() { ane_close(p_, nullptr); }
    void close() { detail::call(ane_close, std::exchange(p_, nullptr)); }
    size_t procedure_count() const { return ane_procedure_count(p_); }
    const ane_procedure &procedure_info(size_t i) const {
        auto p = ane_procedure_info(p_, i);
        if (!p)
            throw std::out_of_range("procedure index");
        return *p;
    }
    size_t procedure_index(const char *name) const {
        size_t index;
        detail::call(ane_find_procedure, p_, name, &index);
        return index;
    }
    size_t tensor_index(ane_direction direction, const char *name) const {
        size_t index;
        detail::call(ane_find_tensor, p_, direction, name, &index);
        return index;
    }
    void select_procedure(size_t i) { detail::call(ane_select_procedure, p_, i); }
    size_t count(ane_direction d) const { return ane_count(p_, d); }
    const ane_tensor &info(ane_direction d, size_t i) const {
        auto t = ane_info(p_, d, i);
        if (!t)
            throw std::out_of_range("tensor index");
        return *t;
    }
    void write(size_t i, const float *v, size_t n) { detail::call(ane_write, p_, i, v, n); }
    void write_f16(size_t i, const uint16_t *v, size_t n) {
        detail::call(ane_write_f16, p_, i, v, n);
    }
    void read_f16(size_t i, uint16_t *v, size_t n) { detail::call(ane_read_f16, p_, i, v, n); }
    ane_request_diagnostics inspect_request() const {
        ane_request_diagnostics d{};
        detail::call(ane_inspect_request, p_, &d);
        return d;
    }
    void evaluate() { detail::call(ane_evaluate, p_); }
    ane_link output_to(size_t procedure, size_t output, size_t destination_input) const {
        return {destination_input, p_, procedure, output};
    }
    void evaluate(std::initializer_list<ane_link> links) {
        detail::call(ane_evaluate_linked, p_, links.begin(), links.size());
    }
    void read(size_t i, float *v, size_t n) { detail::call(ane_read, p_, i, v, n); }
};
class graph {
    ane_graph *p_{};
    template <class Fn, class... Args> ane_value value(Fn fn, Args... args) {
        ane_value v{};
        detail::call(fn, p_, args..., &v);
        return v;
    }

  public:
    graph() { detail::call(ane_graph_create, &p_); }
    graph(const graph &) = delete;
    graph &operator=(const graph &) = delete;
    graph(graph &&o) noexcept : p_(std::exchange(o.p_, nullptr)) {}
    graph &operator=(graph &&o) noexcept {
        std::swap(p_, o.p_);
        return *this;
    }
    ~graph() { ane_graph_destroy(p_); }
    ane_value input(const char *name, ane_shape shape) {
        return value(ane_graph_input, name, shape);
    }
    ane_value constant(ane_shape shape, const float *data, size_t count) {
        return value(ane_graph_constant, shape, data, count);
    }
    template <class Range> ane_value constant(ane_shape shape, const Range &data) {
        return constant(shape, std::data(data), std::size(data));
    }
    ane_value constant(ane_shape shape, std::initializer_list<float> data) {
        return constant(shape, data.begin(), data.size());
    }
    ane_value constant_f16(ane_shape shape, const uint16_t *bits, size_t count) {
        return value(ane_graph_constant_f16, shape, bits, count);
    }
    ane_value matmul(ane_value lhs, ane_value rhs, bool transpose_lhs = false,
                     bool transpose_rhs = false) {
        return value(ane_graph_matmul, lhs, rhs, transpose_lhs, transpose_rhs);
    }
    ane_value matmul_by_rows(ane_value lhs, ane_value rhs, size_t rows_per_block,
                             bool transpose_lhs = false, bool transpose_rhs = false) {
        return value(ane_graph_matmul_by_rows, lhs, rhs, rows_per_block, transpose_lhs,
                     transpose_rhs);
    }
    ane_value add(ane_value lhs, ane_value rhs) { return value(ane_graph_add, lhs, rhs); }
    ane_value mul(ane_value lhs, ane_value rhs) { return value(ane_graph_mul, lhs, rhs); }
    ane_value relu(ane_value x) { return value(ane_graph_relu, x); }
    ane_shape shape(ane_value x) const {
        ane_shape s{};
        detail::call(ane_graph_shape, p_, x, &s);
        return s;
    }
    void output(const char *name, ane_value x) { detail::call(ane_graph_output, p_, name, x); }
    // Seals the graph. The view borrows its MIL and weight buffers from this graph.
    ane_program build() & {
        ane_program program{};
        detail::call(ane_graph_build, p_, &program);
        return program;
    }
    session open(ane_setup_times *times = nullptr) {
        session s;
        detail::call(ane_graph_open, p_, &s.p_, times);
        return s;
    }
};
} // namespace ane
