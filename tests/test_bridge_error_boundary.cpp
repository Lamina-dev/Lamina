#include "bridge/conversions.hpp"
#include "allocation_probe.hpp"
#include "bridge/callback.hpp"
#include "bridge/mathematics_error.hpp"
#include "bridge/result.hpp"
#include "bridge/value.hpp"
#include "runtime/object/assumptions.hpp"
#include "runtime/object/tuple.hpp"
#include "runtime/object/StringObj.hpp"
#include "runtime/object/code_module.hpp"
#include "runtime/object/random.hpp"
#include "runtime/object/sparse.hpp"
#include "runtime/object/table.hpp"
#include "runtime/opcode.hpp"
#include "runtime/vm.hpp"
#include <lmcas/text.hpp>
#include <lmcas/rules.hpp>
#include <lmcas/functions.hpp>
#include <lmcas/relations.hpp>
#include <lmcas/quantity.hpp>

#include <new>
#include <iostream>
#include <limits>
#include <string_view>
#include <algorithm>
#include <array>
#include <cmath>
#include <atomic>
#include <cstdlib>
#include <thread>
#include <numeric>
#include <type_traits>
#include <tuple>

namespace lmx::bridge {
extern "C" LmValue* lmx_kernel_sparse_linear_algebra_iterative_converged(const LmValue*) noexcept;

extern "C" LmValue* lmx_kernel_math_log2(const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_complex_numbers_real_part(const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_complex_numbers_imaginary_part(const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_math_exp2(const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_computer_algebra_structurally_equal(
    const LmValue*, const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_computer_algebra_to_text(const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_computer_algebra_table_has(const LmValue*, const StringObj*) noexcept;
extern "C" LmValue* lmx_kernel_linear_algebra_vector_size(const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_linear_algebra_row_count(const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_linear_algebra_column_count(const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_computer_algebra_table_size(const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_sparse_linear_algebra_row_count(const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_sparse_linear_algebra_column_count(const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_sparse_linear_algebra_nonzero_count(const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_integration_value(const LmValue*) noexcept;
extern "C" StringObj* lmx_kernel_integration_status(const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_nonlinear_equations_root(const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_units_strip(const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_units_unit(const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_math_hypot(const LmValue*, const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_cas_system_by_symbols(
    const LmValue*, const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_cas_polynomial_system_by_symbols(
    const LmValue*, const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_cas_parametric_piecewise_by_symbols(
    const LmValue*, const LmValue*, const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_cas_groebner_basis_by_symbols(
    const LmValue*, const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_cas_reduced_groebner_basis_by_symbols(
    const LmValue*, const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_cas_ideal_membership_by_symbols(
    const LmValue*, const LmValue*, const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_cas_elimination_ideal_by_symbols(
    const LmValue*, const LmValue*, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_cas_inequality(
    const LmValue*, const StringObj*, const StringObj*) noexcept;
extern "C" LmValue* lmx_kernel_complex_numbers_exponential(
    const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_fast_fourier_transform_forward(
    const LmValue*, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_interpolation_linear(
    const LmValue*, const LmValue*, const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_random_gamma(
    const LmValue*, const LmValue*, const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_tensor_add(
    const LmValue*, const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_stats_covariance_matrix_sample(
    const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_ordinary_differential_equations_euler(
    const LmValue*, const LmValue*, const LmValue*, const LmValue*,
    const LmValue*, const LmValue*, const LmValue*, LmInt, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_linalg_numeric_eigendecomposition(const LmValue*, bool, bool, LmInt, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_linalg_numeric_singular_value_decomposition(const LmValue*, LmInt, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_random_shuffle(
    const LmValue*, const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_computer_algebra_integrate_simpson_by_name(
    const LmValue*, const StringObj*, const LmValue*, const LmValue*, LmInt, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_computer_algebra_integrate_gaussian_by_name(
    const LmValue*, const StringObj*, const LmValue*, const LmValue*, LmInt, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_computer_algebra_integrate_adaptive_by_name(
    const LmValue*, const StringObj*, const LmValue*, const LmValue*, const LmValue*, LmInt, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_computer_algebra_integrate_simpson_by_symbol(
    const LmValue*, const LmValue*, const LmValue*, const LmValue*, LmInt, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_computer_algebra_integrate_gaussian_by_symbol(
    const LmValue*, const LmValue*, const LmValue*, const LmValue*, LmInt, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_computer_algebra_integrate_adaptive_by_symbol(
    const LmValue*, const LmValue*, const LmValue*, const LmValue*, const LmValue*, LmInt, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_computer_algebra_integral_transforms_laplace_by_names(
    const LmValue*, const StringObj*, const StringObj*) noexcept;
extern "C" LmValue* lmx_kernel_computer_algebra_integral_transforms_laplace_by_symbols(
    const LmValue*, const LmValue*, const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_computer_algebra_integral_transforms_fourier_by_names(
    const LmValue*, const StringObj*, const StringObj*) noexcept;

extern "C" LmValue* lmx_kernel_cas_parse(const StringObj*) noexcept;
extern "C" LmInt lmx_printf(const char*, ...);
extern "C" LmValue* lmx_kernel_computer_algebra_evaluate_real(const LmValue*, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_computer_algebra_evaluate_real_with_assumptions(
    const LmValue*, const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_integration_adaptive(
    const LmValue*, const LmValue*, const LmValue*, const LmValue*, const LmValue*, LmInt, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_integration_romberg(
    const LmValue*, const LmValue*, const LmValue*, const LmValue*, LmInt, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_integration_tanh_sinh(
    const LmValue*, const LmValue*, const LmValue*, const LmValue*, LmInt, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_integration_gauss_legendre(
    const LmValue*, const LmValue*, const LmValue*, LmInt, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_optimization_gradient_descent(
    const LmValue*, const LmValue*, const LmValue*, const LmValue*, const LmValue*, LmInt, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_optimization_limited_memory_broyden_fletcher_goldfarb_shanno(
    const LmValue*, const LmValue*, const LmValue*, const LmValue*, const LmValue*, LmInt, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_optimization_levenberg_marquardt_with_jacobian(
    const LmValue*, const LmValue*, const LmValue*, const LmValue*, const LmValue*, LmInt, LmInt) noexcept;
extern "C" LmValue* lmx_kernel_ordinary_differential_equations_implicit_euler_with_jacobian(
    const LmValue*, const LmValue*, const LmValue*, const LmValue*, const LmValue*,
    const LmValue*, const LmValue*, const LmValue*, LmInt, LmInt) noexcept;

namespace {
using Handle = std::unique_ptr<LmValue, decltype(&lmx_valueRelease)>;

template <typename T>
struct NativeArgument {
    T value;
    template <typename U>
    explicit NativeArgument(U&& input) : value(std::forward<U>(input)) {}
    T get() const { return value; }
};

template <>
struct NativeArgument<const LmValue*> {
    Value value;
    bool is_null;

    explicit NativeArgument(std::nullptr_t) : is_null(true) {}
    explicit NativeArgument(runtime::Object* input)
        : value(input ? object_value(input->get()) : Value{}), is_null(!input) {}
    explicit NativeArgument(const Value& input) : value(input), is_null(false) {}

    const LmValue* get() const {
        return is_null ? nullptr : reinterpret_cast<const LmValue*>(&value);
    }
};

template <typename... Parameters, typename... Arguments>
LmValue* native_call(LmValue* (*function)(Parameters...) noexcept,
                     Arguments&&... arguments) {
    std::tuple<NativeArgument<Parameters>...> converted{
        std::forward<Arguments>(arguments)...};
    return std::apply([&](const auto&... values) {
        return function(values.get()...);
    }, converted);
}

template <typename Function, typename... Arguments>
AdtObj* native_result(Function function, Arguments&&... arguments) {
    auto* handle = native_call(function, std::forward<Arguments>(arguments)...);
    if (!handle) return nullptr;
    auto owner = take_value(handle);
    auto* result = checked_object<AdtObj>(
        reinterpret_cast<const LmValue*>(&owner));
    return static_cast<AdtObj*>(result->get());
}

template <typename Function, typename... Arguments>
double native_real(Function function, Arguments&&... arguments) {
    auto owner = take_value(
        native_call(function, std::forward<Arguments>(arguments)...));
    const auto* result = checked_object<AdtObj>(
        reinterpret_cast<const LmValue*>(&owner));
    const auto* number = result->constructor() == "Ok" ? result->field(0) : nullptr;
    if (!number) throw std::runtime_error("numeric native result failed");
    return runtime::numeric_real(*number, "bridge regression");
}

using runtime::math_context;

Value parsed(std::string_view text) {
    return Value(kernel_take(lmcas::parse(text, math_context()), "test.parse"));
}

Value approximate(std::string_view text, LmInt precision) {
    return runtime::numeric_approximate(parsed(text), Value(precision));
}

double real(const Value& value) {
    return runtime::numeric_real(value, "bridge regression");
}

double element(const Value& value, std::size_t index) {
    return real(Value(kernel_take(value.math_val.child(index), "test.element")));
}

const LmValue* borrow(const Value& value) {
    return reinterpret_cast<const LmValue*>(&value);
}

bool has_number(const runtime::AdtObj* result, double expected) {
    const auto* value = result && result->type_name() == "Result" &&
                                result->constructor() == "Ok"
                            ? result->field(0) : nullptr;
    return value && std::abs(runtime::numeric_real(
        runtime::numeric_approximate(*value, Value(LmInt{15})),
        "bridge regression") - expected) <= 1e-12;
}

bool has_bound_number(const runtime::AdtObj* result, const int point, const double expected) {
    const auto* value = result && result->type_name() == "Result" &&
                                result->constructor() == "Ok"
                            ? result->field(0) : nullptr;
    if (!value) return false;
    auto rule = kernel_take(lmcas::rule(parsed("x").math_val,
        Value(LmInt{point}).math_val, math_context()), "test.rule");
    auto expression = kernel_take(lmcas::substitute(value->math_val, rule, math_context()), "test.substitute");
    const auto approximate = runtime::numeric_approximate(Value(expression), Value(LmInt{15}));
    return std::abs(real(approximate) - expected) <= 1e-12;
}

runtime::AdtObj* allocation_failure_probe() noexcept try {
    throw std::bad_alloc{};
} catch (...) {
    return c_abi_current_exception(__func__);
}

runtime::AdtObj* checked_failure_probe() noexcept try {
    throw runtime::VmFault(runtime::MathError{
        MathErrorCode::DomainError, "checked.operation", "checked failure"});
} catch (...) {
    return c_abi_current_exception(__func__);
}

bool has_error(const runtime::AdtObj* result, const char* code,
               const char* operation = nullptr, const char* message = nullptr) {
    if (!result || result->type_name() != "Result" ||
        result->constructor() != "Err") {
        return false;
    }
    const auto* error_field = result->field(0);
    const auto* error =
        error_field && error_field->kind == runtime::ValueKind::Obj &&
                error_field->obj &&
                error_field->obj->get_kind() == runtime::ObjectKind::Adt
            ? static_cast<const runtime::AdtObj*>(error_field->obj)
            : nullptr;
    if (!error || error->type_name() != adt_type::MathError) return false;
    const auto* code_field = error->field(0);
    const auto* code_value =
        code_field && code_field->kind == runtime::ValueKind::Obj &&
                code_field->obj &&
                code_field->obj->get_kind() == runtime::ObjectKind::Adt
            ? static_cast<const runtime::AdtObj*>(code_field->obj)
            : nullptr;
    const auto* operation_field = error->field(1);
    const auto* operation_value =
        operation_field && operation_field->kind == runtime::ValueKind::Obj &&
                operation_field->obj &&
                operation_field->obj->get_kind() == runtime::ObjectKind::String
            ? static_cast<const runtime::StringObj*>(operation_field->obj)
            : nullptr;
    const auto* message_field = error->field(2);
    const auto* message_value =
        message_field && message_field->kind == runtime::ValueKind::Obj &&
                message_field->obj &&
                message_field->obj->get_kind() == runtime::ObjectKind::String
            ? static_cast<const runtime::StringObj*>(message_field->obj)
            : nullptr;
    return code_value && code_value->constructor() == code &&
           operation_value &&
           (!operation || std::string_view(operation_value->c_str()) == operation) &&
           (!message ||
            (message_value &&
             std::string_view(message_value->c_str()) == message));
}

bool structural_comparison_probe(bool allocation_failures) {
    const auto invoke = [](const Value& lhs, const Value& rhs) {
        auto* handle = lmx_kernel_computer_algebra_structurally_equal(
            reinterpret_cast<const LmValue*>(&lhs),
            reinterpret_cast<const LmValue*>(&rhs));
        if (!handle) return OwnedObject<AdtObj>{};
        auto owner = take_value(handle);
        auto* result = checked_object<AdtObj>(
            reinterpret_cast<const LmValue*>(&owner));
        return adopt_object(static_cast<AdtObj*>(result->get()));
    };
    const auto has_bool = [](const AdtObj* result, bool expected) {
        const auto* value = result && result->type_name() == "Result" &&
                                     result->constructor() == "Ok"
            ? result->field(0) : nullptr;
        return value && value->kind == ValueKind::Bool &&
               value->bool_val == expected;
    };
    struct Comparison {
        Value lhs;
        Value rhs;
        bool expected;
    };
    const Comparison comparisons[] = {
        {Value(LmInt{1}), Value(2, 2), true},
        {Value(2, 4), Value(1, 2), true},
        {Value(1, 2), Value(0.5), false},
        {approximate("0.5", 5), approximate("0.5", 5), true},
        {approximate("0.5", 5), approximate("0.5", 15), false},
        {Value(-0.0), Value(0.0), false},
        {Value(0.5), Value(0.5000000000000001), false},
        {Value(LmInt{1}), parsed("1"), true},
        {approximate("0.5", 5), parsed("approximate(0.5,5)"), true}
    };
    for (const auto& comparison : comparisons) {
        auto result = invoke(comparison.lhs, comparison.rhs);
        if (!has_bool(result.get(), comparison.expected)) return false;
    }
    if (!allocation_failures) return true;
    for (const bool expected : {true, false}) {
        const Value lhs = approximate("0.5", 5);
        const Value rhs = approximate("0.5", expected ? 5 : 15);
        std::size_t count = 0;
        for (std::size_t ordinal = 0; ordinal <= count; ++ordinal) {
            runtime::MathScope invocation({}, {});
            {
                test::AllocationProbeScope probe(
                    ordinal == 0 ? std::numeric_limits<std::size_t>::max() : ordinal);
                auto result = invoke(lhs, rhs);
                const bool correct = ordinal == 0
                    ? has_bool(result.get(), expected)
                    : probe.failed() && (!result || has_error(result.get(),
                        "AllocationFailure", "lmx_kernel_computer_algebra_structurally_equal"));
                if (ordinal == 0) count = probe.count();
                result.reset();
                if (!correct || count == 0 || probe.outstanding() != 0) return false;
            }
            auto retry = invoke(lhs, rhs);
            if (!has_bool(retry.get(), expected)) return false;
        }
    }
    return true;
}

bool text_rendering_probe(bool allocation_failures) {
    const std::string long_name(128, 'x');
    const Value inputs[] = {
        Value(LmInt{12345}),
        parsed(long_name)
    };
    const std::string_view expected[] = {"12345", long_name};
    const auto matches = [](const AdtObj* result, std::string_view text) {
        const auto* field = result && result->constructor() == "Ok" ? result->field(0) : nullptr;
        return field && field->kind == ValueKind::Obj && field->obj &&
            field->obj->get_kind() == runtime::ObjectKind::String &&
            std::string_view(static_cast<const StringObj*>(field->obj)->c_str()) == text;
    };
    for (std::size_t i = 0; i < std::size(inputs); ++i) {
        if (!allocation_failures) {
            auto result = adopt_object(native_result(lmx_kernel_computer_algebra_to_text, inputs[i]));
            if (!matches(result.get(), expected[i])) return false;
            continue;
        }
        std::size_t count = 0;
        for (std::size_t ordinal = 0; ordinal <= count; ++ordinal) {
            runtime::MathScope invocation({}, {});
            {
                test::AllocationProbeScope probe(
                    ordinal == 0 ? std::numeric_limits<std::size_t>::max() : ordinal);
                auto result = adopt_object(native_result(lmx_kernel_computer_algebra_to_text, inputs[i]));
                const bool correct = ordinal == 0 ? matches(result.get(), expected[i])
                    : probe.failed() && (!result || has_error(result.get(), "AllocationFailure",
                        "lmx_kernel_computer_algebra_to_text"));
                if (ordinal == 0) count = probe.count();
                result.reset();
                if (!correct || count == 0 || probe.outstanding() != 0) return false;
            }
            auto retry = adopt_object(native_result(lmx_kernel_computer_algebra_to_text, inputs[i]));
            if (!matches(retry.get(), expected[i])) return false;
        }
    }
    return true;
}


const AdtObj* decomposition_value(const AdtObj* result, const char* type) {
    const auto* field = result && result->constructor() == "Ok"
                            ? result->field(0) : nullptr;
    const auto* value = field && field->kind == ValueKind::Obj && field->obj
                            ? static_cast<const AdtObj*>(field->obj) : nullptr;
    return value && value->type_name() == type ? value : nullptr;
}

const Value* decomposition_field(const AdtObj* value, std::size_t index, lmcas::ExpressionKind kind) {
    const auto* field = value ? value->field(index) : nullptr;
    return field && field->kind == ValueKind::Math &&
        field->math_val.kind() == kind ? field : nullptr;
}

bool eigen_equations(const AdtObj* result, const Value& input,
                     const std::span<const double> real,
                     const std::span<const double> imag) {
    const auto* value = decomposition_value(result, adt_type::EigenResult);
    const auto* values = decomposition_field(value, 0, lmcas::ExpressionKind::Vector);
    const auto* vectors = decomposition_field(value, 1, lmcas::ExpressionKind::Matrix);
    const auto n = input.math_val.shape()->rows;
    if (!values || !vectors || values->math_val.child_count() != n ||
        vectors->math_val.shape()->rows != n || vectors->math_val.shape()->cols != n)
        return false;
    for (std::size_t column = 0; column < n; ++column) {
        const Value lambda(kernel_take(values->math_val.child(column), "test.eigenvalue"));
        if (lambda.math_val.kind() != lmcas::ExpressionKind::Complex) return false;
        const auto re = element(lambda, 0);
        const auto im = element(lambda, 1);
        if (!std::isfinite(re) || !std::isfinite(im) ||
            std::abs(re - real[column]) > 1e-10 ||
            std::abs(im - imag[column]) > 1e-10) return false;
        double norm = 0.0;
        for (std::size_t row = 0; row < n; ++row) {
            const Value v(kernel_take(vectors->math_val.child(row * n + column), "test.eigenvector"));
            if (v.math_val.kind() != lmcas::ExpressionKind::Complex) return false;
            const auto vr = element(v, 0);
            const auto vi = element(v, 1);
            if (!std::isfinite(vr) || !std::isfinite(vi)) return false;
            norm = std::hypot(norm, std::hypot(vr, vi));
            double ar = 0.0;
            double ai = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                const Value entry(kernel_take(vectors->math_val.child(k * n + column), "test.eigenvector"));
                const auto coefficient = element(input, row * n + k);
                ar += coefficient * element(entry, 0);
                ai += coefficient * element(entry, 1);
            }
            if (!std::isfinite(ar) || !std::isfinite(ai) ||
                std::abs(ar - (re * vr - im * vi)) > 1e-10 ||
                std::abs(ai - (re * vi + im * vr)) > 1e-10) return false;
        }
        if (!std::isfinite(norm) || norm < 0.5) return false;
    }
    return true;
}

bool eigen_order_probe() {
    Value cycle = parsed("matrix(3,3,3,0,0,0,1,0,0,0,2)");
    Value complex = parsed("matrix(3,3,4,0,0,0,0,-1,0,1,0)");
    Value repeated = parsed("matrix(3,3,2,0,0,0,1,0,0,0,2)");
    const double cycle_real[] = {3.0, 1.0, 2.0};
    const double complex_real[] = {4.0, 0.0, 0.0};
    const double repeated_real[] = {2.0, 1.0, 2.0};
    const double zero_imag[] = {0.0, 0.0, 0.0};
    const double complex_imag[] = {0.0, 1.0, -1.0};
    auto cycle_result = adopt_object(native_result(lmx_kernel_linalg_numeric_eigendecomposition, cycle, false, true, 1000, 15));
    auto complex_result = adopt_object(native_result(lmx_kernel_linalg_numeric_eigendecomposition, complex, false, true, 1000, 15));
    auto repeated_result = adopt_object(native_result(lmx_kernel_linalg_numeric_eigendecomposition, repeated, false, true, 1000, 15));
    if (!eigen_equations(cycle_result.get(), cycle, cycle_real, zero_imag) ||
        !eigen_equations(complex_result.get(), complex, complex_real, complex_imag) ||
        !eigen_equations(repeated_result.get(), repeated, repeated_real, zero_imag))
        return false;

    return true;
}

bool svd_equations(const AdtObj* result, const Value& input) {
    const auto* value = decomposition_value(result, adt_type::SvdResult);
    const auto* u = decomposition_field(value, 0, lmcas::ExpressionKind::Matrix);
    const auto* s = decomposition_field(value, 1, lmcas::ExpressionKind::Vector);
    const auto* vt = decomposition_field(value, 2, lmcas::ExpressionKind::Matrix);
    const auto m = input.math_val.shape()->rows;
    const auto n = input.math_val.shape()->cols;
    if (!u || !s || !vt ||
        u->math_val.shape()->rows != m || u->math_val.shape()->cols != m ||
        vt->math_val.shape()->rows != n || vt->math_val.shape()->cols != n ||
        s->math_val.child_count() != std::min(m, n))
        return false;
    for (std::size_t k = 0; k < s->math_val.child_count(); ++k)
        if (element(*s, k) < 0 || (k && element(*s, k) > element(*s, k - 1))) return false;
    for (std::size_t row = 0; row < m; ++row)
        for (std::size_t column = 0; column < n; ++column) {
            double sum = 0.0;
            for (std::size_t k = 0; k < s->math_val.child_count(); ++k)
                sum += element(*u, row * m + k) * element(*s, k) * element(*vt, k * n + column);
            if (!std::isfinite(sum) ||
                std::abs(sum - element(input, row * n + column)) >
                    1e-10) return false;
        }
    return true;
}

bool decomposition_allocation_probe(bool allocation_failures) {
    Value input = parsed("matrix(3,3,3,0,0,0,1,0,0,0,2)");
    const double real[] = {3.0, 1.0, 2.0};
    const double imag[] = {0.0, 0.0, 0.0};
    for (const bool eigen : {true, false}) {
        const auto decompose = [&] {
            return adopt_object(eigen
                ? native_result(lmx_kernel_linalg_numeric_eigendecomposition, input, false, true, 1000, 15)
                : native_result(lmx_kernel_linalg_numeric_singular_value_decomposition, input, 1000, 15));
        };
        if (!allocation_failures) {
            auto result = decompose();
            if (!(eigen ? eigen_equations(result.get(), input, real, imag)
                        : svd_equations(result.get(), input))) return false;
            continue;
        }
        std::size_t count = 0;
        {
            runtime::MathScope invocation({}, {});
            test::AllocationProbeScope probe;
            auto result = decompose();
            test::allocation_probe_stop();
            const bool correct = eigen
                ? eigen_equations(result.get(), input, real, imag)
                : svd_equations(result.get(), input);
            count = probe.count();
            result.reset();
            if (!correct || count == 0 || probe.outstanding() != 0) {
                std::cerr << (eigen ? "eigen" : "svd") << " allocation baseline: correct="
                          << correct << ", allocations=" << count
                          << ", outstanding=" << probe.outstanding() << '\n';
                return false;
            }
        }
        for (std::size_t ordinal = 1; ordinal <= count; ++ordinal) {
            {
                runtime::MathScope scope({}, {});
                test::AllocationProbeScope probe(ordinal);
                auto result = decompose();
                test::allocation_probe_stop();
                const bool correct = result && result->constructor() == "Ok"
                    ? (eigen ? eigen_equations(result.get(), input, real, imag)
                             : svd_equations(result.get(), input))
                    : !result || has_error(result.get(), "AllocationFailure",
                                eigen ? "lmx_kernel_linalg_numeric_eigendecomposition"
                                      : "lmx_kernel_linalg_numeric_singular_value_decomposition");
                if (!correct && result) {
                    std::cerr << (eigen ? "eigen" : "svd") << " allocation " << ordinal
                              << ": " << result->constructor();
                    if (const auto* field = result->field(0))
                        std::cerr << ' ' << field->to_string();
                    std::cerr << '\n';
                }
                result.reset();
                if (!probe.failed() || !correct || probe.outstanding() != 0) {
                    std::cerr << (eigen ? "eigen" : "svd") << " allocation " << ordinal
                              << '/' << count << ": injected=" << probe.failed()
                              << ", correct=" << correct
                              << ", outstanding=" << probe.outstanding() << '\n';
                    return false;
                }
            }
        }
    }
    return true;
}


thread_local std::array<Value, 5> snapshot_callbacks;
thread_local Value* captured_argument = nullptr;
thread_local Value callback_matrix;
thread_local bool resize_callback_ok = false;
thread_local bool callback_failure = false;

LmValue* capture_vector_argument(const LmValue* value) noexcept try {
    if (callback_failure)
        throw runtime::VmFault(runtime::MathError{
            MathErrorCode::Cancelled, "callback.original", std::string(128, 'c')});
    const auto& argument = borrow_value(value);
    if (captured_argument) *captured_argument = argument;
    return owned_value(argument);
} catch (...) {
    return value_current_exception("capture_vector_argument");
}

LmValue* capture_scalar_argument(const LmValue* value) noexcept {
    return abi_value_call("capture_scalar_argument", [&] {
        if (captured_argument) *captured_argument = borrow_value(value);
        return Value(kernel_take(math_argument(value).child(0), "capture_scalar_argument"));
    });
}

LmValue* capture_matrix_argument(const LmValue* value) noexcept try {
    if (captured_argument) *captured_argument = borrow_value(value);
    return owned_value(callback_matrix);
} catch (...) {
    return value_current_exception("capture_matrix_argument");
}

bool callback_snapshots_probe() {
    auto& context = math_context();
    callback_matrix = parsed("matrix(2,2,1,0,0,1)");
    for (std::size_t kind = 0; kind != 5; ++kind) {
        Value saved;
        {
            NumericalCallbacks callbacks("callback.snapshot");
            auto vector = callbacks.vector(snapshot_callbacks[kind], kind == 2);
            auto objective = callbacks.objective(snapshot_callbacks[kind]);
            auto ode = callbacks.ode(snapshot_callbacks[kind], kind == 4);
            const auto run = [&](const std::vector<lmcas::Expression>& input) {
                if (kind == 1) {
                    auto result = objective(input, context);
                    callbacks.rethrow();
                    return result && lmcas::same_structure(result.value(), input[0]);
                }
                auto result = kind >= 3 ? ode(parsed("0").math_val, input, context)
                                        : vector(input, context);
                callbacks.rethrow();
                if (!result) return false;
                const auto expected = kind == 2 || kind == 4
                    ? expression_elements(borrow(callback_matrix), "test") : input;
                if (result.value().size() != expected.size()) return false;
                for (std::size_t i = 0; i != expected.size(); ++i)
                    if (!lmcas::same_structure(result.value()[i], expected[i])) return false;
                return true;
            };
            captured_argument = &saved;
            bool first = run({parsed("1").math_val, parsed("2").math_val});
            captured_argument = nullptr;
            if (!first || !saved.declared_type || saved != parsed("vector(1,2)")) return false;
            for (int value = 3; value != 6; ++value) {
                if (!run({Value(LmInt{value}).math_val, parsed("4").math_val}) ||
                    saved != parsed("vector(1,2)")) return false;
            }
            if (kind == 0) {
                for (std::size_t size : {3U, 2U, 3U}) {
                    std::vector<lmcas::Expression> input(size, parsed("7").math_val);
                    if (!run(input)) return false;
                }
            }
        }
        if (saved != parsed("vector(1,2)")) return false;
    }
    NumericalCallbacks failed("callback.snapshot");
    auto callback = failed.vector(snapshot_callbacks[0]);
    callback_failure = true;
    auto outcome = callback({parsed("1").math_val, parsed("2").math_val}, context);
    callback_failure = false;
    if (outcome) return false;
    try { failed.rethrow(); }
    catch (const runtime::VmFault& error) {
        callback_matrix = Value{};
        return error.math_error() && error.math_error()->code == MathErrorCode::Cancelled &&
            error.math_error()->operation == "callback.original" &&
            error.math_error()->message == std::string(128, 'c');
    }
    return false;
}

LmInt resized_callback_entry() noexcept {
    try {
        resize_callback_ok = callback_snapshots_probe();
        return resize_callback_ok ? 1 : 0;
    } catch (const std::exception& error) {
        captured_argument = nullptr;
        std::cerr << error.what() << '\n';
        return 0;
    }
}

bool resized_callback_probe() {
    const auto state = std::unique_ptr<LmState, decltype(&lmx_deleteState)>(
        lmx_newState(), &lmx_deleteState);
    auto* module = reinterpret_cast<runtime::CodeModuleObj*>(lmx_doString(
        state.get(), "func identity(value vector<num>) -> vector<num> { value }\n",
        "callback_resize.lm"));
    if (!module || module->funcs.empty()) {
        std::cerr << "resize callback fixture has "
                  << (module ? module->funcs.size() : 0) << " functions\n";
        return false;
    }
    const auto index = module->native_funcs.size();
    if (index > std::numeric_limits<std::uint16_t>::max() - 3) return false;
    static constexpr uint8_t integer_descriptor[] = {1, 1};
    static constexpr uint8_t scalar_descriptor[] = {1, 0};
    static constexpr uint8_t vector_descriptor[] = {
        7, 6, 0, 0, 0, 'v', 'e', 'c', 't', 'o', 'r',
        1, 0, 0, 0, 2, 0, 0, 0, 1, 0};
    static constexpr uint8_t matrix_descriptor[] = {
        7, 6, 0, 0, 0, 'm', 'a', 't', 'r', 'i', 'x',
        1, 0, 0, 0, 2, 0, 0, 0, 1, 0};
    const auto integer_contract = runtime::native_numeric_contract(
        integer_descriptor, sizeof(integer_descriptor));
    const auto scalar_contract = runtime::native_numeric_contract(
        scalar_descriptor, sizeof(scalar_descriptor));
    const auto vector_contract = runtime::native_numeric_contract(
        vector_descriptor, sizeof(vector_descriptor));
    const auto matrix_contract = runtime::native_numeric_contract(
        matrix_descriptor, sizeof(matrix_descriptor));
    Value untyped = parsed("vector(1,2)");
    try {
        runtime::require_numeric_contract(untyped, vector_contract);
        return false;
    } catch (const runtime::VmFault& error) {
        if (!error.math_error() || error.math_error()->code != MathErrorCode::DomainError ||
            error.math_error()->message != "missing declared generic identity") return false;
    }
    auto integer_vector_descriptor = std::to_array(vector_descriptor);
    integer_vector_descriptor.back() = 1;
    const auto integer_vector_contract = runtime::native_numeric_contract(
        integer_vector_descriptor.data(), integer_vector_descriptor.size());
    runtime::declare_value_type(untyped, integer_vector_contract);
    try {
        runtime::require_numeric_contract(untyped, vector_contract);
        return false;
    } catch (const runtime::VmFault& error) {
        if (!error.math_error() || error.math_error()->code != MathErrorCode::DomainError ||
            error.math_error()->message != "declared generic identity mismatch") return false;
    }
    module->native_funcs.emplace_back(
        reinterpret_cast<const void*>(&resized_callback_entry), 0, nullptr,
        runtime::NativeAbiKind::Int64, "resized_callback_entry",
        std::vector<runtime::NativeContract>{integer_contract});
    const runtime::NativeAbiKind vector_argument[] = {runtime::NativeAbiKind::Value};
    module->native_funcs.emplace_back(
        reinterpret_cast<const void*>(&capture_vector_argument), 1,
        vector_argument, runtime::NativeAbiKind::Value, "capture_vector_argument",
        std::vector<runtime::NativeContract>{vector_contract, vector_contract});
    module->native_funcs.emplace_back(
        reinterpret_cast<const void*>(&capture_scalar_argument), 1,
        vector_argument, runtime::NativeAbiKind::Value, "capture_scalar_argument",
        std::vector<runtime::NativeContract>{vector_contract, scalar_contract});
    module->native_funcs.emplace_back(
        reinterpret_cast<const void*>(&capture_matrix_argument), 1,
        vector_argument, runtime::NativeAbiKind::Value, "capture_matrix_argument",
        std::vector<runtime::NativeContract>{vector_contract, matrix_contract});
    // Registered addresses use first-class calls; CCall requires a loaded library.
    std::array<std::array<std::uint8_t, 16>, 5> callback_code{};
    std::vector<runtime::FuncObj> functions;
    functions.reserve(callback_code.size());
    const std::size_t native_offsets[] = {1, 2, 3, 1, 3};
    for (std::size_t i = 0; i < callback_code.size(); ++i) {
        const auto native_index = index + native_offsets[i];
        callback_code[i] = {
            static_cast<std::uint8_t>(runtime::Opcode::LGet), 255,
            static_cast<std::uint8_t>(i >= 3 ? 1 : 0), 0,
            static_cast<std::uint8_t>(runtime::Opcode::GetNativeFunc), 1,
            static_cast<std::uint8_t>(native_index),
            static_cast<std::uint8_t>(native_index >> 8U),
            static_cast<std::uint8_t>(runtime::Opcode::Call), 1, 1, 0,
            static_cast<std::uint8_t>(runtime::Opcode::Ret), 0, 0, 0};
        functions.emplace_back(module, callback_code[i].data(),
                               callback_code[i].size(), i >= 3 ? 2 : 1);
        snapshot_callbacks[i] = Value(&functions.back());
    }
    const std::uint8_t code[] = {
        static_cast<std::uint8_t>(runtime::Opcode::GetNativeFunc), 1,
        static_cast<std::uint8_t>(index),
        static_cast<std::uint8_t>(index >> 8U),
        static_cast<std::uint8_t>(runtime::Opcode::Call), 1, 0, 0,
        static_cast<std::uint8_t>(runtime::Opcode::Halt), 0, 0, 0};
    module->code = code;
    module->code_len = sizeof(code);
    runtime::LaminaVM vm(0, nullptr);
    resize_callback_ok = false;
    const auto status = vm.run(module);
    snapshot_callbacks.fill(Value{});
    return status == 0 && resize_callback_ok;
}

bool bind_native(runtime::CodeModuleObj& module, std::string_view name,
                 const void* address) {
    bool found = false;
    for (auto& native : module.native_funcs) {
        if (native.name == name) {
            native.addr = address;
            found = true;
        }
    }
    for (auto& imported : module.imports)
        found = bind_native(*imported, name, address) || found;
    return found;
}

bool accumulated_budget_probe() {
    const auto state = std::unique_ptr<LmState, decltype(&lmx_deleteState)>(
        lmx_newState(), &lmx_deleteState);
    auto* module = reinterpret_cast<runtime::CodeModuleObj*>(lmx_doString(
        state.get(), R"(
import std
import std.cas.raw
import std.integrate
import std.mathematics_error

func observe(error mathematics_error.MathError, expected mathematics_error.MathErrorCode) {
    if mathematics_error.code(error) != expected { raise("wrong error code") }
    if mathematics_error.operation(error) == "" { raise("missing error operation") }
    if mathematics_error.message(error) == "" { raise("missing error message") }
}
func square(x num) -> num { x * x }

match raw.parse("0^0") {
    Result.Ok(value) => match raw.evaluate_real(value, 30) {
        Result.Ok(_) => raise("missing domain error"),
        Result.Err(error) => observe(error, mathematics_error.DomainError)
    },
    Result.Err(error) => observe(error, mathematics_error.DomainError)
}
match raw.parse("(") {
    Result.Ok(_) => raise("missing parse error"),
    Result.Err(error) => observe(error, mathematics_error.ParseError)
}
let values = [41, 42]
if values[1] != 42 { raise("array indexing after error") }
std.printf("%d|%s\n", values[1], "alive")
let integral = integrate.adaptive(square, 0, 1, 1e-10, 1e-10, 20, 30)
let value = integrate.value(integral)
if value < 0.3333333333 or value > 0.3333333334 {
    raise("callback after error")
}
)", "accumulated_budget.lm"));
    if (!module) return false;
    // The test executable owns the VM TLS; do not call the shared library's copy.
    const std::pair<std::string_view, const void*> natives[] = {
        {"lmx_printf", reinterpret_cast<const void*>(&lmx_printf)},
        {"lmx_kernel_cas_parse", reinterpret_cast<const void*>(&lmx_kernel_cas_parse)},
        {"lmx_kernel_computer_algebra_evaluate_real",
            reinterpret_cast<const void*>(&lmx_kernel_computer_algebra_evaluate_real)},
        {"lmx_kernel_integration_adaptive",
            reinterpret_cast<const void*>(&lmx_kernel_integration_adaptive)},
        {"lmx_kernel_integration_value",
            reinterpret_cast<const void*>(&lmx_kernel_integration_value)}
    };
    for (const auto& [name, address] : natives)
        if (!bind_native(*module, name, address)) return false;
    runtime::MathScope scope({}, {});
    const StringObj symbol(std::string(4096, 'x'));
    for (int i = 0; i != 2442; ++i) {
        auto result = adopt_object(native_result(lmx_kernel_cas_parse, &symbol));
        const auto* value = result && result->constructor() == "Ok" ? result->field(0) : nullptr;
        if (!value || value->kind != ValueKind::Math ||
            value->math_val.kind() != lmcas::ExpressionKind::Symbol) return false;
    }
    const auto before = scope.context().steps_used();
    if (before <= 10'000'000) return false;
    runtime::LaminaVM vm(0, nullptr);
    return vm.run(module) == 0 && scope.context().steps_used() > before;
}

thread_local std::array<Value, 9> control_callbacks;
thread_local std::size_t objective_calls = 0;
thread_local std::size_t residual_calls = 0;
thread_local std::size_t jacobian_calls = 0;
thread_local std::size_t center_calls = 0;
thread_local bool controls_ok = false;

template <std::size_t Kind>
LmValue* control_callback(const LmValue* value) noexcept {
    return abi_value_call("control_callback", [&] {
        if (Kind < 2) return Value(LmInt{Kind == 0 ? 1 : 0});
        const Value x = Kind == 2 ? borrow_value(value)
            : Value(kernel_take(math_argument(value).child(0), "control_callback"));
        const auto add = [](const Value& a, const Value& b) {
            return runtime::numeric_binary(runtime::Opcode::IAdd, a, b);
        };
        const auto subtract = [](const Value& a, const Value& b) {
            return runtime::numeric_binary(runtime::Opcode::ISub, a, b);
        };
        const auto multiply = [](const Value& a, const Value& b) {
            return runtime::numeric_binary(runtime::Opcode::IMul, a, b);
        };
        Value output;
        if (Kind == 2) {
            const auto order = kernel_take(lmcas::numeric_compare(
                x.math_val, Value(1, 2).math_val, math_context()), "control_callback");
            if (order == 0 && ++center_calls == 11)
                throw runtime::VmFault(runtime::MathError{
                    MathErrorCode::Cancelled, "quadrature.center", "eleventh center sample"});
            return order < 0 ? subtract(Value(1, 2), x) : subtract(x, Value(1, 2));
        } else if (Kind == 3) {
            ++objective_calls;
            return multiply(Value(LmInt{1} << 51), multiply(x, x));
        } else if (Kind == 4) {
            output = multiply(Value(LmInt{1} << 52), x);
        } else if (Kind == 5) {
            ++residual_calls;
            output = add(add(Value(LmInt{1}), x),
                multiply(Value(LmInt{1'000'000'000'000'000'000}), multiply(x, x)));
        } else if (Kind == 6) {
            output = add(Value(LmInt{1}),
                multiply(Value(LmInt{2'000'000'000'000'000'000}), x));
        } else if (Kind == 7) {
            output = multiply(Value(LmInt{10}),
                subtract(subtract(x, Value(LmInt{1})), multiply(x, x)));
        } else if (Kind == 8) {
            ++jacobian_calls;
            output = multiply(Value(LmInt{10}),
                subtract(Value(LmInt{1}), multiply(Value(LmInt{2}), x)));
        }
        if (Kind == 6 || Kind == 8)
            return Value(kernel_take(lmcas::matrix(1, 1, {output.math_val}, math_context()),
                "control_callback"));
        else
            return Value(kernel_take(lmcas::vector({output.math_val}, math_context()),
                "control_callback"));
    });
}

bool quadrature_controls_probe() {
    const Value zero(LmInt{0}), one(LmInt{1}), tolerance = parsed("1e-10");
    const auto integral_is = [](const AdtObj* result, double expected) {
        const auto* value = decomposition_value(result, adt_type::IntegralResult);
        return value && value->field(0) && std::abs(real(*value->field(0)) - expected) < 1e-12 &&
            value->field(3) &&
            std::string_view(checked_object<StringObj>(borrow(*value->field(3)))->c_str()) == "ok";
    };
    auto adaptive = adopt_object(native_result(lmx_kernel_integration_adaptive,
        control_callbacks[0], zero, one, tolerance, zero, 65, 30));
    auto romberg = adopt_object(native_result(lmx_kernel_integration_romberg,
        control_callbacks[0], zero, one, tolerance, 31, 30));
    auto tanh_sinh = adopt_object(native_result(lmx_kernel_integration_tanh_sinh,
        control_callbacks[1], zero, one, tolerance, 1'000'001, 30));
    if (!integral_is(adaptive.get(), 1) || !integral_is(romberg.get(), 1) ||
        !integral_is(tanh_sinh.get(), 0)) return false;
    for (const LmInt count : {0, -1}) {
        auto bad_adaptive = adopt_object(native_result(lmx_kernel_integration_adaptive,
            control_callbacks[0], zero, one, tolerance, zero, count, 30));
        auto bad_romberg = adopt_object(native_result(lmx_kernel_integration_romberg,
            control_callbacks[0], zero, one, tolerance, count, 30));
        auto bad_tanh_sinh = adopt_object(native_result(lmx_kernel_integration_tanh_sinh,
            control_callbacks[1], zero, one, tolerance, count, 30));
        if (!has_error(bad_adaptive.get(), "InvalidArgument") ||
            !has_error(bad_romberg.get(), "InvalidArgument") ||
            !has_error(bad_tanh_sinh.get(), "InvalidArgument")) return false;
    }
    for (const LmInt order : {0, -1, 21}) {
        auto gaussian = adopt_object(native_result(lmx_kernel_integration_gauss_legendre,
            control_callbacks[0], zero, one, order, 30));
        if (!has_error(gaussian.get(), "InvalidArgument")) return false;
    }
    center_calls = 0;
    auto cancelled = adopt_object(native_result(lmx_kernel_integration_tanh_sinh,
        control_callbacks[2], zero, one, parsed("1e-30"), 20000, 30));
    return center_calls == 11 && has_error(cancelled.get(), "Cancelled",
        "quadrature.center", "eleventh center sample");
}

bool optimizer_controls_probe() {
    const Value zero(LmInt{0}), initial = parsed("vector(1)");
    const auto check = [](const AdtObj* result, bool converged, const char* status) {
        const auto* value = decomposition_value(result, adt_type::OptimizeResult);
        return value && value->field(0) && value->field(1) &&
            value->field(1)->kind == ValueKind::Bool && value->field(1)->bool_val == converged &&
            value->field(2) && real(*value->field(2)) == 1 && value->field(4) &&
            std::string_view(checked_object<StringObj>(borrow(*value->field(4)))->c_str()) == status;
    };
    for (const auto optimizer : {lmx_kernel_optimization_gradient_descent,
            lmx_kernel_optimization_limited_memory_broyden_fletcher_goldfarb_shanno}) {
        objective_calls = 0;
        auto result = adopt_object(native_result(optimizer,
            control_callbacks[3], control_callbacks[4], initial, zero, zero, 1, 80));
        if (!check(result.get(), true, "none") || objective_calls <= 53) {
            std::cerr << "minimizer calls=" << objective_calls;
            if (result && result->field(0)) std::cerr << ' ' << result->field(0)->to_string();
            std::cerr << '\n';
            return false;
        }
        const auto* output = decomposition_value(result.get(), adt_type::OptimizeResult);
        if (element(*output->field(0), 0) != 0 || real(*output->field(3)) != 0) return false;
    }
    residual_calls = 0;
    auto lm = adopt_object(native_result(lmx_kernel_optimization_levenberg_marquardt_with_jacobian,
        control_callbacks[5], control_callbacks[6], parsed("vector(0)"), zero, zero, 1, 80));
    if (!check(lm.get(), false, "max_iter") || residual_calls != 23) {
        std::cerr << "LM calls=" << residual_calls;
        if (lm && lm->field(0)) std::cerr << ' ' << lm->field(0)->to_string();
        std::cerr << '\n';
        return false;
    }
    const auto* output = decomposition_value(lm.get(), adt_type::OptimizeResult);
    return element(*output->field(0), 0) < 0 &&
        kernel_take(lmcas::numeric_compare(output->field(3)->math_val,
            zero.math_val, math_context()), "test.residual") > 0 &&
        kernel_take(lmcas::numeric_compare(output->field(3)->math_val,
            Value(LmInt{1}).math_val, math_context()), "test.residual") < 0;
}

bool ode_controls_probe() {
    const Value zero(LmInt{0}), one(LmInt{1});
    jacobian_calls = 0;
    auto result = adopt_object(native_result(
        lmx_kernel_ordinary_differential_equations_implicit_euler_with_jacobian,
        control_callbacks[7], control_callbacks[8], parsed("vector(1)"), zero, one,
        parsed("0.1"), parsed("1e-15"), zero, 1, 80));
    return jacobian_calls > 50 && jacobian_calls < 80 &&
        has_error(result.get(), "ConvergenceFailure",
            "lmx_kernel_ordinary_differential_equations_implicit_euler_with_jacobian",
            "max steps reached");
}

LmInt controls_entry() noexcept {
    try {
        const std::pair<const char*, bool (*)()> probes[] = {
            {"quadrature controls", quadrature_controls_probe},
            {"optimizer controls", optimizer_controls_probe},
            {"ODE controls", ode_controls_probe}
        };
        for (const auto& [name, run] : probes) {
            if (!run()) {
                std::cerr << name << " probe failed\n";
                return 0;
            }
        }
        controls_ok = true;
        return 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 0;
    }
}

bool numerical_controls_probe() {
    const auto state = std::unique_ptr<LmState, decltype(&lmx_deleteState)>(
        lmx_newState(), &lmx_deleteState);
    auto* module = reinterpret_cast<runtime::CodeModuleObj*>(lmx_doString(
        state.get(), "func identity(value num) -> num { value }\n", "numerical_controls.lm"));
    if (!module) return false;
    const auto index = module->native_funcs.size();
    if (index > std::numeric_limits<std::uint16_t>::max() - control_callbacks.size()) return false;
    static constexpr uint8_t integer_descriptor[] = {1, 1};
    static constexpr uint8_t scalar_descriptor[] = {1, 0};
    static constexpr uint8_t vector_descriptor[] = {
        7, 6, 0, 0, 0, 'v', 'e', 'c', 't', 'o', 'r',
        1, 0, 0, 0, 2, 0, 0, 0, 1, 0};
    static constexpr uint8_t matrix_descriptor[] = {
        7, 6, 0, 0, 0, 'm', 'a', 't', 'r', 'i', 'x',
        1, 0, 0, 0, 2, 0, 0, 0, 1, 0};
    const auto integer_contract = runtime::native_numeric_contract(
        integer_descriptor, sizeof(integer_descriptor));
    const auto scalar_contract = runtime::native_numeric_contract(
        scalar_descriptor, sizeof(scalar_descriptor));
    const auto vector_contract = runtime::native_numeric_contract(
        vector_descriptor, sizeof(vector_descriptor));
    const auto matrix_contract = runtime::native_numeric_contract(
        matrix_descriptor, sizeof(matrix_descriptor));
    module->native_funcs.emplace_back(
        reinterpret_cast<const void*>(&controls_entry), 0, nullptr,
        runtime::NativeAbiKind::Int64, "controls_entry",
        std::vector<runtime::NativeContract>{integer_contract});
    const auto callbacks = std::to_array<decltype(&control_callback<0>)>({
        &control_callback<0>, &control_callback<1>, &control_callback<2>,
        &control_callback<3>, &control_callback<4>, &control_callback<5>,
        &control_callback<6>, &control_callback<7>, &control_callback<8>});
    const runtime::NativeAbiKind argument[] = {runtime::NativeAbiKind::Value};
    std::array<std::array<std::uint8_t, 16>, 9> callback_code{};
    std::vector<runtime::FuncObj> functions;
    functions.reserve(callback_code.size());
    for (std::size_t i = 0; i != callbacks.size(); ++i) {
        module->native_funcs.emplace_back(reinterpret_cast<const void*>(callbacks[i]),
            1, argument, runtime::NativeAbiKind::Value, "control_callback",
            std::vector<runtime::NativeContract>{
                i < 3 ? scalar_contract : vector_contract,
                i < 4 ? scalar_contract : i == 6 || i == 8 ? matrix_contract : vector_contract});
        const auto native_index = index + i + 1;
        callback_code[i] = {
            static_cast<std::uint8_t>(runtime::Opcode::LGet), 255,
            static_cast<std::uint8_t>(i >= 7 ? 1 : 0), 0,
            static_cast<std::uint8_t>(runtime::Opcode::GetNativeFunc), 1,
            static_cast<std::uint8_t>(native_index),
            static_cast<std::uint8_t>(native_index >> 8U),
            static_cast<std::uint8_t>(runtime::Opcode::Call), 1, 1, 0,
            static_cast<std::uint8_t>(runtime::Opcode::Ret), 0, 0, 0};
        functions.emplace_back(module, callback_code[i].data(),
            callback_code[i].size(), i >= 7 ? 2 : 1);
        control_callbacks[i] = Value(&functions.back());
    }
    const std::uint8_t code[] = {
        static_cast<std::uint8_t>(runtime::Opcode::GetNativeFunc), 1,
        static_cast<std::uint8_t>(index), static_cast<std::uint8_t>(index >> 8U),
        static_cast<std::uint8_t>(runtime::Opcode::Call), 1, 0, 0,
        static_cast<std::uint8_t>(runtime::Opcode::Halt), 0, 0, 0};
    module->code = code;
    module->code_len = sizeof(code);
    controls_ok = false;
    runtime::LaminaVM vm(0, nullptr);
    const auto status = vm.run(module);
    control_callbacks.fill(Value{});
    return status == 0 && controls_ok;
}

bool copied_inputs_probe() {
    Value input = parsed("vector(1,2,3,4)");
    auto rng = make_owned_object<runtime::RandomObj>(kernel_take(
        lmcas::random::Generator::create(12345, math_context()), "test.random"));
    auto result = adopt_object(native_result(lmx_kernel_random_shuffle, rng.get(), input));
    const auto* field = result && result->constructor() == "Ok" ? result->field(0) : nullptr;
    if (!field || field->kind != ValueKind::Math || field->math_val.child_count() != 4 ||
        input != parsed("vector(1,2,3,4)")) return false;
    std::array<double, 4> sorted{};
    for (std::size_t i = 0; i != sorted.size(); ++i) sorted[i] = element(*field, i);
    std::ranges::sort(sorted);
    return sorted == std::array<double, 4>{1, 2, 3, 4};
}

bool real_math_probe() {
    runtime::MathScope scope({}, {});
    Value eight(LmInt{8}), three(LmInt{3}), four(LmInt{4});
    Value symbol = parsed("x");
    Value invalid(new runtime::MathErrorObj({MathErrorCode::ParseError,
        "parse_expr", "bad expression"}), ValueKind::MathError);

    auto log_value = adopt_object(native_result(lmx_kernel_math_log2, eight));
    auto exp_value = adopt_object(native_result(lmx_kernel_math_exp2, three));
    auto hypot_value = adopt_object(native_result(lmx_kernel_math_hypot, three, four));
    auto log_unbound = adopt_object(native_result(lmx_kernel_math_log2, symbol));
    auto exp_unbound = adopt_object(native_result(lmx_kernel_math_exp2, symbol));
    auto hypot_unbound = adopt_object(native_result(lmx_kernel_math_hypot, three, symbol));
    auto log_invalid = adopt_object(native_result(lmx_kernel_math_log2, invalid));
    auto exp_invalid = adopt_object(native_result(lmx_kernel_math_exp2, invalid));
    auto hypot_invalid = adopt_object(native_result(lmx_kernel_math_hypot, invalid, four));

    return has_number(log_value.get(), 3.0) &&
           has_number(exp_value.get(), 8.0) &&
           has_number(hypot_value.get(), 5.0) &&
           has_bound_number(log_unbound.get(), 8, 3.0) &&
           has_bound_number(exp_unbound.get(), 3, 8.0) &&
           has_error(hypot_unbound.get(), "Inconclusive") &&
           has_error(log_invalid.get(), "ParseError", "parse_expr") &&
           has_error(exp_invalid.get(), "ParseError", "parse_expr") &&
           has_error(hypot_invalid.get(), "ParseError", "parse_expr");
}

const runtime::TupleObj* result_tuple(const AdtObj* result,
                                      std::size_t size) {
    const auto* field = result && result->type_name() == "Result" &&
                                 result->constructor() == "Ok"
                            ? result->field(0) : nullptr;
    if (!field || field->kind != ValueKind::Tuple || !field->obj ||
        field->obj->get_kind() != runtime::ObjectKind::Tuple) return nullptr;
    const auto* tuple = static_cast<const runtime::TupleObj*>(field->obj);
    return tuple->size() == size ? tuple : nullptr;
}

bool quadrature_tuple(const AdtObj* result) {
    const auto* tuple = result_tuple(result, 2);
    if (!tuple) return false;
    const auto& value = tuple->get(0);
    const auto& error = tuple->get(1);
    return value.kind == ValueKind::Math && error.kind == ValueKind::Math &&
           std::isfinite(real(value)) && std::isfinite(real(error)) &&
           std::abs(real(value) - 1.0 / 3.0) < 1e-12 &&
           real(error) >= 0.0 && real(error) < 1e-12;
}

bool quadrature_tuple_probe() {
    const StringObj x_name("x");
    Value expression = parsed("x^2"), variable = parsed("x");
    Value lower(LmInt{0}), upper(LmInt{1});
    Value tolerance = parsed("1e-10");
    for (const bool symbol : {false, true}) {
        auto simpson = adopt_object(symbol
            ? native_result(lmx_kernel_computer_algebra_integrate_simpson_by_symbol, expression, variable, lower, upper, 8, 15)
            : native_result(lmx_kernel_computer_algebra_integrate_simpson_by_name, expression, &x_name, lower, upper, 8, 15));
        auto gaussian = adopt_object(symbol
            ? native_result(lmx_kernel_computer_algebra_integrate_gaussian_by_symbol, expression, variable, lower, upper, 3, 15)
            : native_result(lmx_kernel_computer_algebra_integrate_gaussian_by_name, expression, &x_name, lower, upper, 3, 15));
        auto adaptive = adopt_object(symbol
            ? native_result(lmx_kernel_computer_algebra_integrate_adaptive_by_symbol, expression, variable, lower, upper, tolerance, 12, 15)
            : native_result(lmx_kernel_computer_algebra_integrate_adaptive_by_name, expression, &x_name, lower, upper, tolerance, 12, 15));
        if (!quadrature_tuple(simpson.get()) ||
            !quadrature_tuple(gaussian.get()) ||
            !quadrature_tuple(adaptive.get())) return false;
    }
    Value fourth_power = parsed("x^4");
    auto simpson = adopt_object(native_result(lmx_kernel_computer_algebra_integrate_simpson_by_name, fourth_power, &x_name, lower, upper, 4, 15));
    const auto* simpson_tuple = result_tuple(simpson.get(), 2);
    auto gaussian = adopt_object(native_result(lmx_kernel_computer_algebra_integrate_gaussian_by_name, expression, &x_name, lower, upper, 1, 15));
    const auto* gaussian_tuple = result_tuple(gaussian.get(), 2);
    if (!simpson_tuple || !gaussian_tuple ||
        simpson_tuple->get(0).kind != ValueKind::Math ||
        simpson_tuple->get(1).kind != ValueKind::Math ||
        gaussian_tuple->get(0).kind != ValueKind::Math ||
        gaussian_tuple->get(1).kind != ValueKind::Math ||
        std::abs(real(simpson_tuple->get(0)) - 0.2) > 1e-12 ||
        std::abs(real(simpson_tuple->get(1)) - 1.0 / 30720.0) > 1e-12 ||
        std::abs(real(gaussian_tuple->get(0)) - 0.25) > 1e-12 ||
        std::abs(real(gaussian_tuple->get(1)) - 1.0 / 12.0) > 1e-12)
        return false;
    return true;
}

bool expression_value(const Value& value, const lmcas::Expression& expected) {
    if (value.kind != ValueKind::Math) return false;
    auto proof = lmcas::semantics::equivalent(value.math_val, expected, math_context());
    return proof && proof.value().verdict() == lmcas::semantics::Verdict::Proven;
}

bool condition_samples_match(const ArrayObj& conditions, const Value& expected) {
    using lmcas::semantics::Property;
    const std::pair<std::string_view, Property> properties[] = {
        {"Defined", Property::Defined}, {"Real", Property::Real},
        {"Integer", Property::Integer}, {"Nonzero", Property::Nonzero},
        {"Positive", Property::Positive}, {"Nonnegative", Property::Nonnegative},
        {"ExtendedReal", Property::ExtendedReal}, {"Finite", Property::Finite},
        {"PrincipalLogInterior", Property::PrincipalLogInterior}};
    for (const int a : {-1, 0, 1}) {
        for (const int s : {-1, 0, 1}) {
            const std::vector<lmcas::Rule> substitutions{
                kernel_take(lmcas::rule(parsed("a").math_val, Value(LmInt{a}).math_val, math_context()), "test"),
                kernel_take(lmcas::rule(parsed("s").math_val, Value(LmInt{s}).math_val, math_context()), "test")};
            bool actual = true;
            for (const auto& condition : conditions.values()) {
                auto* record = checked_object<AdtObj>(borrow(condition));
                if (record->type_name() != adt_type::Condition || !record->field(2)) return false;
                const auto* name = checked_object<StringObj>(borrow(*record->field(1)));
                const auto property = std::find_if(std::begin(properties), std::end(properties),
                    [&](const auto& item) { return item.first == name->c_str(); });
                if (property == std::end(properties) || record->field(2)->kind != ValueKind::Bool) return false;
                auto subject = kernel_take(lmcas::substitute(record->field(0)->math_val,
                    substitutions, math_context()), "test");
                auto proof = kernel_take(lmcas::semantics::query(subject, property->second, math_context()), "test");
                if (proof.verdict() == lmcas::semantics::Verdict::Undetermined) return false;
                actual = actual && ((proof.verdict() == lmcas::semantics::Verdict::Proven) == record->field(2)->bool_val);
            }
            auto target = kernel_take(lmcas::substitute(expected.math_val, substitutions, math_context()), "test");
            if (actual != runtime::condition_value(Value(target))) return false;
        }
    }
    return true;
}

bool transform_tuple(const AdtObj* result, const Value& expression,
                     const Value* condition, const Value* roc) {
    const auto* tuple = result_tuple(result, 3);
    if (!tuple || !expression_value(tuple->get(0), expression.math_val)) return false;
    for (const auto index : {1, 2}) {
        const auto* array = checked_object<ArrayObj>(borrow(tuple->get(index)));
        const auto* expected = index == 1 ? condition : roc;
        if (!expected) {
            if (array->len() != 0) return false;
        } else if (!array->len() || !condition_samples_match(*array, *expected)) return false;
    }
    return true;
}

Value positive(std::string_view variable) {
    return runtime::numeric_binary(runtime::Opcode::ICmpGt, parsed(variable), Value(LmInt{0}));
}

bool transform_tuple_probe() {
    const StringObj t_name("t"), s_name("s"), omega_name("omega");
    Value one(LmInt{1}), t = parsed("t"), s = parsed("s");
    const auto reciprocal = parsed("1/s");
    const auto roc = positive("s");
    auto names = adopt_object(native_result(lmx_kernel_computer_algebra_integral_transforms_laplace_by_names, one, &t_name, &s_name));
    auto symbols = adopt_object(native_result(lmx_kernel_computer_algebra_integral_transforms_laplace_by_symbols, one, t, s));
    if (!transform_tuple(names.get(), reciprocal, nullptr, &roc) ||
        !transform_tuple(symbols.get(), reciprocal, nullptr, &roc)) return false;

    auto assumptions = kernel_take(lmcas::Assumptions::create({
        {parsed("a").math_val, lmcas::semantics::Property::Real},
        {t.math_val, lmcas::semantics::Property::Real}}, math_context()), "test");
    runtime::MathScope scope({}, {}, assumptions);
    Value input = parsed("3*exp(-2*a*abs(t))");
    auto fourier = adopt_object(native_result(lmx_kernel_computer_algebra_integral_transforms_fourier_by_names,
        input, &t_name, &omega_name));
    const auto expected = parsed("12*a/(4*a^2+omega^2)");
    const auto condition = positive("a");
    const auto* tuple = result_tuple(fourier.get(), 3);
    const auto omega = parsed("omega");
    const std::vector<lmcas::semantics::Condition> region{
        {omega.math_val, lmcas::semantics::Property::Real}};
    const auto expected_region = conditions_value(region);
    if (!tuple || tuple->get(2) != expected_region) return false;
    const auto* conditions = checked_object<ArrayObj>(borrow(tuple->get(1)));
    if (conditions->len() != 1 || !condition_samples_match(*conditions, condition)) return false;
    // Compare on the transform's domain: positive decay and real frequency.
    auto comparison = kernel_take(lmcas::Assumptions::create({
        {parsed("a").math_val, lmcas::semantics::Property::Positive},
        {omega.math_val, lmcas::semantics::Property::Real}}, math_context()), "test");
    runtime::MathScope comparison_scope({}, {}, comparison);
    return expression_value(tuple->get(0), expected.math_val);
}

bool tuple_allocation_probe() {
    const StringObj x_name("x"), t_name("t"), s_name("s"), omega_name("omega");
    Value expression = parsed("x^2"), lower(LmInt{0}), upper(LmInt{1});
    Value tolerance = parsed("1e-10"), one(LmInt{1});
    auto assumptions = kernel_take(lmcas::Assumptions::create({
        {parsed("a").math_val, lmcas::semantics::Property::Real},
        {parsed("t").math_val, lmcas::semantics::Property::Real}}, math_context()), "test");
    runtime::MathScope scope({}, {}, assumptions);
    Value fourier = parsed("3*exp(-2*a*abs(t))");
    for (int operation = 0; operation != 5; ++operation) {
        const auto invoke = [&]() -> AdtObj* {
            switch (operation) {
            case 0: return native_result(lmx_kernel_computer_algebra_integrate_simpson_by_name, expression, &x_name, lower, upper, 8, 15);
            case 1: return native_result(lmx_kernel_computer_algebra_integrate_gaussian_by_name, expression, &x_name, lower, upper, 3, 15);
            case 2: return native_result(lmx_kernel_computer_algebra_integrate_adaptive_by_name, expression, &x_name, lower, upper, tolerance, 12, 15);
            case 3: return native_result(lmx_kernel_computer_algebra_integral_transforms_laplace_by_names, one, &t_name, &s_name);
            default: return native_result(lmx_kernel_computer_algebra_integral_transforms_fourier_by_names, fourier, &t_name, &omega_name);
            }
        };
        std::size_t count = 0;
        for (std::size_t ordinal = 0; ordinal <= count; ++ordinal) {
            runtime::MathScope invocation({}, {}, assumptions);
            test::AllocationProbeScope probe(ordinal == 0 ? std::numeric_limits<std::size_t>::max() : ordinal);
            auto result = adopt_object(invoke());
            test::allocation_probe_stop();
            const bool correct = ordinal == 0
                ? result_tuple(result.get(), operation < 3 ? 2 : 3) != nullptr
                : probe.failed() && (!result || has_error(result.get(), "AllocationFailure"));
            if (ordinal == 0) count = probe.count();
            result.reset();
            if (!correct || count == 0 || probe.outstanding() != 0) return false;
        }
    }
    return true;
}

bool real_evaluation_probe() {
    constexpr const char* operation = "lmx_kernel_computer_algebra_evaluate_real_with_assumptions";
    auto snapshot = kernel_take(lmcas::Assumptions::empty(math_context()), "test.assumptions");
    auto assumptions = make_owned_object<runtime::AssumptionsObj>(snapshot);
    const Value request = parsed("derivative(\"real\",q,2,abs(q))");
    const auto* outer = &math_context();
    auto result = adopt_object(native_result(
        lmx_kernel_computer_algebra_evaluate_real_with_assumptions, assumptions.get(), request));
    if (!result || result->constructor() != "Ok" || !result->field(0)) return false;
    const auto* value = checked_object<AdtObj>(borrow(*result->field(0)));
    if (value->type_name() != adt_type::ExpressionResult || value->constructor() != "Value" ||
        !value->field(0) || !expression_value(*value->field(0), Value(LmInt{1}).math_val) ||
        assumptions->snapshot() != snapshot || &math_context() != outer) return false;

    auto null_context = adopt_object(native_result(
        lmx_kernel_computer_algebra_evaluate_real_with_assumptions, nullptr, request));
    auto null_expression = adopt_object(native_result(
        lmx_kernel_computer_algebra_evaluate_real_with_assumptions, assumptions.get(), nullptr));
    auto wrong_context = adopt_object(native_result(
        lmx_kernel_computer_algebra_evaluate_real_with_assumptions, Value(LmInt{1}), request));
    auto wrong_expression = adopt_object(native_result(
        lmx_kernel_computer_algebra_evaluate_real_with_assumptions, assumptions.get(), Value(false)));
    auto complex = adopt_object(native_result(
        lmx_kernel_computer_algebra_evaluate_real_with_assumptions, assumptions.get(),
        parsed("derivative(\"complex\",q,2,q^2)")));
    if (!has_error(null_context.get(), "InvalidArgument") ||
        !has_error(null_expression.get(), "InvalidArgument") ||
        !has_error(wrong_context.get(), "DomainError") ||
        !has_error(wrong_expression.get(), "DomainError") ||
        !has_error(complex.get(), "InvalidArgument", operation)) return false;
    {
        lmcas::Budget budget;
        budget.max_steps = 0;
        runtime::MathScope limited(budget, {});
        auto exhausted = adopt_object(native_result(
            lmx_kernel_computer_algebra_evaluate_real_with_assumptions, assumptions.get(), request));
        if (!has_error(exhausted.get(), "ResourceLimit", operation)) return false;
    }
    {
        runtime::MathScope cancelled({}, {});
        cancelled.context().cancel();
        auto stopped = adopt_object(native_result(
            lmx_kernel_computer_algebra_evaluate_real_with_assumptions, assumptions.get(), request));
        if (!has_error(stopped.get(), "Cancelled", operation)) return false;
    }
    return assumptions->snapshot() == snapshot && &math_context() == outer;
}

bool numeric_status_probe() {
    const std::pair<lmcas::ErrorCode, const char*> codes[] = {
        {lmcas::ErrorCode::Domain, "DomainError"},
        {lmcas::ErrorCode::NumericalRange, "NumericalRange"},
        {lmcas::ErrorCode::AllocationFailure, "AllocationFailure"},
        {lmcas::ErrorCode::ResourceLimit, "ResourceLimit"},
        {lmcas::ErrorCode::Cancelled, "Cancelled"},
        {lmcas::ErrorCode::ConflictingRules, "ConflictingRules"},
        {lmcas::ErrorCode::InvalidPatternVariables, "InvalidPatternVariables"}};
    for (const auto& [code, name] : codes) {
        auto result = adopt_object(result_error(lmcas::Failure{code, "original failure"}, "original.operation"));
        if (!has_error(result.get(), name, "original.operation", "original failure")) return false;
    }
    return true;
}

bool numeric_root_probe() {
    const auto root = [](Value number) {
        return take_object_value(make_owned_object<AdtObj>(adt_type::RootResult, "RootResult",
            std::vector<Value>{Value(true), Value(LmInt{1}), std::move(number)}));
    };
    for (const Value& number : {Value(LmInt{1}), Value(1, 2), Value(-0.0), parsed("x"), parsed("complex(1,1)")}) {
        Value owner = root(number);
        Value extracted = take_value(native_call(lmx_kernel_nonlinear_equations_root, owner));
        owner = Value{};
        if (extracted != number) return false;
    }
    const Value failure(new runtime::MathErrorObj({MathErrorCode::DomainError,
        "root.expression", "invalid root"}), ValueKind::MathError);
    Value owner = root(failure);
    const Handle extracted(native_call(lmx_kernel_nonlinear_equations_root, owner), lmx_valueRelease);
    if (!extracted) return false;
    const auto& failure_value = borrow_value(extracted.get());
    if (failure_value.kind != ValueKind::MathError ||
        static_cast<runtime::MathErrorObj*>(failure_value.obj)->error().operation != "root.expression" ||
        static_cast<runtime::MathErrorObj*>(failure_value.obj)->error().code != MathErrorCode::DomainError ||
        static_cast<runtime::MathErrorObj*>(failure_value.obj)->error().message != "invalid root") return false;
    const Value missing = take_object_value(make_owned_object<AdtObj>(
        adt_type::RootResult, "RootResult", std::vector<Value>{}));
    const Value scalar(LmInt{1});
    const std::pair<const Value*, MathErrorCode> invalid[] = {
        {nullptr, MathErrorCode::InvalidArgument},
        {&missing, MathErrorCode::InvalidArgument},
        {&scalar, MathErrorCode::DomainError}
    };
    for (const auto& [input, expected] : invalid) {
        const Handle output(lmx_kernel_nonlinear_equations_root(input ? borrow(*input) : nullptr), lmx_valueRelease);
        if (!output) return false;
        const auto& value = borrow_value(output.get());
        if (value.kind != ValueKind::MathError ||
            static_cast<runtime::MathErrorObj*>(value.obj)->error().code != expected) return false;
    }
    return true;
}

bool lifecycle_failure_probe() {
    const StringObj x_name("x");
    Value expression = parsed("x"), lower(LmInt{0}), upper(LmInt{1});
    std::array<bool, 2> correct{};
    std::array<std::thread, 2> workers;
    for (std::size_t index = 0; index != workers.size(); ++index) {
        workers[index] = std::thread([&, index] {
            try {
                {
                    runtime::MathScope cancelled({}, {});
                    std::thread cancel([&] { cancelled.context().cancel(); });
                    cancel.join();
                    auto result = adopt_object(native_result(lmx_kernel_computer_algebra_integrate_simpson_by_name,
                        expression, &x_name, lower, upper, 10, 15));
                    if (!has_error(result.get(), "Cancelled")) return;
                }
                {
                    lmcas::Budget budget;
                    budget.max_steps = 0;
                    runtime::MathScope limited(budget, {});
                    auto result = adopt_object(native_result(lmx_kernel_computer_algebra_integrate_simpson_by_name,
                        expression, &x_name, lower, upper, 10, 15));
                    if (!has_error(result.get(), "ResourceLimit")) return;
                }
                {
                    runtime::MathScope scope({}, {});
                    const auto* outer = &scope.context();
                    { runtime::MathScope nested; if (&nested.context() != outer) return; }
                    auto result = adopt_object(native_result(lmx_kernel_computer_algebra_integrate_simpson_by_name,
                        expression, &x_name, lower, upper, 10, 15));
                    const auto* tuple = result_tuple(result.get(), 2);
                    correct[index] = tuple && std::abs(real(tuple->get(0)) - 0.5) < 1e-12;
                }
            } catch (...) {}
        });
    }
    for (auto& worker : workers) worker.join();
    return correct[0] && correct[1];
}

bool metadata_probe(bool allocation_failures) {
    Value vector = parsed("vector(1,2,3)");
    Value matrix = parsed("matrix(2,3,0,0,4,0,0,0)");
    auto sparse_data = kernel_take(lmcas::sparse::from_dense(
        matrix.math_val, parsed("0").math_val, math_context()), "test.sparse");
    if (!sparse_data) return false;
    Value sparse(new runtime::SparseMatrixObj(std::move(*sparse_data)), ValueKind::Sparse);
    std::string key(64, 'k');
    key[32] = '\0';
    const StringObj key_text(key), missing(key.substr(0, 32));
    Value table(new runtime::TableObj({{key, Value(LmInt{7})}}), ValueKind::Table);
    Value complex = parsed("complex(3,4)");
    if (native_real(lmx_kernel_complex_numbers_real_part, complex) != 3 ||
        native_real(lmx_kernel_complex_numbers_imaginary_part, complex) != 4 ||
        native_real(lmx_kernel_linear_algebra_vector_size, vector) != 3 ||
        native_real(lmx_kernel_linear_algebra_row_count, matrix) != 2 ||
        native_real(lmx_kernel_linear_algebra_column_count, matrix) != 3 ||
        native_real(lmx_kernel_sparse_linear_algebra_row_count, sparse) != 2 ||
        native_real(lmx_kernel_sparse_linear_algebra_column_count, sparse) != 3 ||
        native_real(lmx_kernel_sparse_linear_algebra_nonzero_count, sparse) != 1 ||
        native_real(lmx_kernel_computer_algebra_table_size, table) != 1) return false;
    Value iterative = take_object_value(make_owned_object<AdtObj>(
        adt_type::IterativeResult, "IterativeResult", std::vector<Value>{
            vector, Value(true), Value(LmInt{1}), Value(1.0), Value(0.0)}));
    auto converged = adopt_object(native_result(
        lmx_kernel_sparse_linear_algebra_iterative_converged, iterative));
    const auto* convergence = converged && converged->constructor() == "Ok" ? converged->field(0) : nullptr;
    if (!convergence || convergence->kind != ValueKind::Bool || !convergence->bool_val) return false;
    for (bool present : {true, false}) {
        auto result = adopt_object(native_result(lmx_kernel_computer_algebra_table_has,
            table, present ? &key_text : &missing));
        const auto* field = result && result->constructor() == "Ok" ? result->field(0) : nullptr;
        if (!field || field->kind != ValueKind::Bool || field->bool_val != present) return false;
    }
    Value integral = take_object_value(make_owned_object<AdtObj>(
        adt_type::IntegralResult, "IntegralResult", std::vector<Value>{
            Value(-0.0), Value(0.0), Value(LmInt{1}),
            take_object_value(make_owned_object<StringObj>("ok"))}));
    const std::string unit = "m/m*m/m*m/m*m/m*m/m*m/m*m/m*m/m";
    Value quantity(kernel_take(lmcas::units::display_quantity(
        Value(-0.0).math_val, unit, math_context()), "test.quantity"));
    auto integral_value = take_value(native_call(lmx_kernel_integration_value, integral));
    auto status = adopt_object(lmx_kernel_integration_status(borrow(integral)));
    if (!std::signbit(real(integral_value)) ||
        !status || std::string_view(status->c_str()) != "ok" ||
        !std::signbit(native_real(lmx_kernel_units_strip, quantity))) return false;
    if (status.get() != static_cast<AdtObj*>(integral.obj)->field(3)->obj ||
        lmx_kernel_integration_status(nullptr)) return false;
    Value invalid_integral = take_object_value(make_owned_object<AdtObj>(
        adt_type::IntegralResult, "IntegralResult", std::vector<Value>{}));
    if (allocation_failures) {
        {
            test::AllocationProbeScope probe(1);
            auto retained = adopt_object(lmx_kernel_integration_status(borrow(integral)));
            test::allocation_probe_stop();
            if (!retained || retained.get() != status.get() ||
                probe.count() != 0 || probe.failed() || probe.outstanding() != 0) return false;
        }
        for (const bool quantity_text : {false, true}) {
            std::size_t count = 0;
            for (std::size_t ordinal = 0; ordinal <= count; ++ordinal) {
                runtime::MathScope invocation({}, {});
                test::AllocationProbeScope probe(
                    ordinal == 0 ? std::numeric_limits<std::size_t>::max() : ordinal);
                Value output;
                if (quantity_text) {
                    auto* handle = native_call(lmx_kernel_units_unit, quantity);
                    if (handle) output = take_value(handle);
                } else {
                    auto text = adopt_object(lmx_kernel_integration_status(borrow(invalid_integral)));
                    if (text) output = take_object_value(std::move(text));
                }
                test::allocation_probe_stop();
                bool correct = false;
                if (ordinal == 0) {
                    const Value* text = &output;
                    if (quantity_text) {
                        const auto* result = checked_object<AdtObj>(borrow(output));
                        text = result->constructor() == "Ok" ? result->field(0) : nullptr;
                    }
                    correct = text && std::string_view(checked_object<StringObj>(borrow(*text))->c_str()) ==
                        (quantity_text ? std::string_view(unit) : std::string_view("invalid"));
                    count = probe.count();
                } else if (probe.failed()) {
                    if (output.kind == ValueKind::Null) correct = true;
                    else if (quantity_text)
                        correct = has_error(checked_object<AdtObj>(borrow(output)), "AllocationFailure");
                }
                output = Value{};
                if (!correct || count == 0 || probe.outstanding() != 0) return false;
            }
        }
    }
    integral = Value{};
    if (std::string_view(status->c_str()) != "ok") return false;
    auto label = adopt_object(native_result(lmx_kernel_units_unit, quantity));
    quantity = Value{};
    const auto* field = label && label->constructor() == "Ok" ? label->field(0) : nullptr;
    return field && std::string_view(checked_object<StringObj>(borrow(*field))->c_str()) == unit;
}

} // namespace

extern "C" int lmx_test_c_abi_exception_boundaries(bool allocation_failures) noexcept {
    int stage = 0;
    try {
        if (allocation_failures) {
            const std::pair<int, bool (*)()> probes[] = {
                {19, [] { return metadata_probe(true); }},
                {16, [] { return structural_comparison_probe(true); }},
                {17, [] { return text_rendering_probe(true); }},
                {6, [] { return decomposition_allocation_probe(true); }},
                {13, tuple_allocation_probe}
            };
            for (const auto& [code, run] : probes) {
                stage = code;
                runtime::MathScope scope({}, {});
                if (!run()) return code;
            }
            return 0;
        }
        const std::pair<int, bool (*)()> probes[] = {
            {14, numeric_status_probe},
            {15, lifecycle_failure_probe},
            {18, numeric_root_probe},
            {19, [] { return metadata_probe(false); }},
            {16, [] { return structural_comparison_probe(false); }},
            {17, [] { return text_rendering_probe(false); }},
            {5, eigen_order_probe},
            {6, [] { return decomposition_allocation_probe(false); }},
            {8, resized_callback_probe},
            {9, copied_inputs_probe},
            {11, quadrature_tuple_probe},
            {12, transform_tuple_probe},
            {20, accumulated_budget_probe},
            {21, numerical_controls_probe},
            {22, real_evaluation_probe}
        };
        for (const auto& [code, run] : probes) {
            stage = code;
            runtime::MathScope scope({}, {});
            if (!run()) return code;
        }
        stage = 1;
        runtime::MathScope scope({}, {});
        auto allocation = adopt_object(allocation_failure_probe());
        auto checked = adopt_object(checked_failure_probe());

        auto null_system =
            adopt_object(native_result(lmx_kernel_cas_system_by_symbols, nullptr, nullptr));

        auto integer_variables = make_owned_object<ArrayObj>();
        integer_variables->append(Value{static_cast<LmInt>(1)});
        auto non_expression_variable = adopt_object(
            native_result(lmx_kernel_cas_system_by_symbols, nullptr, integer_variables.get()));

        auto numeric_variables = make_owned_object<ArrayObj>();
        numeric_variables->append(parsed("1"));
        auto non_symbol_variable = adopt_object(
            native_result(lmx_kernel_cas_system_by_symbols, nullptr, numeric_variables.get()));

        Value variable = parsed("x");
        const StringObj x_name("x"), unknown_token("="), empty_token(""), binary_token("<\0", 2);
        auto unknown_relation =
            adopt_object(native_result(lmx_kernel_cas_inequality, variable, &unknown_token, &x_name));
        auto empty_relation =
            adopt_object(native_result(lmx_kernel_cas_inequality, variable, &empty_token, &x_name));
        auto binary_relation =
            adopt_object(native_result(lmx_kernel_cas_inequality, variable, &binary_token, &x_name));

        auto null_complex_exponential =
            adopt_object(native_result(lmx_kernel_complex_numbers_exponential, nullptr));
        auto null_fft =
            adopt_object(native_result(lmx_kernel_fast_fourier_transform_forward, nullptr, 15));
        auto null_interpolation =
            adopt_object(native_result(lmx_kernel_interpolation_linear, nullptr, nullptr, nullptr));
        auto null_random_gamma =
            adopt_object(native_result(lmx_kernel_random_gamma, nullptr, Value(LmInt{1}), Value(LmInt{1})));
        auto null_tensor_add =
            adopt_object(native_result(lmx_kernel_tensor_add, nullptr, nullptr));
        auto null_matrix_stat =
            adopt_object(native_result(lmx_kernel_stats_covariance_matrix_sample, nullptr));
        auto null_ode = adopt_object(
            native_result(lmx_kernel_ordinary_differential_equations_euler, nullptr, nullptr,
                Value(LmInt{0}), Value(LmInt{1}), parsed("0.1"), parsed("1e-9"), parsed("1e-9"), 10, 15));

        auto valid_symbols = make_owned_object<ArrayObj>();
        valid_symbols->append(parsed("x"));
        auto invalid_values = make_owned_object<ArrayObj>();
        invalid_values->append(Value(false));

        auto groebner_symbol_first = adopt_object(
            native_result(lmx_kernel_cas_groebner_basis_by_symbols, invalid_values.get(), invalid_values.get()));
        auto groebner_names_after_symbols = adopt_object(
            native_result(lmx_kernel_cas_groebner_basis_by_symbols, invalid_values.get(), valid_symbols.get()));
        auto reduced_symbol_first = adopt_object(
            native_result(lmx_kernel_cas_reduced_groebner_basis_by_symbols, invalid_values.get(), invalid_values.get()));
        auto reduced_names_after_symbols = adopt_object(
            native_result(lmx_kernel_cas_reduced_groebner_basis_by_symbols, invalid_values.get(), valid_symbols.get()));
        auto membership_symbol_first = adopt_object(
            native_result(lmx_kernel_cas_ideal_membership_by_symbols, nullptr, nullptr, invalid_values.get()));
        auto membership_names_after_symbols = adopt_object(
            native_result(lmx_kernel_cas_ideal_membership_by_symbols, nullptr, nullptr, valid_symbols.get()));
        auto elimination_symbol_first = adopt_object(
            native_result(lmx_kernel_cas_elimination_ideal_by_symbols, invalid_values.get(), invalid_values.get(), -1));
        auto elimination_names_after_symbols = adopt_object(
            native_result(lmx_kernel_cas_elimination_ideal_by_symbols, invalid_values.get(), valid_symbols.get(), -1));
        auto polynomial_system_symbol_first = adopt_object(
            native_result(lmx_kernel_cas_polynomial_system_by_symbols, invalid_values.get(), invalid_values.get()));
        auto polynomial_system_names_after_symbols = adopt_object(
            native_result(lmx_kernel_cas_polynomial_system_by_symbols, invalid_values.get(), valid_symbols.get()));
        auto piecewise_unknown_first = adopt_object(
            native_result(lmx_kernel_cas_parametric_piecewise_by_symbols, invalid_values.get(), invalid_values.get(), invalid_values.get()));
        auto piecewise_parameter_second = adopt_object(
            native_result(lmx_kernel_cas_parametric_piecewise_by_symbols, invalid_values.get(), valid_symbols.get(), invalid_values.get()));
        auto piecewise_names_after_symbols = adopt_object(
            native_result(lmx_kernel_cas_parametric_piecewise_by_symbols, invalid_values.get(), valid_symbols.get(), valid_symbols.get()));

        return real_math_probe() &&
               has_error(allocation.get(), "AllocationFailure",
                         "allocation_failure_probe") &&
                       has_error(checked.get(), "DomainError",
                                 "checked.operation", "checked failure") &&
               has_error(null_system.get(), "InvalidArgument") &&
               has_error(non_expression_variable.get(), "InvalidArgument") &&
               has_error(non_symbol_variable.get(), "InvalidArgument") &&
               has_error(unknown_relation.get(), "InvalidArgument") &&
               has_error(empty_relation.get(), "InvalidArgument") &&
               has_error(binary_relation.get(), "InvalidArgument") &&
               has_error(null_complex_exponential.get(), "InvalidArgument") &&
               has_error(null_fft.get(), "InvalidArgument") &&
               has_error(null_interpolation.get(), "InvalidArgument") &&
               has_error(null_random_gamma.get(), "InvalidArgument") &&
               has_error(null_tensor_add.get(), "InvalidArgument") &&
               has_error(null_matrix_stat.get(), "InvalidArgument") &&
               has_error(null_ode.get(), "InvalidArgument") &&
               has_error(groebner_symbol_first.get(), "InvalidArgument",
                         "lmx_kernel_cas_groebner_basis_by_symbols", "expected a single symbol") &&
               has_error(groebner_names_after_symbols.get(), "DomainError") &&
               has_error(reduced_symbol_first.get(), "InvalidArgument",
                         "lmx_kernel_cas_reduced_groebner_basis_by_symbols", "expected a single symbol") &&
               has_error(reduced_names_after_symbols.get(), "DomainError") &&
               has_error(membership_symbol_first.get(), "InvalidArgument",
                         "lmx_kernel_cas_ideal_membership_by_symbols", "expected a single symbol") &&
               has_error(membership_names_after_symbols.get(), "InvalidArgument") &&
               has_error(elimination_symbol_first.get(), "InvalidArgument",
                         "lmx_kernel_cas_elimination_ideal_by_symbols", "expected a single symbol") &&
               has_error(elimination_names_after_symbols.get(), "InvalidArgument",
                         "lmx_kernel_cas_elimination_ideal_by_symbols", "invalid elimination count") &&
               has_error(polynomial_system_symbol_first.get(), "InvalidArgument",
                         "lmx_kernel_cas_polynomial_system_by_symbols", "expected a single symbol") &&
               has_error(polynomial_system_names_after_symbols.get(), "DomainError") &&
               has_error(piecewise_unknown_first.get(), "InvalidArgument",
                         "lmx_kernel_cas_parametric_piecewise_by_symbols", "expected a single symbol") &&
               has_error(piecewise_parameter_second.get(), "InvalidArgument",
                         "lmx_kernel_cas_parametric_piecewise_by_symbols", "expected a single symbol") &&
               has_error(piecewise_names_after_symbols.get(), "DomainError")
            ? 0
            : 1;
    } catch (const std::exception& error) {
        std::cerr << "C ABI probe " << stage << ": " << error.what() << '\n';
        return 2;
    } catch (...) {
        std::cerr << "C ABI probe " << stage << ": unknown exception\n";
        return 2;
    }
}

} // namespace lmx::bridge
