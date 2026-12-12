#include "bridge/value.hpp"
#include "bridge/result.hpp"
#include "bridge/callback.hpp"
#include "runtime/math_context.hpp"
#include "runtime/numeric.hpp"
#include <lmcas/numeric_quadrature.hpp>
#include <lmcas/numbers.hpp>
#include <limits>

using namespace lmx::bridge;

namespace {
AdtObj* integrate(
    const char* operation, lmcas::numeric::QuadratureMethod method,
    const LmValue* function, const LmValue* lower, const LmValue* upper,
    const LmValue* absolute_tolerance, const LmValue* relative_tolerance,
    LmInt count, LmInt precision, bool estimate) {
    using Method = lmcas::numeric::QuadratureMethod;
    if (count <= 0)
        return result_error(MathErrorCode::InvalidArgument, operation,
                            "integrate: invalid count");
    if (static_cast<std::uintmax_t>(count) > std::numeric_limits<std::size_t>::max())
        return result_error(MathErrorCode::NumericalRange, operation,
                            "integrate: count exceeds size_t range");
    auto& context = lmx::runtime::math_context();
    const auto size = static_cast<std::size_t>(count);
    lmcas::numeric::QuadratureControls controls{
        size, size, std::nullopt, std::nullopt, size,
        method == Method::TanhSinh ? lmcas::Budget::unlimited : size,
        method == Method::TanhSinh ? size : lmcas::Budget::unlimited};
    if (absolute_tolerance) controls.absolute_tolerance = math_argument(absolute_tolerance);
    if (relative_tolerance) controls.relative_tolerance = math_argument(relative_tolerance);
    else if (estimate) controls.relative_tolerance = kernel_take(lmcas::integer(0, context), operation);
    NumericalCallbacks callbacks(operation);
    lmcas::numeric::QuadratureProblem problem{
        method, std::move(controls), callbacks.scalar(borrow_value(function)),
        std::nullopt, std::nullopt};
    if (lower) problem.lower = math_argument(lower);
    if (upper) problem.upper = math_argument(upper);
    auto outcome = lmcas::numeric::quadrature(problem, precision, context);
    callbacks.rethrow();
    auto output = kernel_take(std::move(outcome), operation);
    using Stop = lmcas::numeric::QuadratureStop;
    const bool depth_warning = method == Method::AdaptiveSimpson && output.stop == Stop::DepthLimit;
    if (output.stop != Stop::Complete && !depth_warning)
        return result_error(MathErrorCode::ConvergenceFailure, operation,
                            "integrate: numerical stopping limit reached");
    if (!output.value || (estimate && !output.absolute_error))
        return result_error(MathErrorCode::ConvergenceFailure, operation,
                            "integrate: no completed estimate");
    if (!estimate) return result_ok(Value(std::move(*output.value)));
    std::vector<Value> fields;
    fields.emplace_back(std::move(*output.value));
    fields.emplace_back(std::move(*output.absolute_error));
    fields.emplace_back(kernel_take(lmcas::numbers::from_unsigned(output.evaluations, context), operation));
    fields.emplace_back(take_object_value(make_owned_object<StringObj>(
        depth_warning ? "warning_max_depth" : "ok"), ValueKind::Obj));
    return result_ok(new AdtObj(adt_type::IntegralResult, "IntegralResult", std::move(fields)), ValueKind::Obj);
}
} // namespace

extern "C" LM_API LmValue* lmx_kernel_integration_adaptive(
    const LmValue* function, const LmValue* lower, const LmValue* upper,
    const LmValue* absolute_tolerance, const LmValue* relative_tolerance,
    LmInt max_depth, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return integrate(operation, lmcas::numeric::QuadratureMethod::AdaptiveSimpson,
            function, lower, upper, absolute_tolerance, relative_tolerance, max_depth, precision, true);
    });
}

extern "C" LM_API LmValue* lmx_kernel_integration_trapezoid(
    const LmValue* function, const LmValue* lower, const LmValue* upper, 
    LmInt intervals, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return integrate(operation, lmcas::numeric::QuadratureMethod::Trapezoid,
            function, lower, upper, nullptr, nullptr,
            intervals, precision, false);
    });
}

extern "C" LM_API LmValue* lmx_kernel_integration_simpson(
    const LmValue* function, const LmValue* lower, const LmValue* upper, 
    LmInt intervals, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return integrate(operation, lmcas::numeric::QuadratureMethod::Simpson,
            function, lower, upper, nullptr, nullptr,
            intervals, precision, false);
    });
}

extern "C" LM_API LmValue* lmx_kernel_integration_gauss_legendre(
    const LmValue* function, const LmValue* lower, const LmValue* upper, 
    LmInt order, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return integrate(operation, lmcas::numeric::QuadratureMethod::Legendre,
            function, lower, upper, nullptr, nullptr,
            order, precision, false);
    });
}

extern "C" LM_API LmValue* lmx_kernel_integration_gauss_hermite(
    const LmValue* function, 
    LmInt order, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return integrate(operation, lmcas::numeric::QuadratureMethod::Hermite,
            function, nullptr, nullptr, nullptr, nullptr,
            order, precision, false);
    });
}

extern "C" LM_API LmValue* lmx_kernel_integration_gauss_laguerre(
    const LmValue* function, 
    LmInt order, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return integrate(operation, lmcas::numeric::QuadratureMethod::Laguerre,
            function, nullptr, nullptr, nullptr, nullptr,
            order, precision, false);
    });
}

extern "C" LM_API LmValue* lmx_kernel_integration_romberg(
    const LmValue* function, const LmValue* lower, const LmValue* upper, const LmValue* tolerance, 
    LmInt max_iterations, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return integrate(operation, lmcas::numeric::QuadratureMethod::Romberg,
            function, lower, upper, tolerance, nullptr,
            max_iterations, precision, true);
    });
}

extern "C" LM_API LmValue* lmx_kernel_integration_tanh_sinh(
    const LmValue* function, const LmValue* lower, const LmValue* upper, const LmValue* tolerance, 
    LmInt max_nodes, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return integrate(operation, lmcas::numeric::QuadratureMethod::TanhSinh,
            function, lower, upper, tolerance, nullptr,
            max_nodes, precision, true);
    });
}

extern "C" LM_API LmValue* lmx_kernel_integration_value(const LmValue* result) noexcept {
    const char* operation = __func__;
    return abi_value_call(operation, [&] {
        const auto* object = checked_object<AdtObj>(result);
        const auto* field = object->field(0);
        if (object->type_name() != adt_type::IntegralResult || object->constructor() != "IntegralResult" || !field)
            throw lmx::runtime::VmFault(lmx::runtime::MathError{
                MathErrorCode::InvalidArgument, operation, "integrate: invalid IntegralResult"});
        return Value(lmx::runtime::numeric_expression(*field));
    });
}

extern "C" LM_API StringObj* lmx_kernel_integration_status(const LmValue* result) noexcept {
    try {
        const auto* object = checked_object<AdtObj>(result);
        const auto* field = object->field(3);
        if (object->type_name() != adt_type::IntegralResult || object->constructor() != "IntegralResult" ||
            !field || field->kind != ValueKind::Obj || !field->obj ||
            field->obj->get_kind() != lmx::runtime::ObjectKind::String)
            return make_owned_object<StringObj>("invalid").release();
        return static_cast<StringObj*>(field->obj->get());
    } catch (...) {
        return nullptr;
    }
}
