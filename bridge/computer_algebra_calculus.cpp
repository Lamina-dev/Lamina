#include "bridge/calculus_internal.hpp"
#include "runtime/object/tuple.hpp"
#include <lmcas/calculus.hpp>
#include <lmcas/geometric_calculus.hpp>
#include <lmcas/numeric_quadrature.hpp>
#include <lmcas/text.hpp>
#include <limits>

using namespace lmx::bridge;
using namespace lmx::bridge::calculus_internal;
using lmx::runtime::math_context;

namespace {
AdtObj* quadrature_result(lmcas::numeric::QuadratureEstimate estimate, const char* operation) {
    if (estimate.stop != lmcas::numeric::QuadratureStop::Complete)
        return result_error(MathErrorCode::ConvergenceFailure, operation, "quadrature did not converge");
    if (!estimate.value || !estimate.absolute_error)
        return result_error(MathErrorCode::Inconclusive, operation, "quadrature estimate is incomplete");
    auto fields = std::make_unique<Value[]>(2);
    fields[0] = Value(std::move(*estimate.value));
    fields[1] = Value(std::move(*estimate.absolute_error));
    auto tuple = make_owned_object<lmx::runtime::TupleObj>(fields.get(), 2);
    fields.release();
    return result_ok(tuple.release(), ValueKind::Tuple);
}

AdtObj* quadrature(lmcas::numeric::QuadratureMethod method,
    const LmValue* value, lmcas::Expression variable, const LmValue* lower, const LmValue* upper,
    LmInt count, const LmValue* tolerance, LmInt precision, const char* operation) {
    lmcas::numeric::QuadratureControls controls{};
    controls.maximum_evaluations = std::numeric_limits<std::size_t>::max();
    if (method == lmcas::numeric::QuadratureMethod::Simpson) controls.panels = index(count, operation, true);
    else if (method == lmcas::numeric::QuadratureMethod::Legendre) controls.order = index(count, operation, true);
    else {
        controls.maximum_depth = index(count, operation, true);
        controls.absolute_tolerance = math_argument(tolerance);
        controls.relative_tolerance = kernel_take(lmcas::integer(0, math_context()), operation);
    }
    auto function = kernel_take(lmcas::numeric::scalar_function(math_argument(value), std::move(variable), math_context()), operation);
    lmcas::numeric::QuadratureProblem problem{method, std::move(controls), std::move(function), math_argument(lower), math_argument(upper)};
    return quadrature_result(kernel_take(lmcas::numeric::quadrature_estimate(problem, precision, math_context()), operation), operation);
}
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integrate_simpson_by_name(const LmValue* value, const StringObj* variable, const LmValue* lower, const LmValue* upper, LmInt intervals, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return quadrature(lmcas::numeric::QuadratureMethod::Simpson, value, named_symbol(variable->value(), operation), lower, upper, intervals, nullptr, precision, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integrate_simpson_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* lower, const LmValue* upper, LmInt intervals, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return quadrature(lmcas::numeric::QuadratureMethod::Simpson, value, checked_symbol(math_argument(variable), operation), lower, upper, intervals, nullptr, precision, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integrate_gaussian_by_name(const LmValue* value, const StringObj* variable, const LmValue* lower, const LmValue* upper, LmInt points, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return quadrature(lmcas::numeric::QuadratureMethod::Legendre, value, named_symbol(variable->value(), operation), lower, upper, points, nullptr, precision, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integrate_gaussian_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* lower, const LmValue* upper, LmInt points, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return quadrature(lmcas::numeric::QuadratureMethod::Legendre, value, checked_symbol(math_argument(variable), operation), lower, upper, points, nullptr, precision, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integrate_adaptive_by_name(const LmValue* value, const StringObj* variable, const LmValue* lower, const LmValue* upper, const LmValue* tolerance, LmInt max_depth, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return quadrature(lmcas::numeric::QuadratureMethod::AdaptiveSimpson, value, named_symbol(variable->value(), operation), lower, upper, max_depth, tolerance, precision, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integrate_adaptive_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* lower, const LmValue* upper, const LmValue* tolerance, LmInt max_depth, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return quadrature(lmcas::numeric::QuadratureMethod::AdaptiveSimpson, value, checked_symbol(math_argument(variable), operation), lower, upper, max_depth, tolerance, precision, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_gradient_by_names(const LmValue* value, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::calculus::total_differential(math_argument(value), symbols(variables, true, operation), math_context()), operation);
        return result_ok(geometry_result_value(vector_value(result.expression(), operation), result.conditions(), result.kind()));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_gradient_by_symbols(const LmValue* value, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::calculus::total_differential(math_argument(value), symbols(variables, false, operation), math_context()), operation);
        return result_ok(geometry_result_value(vector_value(result.expression(), operation), result.conditions(), result.kind()));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_divergence_by_names(const LmValue* value, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::calculus::divergence(vector_argument(value, operation), symbols(variables, true, operation), math_context()), operation);
        return result_ok(geometry_result_value(Value(result.expression()), result.conditions(), result.kind()));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_divergence_by_symbols(const LmValue* value, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::calculus::divergence(vector_argument(value, operation), symbols(variables, false, operation), math_context()), operation);
        return result_ok(geometry_result_value(Value(result.expression()), result.conditions(), result.kind()));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_curl_by_names(const LmValue* value, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::calculus::curl(vector_argument(value, operation), symbols(variables, true, operation), math_context()), operation);
        return result_ok(geometry_result_value(vector_value(result.expression(), operation), result.conditions(), result.kind()));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_curl_by_symbols(const LmValue* value, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::calculus::curl(vector_argument(value, operation), symbols(variables, false, operation), math_context()), operation);
        return result_ok(geometry_result_value(vector_value(result.expression(), operation), result.conditions(), result.kind()));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_laplacian_by_names(const LmValue* value, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::calculus::laplacian(math_argument(value), symbols(variables, true, operation), math_context()), operation);
        return result_ok(geometry_result_value(Value(result.expression()), result.conditions(), result.kind()));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_laplacian_by_symbols(const LmValue* value, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::calculus::laplacian(math_argument(value), symbols(variables, false, operation), math_context()), operation);
        return result_ok(geometry_result_value(Value(result.expression()), result.conditions(), result.kind()));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_jacobian_by_names(const LmValue* value, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::calculus::jacobian(vector_argument(value, operation), symbols(variables, true, operation), math_context()), operation);
        return result_ok(geometry_result_value(Value(result.expression()), result.conditions(), result.kind()));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_jacobian_by_symbols(const LmValue* value, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::calculus::jacobian(vector_argument(value, operation), symbols(variables, false, operation), math_context()), operation);
        return result_ok(geometry_result_value(Value(result.expression()), result.conditions(), result.kind()));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_hessian_by_names(const LmValue* value, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::calculus::hessian(math_argument(value), symbols(variables, true, operation), math_context()), operation);
        return result_ok(geometry_result_value(Value(result.expression()), result.conditions(), result.kind()));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_hessian_by_symbols(const LmValue* value, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::calculus::hessian(math_argument(value), symbols(variables, false, operation), math_context()), operation);
        return result_ok(geometry_result_value(Value(result.expression()), result.conditions(), result.kind()));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_volume_revolution_x(const LmValue* value, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        lmcas::IntegrationDomain domain{named_symbol("x", operation), math_argument(lower), math_argument(upper)};
        auto result = require_value(kernel_take(lmcas::calculus::volume_of_revolution(math_argument(value), std::move(domain), math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_arc_length_x(const LmValue* value, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        lmcas::IntegrationDomain domain{named_symbol("x", operation), math_argument(lower), math_argument(upper)};
        auto result = require_value(kernel_take(lmcas::calculus::arc_length(math_argument(value), std::move(domain), math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_to_text(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(new StringObj(kernel_take(lmcas::display(math_argument(value), math_context()), operation)), ValueKind::Obj);
    });
}
