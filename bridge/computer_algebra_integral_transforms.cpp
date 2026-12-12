#include "bridge/calculus_internal.hpp"
#include <lmcas/calculus.hpp>
#include <lmcas/complex_analysis.hpp>
#include <lmcas/expansions.hpp>
#include <lmcas/summation.hpp>
#include <lmcas/transforms.hpp>
#include <limits>

using namespace lmx::bridge;
using lmx::runtime::math_context;
using lmcas::Expression;

namespace {
Expression variable_argument(const StringObj* name, const char* operation) {
    return calculus_internal::named_symbol(name->value(), operation);
}

Expression variable_argument(const LmValue* value, const char* operation) {
    return checked_symbol(math_argument(value), operation);
}

std::size_t expansion_order(LmInt order, const char* operation, bool positive = false) {
    return calculus_internal::index(order, operation, positive);
}

AdtObj* transform_result(lmcas::Outcome<std::optional<lmcas::analysis::Transform>> result,
                         const char* operation) {
    auto value = require_value(kernel_take(std::move(result), operation), operation);
    auto tuple = make_owned_object<lmx::runtime::TupleObj>(3);
    tuple->set(0, Value(std::move(value.value)));
    tuple->set(1, conditions_value(value.conditions));
    tuple->set(2, conditions_value(value.region));
    return result_ok(tuple.release(), ValueKind::Tuple);
}

AdtObj* laurent_result(lmcas::analysis::LaurentExpansion result, const char* operation) {
    const char* singularity = "regular";
    switch (result.singularity) {
    case lmcas::analysis::LaurentSingularity::Regular: break;
    case lmcas::analysis::LaurentSingularity::Removable: singularity = "removable"; break;
    case lmcas::analysis::LaurentSingularity::Pole: singularity = "pole"; break;
    case lmcas::analysis::LaurentSingularity::Essential: singularity = "essential"; break;
    }
    if (result.pole_order > static_cast<std::uint64_t>(std::numeric_limits<LmInt>::max()))
        return result_error(MathErrorCode::NumericalRange, operation, "pole order exceeds integer range");
    std::vector<Value> fields;
    fields.reserve(5);
    fields.emplace_back(std::move(result.value));
    fields.emplace_back(object_value(new StringObj(singularity)));
    fields.emplace_back(static_cast<LmInt>(result.pole_order));
    fields.emplace_back(std::move(result.residue));
    fields.emplace_back(conditions_value(result.conditions));
    return result_ok(new AdtObj(adt_type::LaurentResult, "LaurentResult", std::move(fields)), ValueKind::Obj);
}

AdtObj* expansion_result(lmcas::semantics::Result result) {
    const char* kind = result.kind() == lmcas::semantics::ResultKind::Value ? "value"
        : result.kind() == lmcas::semantics::ResultKind::Conditional ? "conditional" : "unevaluated";
    std::vector<Value> fields;
    fields.emplace_back(object_value(new StringObj(kind)));
    fields.emplace_back(Value(result.expression()));
    fields.emplace_back(conditions_value(result.conditions()));
    return result_ok(new AdtObj(adt_type::ExpansionResult, "ExpansionResult", std::move(fields)), ValueKind::Obj);
}
} // namespace

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integral_transforms_evaluate(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transform_result(lmcas::analysis::evaluate_transform(math_argument(value), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integral_transforms_laplace_by_names(const LmValue* value, const StringObj* variable, const StringObj* spectral) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transform_result(lmcas::analysis::laplace(math_argument(value), variable_argument(variable, operation), variable_argument(spectral, operation), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integral_transforms_inverse_laplace_by_names(const LmValue* value, const StringObj* variable, const StringObj* spectral) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transform_result(lmcas::analysis::inverse_laplace(math_argument(value), variable_argument(variable, operation), variable_argument(spectral, operation), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integral_transforms_fourier_by_names(const LmValue* value, const StringObj* variable, const StringObj* spectral) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transform_result(lmcas::analysis::fourier(math_argument(value), variable_argument(variable, operation), variable_argument(spectral, operation), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integral_transforms_inverse_fourier_by_names(const LmValue* value, const StringObj* variable, const StringObj* spectral) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transform_result(lmcas::analysis::inverse_fourier(math_argument(value), variable_argument(variable, operation), variable_argument(spectral, operation), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integral_transforms_z_transform_by_names(const LmValue* value, const StringObj* variable, const StringObj* spectral) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transform_result(lmcas::analysis::z_transform(math_argument(value), variable_argument(variable, operation), variable_argument(spectral, operation), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_implicit_differentiate_by_names(const LmValue* value, const StringObj* independent, const StringObj* dependent) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::implicit_differentiate(math_argument(value), variable_argument(independent, operation), variable_argument(dependent, operation), math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integral_transforms_laplace_by_symbols(const LmValue* value, const LmValue* variable, const LmValue* spectral) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transform_result(lmcas::analysis::laplace(math_argument(value), variable_argument(variable, operation), variable_argument(spectral, operation), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integral_transforms_inverse_laplace_by_symbols(const LmValue* value, const LmValue* variable, const LmValue* spectral) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transform_result(lmcas::analysis::inverse_laplace(math_argument(value), variable_argument(variable, operation), variable_argument(spectral, operation), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integral_transforms_fourier_by_symbols(const LmValue* value, const LmValue* variable, const LmValue* spectral) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transform_result(lmcas::analysis::fourier(math_argument(value), variable_argument(variable, operation), variable_argument(spectral, operation), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integral_transforms_inverse_fourier_by_symbols(const LmValue* value, const LmValue* variable, const LmValue* spectral) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transform_result(lmcas::analysis::inverse_fourier(math_argument(value), variable_argument(variable, operation), variable_argument(spectral, operation), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integral_transforms_z_transform_by_symbols(const LmValue* value, const LmValue* variable, const LmValue* spectral) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transform_result(lmcas::analysis::z_transform(math_argument(value), variable_argument(variable, operation), variable_argument(spectral, operation), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_implicit_differentiate_by_symbols(const LmValue* value, const LmValue* independent, const LmValue* dependent) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::implicit_differentiate(math_argument(value), variable_argument(independent, operation), variable_argument(dependent, operation), math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_implicit_system_by_names(
    const LmValue* equations, const StringObj* independent, const LmValue* dependents) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::implicit_differentiate(
            calculus_internal::vector_argument(equations, operation), variable_argument(independent, operation),
            calculus_internal::symbols(dependents, true, operation), math_context()), operation), operation);
        return result_ok(geometry_result_value(calculus_internal::vector_value(result.expression(), operation),
            result.conditions(), result.kind()));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_implicit_system_by_symbols(
    const LmValue* equations, const LmValue* independent, const LmValue* dependents) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::implicit_differentiate(
            calculus_internal::vector_argument(equations, operation), variable_argument(independent, operation),
            calculus_internal::symbols(dependents, false, operation), math_context()), operation), operation);
        return result_ok(geometry_result_value(calculus_internal::vector_value(result.expression(), operation),
            result.conditions(), result.kind()));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integral_transforms_convolve_by_name(const LmValue* lhs, const LmValue* rhs, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transform_result(lmcas::analysis::convolve(math_argument(lhs), math_argument(rhs), variable_argument(variable, operation), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_residue_by_name(const LmValue* value, const StringObj* variable, const LmValue* point) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::residue(math_argument(value), variable_argument(variable, operation), math_argument(point), math_context()), operation), operation);
        return result_ok(Value(project_result(std::move(result), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_residue_result_by_name(const LmValue* value, const StringObj* variable, const LmValue* point) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::residue(math_argument(value), variable_argument(variable, operation), math_argument(point), math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_cauchy_integral_by_name(const LmValue* value, const StringObj* variable, const LmValue* point, LmInt order) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto n = expansion_order(order, operation, true);
        auto result = require_value(kernel_take(lmcas::analysis::cauchy_integral(math_argument(value), variable_argument(variable, operation), math_argument(point), n, math_context()), operation), operation);
        return result_ok(Value(project_result(std::move(result), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_is_analytic_by_name(const LmValue* value, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto proof = kernel_take(lmcas::analysis::is_analytic(math_argument(value), variable_argument(variable, operation), math_context()), operation);
        auto tuple = make_owned_object<lmx::runtime::TupleObj>(2);
        tuple->set(0, truth_value(proof.verdict()));
        tuple->set(1, conditions_value(proof.conditions()));
        return result_ok(tuple.release(), ValueKind::Tuple);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_laurent_series_by_name(const LmValue* value, const StringObj* variable, const LmValue* center, LmInt negative_order, LmInt positive_order) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::laurent_series(math_argument(value), variable_argument(variable, operation), math_argument(center), expansion_order(negative_order, operation), expansion_order(positive_order, operation), math_context()), operation), operation);
        require_conditions(result.conditions, operation);
        return result_ok(Value(std::move(result.value)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_asymptotic_by_name(const LmValue* value, const StringObj* variable, LmInt order) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::asymptotic_series(math_argument(value), variable_argument(variable, operation), expansion_order(order, operation), math_context()), operation), operation);
        return result_ok(Value(project_result(std::move(result), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_symbolic_sum_by_name(const LmValue* value, const StringObj* variable, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::analysis::sum(math_argument(value), {variable_argument(variable, operation), math_argument(lower), math_argument(upper)}, math_context()), operation);
        return result_ok(Value(project_result(std::move(result), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_symbolic_product_by_name(const LmValue* value, const StringObj* variable, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::analysis::product(math_argument(value), {variable_argument(variable, operation), math_argument(lower), math_argument(upper)}, math_context()), operation);
        return result_ok(Value(project_result(std::move(result), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integral_transforms_convolve_by_symbol(const LmValue* lhs, const LmValue* rhs, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transform_result(lmcas::analysis::convolve(math_argument(lhs), math_argument(rhs), variable_argument(variable, operation), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_residue_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* point) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::residue(math_argument(value), variable_argument(variable, operation), math_argument(point), math_context()), operation), operation);
        return result_ok(Value(project_result(std::move(result), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_residue_result_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* point) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::residue(math_argument(value), variable_argument(variable, operation), math_argument(point), math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_cauchy_integral_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* point, LmInt order) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto n = expansion_order(order, operation, true);
        auto result = require_value(kernel_take(lmcas::analysis::cauchy_integral(math_argument(value), variable_argument(variable, operation), math_argument(point), n, math_context()), operation), operation);
        return result_ok(Value(project_result(std::move(result), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_is_analytic_by_symbol(const LmValue* value, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto proof = kernel_take(lmcas::analysis::is_analytic(math_argument(value), variable_argument(variable, operation), math_context()), operation);
        auto tuple = make_owned_object<lmx::runtime::TupleObj>(2);
        tuple->set(0, truth_value(proof.verdict()));
        tuple->set(1, conditions_value(proof.conditions()));
        return result_ok(tuple.release(), ValueKind::Tuple);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_laurent_series_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* center, LmInt negative_order, LmInt positive_order) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::laurent_series(math_argument(value), variable_argument(variable, operation), math_argument(center), expansion_order(negative_order, operation), expansion_order(positive_order, operation), math_context()), operation), operation);
        require_conditions(result.conditions, operation);
        return result_ok(Value(std::move(result.value)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_asymptotic_by_symbol(const LmValue* value, const LmValue* variable, LmInt order) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::asymptotic_series(math_argument(value), variable_argument(variable, operation), expansion_order(order, operation), math_context()), operation), operation);
        return result_ok(Value(project_result(std::move(result), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_symbolic_sum_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::analysis::sum(math_argument(value), {variable_argument(variable, operation), math_argument(lower), math_argument(upper)}, math_context()), operation);
        return result_ok(Value(project_result(std::move(result), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_symbolic_product_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::analysis::product(math_argument(value), {variable_argument(variable, operation), math_argument(lower), math_argument(upper)}, math_context()), operation);
        return result_ok(Value(project_result(std::move(result), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_laurent_result_by_name(const LmValue* value, const StringObj* variable, const LmValue* center, LmInt negative_order, LmInt positive_order) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::laurent_series(math_argument(value), variable_argument(variable, operation), math_argument(center), expansion_order(negative_order, operation), expansion_order(positive_order, operation), math_context()), operation), operation);
        return laurent_result(std::move(result), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_asymptotic_result_by_name(const LmValue* value, const StringObj* variable, LmInt order) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return expansion_result(require_value(kernel_take(lmcas::analysis::asymptotic_series(math_argument(value), variable_argument(variable, operation), expansion_order(order, operation), math_context()), operation), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_fourier_result_by_name(const LmValue* value, const StringObj* variable, const LmValue* period, LmInt terms) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return expansion_result(require_value(kernel_take(lmcas::analysis::fourier_series(math_argument(value), variable_argument(variable, operation), math_argument(period), expansion_order(terms, operation), math_context()), operation), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_symbolic_sum_result_by_name(const LmValue* value, const StringObj* variable, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return expansion_result(kernel_take(lmcas::analysis::sum(math_argument(value), {variable_argument(variable, operation), math_argument(lower), math_argument(upper)}, math_context()), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_symbolic_product_result_by_name(const LmValue* value, const StringObj* variable, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return expansion_result(kernel_take(lmcas::analysis::product(math_argument(value), {variable_argument(variable, operation), math_argument(lower), math_argument(upper)}, math_context()), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_laurent_result_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* center, LmInt negative_order, LmInt positive_order) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::laurent_series(math_argument(value), variable_argument(variable, operation), math_argument(center), expansion_order(negative_order, operation), expansion_order(positive_order, operation), math_context()), operation), operation);
        return laurent_result(std::move(result), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_asymptotic_result_by_symbol(const LmValue* value, const LmValue* variable, LmInt order) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return expansion_result(require_value(kernel_take(lmcas::analysis::asymptotic_series(math_argument(value), variable_argument(variable, operation), expansion_order(order, operation), math_context()), operation), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_fourier_result_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* period, LmInt terms) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return expansion_result(require_value(kernel_take(lmcas::analysis::fourier_series(math_argument(value), variable_argument(variable, operation), math_argument(period), expansion_order(terms, operation), math_context()), operation), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_symbolic_sum_result_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return expansion_result(kernel_take(lmcas::analysis::sum(math_argument(value), {variable_argument(variable, operation), math_argument(lower), math_argument(upper)}, math_context()), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_symbolic_product_result_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return expansion_result(kernel_take(lmcas::analysis::product(math_argument(value), {variable_argument(variable, operation), math_argument(lower), math_argument(upper)}, math_context()), operation));
    });
}
