#include "bridge/calculus_internal.hpp"
#include "runtime/object/assumptions.hpp"
#include <lmcas/calculus.hpp>
#include <lmcas/collections.hpp>
#include <lmcas/geometric_calculus.hpp>
#include <lmcas/series.hpp>
#include <lmcas/expansions.hpp>
#include <lmcas/vector_integrals.hpp>

using namespace lmx::bridge;
using lmx::bridge::calculus_internal::named_symbol;
using lmx::runtime::AssumptionsObj;
using lmx::runtime::MathScope;
using lmx::runtime::math_context;
using lmcas::Expression;
using lmx::runtime::TableObj;

namespace {
Expression variable_argument(const StringObj* name, const char* operation) {
    return named_symbol(name->value(), operation);
}

Expression variable_argument(const LmValue* value, const char* operation) {
    return checked_symbol(math_argument(value), operation);
}

std::size_t series_order(LmInt order, const char* operation, bool positive = false) {
    return calculus_internal::index(order, operation, positive);
}

AdtObj* series_result(std::optional<lmcas::analysis::SeriesExpansion> result) {
    std::vector<Value> fields;
    if (!result)
        return result_ok(new AdtObj(adt_type::SeriesExpansion, "UnresolvedSeries", std::move(fields)), ValueKind::Obj);
    fields.reserve(3);
    fields.emplace_back(std::move(result->value));
    fields.emplace_back(std::move(result->remainder));
    fields.emplace_back(conditions_value(result->conditions));
    return result_ok(new AdtObj(adt_type::SeriesExpansion, "SeriesExpansion", std::move(fields)), ValueKind::Obj);
}

AdtObj* conditioned_value(Expression value, const std::vector<lmcas::semantics::Condition>& conditions) {
    std::vector<Value> fields;
    fields.reserve(2);
    fields.emplace_back(std::move(value));
    fields.emplace_back(conditions_value(conditions));
    return result_ok(new AdtObj(adt_type::ConditionedValue, "ConditionedValue", std::move(fields)), ValueKind::Obj);
}

AdtObj* convergence_result(const std::optional<lmcas::analysis::SeriesConvergence>& result,
                           bool include_conditions, const char* operation) {
    const char* state = "inconclusive";
    const char* method = "";
    if (result) {
        if (!include_conditions) require_conditions(result->conditions, operation);
        state = result->verdict == lmcas::analysis::ConvergenceVerdict::Convergent ? "convergent" : "divergent";
        switch (result->method) {
        case lmcas::analysis::ConvergenceMethod::Geometric: method = "geometric"; break;
        case lmcas::analysis::ConvergenceMethod::Power: method = "p-series"; break;
        case lmcas::analysis::ConvergenceMethod::Ratio: method = "ratio"; break;
        case lmcas::analysis::ConvergenceMethod::Term: method = "term"; break;
        case lmcas::analysis::ConvergenceMethod::Leibniz: method = "leibniz"; break;
        }
    }
    std::vector<Value> fields;
    fields.reserve(include_conditions ? 3 : 2);
    fields.emplace_back(object_value(new StringObj(state)));
    fields.emplace_back(object_value(new StringObj(method)));
    if (!include_conditions)
        return result_ok(new AdtObj(adt_type::ConvergenceInfo, "ConvergenceInfo", std::move(fields)), ValueKind::Obj);
    fields.emplace_back(result ? conditions_value(result->conditions) : object_value(new ArrayObj()));
    return result_ok(new AdtObj(adt_type::ConvergenceResult, "ConvergenceResult", std::move(fields)), ValueKind::Obj);
}

AdtObj* inflection_result(std::optional<lmcas::calculus::InflectionCandidates> result, const char* operation) {
    auto points = require_value(std::move(result), operation);
    return result_ok(geometry_result_value(expressions_value(points.values), points.conditions));
}

AdtObj* asymptotes_result(lmcas::calculus::Asymptotes result) {
    auto oblique = make_owned_object<ArrayObj>();
    for (auto& line : result.oblique) {
        auto pair = make_owned_object<ArrayObj>();
        pair->append(Value(std::move(line.slope)));
        pair->append(Value(std::move(line.intercept)));
        oblique->append(take_object_value(std::move(pair), ValueKind::Obj));
    }
    std::vector<Value> fields;
    fields.reserve(4);
    fields.emplace_back(expressions_value(result.vertical));
    fields.emplace_back(expressions_value(result.horizontal));
    fields.emplace_back(take_object_value(std::move(oblique), ValueKind::Obj));
    fields.emplace_back(conditions_value(result.conditions));
    return result_ok(new AdtObj(adt_type::Asymptotes, "Asymptotes", std::move(fields)), ValueKind::Obj);
}
} // namespace

extern "C" LM_API LmValue* lmx_kernel_series_by_name(const LmValue* value, const StringObj* variable, LmInt order) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return series_result(kernel_take(lmcas::analysis::series(math_argument(value),
            variable_argument(variable, operation), series_order(order, operation), math_context()), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_by_symbol(const LmValue* value, const LmValue* variable, LmInt order) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return series_result(kernel_take(lmcas::analysis::series(math_argument(value),
            variable_argument(variable, operation), series_order(order, operation), math_context()), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_at_infinity_by_name(const LmValue* value, const StringObj* variable, LmInt order) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return series_result(kernel_take(lmcas::analysis::series_at_infinity(math_argument(value),
            variable_argument(variable, operation), series_order(order, operation), math_context()), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_at_infinity_by_symbol(const LmValue* value, const LmValue* variable, LmInt order) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return series_result(kernel_take(lmcas::analysis::series_at_infinity(math_argument(value),
            variable_argument(variable, operation), series_order(order, operation), math_context()), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_coefficient_by_name(const LmValue* value, const StringObj* variable, const LmValue* center, const LmValue* index) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::series_coefficient(math_argument(value),
            variable_argument(variable, operation), math_argument(center), math_argument(index), math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_coefficient_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* center, const LmValue* index) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::series_coefficient(math_argument(value),
            variable_argument(variable, operation), math_argument(center), math_argument(index), math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_add(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto a = array_expressions(checked_object<ArrayObj>(lhs), operation);
        const auto b = array_expressions(checked_object<ArrayObj>(rhs), operation);
        auto values = kernel_take(lmcas::analysis::add_series(a, b, math_context()), operation);
        return result_ok(expressions_value(values));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_multiply(const LmValue* lhs, const LmValue* rhs, LmInt order) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto a = array_expressions(checked_object<ArrayObj>(lhs), operation);
        const auto b = array_expressions(checked_object<ArrayObj>(rhs), operation);
        auto values = kernel_take(lmcas::analysis::multiply_series(a, b, series_order(order, operation, true), math_context()), operation);
        return result_ok(expressions_value(values));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_compose(const LmValue* lhs, const LmValue* rhs, LmInt order) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto a = array_expressions(checked_object<ArrayObj>(lhs), operation);
        const auto b = array_expressions(checked_object<ArrayObj>(rhs), operation);
        auto values = kernel_take(lmcas::analysis::compose_series(a, b, series_order(order, operation, true), math_context()), operation);
        return result_ok(expressions_value(values));
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_multiply_prefix(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto a = array_expressions(checked_object<ArrayObj>(lhs), operation);
        const auto b = array_expressions(checked_object<ArrayObj>(rhs), operation);
        return result_ok(expressions_value(kernel_take(lmcas::analysis::multiply_series(a, b, math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_compose_prefix(const LmValue* outer, const LmValue* inner) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto f = array_expressions(checked_object<ArrayObj>(outer), operation);
        const auto g = array_expressions(checked_object<ArrayObj>(inner), operation);
        return result_ok(expressions_value(kernel_take(lmcas::analysis::compose_series(f, g, math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_fourier_by_name(const LmValue* value, const StringObj* variable, const LmValue* period, LmInt terms) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::fourier_series(math_argument(value), variable_argument(variable, operation), math_argument(period), series_order(terms, operation), math_context()), operation), operation);
        return result_ok(Value(project_result(std::move(result), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_convergence_radius_by_name(const LmValue* coefficients, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto values = array_expressions(checked_object<ArrayObj>(coefficients), operation);
        auto result = require_value(kernel_take(lmcas::analysis::convergence_radius(values, variable_argument(variable, operation), math_context()), operation), operation);
        require_conditions(result.conditions, operation);
        return result_ok(Value(std::move(result.value)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_limit_inferior_by_name(const LmValue* value, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::lim_inf(math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
        require_conditions(result.conditions, operation);
        return result_ok(Value(std::move(result.value)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_limit_superior_by_name(const LmValue* value, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::lim_sup(math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
        require_conditions(result.conditions, operation);
        return result_ok(Value(std::move(result.value)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_convergence_test_by_name(const LmValue* value, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::analysis::convergence_test(math_argument(value), variable_argument(variable, operation), math_context()), operation);
        return convergence_result(result, false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_fourier_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* period, LmInt terms) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::fourier_series(math_argument(value), variable_argument(variable, operation), math_argument(period), series_order(terms, operation), math_context()), operation), operation);
        return result_ok(Value(project_result(std::move(result), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_convergence_radius_by_symbol(const LmValue* coefficients, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto values = array_expressions(checked_object<ArrayObj>(coefficients), operation);
        auto result = require_value(kernel_take(lmcas::analysis::convergence_radius(values, variable_argument(variable, operation), math_context()), operation), operation);
        require_conditions(result.conditions, operation);
        return result_ok(Value(std::move(result.value)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_limit_inferior_by_symbol(const LmValue* value, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::lim_inf(math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
        require_conditions(result.conditions, operation);
        return result_ok(Value(std::move(result.value)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_limit_superior_by_symbol(const LmValue* value, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::lim_sup(math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
        require_conditions(result.conditions, operation);
        return result_ok(Value(std::move(result.value)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_convergence_test_by_symbol(const LmValue* value, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::analysis::convergence_test(math_argument(value), variable_argument(variable, operation), math_context()), operation);
        return convergence_result(result, false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_inverse_derivative_by_name(const LmValue* value, const StringObj* variable, const LmValue* point) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::inverse_derivative(math_argument(value), variable_argument(variable, operation), math_argument(point), math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_inverse_function_by_name(const LmValue* value, const StringObj* variable, const LmValue* target) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::preimages(math_argument(value), variable_argument(variable, operation), math_argument(target), lmcas::solve::RootDomain::Complex, math_context()), operation), operation);
        require_conditions(lmcas::solve::conditions(result), operation);
        if (std::holds_alternative<lmcas::solve::AllPolynomialSolutions>(result))
            return result_error(MathErrorCode::Inconclusive, operation, "inverse has infinitely many values");
        std::vector<Expression> values;
        if (const auto* finite = std::get_if<lmcas::solve::FinitePolynomialSolutions>(&result)) {
            values.reserve(finite->roots.size());
            for (const auto& root : finite->roots) values.push_back(root.value);
        }
        return result_ok(Value(kernel_take(lmcas::collections::finite_set(std::move(values), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_asymptotes_by_name(const LmValue* value, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::asymptotes(math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
        return asymptotes_result(std::move(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_continuity_at_by_name(const LmValue* value, const StringObj* variable, const LmValue* point) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto result = require_value(kernel_take(lmcas::calculus::continuity_at(math_argument(value), variable_argument(variable, operation), math_argument(point), math_context()), operation), operation);
        const char* name = "essential";
        switch (result) {
        case lmcas::calculus::Continuity::Continuous: name = "continuous"; break;
        case lmcas::calculus::Continuity::Removable: name = "removable"; break;
        case lmcas::calculus::Continuity::Jump: name = "jump"; break;
        case lmcas::calculus::Continuity::Essential: break;
        }
        return result_ok(new StringObj(name), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_inflection_points_by_name(const LmValue* value, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return inflection_result(kernel_take(lmcas::calculus::inflection_points(
            math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_curvature_by_name(const LmValue* value, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::curvature(math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_curvature_parametric_by_name(const LmValue* x, const LmValue* y, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::curvature_parametric(math_argument(x), math_argument(y), variable_argument(variable, operation), math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_surface_area_x_by_name(const LmValue* value, const StringObj* variable, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::surface_area_of_revolution(math_argument(value), {variable_argument(variable, operation), math_argument(lower), math_argument(upper)}, lmcas::calculus::RevolutionAxis::Independent, math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_surface_area_y_by_name(const LmValue* value, const StringObj* variable, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::surface_area_of_revolution(math_argument(value), {variable_argument(variable, operation), math_argument(lower), math_argument(upper)}, lmcas::calculus::RevolutionAxis::Dependent, math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_inverse_derivative_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* point) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::inverse_derivative(math_argument(value), variable_argument(variable, operation), math_argument(point), math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_inverse_function_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* target) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::preimages(math_argument(value), variable_argument(variable, operation), math_argument(target), lmcas::solve::RootDomain::Complex, math_context()), operation), operation);
        require_conditions(lmcas::solve::conditions(result), operation);
        if (std::holds_alternative<lmcas::solve::AllPolynomialSolutions>(result))
            return result_error(MathErrorCode::Inconclusive, operation, "inverse has infinitely many values");
        std::vector<Expression> values;
        if (const auto* finite = std::get_if<lmcas::solve::FinitePolynomialSolutions>(&result)) {
            values.reserve(finite->roots.size());
            for (const auto& root : finite->roots) values.push_back(root.value);
        }
        return result_ok(Value(kernel_take(lmcas::collections::finite_set(std::move(values), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_asymptotes_by_symbol(const LmValue* value, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::asymptotes(math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
        return asymptotes_result(std::move(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_continuity_at_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* point) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto result = require_value(kernel_take(lmcas::calculus::continuity_at(math_argument(value), variable_argument(variable, operation), math_argument(point), math_context()), operation), operation);
        const char* name = "essential";
        switch (result) {
        case lmcas::calculus::Continuity::Continuous: name = "continuous"; break;
        case lmcas::calculus::Continuity::Removable: name = "removable"; break;
        case lmcas::calculus::Continuity::Jump: name = "jump"; break;
        case lmcas::calculus::Continuity::Essential: break;
        }
        return result_ok(new StringObj(name), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_inflection_points_by_symbol(const LmValue* value, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return inflection_result(kernel_take(lmcas::calculus::inflection_points(
            math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_calculus_inflection_candidates_by_name(const LmValue* value, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return inflection_result(kernel_take(lmcas::calculus::inflection_candidates(
            math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_calculus_inflection_candidates_by_symbol(const LmValue* value, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return inflection_result(kernel_take(lmcas::calculus::inflection_candidates(
            math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_calculus_inflection_points_with_assumptions_by_name(
    const LmValue* context, const LmValue* value, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(context);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return inflection_result(kernel_take(lmcas::calculus::inflection_points(
            math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_calculus_inflection_points_with_assumptions_by_symbol(
    const LmValue* context, const LmValue* value, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(context);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return inflection_result(kernel_take(lmcas::calculus::inflection_points(
            math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_calculus_inflection_candidates_with_assumptions_by_name(
    const LmValue* context, const LmValue* value, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(context);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return inflection_result(kernel_take(lmcas::calculus::inflection_candidates(
            math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_calculus_inflection_candidates_with_assumptions_by_symbol(
    const LmValue* context, const LmValue* value, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(context);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return inflection_result(kernel_take(lmcas::calculus::inflection_candidates(
            math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_curvature_by_symbol(const LmValue* value, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::curvature(math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_curvature_parametric_by_symbol(const LmValue* x, const LmValue* y, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::curvature_parametric(math_argument(x), math_argument(y), variable_argument(variable, operation), math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_surface_area_x_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::surface_area_of_revolution(math_argument(value), {variable_argument(variable, operation), math_argument(lower), math_argument(upper)}, lmcas::calculus::RevolutionAxis::Independent, math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_surface_area_y_by_symbol(const LmValue* value, const LmValue* variable, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::surface_area_of_revolution(math_argument(value), {variable_argument(variable, operation), math_argument(lower), math_argument(upper)}, lmcas::calculus::RevolutionAxis::Dependent, math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_volume_y(const LmValue* value, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::volume_of_revolution(math_argument(value), {kernel_take(lmcas::symbol("y", math_context()), operation), math_argument(lower), math_argument(upper)}, math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_arc_length_y(const LmValue* value, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::arc_length(math_argument(value), {kernel_take(lmcas::symbol("y", math_context()), operation), math_argument(lower), math_argument(upper)}, math_context()), operation), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_total_differential_by_names(const LmValue* value, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto symbols = calculus_internal::symbols(variables, true, operation);
        auto result = kernel_take(lmcas::calculus::total_differential(math_argument(value), symbols, math_context()), operation);
        const auto& derivatives = result.expression();
        auto components = make_owned_object<ArrayObj>();
        for (std::size_t index = 0; index < symbols.size(); ++index) {
            std::vector<TableObj::Entry> entries;
            entries.emplace_back("derivative", Value(kernel_take(derivatives.child(index), operation)));
            entries.emplace_back("variable", object_value(new StringObj(std::string(symbols[index].symbol_name()))));
            components->append(take_object_value(make_owned_object<TableObj>(std::move(entries)), ValueKind::Table));
        }
        return result_ok(geometry_result_value(take_object_value(std::move(components), ValueKind::Obj),
            result.conditions(), result.kind()));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_integrate_multiple_by_names(const LmValue* value, const LmValue* variables, const LmValue* lowers, const LmValue* uppers) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto symbols = calculus_internal::symbols(variables, true, operation);
        const auto a = array_expressions(checked_object<ArrayObj>(lowers), operation);
        const auto b = array_expressions(checked_object<ArrayObj>(uppers), operation);
        if (symbols.size() != a.size() || symbols.size() != b.size())
            return result_error(MathErrorCode::InvalidArgument, operation, "integration arrays have different lengths");
        std::vector<lmcas::IntegrationDomain> steps;
        steps.reserve(symbols.size());
        for (std::size_t index = 0; index < symbols.size(); ++index)
            steps.push_back({symbols[index], a[index], b[index]});
        auto result = kernel_take(lmcas::calculus::integrate_multiple(math_argument(value), steps, math_context()), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_total_differential_by_symbols(const LmValue* value, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto symbols = calculus_internal::symbols(variables, false, operation);
        auto result = kernel_take(lmcas::calculus::total_differential(math_argument(value), symbols, math_context()), operation);
        const auto& derivatives = result.expression();
        auto components = make_owned_object<ArrayObj>();
        for (std::size_t index = 0; index < symbols.size(); ++index) {
            std::vector<TableObj::Entry> entries;
            entries.emplace_back("derivative", Value(kernel_take(derivatives.child(index), operation)));
            entries.emplace_back("variable", object_value(new StringObj(std::string(symbols[index].symbol_name()))));
            components->append(take_object_value(make_owned_object<TableObj>(std::move(entries)), ValueKind::Table));
        }
        return result_ok(geometry_result_value(take_object_value(std::move(components), ValueKind::Obj),
            result.conditions(), result.kind()));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_calculus_integrate_multiple_by_symbols(const LmValue* value, const LmValue* variables, const LmValue* lowers, const LmValue* uppers) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto symbols = calculus_internal::symbols(variables, false, operation);
        const auto a = array_expressions(checked_object<ArrayObj>(lowers), operation);
        const auto b = array_expressions(checked_object<ArrayObj>(uppers), operation);
        if (symbols.size() != a.size() || symbols.size() != b.size())
            return result_error(MathErrorCode::InvalidArgument, operation, "integration arrays have different lengths");
        std::vector<lmcas::IntegrationDomain> steps;
        steps.reserve(symbols.size());
        for (std::size_t index = 0; index < symbols.size(); ++index)
            steps.push_back({symbols[index], a[index], b[index]});
        auto result = kernel_take(lmcas::calculus::integrate_multiple(math_argument(value), steps, math_context()), operation);
        return result_ok(expression_result_value(result));
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_coefficient_radius_by_name(const LmValue* coefficient, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::convergence_radius(math_argument(coefficient),
            variable_argument(variable, operation), math_context()), operation), operation);
        require_conditions(result.conditions, operation);
        return result_ok(Value(std::move(result.value)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_coefficient_radius_by_symbol(const LmValue* coefficient, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::convergence_radius(math_argument(coefficient),
            variable_argument(variable, operation), math_context()), operation), operation);
        require_conditions(result.conditions, operation);
        return result_ok(Value(std::move(result.value)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_coefficient_radius_result_by_name(const LmValue* coefficient, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::convergence_radius(math_argument(coefficient),
            variable_argument(variable, operation), math_context()), operation), operation);
        return conditioned_value(std::move(result.value), result.conditions);
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_coefficient_radius_result_by_symbol(const LmValue* coefficient, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::convergence_radius(math_argument(coefficient),
            variable_argument(variable, operation), math_context()), operation), operation);
        return conditioned_value(std::move(result.value), result.conditions);
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_convergence_radius_result_by_name(const LmValue* value, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto values = array_expressions(checked_object<ArrayObj>(value), operation);
        auto result = require_value(kernel_take(lmcas::analysis::convergence_radius(values, variable_argument(variable, operation), math_context()), operation), operation);
        return conditioned_value(std::move(result.value), result.conditions);
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_limit_inferior_result_by_name(const LmValue* value, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::lim_inf(math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
        return conditioned_value(std::move(result.value), result.conditions);
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_limit_superior_result_by_name(const LmValue* value, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::lim_sup(math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
        return conditioned_value(std::move(result.value), result.conditions);
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_convergence_test_result_by_name(const LmValue* value, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::analysis::convergence_test(math_argument(value), variable_argument(variable, operation), math_context()), operation);
        return convergence_result(result, true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_convergence_radius_result_by_symbol(const LmValue* value, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto values = array_expressions(checked_object<ArrayObj>(value), operation);
        auto result = require_value(kernel_take(lmcas::analysis::convergence_radius(values, variable_argument(variable, operation), math_context()), operation), operation);
        return conditioned_value(std::move(result.value), result.conditions);
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_limit_inferior_result_by_symbol(const LmValue* value, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::lim_inf(math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
        return conditioned_value(std::move(result.value), result.conditions);
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_limit_superior_result_by_symbol(const LmValue* value, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::analysis::lim_sup(math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
        return conditioned_value(std::move(result.value), result.conditions);
    });
}

extern "C" LM_API LmValue* lmx_kernel_series_convergence_test_result_by_symbol(const LmValue* value, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::analysis::convergence_test(math_argument(value), variable_argument(variable, operation), math_context()), operation);
        return convergence_result(result, true, operation);
    });
}
