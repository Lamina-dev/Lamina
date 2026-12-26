#include "runtime/builtin.hpp"
#include "bridge/calculus_internal.hpp"
#include "bridge/cas/conditions.hpp"
#include "runtime/math_result.hpp"
#include "runtime/object/assumptions.hpp"
#include <lmcas/calculus.hpp>
#include <lmcas/functions.hpp>
#include <lmcas/collections.hpp>
#include <lmcas/geometric_calculus.hpp>
#include <lmcas/series.hpp>
#include <lmcas/sets.hpp>
#include <lmcas/expansions.hpp>
#include <lmcas/vector_integrals.hpp>
#include <span>
#include <unordered_set>

using namespace lmx::bridge;
using lmx::bridge::calculus_internal::named_symbol;
using lmx::runtime::AssumptionsObj;
using lmx::runtime::BuiltinArgs;
using lmx::runtime::MathScope;
using lmx::runtime::math_context;
using lmcas::Expression;
using lmx::runtime::TableObj;

namespace {
Expression variable_argument(const StringObj* name, const char* operation) {
    return named_symbol(name->value(), operation);
}

Expression variable_argument(const Value* value, const char* operation) {
    return checked_symbol(math_argument(value), operation);
}

std::size_t series_order(LmInt order, const char* operation, bool positive = false) {
    return calculus_internal::index(order, operation, positive);
}

template<class Variable>
Value expand_series(decltype(&lmcas::analysis::series) expand, BuiltinArgs args,
                    const Variable* variable, const char* operation) {
    const auto* input = &args[0];
    const auto order = lmx::runtime::concrete_integer(args[2], operation);
    auto result = kernel_take(expand(math_argument(input), variable_argument(variable, operation),
        series_order(order, operation), math_context()), operation);
    if (!result) return lmx::runtime::held_call(operation, args.end, 3);
    return lmx::runtime::series_value(std::move(*result));
}

template<class Variable>
Value compare_scales(BuiltinArgs args, const Variable* variable) {
    const char* operation = "compare_scales";
    auto result = kernel_take(lmcas::analysis::compare_scales(math_argument(&args[0]), math_argument(&args[1]),
        variable_argument(variable, operation), math_context()), operation);
    if (!result) return lmx::runtime::held_call(operation, args.end, 3);
    return project_result(*result);
}

Value puiseux_result(const Value* equation, Expression variable, Expression dependent,
    const Value* center, LmInt order, const char* operation) {
    auto branches = require_value(kernel_take(lmcas::analysis::puiseux(math_argument(equation),
        std::move(variable), std::move(dependent), math_argument(center), series_order(order, operation),
        math_context()), operation), operation);
    auto result = make_owned_object<ArrayObj>(branches.size());
    for (std::size_t i = 0; i < branches.size(); ++i)
        result->store(static_cast<LmInt>(i), lmx::runtime::series_value(std::move(branches[i])));
    return take_object_value(std::move(result), ValueKind::Obj);
}

Value intersection_result(const Value* first, const Value* second, Expression x, Expression y,
    const Value* x0, const Value* y0, const char* operation) {
    auto result = require_value(kernel_take(lmcas::analysis::intersection_multiplicity(
        math_argument(first), math_argument(second), std::move(x), std::move(y),
        math_argument(x0), math_argument(y0), math_context()), operation), operation);
    return lmx::runtime::with_conditions(Value(std::move(result.expression)), result.conditions);
}

Value revert_result(const lmcas::algebra::PolynomialCoefficients& result) {
    return lmx::runtime::with_conditions(expressions_value(result.coefficients), result.conditions);
}

Value convergence_result(const std::optional<lmcas::analysis::SeriesConvergence>& result) {
    const char* state = "inconclusive";
    const char* method = "";
    if (result) {
        state = result->verdict == lmcas::analysis::ConvergenceVerdict::Convergent ? "convergent" : "divergent";
        switch (result->method) {
        case lmcas::analysis::ConvergenceMethod::Geometric: method = "geometric"; break;
        case lmcas::analysis::ConvergenceMethod::Power: method = "p-series"; break;
        case lmcas::analysis::ConvergenceMethod::Ratio: method = "ratio"; break;
        case lmcas::analysis::ConvergenceMethod::Term: method = "term"; break;
        case lmcas::analysis::ConvergenceMethod::Leibniz: method = "leibniz"; break;
        case lmcas::analysis::ConvergenceMethod::Raabe: method = "raabe"; break;
        case lmcas::analysis::ConvergenceMethod::Root: method = "root"; break;
        case lmcas::analysis::ConvergenceMethod::Comparison: method = "comparison"; break;
        }
    }
    auto value = lmx::runtime::tuple_value({Value(new StringObj(state)), Value(new StringObj(method))});
    if (!result) return value;
    return lmx::runtime::with_conditions(std::move(value), result->conditions);
}

Value inflection_result(std::optional<lmcas::calculus::InflectionCandidates> result, const char* operation) {
    auto points = require_value(std::move(result), operation);
    return geometry_result_value(expressions_value(points.values), points.conditions);
}

Value asymptotes_result(lmcas::calculus::Asymptotes result) {
    auto oblique = make_owned_object<ArrayObj>();
    for (auto& line : result.oblique) {
        auto pair = make_owned_object<ArrayObj>();
        pair->append(Value(std::move(line.slope)));
        pair->append(Value(std::move(line.intercept)));
        oblique->append(take_object_value(std::move(pair), ValueKind::Obj));
    }
    return lmx::runtime::with_conditions(lmx::runtime::tuple_value({
        expressions_value(result.vertical), expressions_value(result.horizontal),
        take_object_value(std::move(oblique), ValueKind::Obj)}), result.conditions);
}
} // namespace

namespace lmx::runtime::builtins {
Value cas_series_series_by_name(BuiltinArgs args) {
    return expand_series(lmcas::analysis::series, args, checked_object<StringObj>(&args[1]), "series");
}

Value cas_series_series_by_symbol(BuiltinArgs args) {
    return expand_series(lmcas::analysis::series, args, &args[1], "series");
}

Value cas_series_series_at_infinity_by_name(BuiltinArgs args) {
    return expand_series(lmcas::analysis::series_at_infinity, args, checked_object<StringObj>(&args[1]), "series_at_infinity");
}

Value cas_series_series_at_infinity_by_symbol(BuiltinArgs args) {
    return expand_series(lmcas::analysis::series_at_infinity, args, &args[1], "series_at_infinity");
}

Value cas_series_series_diff_by_name(BuiltinArgs args) {
    return expand_series(lmcas::analysis::differentiate_series, args, checked_object<StringObj>(&args[1]), "diff");
}

Value cas_series_series_diff_by_symbol(BuiltinArgs args) {
    return expand_series(lmcas::analysis::differentiate_series, args, &args[1], "diff");
}

Value cas_series_series_integrate_by_name(BuiltinArgs args) {
    return expand_series(lmcas::analysis::integrate_series, args, checked_object<StringObj>(&args[1]), "integrate");
}

Value cas_series_series_integrate_by_symbol(BuiltinArgs args) {
    return expand_series(lmcas::analysis::integrate_series, args, &args[1], "integrate");
}

Value cas_series_series_inverse_by_name(BuiltinArgs args) {
    return expand_series(lmcas::analysis::inverse_series, args, checked_object<StringObj>(&args[1]), "revert");
}

Value cas_series_series_inverse_by_symbol(BuiltinArgs args) {
    return expand_series(lmcas::analysis::inverse_series, args, &args[1], "revert");
}

Value cas_series_series_compare_scales_by_name(BuiltinArgs args) {
    return compare_scales(args, checked_object<StringObj>(&args[2]));
}

Value cas_series_series_compare_scales_by_symbol(BuiltinArgs args) {
    return compare_scales(args, &args[2]);
}

Value cas_series_series_puiseux_by_name(BuiltinArgs args) {
    const auto* equation = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* dependent = checked_object<StringObj>(&args[2]);
    const auto* center = &args[3];
    const auto order = concrete_integer(args[4], "puiseux");
    const char* operation = "puiseux";
    return puiseux_result(equation, variable_argument(variable, operation),
        variable_argument(dependent, operation), center, order, operation);
}

Value cas_series_series_puiseux_by_symbol(BuiltinArgs args) {
    const auto* equation = &args[0];
    const auto* variable = &args[1];
    const auto* dependent = &args[2];
    const auto* center = &args[3];
    const auto order = concrete_integer(args[4], "puiseux");
    const char* operation = "puiseux";
    return puiseux_result(equation, variable_argument(variable, operation),
        variable_argument(dependent, operation), center, order, operation);
}

Value cas_series_series_intersection_multiplicity_by_name(BuiltinArgs args) {
    const auto* first = &args[0];
    const auto* second = &args[1];
    const auto* x = checked_object<StringObj>(&args[2]);
    const auto* y = checked_object<StringObj>(&args[3]);
    const auto* x0 = &args[4];
    const auto* y0 = &args[5];
    const char* operation = "intersection_multiplicity";
    return intersection_result(first, second, variable_argument(x, operation), variable_argument(y, operation),
        x0, y0, operation);
}

Value cas_series_series_intersection_multiplicity_by_symbol(BuiltinArgs args) {
    const auto* first = &args[0];
    const auto* second = &args[1];
    const auto* x = &args[2];
    const auto* y = &args[3];
    const auto* x0 = &args[4];
    const auto* y0 = &args[5];
    const char* operation = "intersection_multiplicity";
    return intersection_result(first, second, variable_argument(x, operation), variable_argument(y, operation),
        x0, y0, operation);
}

Value cas_series_series_coefficient_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* center = &args[2];
    const auto* index = &args[3];
    const char* operation = "series_coefficient";
    auto result = require_value(kernel_take(lmcas::analysis::series_coefficient(math_argument(value),
        variable_argument(variable, operation), math_argument(center), math_argument(index), math_context()), operation), operation);
    return project_result(result);
}

Value cas_series_series_coefficient_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* center = &args[2];
    const auto* index = &args[3];
    const char* operation = "series_coefficient";
    auto result = require_value(kernel_take(lmcas::analysis::series_coefficient(math_argument(value),
        variable_argument(variable, operation), math_argument(center), math_argument(index), math_context()), operation), operation);
    return project_result(result);
}

Value cas_series_computer_algebra_series_add(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "add";
    const auto a = array_expressions(checked_object<ArrayObj>(lhs), operation);
    const auto b = array_expressions(checked_object<ArrayObj>(rhs), operation);
    auto values = kernel_take(lmcas::analysis::add_series(a, b, math_context()), operation);
    return expressions_value(values);
}

Value cas_series_computer_algebra_series_multiply(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const auto order = concrete_integer(args[2], "multiply");
    const char* operation = "multiply";
    const auto a = array_expressions(checked_object<ArrayObj>(lhs), operation);
    const auto b = array_expressions(checked_object<ArrayObj>(rhs), operation);
    auto values = kernel_take(lmcas::analysis::multiply_series(a, b, series_order(order, operation, true), math_context()), operation);
    return expressions_value(values);
}

Value cas_series_computer_algebra_series_compose(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const auto order = concrete_integer(args[2], "compose");
    const char* operation = "compose";
    const auto a = array_expressions(checked_object<ArrayObj>(lhs), operation);
    const auto b = array_expressions(checked_object<ArrayObj>(rhs), operation);
    auto values = kernel_take(lmcas::analysis::compose_series(a, b, series_order(order, operation, true), math_context()), operation);
    return expressions_value(values);
}

Value cas_series_series_multiply_prefix(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "multiply";
    const auto a = array_expressions(checked_object<ArrayObj>(lhs), operation);
    const auto b = array_expressions(checked_object<ArrayObj>(rhs), operation);
    return expressions_value(kernel_take(lmcas::analysis::multiply_series(a, b, math_context()), operation));
}

Value cas_series_series_compose_prefix(BuiltinArgs args) {
    const auto* outer = &args[0];
    const auto* inner = &args[1];
    const char* operation = "compose";
    const auto f = array_expressions(checked_object<ArrayObj>(outer), operation);
    const auto g = array_expressions(checked_object<ArrayObj>(inner), operation);
    return expressions_value(kernel_take(lmcas::analysis::compose_series(f, g, math_context()), operation));
}

Value cas_series_series_revert(BuiltinArgs args) {
    const auto* input = &args[0];
    const auto order = concrete_integer(args[1], "revert");
    const char* operation = "revert";
    const auto f = array_expressions(checked_object<ArrayObj>(input), operation);
    return revert_result(kernel_take(lmcas::analysis::revert_series(
        f, series_order(order, operation, true), math_context()), operation));
}

Value cas_series_series_revert_prefix(BuiltinArgs args) {
    const auto* input = &args[0];
    const char* operation = "revert";
    const auto f = array_expressions(checked_object<ArrayObj>(input), operation);
    return revert_result(kernel_take(lmcas::analysis::revert_series(f, math_context()), operation));
}

Value cas_calculus_computer_algebra_calculus_inverse_derivative_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* point = &args[2];
    const char* operation = "inverse_derivative";
    auto result = require_value(kernel_take(lmcas::calculus::inverse_derivative(math_argument(value), variable_argument(variable, operation), math_argument(point), math_context()), operation), operation);
    return project_result(result);
}

Value cas_calculus_computer_algebra_calculus_inverse_function_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* target = &args[2];
    const char* operation = "inverse_function";
    auto result = require_value(kernel_take(lmcas::calculus::preimages(math_argument(value), variable_argument(variable, operation), math_argument(target), lmcas::solve::RootDomain::Complex, math_context()), operation), operation);
    if (std::holds_alternative<lmcas::solve::AllPolynomialSolutions>(result))
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "inverse has infinitely many values"});
    std::vector<Expression> values;
    if (const auto* finite = std::get_if<lmcas::solve::FinitePolynomialSolutions>(&result)) {
        values.reserve(finite->roots.size());
        for (const auto& root : finite->roots) values.push_back(root.value);
    }
    return lmx::runtime::with_conditions(Value(kernel_take(
        lmcas::collections::finite_set(std::move(values), math_context()), operation)),
        lmcas::solve::conditions(result));
}

Value cas_calculus_computer_algebra_calculus_asymptotes_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const char* operation = "asymptotes";
    auto result = require_value(kernel_take(lmcas::calculus::asymptotes(math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
    return asymptotes_result(std::move(result));
}

Value cas_calculus_computer_algebra_calculus_continuity_at_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* point = &args[2];
    const char* operation = "continuity_at";
    const auto result = require_value(kernel_take(lmcas::calculus::continuity_at(math_argument(value), variable_argument(variable, operation), math_argument(point), math_context()), operation), operation);
    const char* name = "essential";
    switch (result) {
    case lmcas::calculus::Continuity::Continuous: name = "continuous"; break;
    case lmcas::calculus::Continuity::Removable: name = "removable"; break;
    case lmcas::calculus::Continuity::Jump: name = "jump"; break;
    case lmcas::calculus::Continuity::Essential: break;
    }
    return Value(new StringObj(name), ValueKind::Obj);
}

Value cas_calculus_computer_algebra_calculus_inflection_points_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const char* operation = "inflection_points";
    return inflection_result(kernel_take(lmcas::calculus::inflection_points(
        math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
}

Value cas_calculus_computer_algebra_calculus_curvature_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const char* operation = "curvature";
    auto result = kernel_take(lmcas::calculus::curvature(math_argument(value), variable_argument(variable, operation), math_context()), operation);
    if (!result) {
        auto fn = kernel_take(lmcas::symbolic_function("curvature", 2, math_context()), operation);
        auto held = kernel_take(lmcas::apply(fn, {math_argument(value), variable_argument(variable, operation)}, math_context()), operation);
        return lmx::runtime::with_conditions(Value(std::move(held)), {}, true);
    }
    return project_result(*result);
}

Value cas_calculus_computer_algebra_calculus_curvature_parametric_by_name(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* y = &args[1];
    const auto* variable = checked_object<StringObj>(&args[2]);
    const char* operation = "curvature_parametric";
    auto result = require_value(kernel_take(lmcas::calculus::curvature_parametric(math_argument(x), math_argument(y), variable_argument(variable, operation), math_context()), operation), operation);
    return project_result(result);
}
} // namespace lmx::runtime::builtins

namespace {
Value surface_area(const Value* value, Expression variable, const Value* lower, const Value* upper,
                     lmcas::calculus::RevolutionAxis axis, const char* operation) {
    lmcas::IntegrationDomain domain{std::move(variable), math_argument(lower), math_argument(upper)};
    auto conditions = calculus_internal::interval_conditions(*value, domain.variable,
        domain.lower, domain.upper, operation);
    auto result = require_value(kernel_take(lmcas::calculus::surface_area_of_revolution(
        math_argument(value), std::move(domain), axis, math_context()), operation), operation);
    return lmx::runtime::with_conditions(project_result(result), conditions);
}
}

namespace lmx::runtime::builtins {
Value cas_calculus_computer_algebra_calculus_surface_area_x_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* lower = &args[2];
    const auto* upper = &args[3];
    const char* operation = "surface_area_revolution_x";
    return surface_area(value, variable_argument(variable, operation), lower, upper,
        lmcas::calculus::RevolutionAxis::Independent, operation);
}

Value cas_calculus_computer_algebra_calculus_surface_area_y_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* lower = &args[2];
    const auto* upper = &args[3];
    const char* operation = "surface_area_revolution_y";
    return surface_area(value, variable_argument(variable, operation), lower, upper,
        lmcas::calculus::RevolutionAxis::Dependent, operation);
}

Value cas_calculus_computer_algebra_calculus_inverse_derivative_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* point = &args[2];
    const char* operation = "inverse_derivative";
    auto result = require_value(kernel_take(lmcas::calculus::inverse_derivative(math_argument(value), variable_argument(variable, operation), math_argument(point), math_context()), operation), operation);
    return project_result(result);
}

Value cas_calculus_computer_algebra_calculus_inverse_function_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* target = &args[2];
    const char* operation = "inverse_function";
    auto result = require_value(kernel_take(lmcas::calculus::preimages(math_argument(value), variable_argument(variable, operation), math_argument(target), lmcas::solve::RootDomain::Complex, math_context()), operation), operation);
    if (std::holds_alternative<lmcas::solve::AllPolynomialSolutions>(result))
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "inverse has infinitely many values"});
    std::vector<Expression> values;
    if (const auto* finite = std::get_if<lmcas::solve::FinitePolynomialSolutions>(&result)) {
        values.reserve(finite->roots.size());
        for (const auto& root : finite->roots) values.push_back(root.value);
    }
    return lmx::runtime::with_conditions(Value(kernel_take(
        lmcas::collections::finite_set(std::move(values), math_context()), operation)),
        lmcas::solve::conditions(result));
}

Value cas_calculus_computer_algebra_calculus_asymptotes_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const char* operation = "asymptotes";
    auto result = require_value(kernel_take(lmcas::calculus::asymptotes(math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
    return asymptotes_result(std::move(result));
}

Value cas_calculus_computer_algebra_calculus_continuity_at_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* point = &args[2];
    const char* operation = "continuity_at";
    const auto result = require_value(kernel_take(lmcas::calculus::continuity_at(math_argument(value), variable_argument(variable, operation), math_argument(point), math_context()), operation), operation);
    const char* name = "essential";
    switch (result) {
    case lmcas::calculus::Continuity::Continuous: name = "continuous"; break;
    case lmcas::calculus::Continuity::Removable: name = "removable"; break;
    case lmcas::calculus::Continuity::Jump: name = "jump"; break;
    case lmcas::calculus::Continuity::Essential: break;
    }
    return Value(new StringObj(name), ValueKind::Obj);
}

Value cas_calculus_computer_algebra_calculus_inflection_points_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const char* operation = "inflection_points";
    return inflection_result(kernel_take(lmcas::calculus::inflection_points(
        math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
}

Value cas_calculus_calculus_inflection_candidates_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const char* operation = "inflection_candidates";
    return inflection_result(kernel_take(lmcas::calculus::inflection_candidates(
        math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
}

Value cas_calculus_calculus_inflection_candidates_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const char* operation = "inflection_candidates";
    return inflection_result(kernel_take(lmcas::calculus::inflection_candidates(
        math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
}

Value cas_calculus_calculus_inflection_points_with_assumptions_by_name(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* value = &args[1];
    const auto* variable = checked_object<StringObj>(&args[2]);
    const char* operation = "inflection_points";
    const auto* assumptions = checked_object<AssumptionsObj>(context);
    MathScope scope(assumptions->snapshot());
    return inflection_result(kernel_take(lmcas::calculus::inflection_points(
        math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
}

Value cas_calculus_calculus_inflection_points_with_assumptions_by_symbol(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* value = &args[1];
    const auto* variable = &args[2];
    const char* operation = "inflection_points";
    const auto* assumptions = checked_object<AssumptionsObj>(context);
    MathScope scope(assumptions->snapshot());
    return inflection_result(kernel_take(lmcas::calculus::inflection_points(
        math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
}

Value cas_calculus_calculus_inflection_candidates_with_assumptions_by_name(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* value = &args[1];
    const auto* variable = checked_object<StringObj>(&args[2]);
    const char* operation = "inflection_candidates";
    const auto* assumptions = checked_object<AssumptionsObj>(context);
    MathScope scope(assumptions->snapshot());
    return inflection_result(kernel_take(lmcas::calculus::inflection_candidates(
        math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
}

Value cas_calculus_calculus_inflection_candidates_with_assumptions_by_symbol(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* value = &args[1];
    const auto* variable = &args[2];
    const char* operation = "inflection_candidates";
    const auto* assumptions = checked_object<AssumptionsObj>(context);
    MathScope scope(assumptions->snapshot());
    return inflection_result(kernel_take(lmcas::calculus::inflection_candidates(
        math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
}

Value cas_calculus_computer_algebra_calculus_curvature_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const char* operation = "curvature";
    auto result = kernel_take(lmcas::calculus::curvature(math_argument(value), variable_argument(variable, operation), math_context()), operation);
    if (!result) {
        auto fn = kernel_take(lmcas::symbolic_function("curvature", 2, math_context()), operation);
        auto held = kernel_take(lmcas::apply(fn, {math_argument(value), variable_argument(variable, operation)}, math_context()), operation);
        return lmx::runtime::with_conditions(Value(std::move(held)), {}, true);
    }
    return project_result(*result);
}

Value cas_calculus_computer_algebra_calculus_curvature_parametric_by_symbol(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* y = &args[1];
    const auto* variable = &args[2];
    const char* operation = "curvature_parametric";
    auto result = require_value(kernel_take(lmcas::calculus::curvature_parametric(math_argument(x), math_argument(y), variable_argument(variable, operation), math_context()), operation), operation);
    return project_result(result);
}

Value cas_calculus_computer_algebra_calculus_surface_area_x_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* lower = &args[2];
    const auto* upper = &args[3];
    const char* operation = "surface_area_revolution_x";
    return surface_area(value, variable_argument(variable, operation), lower, upper,
        lmcas::calculus::RevolutionAxis::Independent, operation);
}

Value cas_calculus_computer_algebra_calculus_surface_area_y_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* lower = &args[2];
    const auto* upper = &args[3];
    const char* operation = "surface_area_revolution_y";
    return surface_area(value, variable_argument(variable, operation), lower, upper,
        lmcas::calculus::RevolutionAxis::Dependent, operation);
}

Value cas_calculus_computer_algebra_calculus_volume_y(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* lower = &args[1];
    const auto* upper = &args[2];
    const char* operation = "volume_revolution_y";
    lmcas::IntegrationDomain domain{named_symbol("y", operation), math_argument(lower), math_argument(upper)};
    auto conditions = calculus_internal::interval_conditions(*value, domain.variable,
        domain.lower, domain.upper, operation);
    auto result = require_value(kernel_take(lmcas::calculus::volume_of_revolution(
        math_argument(value), std::move(domain), math_context()), operation), operation);
    return lmx::runtime::with_conditions(project_result(result), conditions);
}

Value cas_calculus_computer_algebra_calculus_arc_length_y(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* lower = &args[1];
    const auto* upper = &args[2];
    const char* operation = "arc_length_y";
    lmcas::IntegrationDomain domain{named_symbol("y", operation), math_argument(lower), math_argument(upper)};
    auto conditions = calculus_internal::interval_conditions(*value, domain.variable,
        domain.lower, domain.upper, operation);
    auto result = require_value(kernel_take(lmcas::calculus::arc_length(
        math_argument(value), std::move(domain), math_context()), operation), operation);
    return lmx::runtime::with_conditions(project_result(result), conditions);
}

Value cas_calculus_computer_algebra_calculus_total_differential_by_names(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const char* operation = "total_differential";
    const auto symbols = calculus_internal::symbols(variables, true, operation);
    auto scope = operand_scope(operation, *value);
    auto result = kernel_take(lmcas::calculus::total_differential(math_argument(value), symbols, math_context()), operation);
    const auto& derivatives = result.expression();
    auto components = make_owned_object<ArrayObj>();
    for (std::size_t index = 0; index < symbols.size(); ++index) {
        std::vector<TableObj::Entry> entries;
        entries.emplace_back("derivative", Value(kernel_take(derivatives.child(index), operation)));
        entries.emplace_back("variable", object_value(new StringObj(std::string(symbols[index].symbol_name()))));
        components->append(take_object_value(make_owned_object<TableObj>(std::move(entries)), ValueKind::Table));
    }
    return geometry_result_value(take_object_value(std::move(components), ValueKind::Obj),
        result.conditions(), result.kind());
}

Value cas_calculus_computer_algebra_calculus_integrate_multiple_by_names(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const auto* lowers = &args[2];
    const auto* uppers = &args[3];
    const char* operation = "integrate_multiple";
    const auto symbols = calculus_internal::symbols(variables, true, operation);
    const auto a = array_expressions(checked_object<ArrayObj>(lowers), operation);
    const auto b = array_expressions(checked_object<ArrayObj>(uppers), operation);
    if (symbols.size() != a.size() || symbols.size() != b.size())
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "integration arrays have different lengths"});
    std::vector<lmcas::IntegrationDomain> steps;
    steps.reserve(symbols.size());
    for (std::size_t index = 0; index < symbols.size(); ++index)
        steps.push_back({symbols[index], a[index], b[index]});
    auto result = kernel_take(lmcas::calculus::integrate_multiple(math_argument(value), steps, math_context()), operation);
    return project_result(result);
}

Value cas_calculus_computer_algebra_calculus_total_differential_by_symbols(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const char* operation = "total_differential";
    const auto symbols = calculus_internal::symbols(variables, false, operation);
    auto scope = operand_scope(operation, *value);
    auto result = kernel_take(lmcas::calculus::total_differential(math_argument(value), symbols, math_context()), operation);
    const auto& derivatives = result.expression();
    auto components = make_owned_object<ArrayObj>();
    for (std::size_t index = 0; index < symbols.size(); ++index) {
        std::vector<TableObj::Entry> entries;
        entries.emplace_back("derivative", Value(kernel_take(derivatives.child(index), operation)));
        entries.emplace_back("variable", object_value(new StringObj(std::string(symbols[index].symbol_name()))));
        components->append(take_object_value(make_owned_object<TableObj>(std::move(entries)), ValueKind::Table));
    }
    return geometry_result_value(take_object_value(std::move(components), ValueKind::Obj),
        result.conditions(), result.kind());
}

Value cas_calculus_computer_algebra_calculus_integrate_multiple_by_symbols(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const auto* lowers = &args[2];
    const auto* uppers = &args[3];
    const char* operation = "integrate_multiple";
    const auto symbols = calculus_internal::symbols(variables, false, operation);
    const auto a = array_expressions(checked_object<ArrayObj>(lowers), operation);
    const auto b = array_expressions(checked_object<ArrayObj>(uppers), operation);
    if (symbols.size() != a.size() || symbols.size() != b.size())
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "integration arrays have different lengths"});
    std::vector<lmcas::IntegrationDomain> steps;
    steps.reserve(symbols.size());
    for (std::size_t index = 0; index < symbols.size(); ++index)
        steps.push_back({symbols[index], a[index], b[index]});
    auto result = kernel_take(lmcas::calculus::integrate_multiple(math_argument(value), steps, math_context()), operation);
    return project_result(result);
}

Value cas_series_fourier_coefficients(BuiltinArgs args) {
    const char* operation = "fourier_coefficients";
    auto result = require_value(kernel_take(lmcas::analysis::fourier_coefficients(
        math_argument(&args[0]), variable_argument(&args[1], operation), math_argument(&args[2]),
        variable_argument(&args[3], operation), math_context()), operation), operation);
    return with_conditions(tuple_value({Value(std::move(result.constant)), Value(std::move(result.cosine)),
        Value(std::move(result.sine)), Value(std::move(result.endpoint_sum))}), result.conditions);
}

Value cas_series_linear_recurrence(BuiltinArgs args) {
    const char* operation = "linear_recurrence";
    auto result = require_value(kernel_take(lmcas::analysis::linear_recurrence(
        array_expressions(checked_object<ArrayObj>(&args[0]), operation), math_argument(&args[1]),
        array_expressions(checked_object<ArrayObj>(&args[2]), operation), math_argument(&args[3]),
        variable_argument(&args[4], operation), math_context()), operation), operation);
    return with_conditions(tuple_value({Value(std::move(result.value)),
        result.limit ? Value(std::move(*result.limit)) : Value{}}), result.conditions);
}

Value cas_series_euler_maclaurin(BuiltinArgs args) {
    const char* operation = "euler_maclaurin";
    const auto order = lmx::runtime::concrete_integer(args[3], operation);
    auto result = require_value(kernel_take(lmcas::analysis::euler_maclaurin(
        math_argument(&args[0]), variable_argument(&args[1], operation), math_argument(&args[2]),
        series_order(order, operation), math_context()), operation), operation);
    return with_conditions(tuple_value({Value(std::move(result.value)), Value(std::move(result.error))}),
        result.conditions);
}

Value cas_series_convergence_interval(BuiltinArgs args) {
    const char* operation = "convergence_interval";
    auto& context = math_context();
    auto result = require_value(kernel_take(lmcas::analysis::convergence_interval(math_argument(&args[0]),
        variable_argument(&args[1], operation), variable_argument(&args[2], operation), context), operation), operation);
    auto conditional = require_value(kernel_take(lmcas::sets::difference(
        result.interval, result.absolute, context), operation), operation);
    auto divergent = require_value(kernel_take(lmcas::sets::complement(result.interval, context), operation), operation);
    return with_conditions(tuple_value({Value(std::move(result.interval)), Value(std::move(result.absolute)),
        Value(std::move(conditional)), Value(std::move(divergent))}), result.conditions);
}

Value cas_series_series_coefficient_radius_result_by_name(BuiltinArgs args) {
    const auto* coefficient = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const char* operation = "convergence_radius";
    auto result = require_value(kernel_take(lmcas::analysis::convergence_radius(math_argument(coefficient),
        variable_argument(variable, operation), math_context()), operation), operation);
    return with_conditions(Value(std::move(result.value)), result.conditions);
}

Value cas_series_series_coefficient_radius_result_by_symbol(BuiltinArgs args) {
    const auto* coefficient = &args[0];
    const auto* variable = &args[1];
    const char* operation = "convergence_radius";
    auto result = require_value(kernel_take(lmcas::analysis::convergence_radius(math_argument(coefficient),
        variable_argument(variable, operation), math_context()), operation), operation);
    return with_conditions(Value(std::move(result.value)), result.conditions);
}

Value cas_series_series_convergence_radius_result_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const char* operation = "convergence_radius";
    const auto values = array_expressions(checked_object<ArrayObj>(value), operation);
    auto result = require_value(kernel_take(lmcas::analysis::convergence_radius(values, variable_argument(variable, operation), math_context()), operation), operation);
    return with_conditions(Value(std::move(result.value)), result.conditions);
}

Value cas_series_series_limit_inferior_result_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const char* operation = "limit_inferior";
    auto result = require_value(kernel_take(lmcas::analysis::lim_inf(math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
    return with_conditions(Value(std::move(result.value)), result.conditions);
}

Value cas_series_series_limit_superior_result_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const char* operation = "limit_superior";
    auto result = require_value(kernel_take(lmcas::analysis::lim_sup(math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
    return with_conditions(Value(std::move(result.value)), result.conditions);
}

Value cas_series_series_convergence_test_result_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const char* operation = "convergence_test";
    auto result = kernel_take(lmcas::analysis::convergence_test(math_argument(value), variable_argument(variable, operation), math_context()), operation);
    return convergence_result(result);
}

Value cas_series_series_convergence_radius_result_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const char* operation = "convergence_radius";
    const auto values = array_expressions(checked_object<ArrayObj>(value), operation);
    auto result = require_value(kernel_take(lmcas::analysis::convergence_radius(values, variable_argument(variable, operation), math_context()), operation), operation);
    return with_conditions(Value(std::move(result.value)), result.conditions);
}

Value cas_series_series_limit_inferior_result_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const char* operation = "limit_inferior";
    auto result = require_value(kernel_take(lmcas::analysis::lim_inf(math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
    return with_conditions(Value(std::move(result.value)), result.conditions);
}

Value cas_series_series_limit_superior_result_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const char* operation = "limit_superior";
    auto result = require_value(kernel_take(lmcas::analysis::lim_sup(math_argument(value), variable_argument(variable, operation), math_context()), operation), operation);
    return with_conditions(Value(std::move(result.value)), result.conditions);
}

Value cas_series_series_convergence_test_result_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const char* operation = "convergence_test";
    auto result = kernel_take(lmcas::analysis::convergence_test(math_argument(value), variable_argument(variable, operation), math_context()), operation);
    return convergence_result(result);
}
} // namespace lmx::runtime::builtins

namespace {

// A closed specialization may change a coefficient, not the expansion coordinate.
bool series_substitution(const Value& input, const Expression& remainder,
    std::span<const lmcas::Rule> rules, const char* operation) {
    std::unordered_set<std::string_view> sources, targets;
    for (const auto& rule : rules) {
        if (rule.left().symbol_domain() != lmcas::SymbolDomain::Complex) return false;
        if (rule.right().symbol_domain() == lmcas::SymbolDomain::Complex) {
            if (!targets.insert(rule.right().symbol_name()).second) return false;
        } else {
            if (rule.right().shape() != lmcas::Shape{} ||
                !kernel_take(lmcas::free_variables(rule.right(), math_context()), operation).empty()) return false;
            const auto finite = kernel_take(lmcas::semantics::query(rule.right(), lmcas::semantics::Property::Finite,
                math_context()), operation);
            if (finite.verdict() != lmcas::semantics::Verdict::Proven || !finite.conditions().empty()) return false;
            for (const auto& coordinate : kernel_take(lmcas::free_variables(remainder, math_context()), operation))
                if (lmcas::same_structure(coordinate, rule.left())) return false;
        }
        sources.insert(rule.left().symbol_name());
    }
    for (auto name : sources) targets.erase(name);
    if (targets.empty()) return true;
    const auto collides = [&](const Expression& value, const Expression* bound = nullptr) {
        for (const auto& variable : kernel_take(lmcas::free_variables(value, math_context()), operation))
            if (targets.contains(variable.symbol_name()) && (!bound || !lmcas::same_structure(variable, *bound)))
                return true;
        return false;
    };
    if (collides(input.math_val)) return false;
    for (const auto& condition : input.math_info->conditions)
        if (collides(condition.subject, condition.scope ? &condition.scope->variable : nullptr) ||
            (condition.scope && collides(condition.scope->interval))) return false;
    return true;
}

Value expansion_part(const Value* value, size_t index, const char* operation) {
    const auto& input = *value;
    const auto* source = series_source(input);
    if (!source)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "expected a series expansion"});
    return lmx::runtime::inherit_math_info(Value(index ? source->remainder : source->value), input);
}
}

namespace lmx::bridge::cas {
std::optional<Value> rename_series(const Value& input, Substitution rules, const char* operation) {
    const auto* source = series_source(input);
    if (!source || !series_substitution(input, source->remainder, {rules.entries, rules.count}, operation))
        return std::nullopt;
    auto result = runtime::series_value({
        kernel_take(rules.apply(source->value, math_context()), operation),
        kernel_take(rules.apply(source->remainder, math_context()), operation),
        kernel_take(rules.specialize(input.math_info->conditions, math_context()), operation)});
    return runtime::with_conditions(std::move(result), {}, input.math_info->unevaluated);
}
} // namespace lmx::bridge::cas

namespace lmx::runtime::builtins {
Value cas_series_series_remainder(BuiltinArgs args) {
    const auto* value = &args[0];
    return expansion_part(value, 1, "remainder");
}

Value cas_series_series_remove_remainder(BuiltinArgs args) {
    const auto* value = &args[0];
    return expansion_part(value, 0, "remove_remainder");
}
} // namespace lmx::runtime::builtins
