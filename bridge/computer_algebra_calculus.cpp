#include "runtime/builtin.hpp"
#include "bridge/calculus_internal.hpp"
#include "bridge/cas/conditions.hpp"
#include "bridge/cas/solutions.hpp"
#include "runtime/object/tuple.hpp"
#include <lmcas/calculus.hpp>
#include <lmcas/extrema.hpp>
#include <lmcas/geometric_calculus.hpp>
#include <lmcas/numeric_quadrature.hpp>
#include <lmcas/text.hpp>
#include <limits>

using namespace lmx::bridge;
using namespace lmx::bridge::calculus_internal;
using lmx::runtime::math_context;

namespace {
Value quadrature_result(lmcas::numeric::QuadratureEstimate estimate,
    const std::vector<lmcas::semantics::Condition>& conditions, const char* operation) {
    using Stop = lmcas::numeric::QuadratureStop;
    const char* failure = nullptr;
    switch (estimate.stop) {
    case Stop::Complete: break;
    case Stop::EvaluationLimit: failure = "quadrature evaluation limit"; break;
    case Stop::DepthLimit: failure = "quadrature depth limit"; break;
    case Stop::LevelLimit: failure = "quadrature level limit"; break;
    case Stop::RoundoffLimit: failure = "quadrature roundoff limit"; break;
    }
    if (failure) throw lmx::runtime::VmFault({MathErrorCode::ConvergenceFailure, operation, failure});
    if (!estimate.value || !estimate.absolute_error)
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "quadrature estimate is incomplete"});
    auto fields = std::make_unique<Value[]>(2);
    fields[0] = Value(std::move(*estimate.value));
    fields[1] = Value(std::move(*estimate.absolute_error));
    auto tuple = make_owned_object<lmx::runtime::TupleObj>(fields.get(), 2);
    fields.release();
    return lmx::runtime::with_conditions(take_object_value(std::move(tuple), ValueKind::Tuple), conditions);
}

Value quadrature(lmcas::numeric::QuadratureMethod method,
    const Value* value, lmcas::Expression variable, const Value* lower, const Value* upper,
    LmInt count, const Value* tolerance, LmInt precision, const char* operation, const Value* points = nullptr) {
    lmcas::numeric::QuadratureControls controls{};
    controls.maximum_evaluations = std::numeric_limits<std::size_t>::max();
    if (points) controls.breakpoints = array_expressions(checked_object<ArrayObj>(points), operation);
    if (method == lmcas::numeric::QuadratureMethod::Simpson) controls.panels = index(count, operation, true);
    else if (method == lmcas::numeric::QuadratureMethod::Legendre) controls.order = index(count, operation, true);
    else {
        controls.maximum_depth = index(count, operation, true);
        controls.absolute_tolerance = math_argument(tolerance);
        controls.relative_tolerance = kernel_take(lmcas::integer(0, math_context()), operation);
    }
    const auto& input = *value;
    auto a = math_argument(lower), b = math_argument(upper);
    auto conditions = interval_conditions(input, variable, a, b, operation);
    // Simpson samples both endpoints, unlike the open interval certificate.
    if (method == lmcas::numeric::QuadratureMethod::Simpson && input.math_info && !input.math_info->conditions.empty()) {
        for (const auto* endpoint : {&a, &b}) {
            auto rule = kernel_take(lmcas::rule(variable, *endpoint, math_context()), operation);
            for (auto& condition : cas::substitute_conditions(input.math_info->conditions, rule, operation))
                conditions.push_back(std::move(condition));
        }
    }
    auto function = kernel_take(lmcas::numeric::scalar_function(math_argument(value), std::move(variable), math_context()), operation);
    lmcas::numeric::QuadratureProblem problem{method, std::move(controls), std::move(function), std::move(a), std::move(b)};
    return quadrature_result(kernel_take(lmcas::numeric::quadrature_estimate(problem, precision, math_context()),
        operation), conditions, operation);
}

Value extrema_result(lmcas::Outcome<std::optional<lmcas::calculus::GlobalExtrema>> result) {
    auto bounds = require_value(kernel_take(std::move(result), "global_extrema"), "global_extrema");
    const auto points = [](const lmcas::calculus::GlobalBound& bound) {
        sequence_budget(bound.points.size(), "global_extrema");
        auto rows = make_owned_object<ArrayObj>(bound.points.size());
        LmInt index = 0;
        for (const auto& row : bound.points) rows->store(index++, expressions_value(row));
        return take_object_value(std::move(rows));
    };
    return lmx::runtime::with_conditions(lmx::runtime::tuple_value({
        Value(std::move(bounds.infimum.value)), points(bounds.infimum),
        Value(std::move(bounds.supremum.value)), points(bounds.supremum)}), bounds.conditions);
}

Value level_extrema(lmx::runtime::BuiltinArgs args, bool restricted) {
    const char* operation = "global_extrema";
    const auto* expressions = restricted ? &args[3] : nullptr;
    std::vector<lmcas::solve::Inequality> restrictions;
    if (restricted) restrictions = cas::inequality_arguments(expressions, &args[4], operation);
    return extrema_result(lmcas::calculus::global_extrema(math_argument(&args[0]), math_argument(&args[1]),
        symbols(&args[2], false, operation), restrictions, math_context(),
        cas::inherited_conditions({&args[0], &args[1], &args[2], expressions})));
}
}

namespace lmx::runtime::builtins {
Value cas_computer_algebra_integrate_simpson_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* lower = &args[2];
    const auto* upper = &args[3];
    const auto intervals = concrete_integer(args[4], "integrate_simpson");
    const auto precision = concrete_integer(args[5], "integrate_simpson");
    const char* operation = "integrate_simpson";
    return quadrature(lmcas::numeric::QuadratureMethod::Simpson, value, named_symbol(variable->value(), operation), lower, upper, intervals, nullptr, precision, operation);
}

Value cas_computer_algebra_integrate_simpson_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* lower = &args[2];
    const auto* upper = &args[3];
    const auto intervals = concrete_integer(args[4], "integrate_simpson");
    const auto precision = concrete_integer(args[5], "integrate_simpson");
    const char* operation = "integrate_simpson";
    return quadrature(lmcas::numeric::QuadratureMethod::Simpson, value, checked_symbol(math_argument(variable), operation), lower, upper, intervals, nullptr, precision, operation);
}

Value cas_computer_algebra_integrate_gaussian_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* lower = &args[2];
    const auto* upper = &args[3];
    const auto points = concrete_integer(args[4], "integrate_gaussian");
    const auto precision = concrete_integer(args[5], "integrate_gaussian");
    const char* operation = "integrate_gaussian";
    return quadrature(lmcas::numeric::QuadratureMethod::Legendre, value, named_symbol(variable->value(), operation), lower, upper, points, nullptr, precision, operation);
}

Value cas_computer_algebra_integrate_gaussian_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* lower = &args[2];
    const auto* upper = &args[3];
    const auto points = concrete_integer(args[4], "integrate_gaussian");
    const auto precision = concrete_integer(args[5], "integrate_gaussian");
    const char* operation = "integrate_gaussian";
    return quadrature(lmcas::numeric::QuadratureMethod::Legendre, value, checked_symbol(math_argument(variable), operation), lower, upper, points, nullptr, precision, operation);
}

static Value adaptive(BuiltinArgs args, bool named, const Value* points) {
    constexpr auto operation = "integrate_adaptive";
    auto variable = named ? named_symbol(checked_object<StringObj>(&args[1])->value(), operation)
                          : checked_symbol(math_argument(&args[1]), operation);
    const auto depth = concrete_integer(args[5], operation);
    const auto precision = concrete_integer(args[6], operation);
    return quadrature(lmcas::numeric::QuadratureMethod::GaussKronrod, &args[0], std::move(variable),
        &args[2], &args[3], depth, &args[4], precision, operation, points);
}

Value cas_computer_algebra_integrate_adaptive_by_name(BuiltinArgs args) {
    return adaptive(args, true, nullptr);
}
Value cas_computer_algebra_integrate_adaptive_by_symbol(BuiltinArgs args) {
    return adaptive(args, false, nullptr);
}
Value cas_computer_algebra_integrate_adaptive_by_name_points(BuiltinArgs args) {
    return adaptive(args, true, &args[7]);
}
Value cas_computer_algebra_integrate_adaptive_by_symbol_points(BuiltinArgs args) {
    return adaptive(args, false, &args[7]);
}

Value cas_calculus_computer_algebra_calculus_gradient_by_names(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const char* operation = "gradient";
    auto scope = operand_scope(operation, *value);
    auto result = kernel_take(lmcas::calculus::total_differential(math_argument(value), symbols(variables, true, operation), math_context()), operation);
    return geometry_result_value(vector_value(result.expression(), operation), result.conditions(), result.kind());
}

Value cas_calculus_computer_algebra_calculus_gradient_by_symbols(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const char* operation = "gradient";
    auto scope = operand_scope(operation, *value);
    auto result = kernel_take(lmcas::calculus::total_differential(math_argument(value), symbols(variables, false, operation), math_context()), operation);
    return geometry_result_value(vector_value(result.expression(), operation), result.conditions(), result.kind());
}

Value cas_geometry_computer_algebra_calculus_divergence_by_names(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const char* operation = "divergence";
    auto scope = operand_scope(operation, *value);
    auto result = kernel_take(lmcas::calculus::divergence(vector_argument(value, operation), symbols(variables, true, operation), math_context()), operation);
    return geometry_result_value(Value(result.expression()), result.conditions(), result.kind());
}

Value cas_geometry_computer_algebra_calculus_divergence_by_symbols(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const char* operation = "divergence";
    auto scope = operand_scope(operation, *value);
    auto result = kernel_take(lmcas::calculus::divergence(vector_argument(value, operation), symbols(variables, false, operation), math_context()), operation);
    return geometry_result_value(Value(result.expression()), result.conditions(), result.kind());
}

Value cas_geometry_computer_algebra_calculus_curl_by_names(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const char* operation = "curl";
    auto scope = operand_scope(operation, *value);
    auto result = kernel_take(lmcas::calculus::curl(vector_argument(value, operation), symbols(variables, true, operation), math_context()), operation);
    return geometry_result_value(vector_value(result.expression(), operation), result.conditions(), result.kind());
}

Value cas_geometry_computer_algebra_calculus_curl_by_symbols(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const char* operation = "curl";
    auto scope = operand_scope(operation, *value);
    auto result = kernel_take(lmcas::calculus::curl(vector_argument(value, operation), symbols(variables, false, operation), math_context()), operation);
    return geometry_result_value(vector_value(result.expression(), operation), result.conditions(), result.kind());
}

Value cas_calculus_computer_algebra_calculus_laplacian_by_names(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const char* operation = "laplacian";
    auto scope = operand_scope(operation, *value);
    auto result = kernel_take(lmcas::calculus::laplacian(math_argument(value), symbols(variables, true, operation), math_context()), operation);
    return geometry_result_value(Value(result.expression()), result.conditions(), result.kind());
}

Value cas_calculus_computer_algebra_calculus_laplacian_by_symbols(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const char* operation = "laplacian";
    auto scope = operand_scope(operation, *value);
    auto result = kernel_take(lmcas::calculus::laplacian(math_argument(value), symbols(variables, false, operation), math_context()), operation);
    return geometry_result_value(Value(result.expression()), result.conditions(), result.kind());
}

Value cas_calculus_computer_algebra_calculus_jacobian_by_names(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const char* operation = "jacobian";
    auto scope = operand_scope(operation, *value);
    auto result = kernel_take(lmcas::calculus::jacobian(vector_argument(value, operation), symbols(variables, true, operation), math_context()), operation);
    return geometry_result_value(Value(result.expression()), result.conditions(), result.kind());
}

Value cas_calculus_computer_algebra_calculus_jacobian_by_symbols(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const char* operation = "jacobian";
    auto scope = operand_scope(operation, *value);
    auto result = kernel_take(lmcas::calculus::jacobian(vector_argument(value, operation), symbols(variables, false, operation), math_context()), operation);
    return geometry_result_value(Value(result.expression()), result.conditions(), result.kind());
}

Value cas_calculus_computer_algebra_calculus_hessian_by_names(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const char* operation = "hessian";
    auto scope = operand_scope(operation, *value);
    auto result = kernel_take(lmcas::calculus::hessian(math_argument(value), symbols(variables, true, operation), math_context()), operation);
    return geometry_result_value(Value(result.expression()), result.conditions(), result.kind());
}

Value cas_calculus_computer_algebra_calculus_hessian_by_symbols(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const char* operation = "hessian";
    auto scope = operand_scope(operation, *value);
    auto result = kernel_take(lmcas::calculus::hessian(math_argument(value), symbols(variables, false, operation), math_context()), operation);
    return geometry_result_value(Value(result.expression()), result.conditions(), result.kind());
}

Value cas_calculus_global_extrema(BuiltinArgs args) {
    return extrema_result(lmcas::calculus::global_extrema(math_argument(&args[0]),
        checked_symbol(math_argument(&args[1]), "global_extrema"), math_argument(&args[2]), math_context(),
        cas::inherited_conditions({&args[0], &args[1], &args[2]})));
}

Value cas_calculus_level_extrema(BuiltinArgs args) {
    return level_extrema(args, false);
}

Value cas_calculus_restricted_extrema(BuiltinArgs args) {
    return level_extrema(args, true);
}

Value cas_calculus_computer_algebra_calculus_volume_revolution_x(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* lower = &args[1];
    const auto* upper = &args[2];
    const char* operation = "volume_revolution_x";
    lmcas::IntegrationDomain domain{named_symbol("x", operation), math_argument(lower), math_argument(upper)};
    auto conditions = interval_conditions(*value, domain.variable, domain.lower, domain.upper, operation);
    auto result = require_value(kernel_take(lmcas::calculus::volume_of_revolution(math_argument(value), std::move(domain), math_context()), operation), operation);
    return lmx::runtime::with_conditions(project_result(result), conditions);
}

Value cas_calculus_computer_algebra_calculus_arc_length_x(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* lower = &args[1];
    const auto* upper = &args[2];
    const char* operation = "arc_length_x";
    lmcas::IntegrationDomain domain{named_symbol("x", operation), math_argument(lower), math_argument(upper)};
    auto conditions = interval_conditions(*value, domain.variable, domain.lower, domain.upper, operation);
    auto result = require_value(kernel_take(lmcas::calculus::arc_length(math_argument(value), std::move(domain), math_context()), operation), operation);
    return lmx::runtime::with_conditions(project_result(result), conditions);
}

Value cas_computer_algebra_to_text(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "to_text";
    return Value(new StringObj(kernel_take(lmcas::display(math_argument(value), math_context()), operation)), ValueKind::Obj);
}
} // namespace lmx::runtime::builtins
