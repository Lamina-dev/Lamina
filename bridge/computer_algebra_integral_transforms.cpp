#include "runtime/builtin.hpp"
#include "runtime/object/assumptions.hpp"
#include "bridge/calculus_internal.hpp"
#include "bridge/cas/conditions.hpp"
#include <lmcas/calculus.hpp>
#include <lmcas/complex_analysis.hpp>
#include <lmcas/expansions.hpp>
#include <lmcas/rules.hpp>
#include <lmcas/summation.hpp>
#include <lmcas/transforms.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;
using lmcas::Expression;
using lmcas::semantics::Condition;
using lmcas::semantics::Property;

namespace {
Expression variable_argument(const StringObj* name, const char* operation) {
    return calculus_internal::named_symbol(name->value(), operation);
}

Expression variable_argument(const Value* value, const char* operation) {
    return checked_symbol(math_argument(value), operation);
}

std::size_t expansion_order(LmInt order, const char* operation, bool positive = false) {
    return calculus_internal::index(order, operation, positive);
}

std::vector<Condition> bound_conditions(const Value& input, const Expression& variable,
                                        const std::vector<Condition>& facts, const char* operation) {
    std::vector<Condition> outer;
    if (!input.math_info) return outer;
    auto& context = math_context();
    const auto depends = [&](const Expression& value) {
        for (const auto& symbol : kernel_take(lmcas::free_variables(value, context), operation))
            if (lmcas::same_structure(symbol, variable)) return true;
        return false;
    };
    std::optional<lmx::runtime::MathScope> scope;
    for (const auto& condition : input.math_info->conditions) {
        if (((!condition.scope || !lmcas::same_structure(condition.scope->variable, variable)) &&
             depends(condition.subject)) || (condition.scope && depends(condition.scope->interval))) {
            if (!scope)
                scope.emplace(kernel_take(lmcas::Assumptions::create(facts, context), operation));
            const auto proof = kernel_take(lmcas::semantics::query(condition, math_context()), operation);
            if (proof.verdict() != lmcas::semantics::Verdict::Proven || !proof.conditions().empty())
                throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation,
                    "input domain does not establish the required binding domain"});
        } else outer.push_back(condition);
    }
    return outer;
}

std::vector<Condition> real_axis(const Value& input, const Expression& variable,
                                 bool unilateral, const char* operation) {
    if (!input.math_info || input.math_info->conditions.empty()) return {};
    auto& context = math_context();
    auto lower = unilateral ? lmcas::integer(0, context) : lmcas::infinity(lmcas::InfinitySign::Negative, context);
    return calculus_internal::interval_conditions(input, variable, kernel_take(std::move(lower), operation),
        kernel_take(lmcas::infinity(lmcas::InfinitySign::Positive, context), operation), operation);
}

Value transform_result(lmcas::analysis::Transform value, bool inverse_laplace = false) {
    auto tuple = make_owned_object<lmx::runtime::TupleObj>(3);
    auto formula = lmx::runtime::with_conditions(Value(std::move(value.value)), value.conditions);
    // Inverse Laplace reports the source spectrum's ROC, not a restriction on time.
    if (!inverse_laplace) formula = lmx::runtime::with_conditions(std::move(formula), value.region);
    tuple->set(0, std::move(formula));
    tuple->set(1, conditions_value(value.conditions));
    tuple->set(2, conditions_value(value.region));
    return Value(tuple.release(), ValueKind::Tuple);
}

lmx::runtime::MathScope transform_scope(const std::vector<Condition>& conditions, const char* operation) {
    if (conditions.empty()) return lmx::runtime::MathScope();
    auto& context = math_context();
    return lmx::runtime::MathScope(
        kernel_take(lmcas::Assumptions::create(conditions, context), operation));
}

Value range_result(const Value& input, const lmcas::IntegerRange& range, bool product, const char* operation) {
    auto& context = math_context();
    std::vector<Condition> conditions;
    if (input.math_info)
        conditions = require_value(kernel_take(lmcas::analysis::range_conditions(
            input.math_info->conditions, range, context), operation), operation);
    auto body = math_argument(&input);
    auto result = product ? lmcas::analysis::product(std::move(body), range, context)
                          : lmcas::analysis::sum(std::move(body), range, context);
    return lmx::runtime::with_conditions(project_result(kernel_take(std::move(result), operation)), conditions);
}

Value transform(const Value* value, const Expression& variable, const Expression& target,
                  decltype(&lmcas::analysis::laplace) apply, const char* operation) {
    const auto& input = *value;
    const bool inverse = apply == lmcas::analysis::inverse_laplace;
    std::vector<Condition> outer;
    if (!inverse && input.math_info && !input.math_info->conditions.empty()) {
        if (apply == lmcas::analysis::z_transform) {
            const std::vector<Condition> indices{{variable, Property::Integer}, {variable, Property::Nonnegative}};
            outer = bound_conditions(input, variable, indices, operation);
        } else {
            outer = real_axis(input, variable, apply == lmcas::analysis::laplace, operation);
        }
    }
    auto scope = transform_scope(outer, operation);
    auto result = require_value(kernel_take(apply(math_argument(value), variable, target, math_context()),
        operation), operation);
    if (inverse) outer = bound_conditions(input, variable, result.region, operation);
    for (auto& condition : outer) result.conditions.push_back(std::move(condition));
    return transform_result(std::move(result), inverse);
}

Value convolve(const Value* lhs, const Value* rhs, const Expression& variable, const char* operation) {
    auto outer = real_axis(*lhs, variable, false, operation);
    for (auto& condition : real_axis(*rhs, variable, false, operation))
        outer.push_back(std::move(condition));
    auto scope = transform_scope(outer, operation);
    auto result = require_value(kernel_take(lmcas::analysis::convolve(
        math_argument(lhs), math_argument(rhs), variable, math_context()), operation), operation);
    for (auto& condition : outer) result.conditions.push_back(std::move(condition));
    return transform_result(std::move(result));
}

std::vector<Condition> germ_conditions(const Value& input, const Expression& variable,
                                       const Expression& center, const char* operation) {
    if (!input.math_info || input.math_info->conditions.empty()) return {};
    return require_value(kernel_take(lmcas::calculus::bound_conditions(input.math_info->conditions,
        lmcas::LimitPoint{variable, center, lmcas::BindingDomain::Complex, lmcas::LimitDirection::Both},
        math_context()), operation), operation);
}

Value contour_result(const Value* value, const Expression& variable, const Value* point,
                       std::size_t order, const char* operation) {
    const auto center = math_argument(point);
    const auto& input = *value;
    auto conditions = germ_conditions(input, variable, center, operation);
    // Cauchy's numerator, unlike a residue, must also be regular at the center.
    if (order && input.math_info && !input.math_info->conditions.empty()) {
        auto rule = kernel_take(lmcas::rule(variable, center, math_context()), operation);
        for (auto& condition : cas::substitute_conditions(input.math_info->conditions, rule, operation))
            conditions.push_back(std::move(condition));
    }
    auto result = require_value(kernel_take(order
        ? lmcas::analysis::cauchy_integral(math_argument(value), variable, center, order, math_context())
        : lmcas::analysis::residue(math_argument(value), variable, center, math_context()), operation), operation);
    return lmx::runtime::with_conditions(project_result(result), conditions);
}

Value laurent(const Value* value, const Expression& variable, const Value* center,
                LmInt negative_order, LmInt positive_order, const char* operation) {
    const auto point = math_argument(center);
    auto conditions = germ_conditions(*value, variable, point, operation);
    auto result = require_value(kernel_take(lmcas::analysis::laurent_series(math_argument(value),
        variable, point, expansion_order(negative_order, operation), expansion_order(positive_order, operation),
        math_context()), operation), operation);
    for (auto& condition : conditions) result.conditions.push_back(std::move(condition));
    return lmx::runtime::with_conditions(Value(std::move(result.value)), result.conditions);
}
} // namespace

namespace lmx::runtime::builtins {
Value cas_integral_transforms_computer_algebra_integral_transforms_evaluate(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "evaluate_transform";
    const auto held = math_argument(value);
    const auto& input = *value;
    auto scope = operand_scope(operation, input);
    auto result = require_value(kernel_take(lmcas::analysis::evaluate_transform(held, math_context()),
        operation), operation);
    lmx::runtime::collect_conditions(input, result.conditions);
    return transform_result(std::move(result), held.transform_type() == lmcas::TransformType::InverseLaplace);
}

Value cas_integral_transforms_computer_algebra_integral_transforms_laplace_by_names(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* spectral = checked_object<StringObj>(&args[2]);
    const char* operation = "laplace";
    return transform(value, variable_argument(variable, operation), variable_argument(spectral, operation),
        lmcas::analysis::laplace, operation);
}

Value cas_integral_transforms_computer_algebra_integral_transforms_inverse_laplace_by_names(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* spectral = checked_object<StringObj>(&args[2]);
    const char* operation = "inverse_laplace";
    return transform(value, variable_argument(variable, operation), variable_argument(spectral, operation),
        lmcas::analysis::inverse_laplace, operation);
}

Value cas_integral_transforms_computer_algebra_integral_transforms_fourier_by_names(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* spectral = checked_object<StringObj>(&args[2]);
    const char* operation = "fourier";
    return transform(value, variable_argument(variable, operation), variable_argument(spectral, operation),
        lmcas::analysis::fourier, operation);
}

Value cas_integral_transforms_computer_algebra_integral_transforms_inverse_fourier_by_names(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* spectral = checked_object<StringObj>(&args[2]);
    const char* operation = "inverse_fourier";
    return transform(value, variable_argument(variable, operation), variable_argument(spectral, operation),
        lmcas::analysis::inverse_fourier, operation);
}

Value cas_integral_transforms_computer_algebra_integral_transforms_z_transform_by_names(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* spectral = checked_object<StringObj>(&args[2]);
    const char* operation = "z";
    return transform(value, variable_argument(variable, operation), variable_argument(spectral, operation),
        lmcas::analysis::z_transform, operation);
}

Value cas_calculus_computer_algebra_calculus_implicit_differentiate_by_names(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* independent = checked_object<StringObj>(&args[1]);
    const auto* dependent = checked_object<StringObj>(&args[2]);
    const char* operation = "implicit_diff";
    auto scope = operand_scope(operation, *value);
    auto result = require_value(kernel_take(lmcas::calculus::implicit_differentiate(math_argument(value), variable_argument(independent, operation), variable_argument(dependent, operation), math_context()), operation), operation);
    return project_result(result);
}

Value cas_integral_transforms_laplace_assuming(BuiltinArgs args) {
    MathScope scope(checked_object<AssumptionsObj>(&args[0])->snapshot());
    return transform(&args[1], variable_argument(&args[2], "laplace"), variable_argument(&args[3], "laplace"),
        lmcas::analysis::laplace, "laplace");
}

Value cas_complex_analysis_circle_integral(BuiltinArgs args) {
    constexpr auto operation = "circle_integral";
    auto variable = variable_argument(&args[1], operation);
    auto outer = bound_conditions(args[0], variable, {{variable, Property::Complex}}, operation);
    auto result = require_value(kernel_take(lmcas::analysis::circle_integral(
        numeric_expression(args[0]), variable, numeric_expression(args[2]), numeric_expression(args[3]),
        math_context()), operation), operation);
    return with_conditions(project_result(result), outer);
}

Value cas_integral_transforms_computer_algebra_integral_transforms_laplace_by_symbols(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* spectral = &args[2];
    const char* operation = "laplace";
    return transform(value, variable_argument(variable, operation), variable_argument(spectral, operation),
        lmcas::analysis::laplace, operation);
}

Value cas_integral_transforms_computer_algebra_integral_transforms_inverse_laplace_by_symbols(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* spectral = &args[2];
    const char* operation = "inverse_laplace";
    return transform(value, variable_argument(variable, operation), variable_argument(spectral, operation),
        lmcas::analysis::inverse_laplace, operation);
}

Value cas_integral_transforms_computer_algebra_integral_transforms_fourier_by_symbols(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* spectral = &args[2];
    const char* operation = "fourier";
    return transform(value, variable_argument(variable, operation), variable_argument(spectral, operation),
        lmcas::analysis::fourier, operation);
}

Value cas_integral_transforms_computer_algebra_integral_transforms_inverse_fourier_by_symbols(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* spectral = &args[2];
    const char* operation = "inverse_fourier";
    return transform(value, variable_argument(variable, operation), variable_argument(spectral, operation),
        lmcas::analysis::inverse_fourier, operation);
}

Value cas_integral_transforms_computer_algebra_integral_transforms_z_transform_by_symbols(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* spectral = &args[2];
    const char* operation = "z";
    return transform(value, variable_argument(variable, operation), variable_argument(spectral, operation),
        lmcas::analysis::z_transform, operation);
}

Value cas_calculus_computer_algebra_calculus_implicit_differentiate_by_symbols(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* independent = &args[1];
    const auto* dependent = &args[2];
    const char* operation = "implicit_diff";
    auto scope = operand_scope(operation, *value);
    auto result = require_value(kernel_take(lmcas::calculus::implicit_differentiate(math_argument(value), variable_argument(independent, operation), variable_argument(dependent, operation), math_context()), operation), operation);
    return project_result(result);
}

Value cas_calculus_computer_algebra_calculus_implicit_system_by_names(BuiltinArgs args) {
    const auto* equations = &args[0];
    const auto* independent = checked_object<StringObj>(&args[1]);
    const auto* dependents = &args[2];
    const char* operation = "implicit_diff";
    auto scope = operand_scope(operation, *equations);
    auto result = require_value(kernel_take(lmcas::calculus::implicit_differentiate(
        calculus_internal::vector_argument(equations, operation), variable_argument(independent, operation),
        calculus_internal::symbols(dependents, true, operation), math_context()), operation), operation);
    return geometry_result_value(calculus_internal::vector_value(result.expression(), operation),
        result.conditions(), result.kind());
}

Value cas_calculus_computer_algebra_calculus_implicit_system_by_symbols(BuiltinArgs args) {
    const auto* equations = &args[0];
    const auto* independent = &args[1];
    const auto* dependents = &args[2];
    const char* operation = "implicit_diff";
    auto scope = operand_scope(operation, *equations);
    auto result = require_value(kernel_take(lmcas::calculus::implicit_differentiate(
        calculus_internal::vector_argument(equations, operation), variable_argument(independent, operation),
        calculus_internal::symbols(dependents, false, operation), math_context()), operation), operation);
    return geometry_result_value(calculus_internal::vector_value(result.expression(), operation),
        result.conditions(), result.kind());
}

Value cas_integral_transforms_computer_algebra_integral_transforms_convolve_by_name(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const auto* variable = checked_object<StringObj>(&args[2]);
    const char* operation = "convolve";
    return convolve(lhs, rhs, variable_argument(variable, operation), operation);
}

Value cas_complex_analysis_computer_algebra_residue_result_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* point = &args[2];
    const char* operation = "residue";
    return contour_result(value, variable_argument(variable, operation), point, 0, operation);
}

Value cas_complex_analysis_computer_algebra_cauchy_integral_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* point = &args[2];
    const auto order = concrete_integer(args[3], "cauchy_integral");
    const char* operation = "cauchy_integral";
    const auto n = expansion_order(order, operation, true);
    return contour_result(value, variable_argument(variable, operation), point, n, operation);
}

Value cas_complex_analysis_computer_algebra_is_analytic_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const char* operation = "is_analytic";
    const auto proof = kernel_take(lmcas::analysis::is_analytic(math_argument(value), variable_argument(variable, operation), math_context()), operation);
    return lmx::runtime::with_conditions(Value(proof.verdict()), proof.conditions());
}

Value cas_integral_transforms_computer_algebra_integral_transforms_convolve_by_symbol(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const auto* variable = &args[2];
    const char* operation = "convolve";
    return convolve(lhs, rhs, variable_argument(variable, operation), operation);
}

Value cas_complex_analysis_computer_algebra_residue_result_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* point = &args[2];
    const char* operation = "residue";
    return contour_result(value, variable_argument(variable, operation), point, 0, operation);
}

Value cas_complex_analysis_computer_algebra_cauchy_integral_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* point = &args[2];
    const auto order = concrete_integer(args[3], "cauchy_integral");
    const char* operation = "cauchy_integral";
    const auto n = expansion_order(order, operation, true);
    return contour_result(value, variable_argument(variable, operation), point, n, operation);
}

Value cas_complex_analysis_computer_algebra_is_analytic_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const char* operation = "is_analytic";
    const auto proof = kernel_take(lmcas::analysis::is_analytic(math_argument(value), variable_argument(variable, operation), math_context()), operation);
    return lmx::runtime::with_conditions(Value(proof.verdict()), proof.conditions());
}

Value cas_series_series_laurent_result_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* center = &args[2];
    const auto negative_order = concrete_integer(args[3], "laurent");
    const auto positive_order = concrete_integer(args[4], "laurent");
    const char* operation = "laurent";
    return laurent(value, variable_argument(variable, operation), center, negative_order, positive_order, operation);
}

Value cas_series_series_asymptotic_result_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto order = concrete_integer(args[2], "asymptotic");
    const char* operation = "asymptotic";
    return project_result(require_value(kernel_take(lmcas::analysis::asymptotic_series(math_argument(value), variable_argument(variable, operation), expansion_order(order, operation), math_context()), operation), operation));
}

Value cas_series_series_fourier_result_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* period = &args[2];
    const auto terms = concrete_integer(args[3], "fourier_series");
    const char* operation = "fourier_series";
    return project_result(require_value(kernel_take(lmcas::analysis::fourier_series(math_argument(value), variable_argument(variable, operation), math_argument(period), expansion_order(terms, operation), math_context()), operation), operation));
}

Value cas_series_series_symbolic_sum_result_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* lower = &args[2];
    const auto* upper = &args[3];
    const char* operation = "symbolic_sum";
    return range_result(*value, {variable_argument(variable, operation), math_argument(lower),
        math_argument(upper)}, false, operation);
}

Value cas_series_series_symbolic_product_result_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* lower = &args[2];
    const auto* upper = &args[3];
    const char* operation = "symbolic_product";
    return range_result(*value, {variable_argument(variable, operation), math_argument(lower),
        math_argument(upper)}, true, operation);
}

Value cas_series_series_laurent_result_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* center = &args[2];
    const auto negative_order = concrete_integer(args[3], "laurent");
    const auto positive_order = concrete_integer(args[4], "laurent");
    const char* operation = "laurent";
    return laurent(value, variable_argument(variable, operation), center, negative_order, positive_order, operation);
}

Value cas_series_series_asymptotic_result_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto order = concrete_integer(args[2], "asymptotic");
    const char* operation = "asymptotic";
    return project_result(require_value(kernel_take(lmcas::analysis::asymptotic_series(math_argument(value), variable_argument(variable, operation), expansion_order(order, operation), math_context()), operation), operation));
}

Value cas_series_series_fourier_result_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* period = &args[2];
    const auto terms = concrete_integer(args[3], "fourier_series");
    const char* operation = "fourier_series";
    return project_result(require_value(kernel_take(lmcas::analysis::fourier_series(math_argument(value), variable_argument(variable, operation), math_argument(period), expansion_order(terms, operation), math_context()), operation), operation));
}

Value cas_series_telescoper(BuiltinArgs args) {
    constexpr auto operation = "telescoper";
    auto result = require_value(kernel_take(lmcas::analysis::zeilberger(math_argument(&args[0]),
        variable_argument(&args[1], operation), variable_argument(&args[2], operation),
        math_context()), operation), operation);
    return tuple_value({expressions_value(result.coefficients), Value(std::move(result.certificate))});
}

Value cas_series_series_symbolic_sum_result_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* lower = &args[2];
    const auto* upper = &args[3];
    const char* operation = "symbolic_sum";
    return range_result(*value, {variable_argument(variable, operation), math_argument(lower),
        math_argument(upper)}, false, operation);
}

Value cas_series_series_symbolic_product_result_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* lower = &args[2];
    const auto* upper = &args[3];
    const char* operation = "symbolic_product";
    return range_result(*value, {variable_argument(variable, operation), math_argument(lower),
        math_argument(upper)}, true, operation);
}
} // namespace lmx::runtime::builtins
