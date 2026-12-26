#include "bridge/value.hpp"
#include "runtime/builtin.hpp"
#include "bridge/result.hpp"
#include "bridge/conversions.hpp"
#include "bridge/cas/conditions.hpp"
#include "bridge/cas/solutions.hpp"
#include "bridge/calculus_internal.hpp"
#include "runtime/math_context.hpp"
#include "runtime/numeric.hpp"
#include "runtime/math_set.hpp"
#include "runtime/object/assumptions.hpp"
#include <lmcas/algebra.hpp>
#include <lmcas/calculus.hpp>
#include <lmcas/collections.hpp>
#include <lmcas/expansions.hpp>
#include <lmcas/equivalence.hpp>
#include <limits>
#include <lmcas/functions.hpp>
#include <lmcas/rules.hpp>
#include <lmcas/sets.hpp>

using namespace lmx::bridge;
using lmx::runtime::AssumptionsObj;
using lmx::runtime::MathScope;
using lmx::runtime::math_context;

std::vector<lmcas::semantics::Condition> lmx::bridge::calculus_internal::interval_conditions(
    const Value& input, const lmcas::Expression& variable, const lmcas::Expression& lower,
    const lmcas::Expression& upper, const char* operation) {
    if (!input.math_info || input.math_info->conditions.empty()) return {};
    return require_value(kernel_take(lmcas::calculus::bound_conditions(input.math_info->conditions,
        lmcas::IntegrationDomain{variable, lower, upper}, math_context()), operation), operation);
}

namespace {
using calculus_internal::coordinate_domain;
using calculus_internal::named_symbol;

Value substitute_many(const Value* expression,
    const Value* variables, const Value* values, const char* operation) {
    auto names = array_strings(checked_object<ArrayObj>(variables), operation);
    const auto* array = checked_object<ArrayObj>(values);
    auto replacements = array_expressions(array, operation);
    if (names.size() != replacements.size())
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "binding count mismatch"});
    std::vector<lmcas::Rule> rules;
    rules.reserve(names.size());
    for (std::size_t i = 0; i < names.size(); ++i)
        rules.push_back(kernel_take(lmcas::rule(named_symbol(names[i], operation), replacements[i], math_context()), operation));
    return cas::substitute_value(expression, rules, array->values(), operation);
}

Value local_result(const lmcas::Expression& input, lmcas::semantics::Result result, const char* operation) {
    if (!math_context().assumptions()) return project_result(result);
    return project_result(kernel_take(lmcas::semantics::retain_assumptions(
        input, std::move(result), math_context()), operation));
}

Value integral_call(const Value* value, lmcas::Expression variable,
    const Value* lower, const Value* upper, const char* operation, bool evaluate) {
    lmcas::IntegrationDomain domain{std::move(variable), math_argument(lower), math_argument(upper)};
    auto outer = calculus_internal::interval_conditions(*value, domain.variable, domain.lower,
        domain.upper, operation);
    auto call = kernel_take(lmcas::integral(math_argument(value), std::move(domain), math_context()), operation);
    if (!evaluate) return with_conditions(Value(std::move(call)), outer, true);
    auto result = kernel_take(lmcas::calculus::integrate(call, math_context()), operation);
    return with_conditions(local_result(call, std::move(result), operation), outer);
}

Value definite_integral(const Value* value, lmcas::Expression variable,
    const Value* lower, const Value* upper, const char* operation) {
    return integral_call(value, std::move(variable), lower, upper, operation, true);
}

lmcas::LimitDirection limit_direction(const StringObj* direction, const char* operation) {
    const std::string_view token = direction->value();
    auto side = lmcas::LimitDirection::Both;
    if (token == "-" || token == "below" || token == "left" || token == "from_below")
        side = lmcas::LimitDirection::FromBelow;
    else if (token == "+" || token == "above" || token == "right" || token == "from_above")
        side = lmcas::LimitDirection::FromAbove;
    else if (!token.empty() && token != "both")
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "invalid limit direction"});
    return side;
}

Value limit_call(const Value* value, lmcas::LimitPoint point, const char* operation) {
    const auto& input = *value;
    std::vector<lmcas::semantics::Condition> outer;
    if (input.math_info && !input.math_info->conditions.empty())
        outer = require_value(kernel_take(lmcas::calculus::bound_conditions(input.math_info->conditions, point,
            math_context()), operation), operation);
    auto call = kernel_take(lmcas::limit(math_argument(value), std::move(point), math_context()), operation);
    return with_conditions(Value(std::move(call)), outer, true);
}

Value limit_result(const Value* value, lmcas::Expression variable,
    lmcas::Expression point, const StringObj* direction, const char* operation) {
    auto request = limit_call(value, {std::move(variable), std::move(point),
        lmcas::BindingDomain::Real, limit_direction(direction, operation)}, operation);
    auto result = kernel_take(lmcas::calculus::limit(request.math_val, math_context()), operation);
    auto* answer = std::get_if<lmcas::semantics::Result>(&result);
    if (!answer)
        throw lmx::runtime::VmFault({MathErrorCode::DomainError, operation, "limit does not exist"});
    return with_conditions(local_result(request.math_val, std::move(*answer), operation), request.math_info->conditions);
}

Value series_result(lmcas::Expression expression, lmcas::Expression variable,
    lmcas::Expression point, LmInt order, const char* operation) {
    if (order < 0 || static_cast<std::uint64_t>(order) > std::numeric_limits<std::size_t>::max())
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "invalid order"});
    auto expansion = require_value(kernel_take(lmcas::analysis::laurent_series(
        std::move(expression), std::move(variable), std::move(point), 0,
        static_cast<std::size_t>(order), math_context()), operation), operation);
    if (expansion.singularity == lmcas::analysis::LaurentSingularity::Pole ||
        expansion.singularity == lmcas::analysis::LaurentSingularity::Essential)
        throw lmx::runtime::VmFault({MathErrorCode::DomainError, operation, "Taylor series requires a regular center"});
    return with_conditions(Value(std::move(expansion.value)), expansion.conditions);
}

Value evaluate(Value value, LmInt precision,
    lmx::runtime::NumericConstraint constraint, const char* operation) {
    value.math_val = kernel_take(lmcas::round_result(std::move(value.math_val), precision, math_context()), operation);
    if (!kernel_take(lmcas::free_variables(value.math_val, math_context()), operation).empty())
        throw lmx::runtime::VmFault({MathErrorCode::UnboundSymbol, operation, "numeric evaluation has unbound symbols"});
    if (value.math_val.kind() == lmcas::ExpressionKind::RoundResult ||
        value.math_val.kind() == lmcas::ExpressionKind::Approximate)
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation,
            "insufficient precision to determine the numeric result"});
    lmx::runtime::require_numeric_constraint(value, constraint);
    return value;
}
}

namespace lmx::runtime::builtins {
Value cas_simplify(BuiltinArgs args) {
    constexpr auto operation = "simplify";
    const auto* expr = &args[0];
    return project_result(kernel_take(lmcas::semantics::formal_simplify(
        math_argument(expr), math_context()), operation));
}
}

namespace lmx::runtime::builtins {
Value cas_computer_algebra_expand(BuiltinArgs args) {
    const auto* expr = &args[0];
    const char* operation = "expand";
    return project_result(kernel_take(lmcas::algebra::expand(
        math_argument(expr), math_context()), operation));
}

Value cas_cas_derivative(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* point = &args[2];
    const auto* domain = checked_object<StringObj>(&args[3]);
    const char* operation = "derivative";
    auto symbol = checked_symbol(math_argument(variable), operation);
    auto expression = kernel_take(lmcas::derivative(math_argument(value),
        {std::move(symbol), math_argument(point), coordinate_domain(domain, operation)},
        math_context()), operation);
    return with_conditions(Value(std::move(expression)), {}, true);
}

Value cas_cas_primitive(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* point = &args[2];
    const auto* domain = checked_object<StringObj>(&args[3]);
    const char* operation = "primitive";
    auto symbol = checked_symbol(math_argument(variable), operation);
    auto expression = kernel_take(lmcas::primitive(math_argument(value),
        {std::move(symbol), math_argument(point), coordinate_domain(domain, operation)},
        math_context()), operation);
    return with_conditions(Value(std::move(expression)), {}, true);
}

Value cas_cas_integral(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* lower = &args[2];
    const auto* upper = &args[3];
    const char* operation = "integral";
    auto symbol = checked_symbol(math_argument(variable), operation);
    return integral_call(value, std::move(symbol), lower, upper, operation, false);
}

Value cas_cas_limit_expression(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const auto* point = &args[2];
    const auto* domain = checked_object<StringObj>(&args[3]);
    const auto* direction = checked_object<StringObj>(&args[4]);
    const char* operation = "limit_expression";
    auto symbol = checked_symbol(math_argument(variable), operation);
    return limit_call(value, {std::move(symbol), math_argument(point),
        coordinate_domain(domain, operation), limit_direction(direction, operation)}, operation);
}

Value cas_predicates(BuiltinArgs args) {
    const char* operation = "predicates";
    const auto& conditions = checked_object<ArrayObj>(&args[0])->values();
    sequence_budget(conditions.size(), operation);
    auto predicates = make_owned_object<ArrayObj>(conditions.size());
    LmInt index = 0;
    for (const auto& item : conditions) {
        auto fact = cas::condition_argument(&item, operation);
        auto predicate = kernel_take(lmcas::solve::condition_predicate(fact, math_context()), operation);
        predicates->store(index++, Value(require_value(std::move(predicate), operation)));
    }
    return take_object_value(std::move(predicates));
}

Value cas_calculus_joint_limit(BuiltinArgs args) {
    const char* operation = "joint_limit";
    auto variables = calculus_internal::symbols(&args[1], false, operation);
    auto point = array_expressions(checked_object<ArrayObj>(&args[2]), operation);
    auto [restrictions, premises] = kernel_take(lmcas::solve::solution_conditions(variables, true,
        cas::inherited_conditions({&args[0]}), math_context()), operation);
    // A restriction may remove a path used to disprove convergence.
    if (!restrictions.empty())
        throw VmFault({MathErrorCode::Inconclusive, operation, "restricted approach domain is unresolved"});
    collect_conditions(args[1], premises);
    collect_conditions(args[2], premises);
    auto result = require_value(kernel_take(lmcas::calculus::joint_limit(
        math_argument(&args[0]), variables, point, math_context()), operation), operation);
    const auto* answer = std::get_if<lmcas::semantics::Result>(&result);
    auto status = take_object_value(make_owned_object<StringObj>(answer ? "exists" : "does not exist"));
    auto value = answer ? with_conditions(project_result(*answer), premises) : Value();
    return with_conditions(tuple_value({status, value}), premises);
}

Value cas_calculus_scalar_potential(BuiltinArgs args) {
    const char* operation = "scalar_potential";
    auto scope = operand_scope(operation, args[0]);
    return project_result(require_value(kernel_take(lmcas::calculus::scalar_potential(
        calculus_internal::vector_argument(&args[0], operation),
        calculus_internal::symbols(&args[1], false, operation), math_context()), operation), operation));
}

Value cas_computer_algebra_differentiate_by_name(BuiltinArgs args) {
    const auto* expr = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const char* operation = "diff";
    auto scope = operand_scope(operation, *expr);
    return project_result(kernel_take(lmcas::calculus::differentiate(math_argument(expr),
        named_symbol(variable->value(), operation), math_context()), operation));
}

Value cas_computer_algebra_integrate_by_name(BuiltinArgs args) {
    const auto* expr = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const char* operation = "integrate";
    return project_result(kernel_take(lmcas::calculus::antiderivative(math_argument(expr), named_symbol(variable->value(), operation), math_context()), operation));
}

Value cas_computer_algebra_differentiate_with_assumptions_by_name(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* expr = &args[1];
    const auto* variable = checked_object<StringObj>(&args[2]);
    const char* operation = "diff";
    const auto* assumptions = checked_object<AssumptionsObj>(context);
    MathScope scope(assumptions->snapshot());
    auto local = operand_scope(operation, *expr);
    auto input = math_argument(expr);
    return local_result(input, kernel_take(lmcas::calculus::differentiate(
        input, named_symbol(variable->value(), operation), math_context()), operation), operation);
}

Value cas_computer_algebra_integrate_with_assumptions_by_name(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* expr = &args[1];
    const auto* variable = checked_object<StringObj>(&args[2]);
    const char* operation = "integrate";
    const auto* assumptions = checked_object<AssumptionsObj>(context);
    MathScope scope(assumptions->snapshot());
    auto local = operand_scope(operation, *expr);
    auto input = math_argument(expr);
    return local_result(input, kernel_take(lmcas::calculus::antiderivative(
        input, named_symbol(variable->value(), operation), math_context()), operation), operation);
}

Value cas_cas_definite_integral_by_name(BuiltinArgs args) {
    const auto* expr = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* lower = &args[2];
    const auto* upper = &args[3];
    const char* operation = "integrate";
    return definite_integral(expr, named_symbol(variable->value(), operation), lower, upper, operation);
}

Value cas_computer_algebra_definite_integral_by_name(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* expr = &args[1];
    const auto* variable = checked_object<StringObj>(&args[2]);
    const auto* lower = &args[3];
    const auto* upper = &args[4];
    const char* operation = "integrate";
    const auto* assumptions = checked_object<AssumptionsObj>(context);
    MathScope scope(assumptions->snapshot());
    return definite_integral(expr, named_symbol(variable->value(), operation),
        lower, upper, operation);
}

Value cas_computer_algebra_limit_with_assumptions_by_name(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* expr = &args[1];
    const auto* variable = checked_object<StringObj>(&args[2]);
    const auto* point = &args[3];
    const auto* direction = checked_object<StringObj>(&args[4]);
    const char* operation = "limit";
    const auto* assumptions = checked_object<AssumptionsObj>(context);
    MathScope scope(assumptions->snapshot());
    return limit_result(expr, named_symbol(variable->value(), operation),
        math_argument(point), direction, operation);
}

Value cas_computer_algebra_limit_by_name(BuiltinArgs args) {
    const auto* expr = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* point = &args[2];
    const auto* direction = checked_object<StringObj>(&args[3]);
    return limit_result(expr, named_symbol(variable->value(), "limit"), math_argument(point), direction, "limit");
}

Value cas_computer_algebra_series_by_name(BuiltinArgs args) {
    const auto* expr = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const auto* point = &args[2];
    const auto order = concrete_integer(args[3], "series");
    return series_result(math_argument(expr), named_symbol(variable->value(), "series"), math_argument(point), order, "series");
}

Value cas_subs_name(BuiltinArgs args) {
    constexpr auto operation = "subs";
    const auto* expr = &args[0];
    const auto* variable = static_cast<const StringObj*>(args[1].obj);
    const auto* replacement = &args[2];
    auto rule = kernel_take(lmcas::rule(named_symbol(variable->value(), operation),
        math_argument(replacement), math_context()), operation);
    return cas::substitute_value(expr, rule, replacement, operation);
}
}

namespace lmx::runtime::builtins {
Value cas_computer_algebra_differentiate_by_symbol(BuiltinArgs args) {
    const auto* expr = &args[0];
    const auto* variable = &args[1];
    const char* operation = "diff";
    auto scope = operand_scope(operation, *expr);
    return project_result(kernel_take(lmcas::calculus::differentiate(math_argument(expr),
        checked_symbol(math_argument(variable), operation), math_context()), operation));
}

Value cas_computer_algebra_integrate_by_symbol(BuiltinArgs args) {
    const auto* expr = &args[0];
    const auto* variable = &args[1];
    const char* operation = "integrate";
    return project_result(kernel_take(lmcas::calculus::antiderivative(math_argument(expr), checked_symbol(math_argument(variable), operation), math_context()), operation));
}

Value cas_computer_algebra_differentiate_with_assumptions_by_symbol(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* expr = &args[1];
    const auto* variable = &args[2];
    const char* operation = "diff";
    const auto* assumptions = checked_object<AssumptionsObj>(context);
    MathScope scope(assumptions->snapshot());
    auto local = operand_scope(operation, *expr);
    auto input = math_argument(expr);
    return local_result(input, kernel_take(lmcas::calculus::differentiate(
        input, checked_symbol(math_argument(variable), operation), math_context()), operation), operation);
}

Value cas_computer_algebra_integrate_with_assumptions_by_symbol(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* expr = &args[1];
    const auto* variable = &args[2];
    const char* operation = "integrate";
    const auto* assumptions = checked_object<AssumptionsObj>(context);
    MathScope scope(assumptions->snapshot());
    auto local = operand_scope(operation, *expr);
    auto input = math_argument(expr);
    return local_result(input, kernel_take(lmcas::calculus::antiderivative(
        input, checked_symbol(math_argument(variable), operation), math_context()), operation), operation);
}

Value cas_cas_definite_integral_by_symbol(BuiltinArgs args) {
    const auto* expr = &args[0];
    const auto* variable = &args[1];
    const auto* lower = &args[2];
    const auto* upper = &args[3];
    const char* operation = "integrate";
    return definite_integral(expr, checked_symbol(math_argument(variable), operation), lower, upper, operation);
}

Value cas_computer_algebra_definite_integral_by_symbol(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* expr = &args[1];
    const auto* variable = &args[2];
    const auto* lower = &args[3];
    const auto* upper = &args[4];
    const char* operation = "integrate";
    const auto* assumptions = checked_object<AssumptionsObj>(context);
    MathScope scope(assumptions->snapshot());
    return definite_integral(expr, checked_symbol(math_argument(variable), operation),
        lower, upper, operation);
}

Value cas_computer_algebra_limit_with_assumptions_by_symbol(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* expr = &args[1];
    const auto* variable = &args[2];
    const auto* point = &args[3];
    const auto* direction = checked_object<StringObj>(&args[4]);
    const char* operation = "limit";
    const auto* assumptions = checked_object<AssumptionsObj>(context);
    MathScope scope(assumptions->snapshot());
    return limit_result(expr, checked_symbol(math_argument(variable), operation),
        math_argument(point), direction, operation);
}

Value cas_computer_algebra_limit_by_symbol(BuiltinArgs args) {
    const auto* expr = &args[0];
    const auto* variable = &args[1];
    const auto* point = &args[2];
    const auto* direction = checked_object<StringObj>(&args[3]);
    return limit_result(expr, checked_symbol(math_argument(variable), "limit"), math_argument(point), direction, "limit");
}

Value cas_computer_algebra_series_symbol(BuiltinArgs args) {
    const auto* expr = &args[0];
    const auto* variable = &args[1];
    const auto* point = &args[2];
    const auto order = concrete_integer(args[3], "series");
    return series_result(math_argument(expr), checked_symbol(math_argument(variable), "series"), math_argument(point), order, "series");
}

Value cas_subs_symbol(BuiltinArgs args) {
    constexpr auto operation = "subs";
    const auto* expr = &args[0];
    const auto* variable = &args[1];
    const auto* replacement = &args[2];
    auto rule = kernel_take(lmcas::rule(checked_symbol(math_argument(variable), operation),
        math_argument(replacement), math_context()), operation);
    return cas::substitute_value(expr, rule, replacement, operation);
}
}


namespace lmx::runtime::builtins {
Value cas_subs_many(BuiltinArgs args) {
    constexpr auto operation = "subs";
    const auto* expr = &args[0];
    const auto* variables = &args[1];
    const auto* replacements = &args[2];
    return substitute_many(expr, variables, replacements, operation);
}
}

namespace lmx::runtime::builtins {
Value cas_computer_algebra_finite_set(BuiltinArgs args) {
    const auto* elements = &args[0];
    return lmx::runtime::math_finite_set(checked_object<ArrayObj>(elements)->values(), "finite_set");
}

Value cas_computer_algebra_interval(BuiltinArgs args) {
    const auto* lower = &args[0];
    const auto* upper = &args[1];
    const auto lower_closed = lmx::runtime::condition_value(args[2]);
    const auto upper_closed = lmx::runtime::condition_value(args[3]);
    return Value(kernel_take(lmcas::sets::interval(math_argument(lower), math_argument(upper), lower_closed, upper_closed, math_context()), "interval"));
}

Value cas_computer_algebra_match(BuiltinArgs args) {
    const auto* expr = &args[0];
    const auto* pattern = &args[1];
    const auto* wildcards = &args[2];
    if (math_argument(wildcards).kind() != lmcas::ExpressionKind::FiniteSet)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidPatternVariables, "match_expr", "expected finite pattern-variable set"});
    auto variables = expression_elements(wildcards, "match_expr");
    auto captures = kernel_take(lmcas::match_expr(math_argument(expr), math_argument(pattern), variables, math_context()), "match_expr");
    if (!captures) return Value{};
    std::vector<TableObj::Entry> entries;
    entries.reserve(captures->size());
    for (auto& capture : *captures)
        entries.emplace_back(std::string(capture.variable.symbol_name()), Value(std::move(capture.value)));
    return Value(new TableObj(std::move(entries)), ValueKind::Table);
}

Value cas_computer_algebra_table_expr(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* key = checked_object<StringObj>(&args[1]);
    const auto* field = checked_object<TableObj>(value)->find(key->value());
    if (!field) throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "table_expr", "CAS table lookup: key is missing"});
    lmx::runtime::require_numeric_constraint(*field, lmx::runtime::NumericConstraint::Any);
    return *field;
}

Value cas_computer_algebra_evaluate_real_with_assumptions(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* expr = &args[1];
    const char* operation = "eval_real";
    const auto* assumptions = checked_object<AssumptionsObj>(context);
    MathScope scope(assumptions->snapshot());
    auto local = operand_scope(operation, *expr);
    auto input = math_argument(expr);
    return local_result(input, kernel_take(lmcas::calculus::evaluate_real(
        input, math_context()), operation), operation);
}

Value cas_computer_algebra_evaluate_real(BuiltinArgs args) {
    const auto* expr = &args[0];
    const auto precision = concrete_integer(args[1], "eval_real");
    return inherit_math_info(evaluate(Value(math_argument(expr)), precision,
        lmx::runtime::NumericConstraint::Real, "eval_real"), *expr);
}

Value cas_computer_algebra_evaluate_real_with(BuiltinArgs args) {
    const auto* expr = &args[0];
    const auto* variables = &args[1];
    const auto* values = &args[2];
    const auto precision = concrete_integer(args[3], "eval_real");
    const char* operation = "eval_real";
    return evaluate(substitute_many(expr, variables, values, operation),
        precision, lmx::runtime::NumericConstraint::Real, operation);
}

Value cas_computer_algebra_evaluate_complex(BuiltinArgs args) {
    const auto* expr = &args[0];
    const auto precision = concrete_integer(args[1], "eval_complex");
    return inherit_math_info(evaluate(Value(math_argument(expr)), precision,
        lmx::runtime::NumericConstraint::Complex, "eval_complex"), *expr);
}

Value cas_computer_algebra_evaluate_complex_with(BuiltinArgs args) {
    const auto* expr = &args[0];
    const auto* variables = &args[1];
    const auto* values = &args[2];
    const auto precision = concrete_integer(args[3], "eval_complex");
    const char* operation = "eval_complex";
    return evaluate(substitute_many(expr, variables, values, operation),
        precision, lmx::runtime::NumericConstraint::Complex, operation);
}

Value cas_computer_algebra_structurally_equal(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    return Value(*lhs == *rhs);
}

Value cas_computer_algebra_equivalent(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const auto proof = kernel_take(lmcas::semantics::equivalent(
        math_argument(lhs), math_argument(rhs), math_context()), "equivalent");
    return equivalence_status(*lhs, *rhs, proof);
}

Value cas_computer_algebra_equivalent_with_options(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const auto* profile = checked_object<StringObj>(&args[2])->c_str();
    const auto steps = concrete_integer(args[3], "equivalent");
    const auto depth = concrete_integer(args[4], "equivalent");
    const auto growth = concrete_integer(args[5], "equivalent");
    if (steps < 0 || depth < 0 || growth < 0 ||
        static_cast<std::uint64_t>(steps) > std::numeric_limits<std::size_t>::max() ||
        static_cast<std::uint64_t>(depth) > std::numeric_limits<std::size_t>::max() ||
        static_cast<std::uint64_t>(growth) > std::numeric_limits<std::size_t>::max())
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "equivalent", "invalid equivalence budget"});
    lmcas::semantics::EquivalenceOptions options;
    const std::string_view name = profile ? profile : "";
    if (name == "Core") options.profile = lmcas::semantics::EquivalenceProfile::Core;
    else if (name == "Trig-Basic") options.profile = lmcas::semantics::EquivalenceProfile::TrigBasic;
    else if (name == "ExpLog-Basic") options.profile = lmcas::semantics::EquivalenceProfile::ExpLogBasic;
    else throw lmx::runtime::VmFault({MathErrorCode::UnsupportedExpression, "equivalent", "unsupported equivalence profile"});
    options.max_steps = static_cast<std::size_t>(steps);
    options.max_depth = static_cast<std::size_t>(depth);
    options.max_node_growth = static_cast<std::size_t>(growth);
    const auto proof = kernel_take(lmcas::semantics::equivalent(
        math_argument(lhs), math_argument(rhs), options, math_context()), "equivalent");
    return equivalence_status(*lhs, *rhs, proof);
}
} // namespace lmx::runtime::builtins
