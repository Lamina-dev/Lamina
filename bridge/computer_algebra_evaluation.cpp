#include "bridge/value.hpp"
#include "bridge/result.hpp"
#include "bridge/conversions.hpp"
#include "bridge/calculus_internal.hpp"
#include "runtime/math_context.hpp"
#include "runtime/numeric.hpp"
#include "runtime/object/assumptions.hpp"
#include <lmcas/algebra.hpp>
#include <lmcas/calculus.hpp>
#include <lmcas/collections.hpp>
#include <lmcas/expansions.hpp>
#include <lmcas/equivalence.hpp>
#include <limits>
#include <lmcas/functions.hpp>
#include <lmcas/rules.hpp>
#include <lmcas/scalar_tasks.hpp>
#include <lmcas/sets.hpp>

using namespace lmx::bridge;
using lmx::runtime::AssumptionsObj;
using lmx::runtime::MathScope;
using lmx::runtime::math_context;

namespace {
using calculus_internal::coordinate_domain;
using calculus_internal::named_symbol;

lmcas::Expression substitute_many(lmcas::Expression expression,
    const LmValue* variables, const LmValue* values, const char* operation) {
    auto names = array_strings(checked_object<ArrayObj>(variables), operation);
    auto replacements = array_expressions(checked_object<ArrayObj>(values), operation);
    if (names.size() != replacements.size())
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "binding count mismatch"});
    std::vector<lmcas::Rule> rules;
    rules.reserve(names.size());
    for (std::size_t i = 0; i < names.size(); ++i)
        rules.push_back(kernel_take(lmcas::rule(named_symbol(names[i], operation), replacements[i], math_context()), operation));
    return kernel_take(lmcas::substitute(std::move(expression), rules, math_context()), operation);
}

lmcas::Expression integral_call(const LmValue* value, lmcas::Expression variable,
    const LmValue* lower, const LmValue* upper, const char* operation) {
    return kernel_take(lmcas::integral(math_argument(value),
        {std::move(variable), math_argument(lower), math_argument(upper)}, math_context()), operation);
}

AdtObj* definite_integral(const LmValue* value, lmcas::Expression variable,
    const LmValue* lower, const LmValue* upper, const char* operation) {
    auto integral = integral_call(value, std::move(variable), lower, upper, operation);
    return result_ok(expression_result_value(kernel_take(
        lmcas::calculus::integrate(std::move(integral), math_context()), operation)));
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

AdtObj* limit_result(lmcas::Expression expression, lmcas::Expression variable,
    lmcas::Expression point, const StringObj* direction, const char* operation) {
    const auto side = limit_direction(direction, operation);
    auto call = kernel_take(lmcas::limit(std::move(expression),
        {std::move(variable), std::move(point), lmcas::BindingDomain::Real, side}, math_context()), operation);
    auto result = kernel_take(lmcas::calculus::limit(std::move(call), math_context()), operation);
    if (auto* value = std::get_if<lmcas::semantics::Result>(&result))
        return result_ok(new AdtObj(adt_type::LimitResult, "Limit", {expression_result_value(*value)}), ValueKind::Obj);
    return result_ok(new AdtObj(adt_type::LimitResult, "DoesNotExist", {}), ValueKind::Obj);
}

AdtObj* series_result(lmcas::Expression expression, lmcas::Expression variable,
    lmcas::Expression point, LmInt order, const char* operation) {
    if (order < 0 || static_cast<std::uint64_t>(order) > std::numeric_limits<std::size_t>::max())
        return result_error(MathErrorCode::InvalidArgument, operation, "invalid order");
    auto expansion = require_value(kernel_take(lmcas::analysis::laurent_series(
        std::move(expression), std::move(variable), std::move(point), 0,
        static_cast<std::size_t>(order), math_context()), operation), operation);
    if (expansion.singularity == lmcas::analysis::LaurentSingularity::Pole ||
        expansion.singularity == lmcas::analysis::LaurentSingularity::Essential)
        return result_error(MathErrorCode::DomainError, operation, "Taylor series requires a regular center");
    require_conditions(expansion.conditions, operation);
    return result_ok(Value(std::move(expansion.value)));
}

AdtObj* evaluate(lmcas::Expression expression, LmInt precision,
    lmx::runtime::NumericConstraint constraint, const char* operation) {
    expression = kernel_take(lmcas::approximate(std::move(expression), precision, math_context()), operation);
    if (!kernel_take(lmcas::free_variables(expression, math_context()), operation).empty())
        return result_error(MathErrorCode::UnboundSymbol, operation, "numeric evaluation has unbound symbols");
    auto value = Value(std::move(expression));
    lmx::runtime::require_numeric_constraint(value, constraint);
    return result_ok(std::move(value));
}
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_simplify(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(project_result(kernel_take(lmcas::semantics::simplify(math_argument(expr), math_context()), __func__), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_expand(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(project_result(kernel_take(lmcas::algebra::expand(math_argument(expr), math_context()), __func__), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_square_root(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::Sqrt, math_argument(expr), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_sine(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::Sin, math_argument(expr), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_cosine(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::Cos, math_argument(expr), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_tangent(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::Tan, math_argument(expr), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_inverse_sine(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::Asin, math_argument(expr), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_inverse_cosine(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::Acos, math_argument(expr), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_inverse_tangent(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::Atan, math_argument(expr), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_exponential(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::Exp, math_argument(expr), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_natural_logarithm(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::Ln, math_argument(expr), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_common_logarithm(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::Log10, math_argument(expr), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_floor(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::Floor, math_argument(expr), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ceil(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::Ceil, math_argument(expr), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_round(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::Round, math_argument(expr), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_real_part(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::RealPart, math_argument(expr), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_imaginary_part(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::ImagPart, math_argument(expr), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_conjugate(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::Conjugate, math_argument(expr), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_absolute_value(const LmValue* expr) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::Abs, math_argument(expr), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_clamp(const LmValue* expr, const LmValue* lower, const LmValue* upper) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(require_value(kernel_take(lmcas::scalar::clamp(math_argument(expr), math_argument(lower), math_argument(upper), math_context()), __func__), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_derivative(const LmValue* value, const LmValue* variable,
    const LmValue* point, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto symbol = checked_symbol(math_argument(variable), operation);
        return result_ok(Value(kernel_take(lmcas::derivative(math_argument(value),
            {std::move(symbol), math_argument(point), coordinate_domain(domain, operation)},
            math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_primitive(const LmValue* value, const LmValue* variable,
    const LmValue* point, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto symbol = checked_symbol(math_argument(variable), operation);
        return result_ok(Value(kernel_take(lmcas::primitive(math_argument(value),
            {std::move(symbol), math_argument(point), coordinate_domain(domain, operation)},
            math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_integral(const LmValue* value, const LmValue* variable,
    const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto symbol = checked_symbol(math_argument(variable), operation);
        return result_ok(Value(integral_call(value, std::move(symbol), lower, upper, operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_limit_expression(const LmValue* value, const LmValue* variable,
    const LmValue* point, const StringObj* domain, const StringObj* direction) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto symbol = checked_symbol(math_argument(variable), operation);
        return result_ok(Value(kernel_take(lmcas::limit(math_argument(value),
            {std::move(symbol), math_argument(point), coordinate_domain(domain, operation),
             limit_direction(direction, operation)}, math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_differentiate_by_name(const LmValue* expr, const StringObj* variable) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(project_result(kernel_take(lmcas::calculus::differentiate(math_argument(expr), named_symbol(variable->value(), __func__), math_context()), __func__), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integrate_by_name(const LmValue* expr, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(expression_result_value(kernel_take(lmcas::calculus::antiderivative(math_argument(expr), named_symbol(variable->value(), operation), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_differentiate_with_assumptions_by_name(
    const LmValue* context, const LmValue* expr, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(context);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return result_ok(expression_result_value(kernel_take(lmcas::calculus::differentiate(
            math_argument(expr), named_symbol(variable->value(), operation), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integrate_with_assumptions_by_name(
    const LmValue* context, const LmValue* expr, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(context);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return result_ok(expression_result_value(kernel_take(lmcas::calculus::antiderivative(
            math_argument(expr), named_symbol(variable->value(), operation), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_definite_integral_by_name(
    const LmValue* context, const LmValue* expr, const StringObj* variable,
    const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(context);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return definite_integral(expr, named_symbol(variable->value(), operation),
            lower, upper, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_limit_with_assumptions_by_name(
    const LmValue* context, const LmValue* expr, const StringObj* variable,
    const LmValue* point, const StringObj* direction) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(context);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return limit_result(math_argument(expr), named_symbol(variable->value(), operation),
            math_argument(point), direction, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_limit_by_name(const LmValue* expr, const StringObj* variable, const LmValue* point, const StringObj* direction) noexcept {
    return abi_result_call(__func__, [&] {
        return limit_result(math_argument(expr), named_symbol(variable->value(), __func__), math_argument(point), direction, __func__);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_by_name(const LmValue* expr, const StringObj* variable, const LmValue* point, LmInt order) noexcept {
    return abi_result_call(__func__, [&] {
        return series_result(math_argument(expr), named_symbol(variable->value(), __func__), math_argument(point), order, __func__);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_substitute_named_by_name(const LmValue* expr, const StringObj* variable, const LmValue* replacement) noexcept {
    return abi_result_call(__func__, [&] {
        auto rule = kernel_take(lmcas::rule(named_symbol(variable->value(), __func__), math_argument(replacement), math_context()), __func__);
        return result_ok(Value(kernel_take(lmcas::substitute(math_argument(expr), rule, math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_differentiate_by_symbol(const LmValue* expr, const LmValue* variable) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(project_result(kernel_take(lmcas::calculus::differentiate(math_argument(expr), checked_symbol(math_argument(variable), __func__), math_context()), __func__), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integrate_by_symbol(const LmValue* expr, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(expression_result_value(kernel_take(lmcas::calculus::antiderivative(math_argument(expr), checked_symbol(math_argument(variable), operation), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_differentiate_with_assumptions_by_symbol(
    const LmValue* context, const LmValue* expr, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(context);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return result_ok(expression_result_value(kernel_take(lmcas::calculus::differentiate(
            math_argument(expr), checked_symbol(math_argument(variable), operation), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_integrate_with_assumptions_by_symbol(
    const LmValue* context, const LmValue* expr, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(context);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return result_ok(expression_result_value(kernel_take(lmcas::calculus::antiderivative(
            math_argument(expr), checked_symbol(math_argument(variable), operation), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_definite_integral_by_symbol(
    const LmValue* context, const LmValue* expr, const LmValue* variable,
    const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(context);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return definite_integral(expr, checked_symbol(math_argument(variable), operation),
            lower, upper, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_limit_with_assumptions_by_symbol(
    const LmValue* context, const LmValue* expr, const LmValue* variable,
    const LmValue* point, const StringObj* direction) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(context);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return limit_result(math_argument(expr), checked_symbol(math_argument(variable), operation),
            math_argument(point), direction, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_limit_by_symbol(const LmValue* expr, const LmValue* variable, const LmValue* point, const StringObj* direction) noexcept {
    return abi_result_call(__func__, [&] {
        return limit_result(math_argument(expr), checked_symbol(math_argument(variable), __func__), math_argument(point), direction, __func__);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_series_symbol(const LmValue* expr, const LmValue* variable, const LmValue* point, LmInt order) noexcept {
    return abi_result_call(__func__, [&] {
        return series_result(math_argument(expr), checked_symbol(math_argument(variable), __func__), math_argument(point), order, __func__);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_substitute_named_by_symbol(const LmValue* expr, const LmValue* variable, const LmValue* replacement) noexcept {
    return abi_result_call(__func__, [&] {
        auto rule = kernel_take(lmcas::rule(checked_symbol(math_argument(variable), __func__), math_argument(replacement), math_context()), __func__);
        return result_ok(Value(kernel_take(lmcas::substitute(math_argument(expr), rule, math_context()), __func__)));
    });
}


extern "C" LM_API LmValue* lmx_kernel_computer_algebra_substitute_many(const LmValue* expr, const LmValue* variables, const LmValue* replacements) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(substitute_many(math_argument(expr), variables, replacements, __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_finite_set(const LmValue* elements) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::collections::finite_set(array_expressions(checked_object<ArrayObj>(elements), __func__), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_interval(const LmValue* lower, const LmValue* upper, bool lower_closed, bool upper_closed) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::sets::interval(math_argument(lower), math_argument(upper), lower_closed, upper_closed, math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_match(const LmValue* expr, const LmValue* pattern, const LmValue* wildcards) noexcept {
    return abi_result_call(__func__, [&] {
        if (math_argument(wildcards).kind() != lmcas::ExpressionKind::FiniteSet)
            return result_error(MathErrorCode::InvalidPatternVariables, __func__, "expected finite pattern-variable set");
        auto variables = expression_elements(wildcards, __func__);
        auto captures = kernel_take(lmcas::match_expr(math_argument(expr), math_argument(pattern), variables, math_context()), __func__);
        if (!captures) return result_ok(Value{});
        std::vector<TableObj::Entry> entries;
        entries.reserve(captures->size());
        for (auto& capture : *captures)
            entries.emplace_back(std::string(capture.variable.symbol_name()), Value(std::move(capture.value)));
        return result_ok(new TableObj(std::move(entries)), ValueKind::Table);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_table_expr(const LmValue* value, const StringObj* key) noexcept {
    return abi_result_call(__func__, [&] {
        const auto* field = checked_object<TableObj>(value)->find(key->value());
        if (!field) return result_error(MathErrorCode::InvalidArgument, __func__, "CAS table lookup: key is missing");
        lmx::runtime::require_numeric_constraint(*field, lmx::runtime::NumericConstraint::Any);
        return result_ok(*field);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_evaluate_real_with_assumptions(
    const LmValue* context, const LmValue* expr) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(context);
        auto expression = math_argument(expr);
        kernel_take(lmcas::free_variables(expression, math_context()), operation);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return result_ok(expression_result_value(kernel_take(lmcas::calculus::evaluate_real(
            std::move(expression), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_evaluate_real(const LmValue* expr, LmInt precision) noexcept {
    return abi_result_call(__func__, [&] {
        return evaluate(math_argument(expr), precision, lmx::runtime::NumericConstraint::Real, __func__);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_evaluate_real_with(const LmValue* expr, const LmValue* variables, const LmValue* values, LmInt precision) noexcept {
    return abi_result_call(__func__, [&] {
        return evaluate(substitute_many(math_argument(expr), variables, values, __func__),
            precision, lmx::runtime::NumericConstraint::Real, __func__);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_evaluate_complex(const LmValue* expr, LmInt precision) noexcept {
    return abi_result_call(__func__, [&] {
        return evaluate(math_argument(expr), precision, lmx::runtime::NumericConstraint::Complex, __func__);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_evaluate_complex_with(const LmValue* expr, const LmValue* variables, const LmValue* values, LmInt precision) noexcept {
    return abi_result_call(__func__, [&] {
        return evaluate(substitute_many(math_argument(expr), variables, values, __func__),
            precision, lmx::runtime::NumericConstraint::Complex, __func__);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_structurally_equal(const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(lmcas::same_structure(math_argument(lhs), math_argument(rhs)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_equivalent(const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(lmx::runtime::numeric_verdict(kernel_take(lmcas::semantics::equivalent(math_argument(lhs), math_argument(rhs), math_context()), __func__), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_equivalent_with_options(
    const LmValue* lhs, const LmValue* rhs, const char* profile,
    LmInt steps, LmInt depth, LmInt growth) noexcept {
    return abi_result_call(__func__, [&] {
        if (steps < 0 || depth < 0 || growth < 0 ||
            static_cast<std::uint64_t>(steps) > std::numeric_limits<std::size_t>::max() ||
            static_cast<std::uint64_t>(depth) > std::numeric_limits<std::size_t>::max() ||
            static_cast<std::uint64_t>(growth) > std::numeric_limits<std::size_t>::max())
            return result_error(MathErrorCode::InvalidArgument, __func__, "invalid equivalence budget");
        lmcas::semantics::EquivalenceOptions options;
        const std::string_view name = profile ? profile : "";
        if (name == "Core") options.profile = lmcas::semantics::EquivalenceProfile::Core;
        else if (name == "Trig-Basic") options.profile = lmcas::semantics::EquivalenceProfile::TrigBasic;
        else if (name == "ExpLog-Basic") options.profile = lmcas::semantics::EquivalenceProfile::ExpLogBasic;
        else return result_error(MathErrorCode::UnsupportedExpression, __func__, "unsupported equivalence profile");
        options.max_steps = static_cast<std::size_t>(steps);
        options.max_depth = static_cast<std::size_t>(depth);
        options.max_node_growth = static_cast<std::size_t>(growth);
        return result_ok(Value(lmx::runtime::numeric_verdict(kernel_take(lmcas::semantics::equivalent(
            math_argument(lhs), math_argument(rhs), options, math_context()), __func__), __func__)));
    });
}
