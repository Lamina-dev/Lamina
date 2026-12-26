#pragma once

#include "bridge/value.hpp"
#include <lmcas/rules.hpp>
#include "substitution.hpp"

namespace lmx::bridge::cas {

lmcas::semantics::Condition condition_argument(const lmx::runtime::Value* value, const char* operation);

using Substitution = lmcas::detail::Substitution;

std::optional<runtime::Value> substitute_ode(
    const runtime::Value& input, Substitution rules, const char* operation);

std::optional<runtime::Value> rename_series(
    const runtime::Value& input, Substitution rules, const char* operation);

runtime::Value substitute_set(const runtime::Value& input, Substitution rules, const char* operation);

template<class Rules>
std::vector<lmcas::semantics::Condition> substitute_conditions(
    const std::vector<lmcas::semantics::Condition>& conditions, const Rules& rules, const char* operation) {
    return kernel_take(lmcas::semantics::specialize_conditions(conditions, rules, runtime::math_context()), operation);
}

inline runtime::Value substitute_value(const runtime::Value& input, Substitution rules, const char* operation) {
    if (input.kind == runtime::ValueKind::Math) {
        const auto shape = input.math_val.shape();
        if (shape && shape->kind == lmcas::ShapeKind::Set) return substitute_set(input, rules, operation);
    }
    if (input.math_info && input.math_info->source) {
        if (auto result = substitute_ode(input, rules, operation)) return std::move(*result);
        if (auto result = rename_series(input, rules, operation)) return std::move(*result);
    }
    runtime::Value result(kernel_take(rules.apply(runtime::numeric_expression(input), runtime::math_context()), operation));
    if (!input.math_info) return result;
    return runtime::with_conditions(std::move(result), kernel_take(
        rules.specialize(input.math_info->conditions, runtime::math_context()), operation), input.math_info->unevaluated);
}

inline runtime::Value substitute_value(const runtime::Value* input, std::span<const lmcas::Rule> rules,
    std::span<const runtime::Value> replacements, const char* operation) {
    std::vector<unsigned char> used;
    for (const auto& value : replacements)
        if (value.math_info) {
            used.resize(rules.size());
            break;
        }
    auto result = substitute_value(*input, {rules.data(), rules.size(), used.empty() ? nullptr : used.data()}, operation);
    for (std::size_t i = 0; i < used.size(); ++i)
        if (used[i]) result = runtime::inherit_math_info(std::move(result), replacements[i]);
    return result;
}

inline runtime::Value substitute_value(const runtime::Value* input, const lmcas::Rule& rule,
    const runtime::Value* replacement, const char* operation) {
    return substitute_value(input, {&rule, 1}, {replacement, 1}, operation);
}

} // namespace lmx::bridge::cas
