#pragma once

#include "bridge/value.hpp"
#include "runtime/object/StringObj.hpp"
#include "runtime/object/array.hpp"
#include "runtime/object/table.hpp"
#include "runtime/object/literal.hpp"

namespace lmx::bridge {

using runtime::AdtObj;
using runtime::ArrayObj;
using runtime::StringObj;
using runtime::TableObj;
using runtime::Value;
using runtime::ValueKind;

inline runtime::MathScope operand_scope(const char* operation, const Value& input, const Value* second = nullptr) {
    std::vector<lmcas::semantics::Condition> conditions;
    runtime::collect_conditions(input, conditions);
    if (second) runtime::collect_conditions(*second, conditions);
    if (conditions.empty()) return runtime::MathScope();
    auto& context = runtime::math_context();
    auto assumptions = kernel_take(lmcas::Assumptions::create(std::move(conditions), context), operation);
    return runtime::MathScope(std::move(assumptions));
}

inline Value project_result(const lmcas::semantics::Result& result) {
    return runtime::with_conditions(Value(result.expression()), result.conditions(),
        result.kind() == lmcas::semantics::ResultKind::Unevaluated);
}

template<class T>
T require_value(std::optional<T> result, const char* operation) {
    if (!result)
        throw runtime::VmFault(runtime::MathError{
            MathErrorCode::Inconclusive, operation, "mathematical result is unresolved"});
    return std::move(*result);
}

Value expressions_value(const std::vector<lmcas::Expression>& expressions);
Value conditions_value(const std::vector<lmcas::semantics::Condition>& conditions);

inline Value geometry_result_value(Value value,
    const std::vector<lmcas::semantics::Condition>& conditions,
    lmcas::semantics::ResultKind kind = lmcas::semantics::ResultKind::Value) {
    return runtime::with_conditions(std::move(value), conditions, kind == lmcas::semantics::ResultKind::Unevaluated);
}

} // namespace lmx::bridge
