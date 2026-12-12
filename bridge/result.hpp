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

inline void require_conditions(const std::vector<lmcas::semantics::Condition>& conditions,
                               const char* operation) {
    for (const auto& condition : conditions) {
        const auto proof = kernel_take(lmcas::semantics::query(condition, runtime::math_context()), operation);
        if (runtime::numeric_verdict(proof, operation) != lmcas::semantics::Verdict::Proven)
            throw runtime::VmFault(runtime::MathError{
                MathErrorCode::Inconclusive, operation, "mathematical premises are unresolved"});
    }
}

inline lmcas::Expression project_result(lmcas::semantics::Result result, const char* operation) {
    require_conditions(result.conditions(), operation);
    return result.expression();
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

inline Value truth_value(lmcas::semantics::Verdict verdict) {
    const char* constructor = verdict == lmcas::semantics::Verdict::Proven ? "Proven" :
        verdict == lmcas::semantics::Verdict::Disproven ? "Disproven" : "Undetermined";
    return take_object_value(make_owned_object<AdtObj>(
        adt_type::Truth, constructor, std::vector<Value>{}), ValueKind::Obj);
}

inline Value geometry_result_value(Value value,
    const std::vector<lmcas::semantics::Condition>& conditions,
    lmcas::semantics::ResultKind kind = lmcas::semantics::ResultKind::Value) {
    std::vector<Value> fields;
    fields.reserve(2);
    fields.push_back(std::move(value));
    fields.push_back(conditions_value(conditions));
    return take_object_value(make_owned_object<AdtObj>(
        adt_type::GeometryResult,
        kind == lmcas::semantics::ResultKind::Unevaluated ? "GeometryUnevaluated" : "GeometryResult",
        std::move(fields)), ValueKind::Obj);
}

inline Value expression_result_value(const lmcas::semantics::Result& result) {
    const auto kind = result.kind();
    const char* constructor = kind == lmcas::semantics::ResultKind::Value ? "Value" :
        kind == lmcas::semantics::ResultKind::Conditional ? "Conditional" : "Unevaluated";
    std::vector<Value> fields;
    fields.reserve(kind == lmcas::semantics::ResultKind::Value ? 1 : 2);
    fields.emplace_back(result.expression());
    if (kind != lmcas::semantics::ResultKind::Value)
        fields.push_back(conditions_value(result.conditions()));
    return take_object_value(make_owned_object<AdtObj>(
        adt_type::ExpressionResult, constructor, std::move(fields)), ValueKind::Obj);
}

} // namespace lmx::bridge
