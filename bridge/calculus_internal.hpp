#pragma once

#include "bridge/value.hpp"
#include "bridge/result.hpp"
#include "bridge/conversions.hpp"
#include <limits>
#include <string_view>

namespace lmx::bridge::calculus_internal {

std::vector<lmcas::semantics::Condition> interval_conditions(
    const Value& input, const lmcas::Expression& variable, const lmcas::Expression& lower,
    const lmcas::Expression& upper, const char* operation);

inline lmcas::BindingDomain coordinate_domain(const StringObj* name, const char* operation,
    const char* error = "unknown calculus coordinate domain") {
    const std::string_view token = name->value();
    if (token == "real") return lmcas::BindingDomain::Real;
    if (token == "complex") return lmcas::BindingDomain::Complex;
    throw runtime::VmFault({MathErrorCode::InvalidArgument, operation, error});
}

inline lmcas::Expression named_symbol(std::string_view name, const char* operation) {
    if (name.empty())
        throw runtime::VmFault({MathErrorCode::InvalidArgument, operation, "empty variable"});
    return kernel_take(lmcas::symbol(name, runtime::math_context()), operation);
}

inline std::vector<lmcas::Expression> symbols(const lmx::runtime::Value* values, bool names, const char* operation) {
    if (!names) {
        auto output = array_expressions(checked_object<ArrayObj>(values), operation);
        for (auto& value : output) value = checked_symbol(std::move(value), operation);
        return output;
    }
    const auto strings = array_strings(checked_object<ArrayObj>(values), operation);
    std::vector<lmcas::Expression> output;
    output.reserve(strings.size());
    for (const auto& name : strings) output.push_back(named_symbol(name, operation));
    return output;
}

inline lmcas::Expression vector_argument(const lmx::runtime::Value* values, const char* operation) {
    return kernel_take(lmcas::vector(array_expressions(checked_object<ArrayObj>(values), operation),
                                    runtime::math_context()), operation);
}

inline Value vector_value(const lmcas::Expression& value, const char* operation) {
    if (value.kind() != lmcas::ExpressionKind::Vector)
        throw runtime::VmFault({MathErrorCode::Inconclusive, operation, "vector components are unresolved"});
    auto output = make_owned_object<ArrayObj>();
    for (std::size_t i = 0; i < value.child_count(); ++i)
        output->append(Value(kernel_take(value.child(i), operation)));
    return take_object_value(std::move(output), ValueKind::Obj);
}

inline std::size_t index(LmInt value, const char* operation, bool positive = false) {
    if (value < 0 || (positive && value == 0))
        throw runtime::VmFault({MathErrorCode::InvalidArgument, operation, "invalid index or count"});
    if (static_cast<std::uint64_t>(value) > std::numeric_limits<std::size_t>::max())
        throw runtime::VmFault({MathErrorCode::ResourceLimit, operation, "index or count exceeds addressable range"});
    return static_cast<std::size_t>(value);
}

} // namespace lmx::bridge::calculus_internal
