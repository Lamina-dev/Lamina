#pragma once

#include "bridge/result.hpp"
#include "bridge/conversions.hpp"
#include <lmcas/linear_algebra.hpp>
#include <limits>

namespace lmx::bridge::linear_algebra {

inline std::size_t index(LmInt value, const char* operation, bool positive = false) {
    if (value < 0 || (positive && value == 0))
        throw runtime::VmFault(MathError{
            MathErrorCode::InvalidArgument, operation, "invalid dimension or index"});
    if (static_cast<std::uintmax_t>(value) > std::numeric_limits<std::size_t>::max())
        throw runtime::VmFault(MathError{
            MathErrorCode::NumericalRange, operation, "dimension or index exceeds size_t range"});
    return static_cast<std::size_t>(value);
}

inline LmInt count(std::size_t value, const char* operation) {
    if (value > static_cast<std::size_t>(std::numeric_limits<LmInt>::max()))
        throw runtime::VmFault(MathError{
            MathErrorCode::NumericalRange, operation, "dimension exceeds int range"});
    return static_cast<LmInt>(value);
}

inline std::vector<std::size_t> indices(const LmValue* values, const char* operation,
                                      bool positive = false) {
    const auto* array = checked_object<ArrayObj>(values);
    std::vector<std::size_t> result;
    result.reserve(array->values().size());
    for (const auto& value : array->values())
        result.push_back(index(runtime::concrete_integer(value, operation), operation, positive));
    return result;
}

inline lmcas::Shape shape(const lmcas::Expression& value, lmcas::ShapeKind kind,
                          const char* operation) {
    const auto result = require_value(value.shape(), operation);
    if (result.kind != kind)
        throw runtime::VmFault(MathError{
            MathErrorCode::InvalidArgument, operation, "unexpected mathematical shape"});
    return result;
}

inline std::vector<lmcas::Expression> entries(const lmcas::Expression& value,
                                              const char* operation) {
    std::vector<lmcas::Expression> result;
    result.reserve(value.child_count());
    for (std::size_t i = 0; i < value.child_count(); ++i)
        result.push_back(kernel_take(value.child(i), operation));
    return result;
}

inline lmcas::Expression column(lmcas::Expression value, const char* operation) {
    const auto dimensions = shape(value, lmcas::ShapeKind::Vector, operation);
    if (value.kind() != lmcas::ExpressionKind::Vector)
        throw runtime::VmFault(MathError{
            MathErrorCode::Inconclusive, operation, "vector entries are unresolved"});
    return kernel_take(lmcas::matrix(dimensions.rows, 1, entries(value, operation),
                                    runtime::math_context()), operation);
}

inline lmcas::Expression vector(lmcas::Expression value, const char* operation) {
    const auto dimensions = shape(value, lmcas::ShapeKind::Matrix, operation);
    if (dimensions.cols != 1 || value.kind() != lmcas::ExpressionKind::Matrix)
        throw runtime::VmFault(MathError{
            MathErrorCode::InvalidArgument, operation, "expected a column matrix"});
    return kernel_take(lmcas::vector(entries(value, operation), runtime::math_context()), operation);
}

inline AdtObj* result(lmcas::Outcome<std::optional<lmcas::Expression>> value,
                      const char* operation) {
    return result_ok(Value(require_value(kernel_take(std::move(value), operation), operation)));
}

inline const Value& field(const LmValue* value, const char* type, std::size_t index,
                          const char* operation) {
    const auto* object = checked_object<AdtObj>(value);
    const auto& name = object->type_name();
    if (name != type)
        throw runtime::VmFault(MathError{
            MathErrorCode::InvalidArgument, operation, "unexpected result type"});
    const auto* result = object->field(index);
    if (!result)
        throw runtime::VmFault(MathError{
            MathErrorCode::InvalidArgument, operation, "missing result field"});
    return *result;
}

} // namespace lmx::bridge::linear_algebra
