#include "runtime/builtin.hpp"
#include "bridge/linear_algebra_internal.hpp"
#include <lmcas/geometry.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;
namespace la = lmcas::linear_algebra;
namespace transport = lmx::bridge::linear_algebra;

namespace lmx::runtime::builtins {
Value linalg_linear_algebra_vector_from_array(BuiltinArgs args) {
    const auto* values = &args[0];
    const char* operation = "vector";
    return Value(kernel_take(lmcas::vector(
        array_expressions(checked_object<ArrayObj>(values), operation), math_context()), operation));
}

Value linalg_linear_algebra_vector_size(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "vector_size";
    return Value(transport::count(transport::shape(
        math_argument(value), lmcas::ShapeKind::Vector, operation).rows, operation));
}

Value linalg_linear_algebra_at(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto index = concrete_integer(args[1], "element_at");
    const char* operation = "element_at";
    const auto input = math_argument(value);
    const auto dimensions = transport::shape(input, lmcas::ShapeKind::Vector, operation);
    if (index < 0 || static_cast<std::uintmax_t>(index) >= dimensions.rows)
        throw lmx::runtime::VmFault({MathErrorCode::IndexOutOfBounds, operation, "vector index out of bounds"});
    if (input.kind() != lmcas::ExpressionKind::Vector)
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "vector entries are unresolved"});
    return Value(kernel_take(input.child(static_cast<std::size_t>(index)), operation));
}

Value linalg_linear_algebra_dot_product(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "dot";
    const auto a = math_argument(lhs), b = math_argument(rhs);
    if (transport::shape(a, lmcas::ShapeKind::Vector, operation).rows !=
        transport::shape(b, lmcas::ShapeKind::Vector, operation).rows)
        throw lmx::runtime::VmFault({MathErrorCode::DimensionMismatch, operation, "dot product requires equal vector lengths"});
    return project_result(require_value(kernel_take(lmcas::geometry::dot(
        a, b, math_context()), operation), operation));
}

Value linalg_linear_algebra_norm(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "norm";
    return transport::result(la::norm(transport::column(math_argument(value), operation),
        la::Norm::Frobenius, math_context()), operation);
}

Value linalg_linear_algebra_cross(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "cross";
    return project_result(require_value(kernel_take(lmcas::geometry::cross(
        math_argument(lhs), math_argument(rhs), math_context()), operation), operation));
}

Value linalg_linear_algebra_vector_add(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "add";
    return transport::result(la::elementwise(math_argument(lhs), math_argument(rhs),
        la::Elementwise::Add, math_context()), operation);
}

Value linalg_linear_algebra_vector_subtract(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "subtract";
    return transport::result(la::elementwise(math_argument(lhs), math_argument(rhs),
        la::Elementwise::Subtract, math_context()), operation);
}

Value linalg_linear_algebra_vector_multiply(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "multiply";
    return transport::result(la::elementwise(math_argument(lhs), math_argument(rhs),
        la::Elementwise::Multiply, math_context()), operation);
}

Value linalg_linear_algebra_divide(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "divide";
    return transport::result(la::elementwise(math_argument(lhs), math_argument(rhs),
        la::Elementwise::Divide, math_context()), operation);
}

Value linalg_linear_algebra_power(BuiltinArgs args) {
    const auto* base = &args[0];
    const auto* exponent = &args[1];
    const char* operation = "pow";
    return transport::result(la::elementwise(math_argument(base), math_argument(exponent),
        la::Elementwise::Power, math_context()), operation);
}

Value linalg_linear_algebra_vector_add_scalar(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* scalar = &args[1];
    const char* operation = "add_scalar";
    return transport::result(la::elementwise(math_argument(value), math_argument(scalar),
        la::Elementwise::Add, math_context()), operation);
}

Value linalg_linear_algebra_vector_subtract_scalar(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* scalar = &args[1];
    const char* operation = "subtract_scalar";
    return transport::result(la::elementwise(math_argument(value), math_argument(scalar),
        la::Elementwise::Subtract, math_context()), operation);
}

Value linalg_linear_algebra_vector_multiply_scalar(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* scalar = &args[1];
    const char* operation = "multiply_scalar";
    return transport::result(la::elementwise(math_argument(value), math_argument(scalar),
        la::Elementwise::Multiply, math_context()), operation);
}

Value linalg_linear_algebra_vector_divide_scalar(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* scalar = &args[1];
    const char* operation = "divide_scalar";
    return transport::result(la::elementwise(math_argument(value), math_argument(scalar),
        la::Elementwise::Divide, math_context()), operation);
}

Value linalg_linear_algebra_vector_power_scalar(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* scalar = &args[1];
    const char* operation = "pow";
    return transport::result(la::elementwise(math_argument(value), math_argument(scalar),
        la::Elementwise::Power, math_context()), operation);
}

Value linalg_linear_algebra_vector_scale(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* scalar = &args[1];
    const char* operation = "scale";
    return transport::result(la::elementwise(math_argument(value), math_argument(scalar),
        la::Elementwise::Multiply, math_context()), operation);
}
} // namespace lmx::runtime::builtins
