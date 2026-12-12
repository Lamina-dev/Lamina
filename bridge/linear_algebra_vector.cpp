#include "bridge/linear_algebra_internal.hpp"
#include <lmcas/geometry.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;
namespace la = lmcas::linear_algebra;
namespace transport = lmx::bridge::linear_algebra;

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_vector_from_array(const LmValue* values) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(kernel_take(lmcas::vector(
            array_expressions(checked_object<ArrayObj>(values), operation), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_vector_size(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(transport::count(transport::shape(
            math_argument(value), lmcas::ShapeKind::Vector, operation).rows, operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_at(const LmValue* value, LmInt index) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto input = math_argument(value);
        const auto dimensions = transport::shape(input, lmcas::ShapeKind::Vector, operation);
        if (index < 0 || static_cast<std::uintmax_t>(index) >= dimensions.rows)
            return result_error(MathErrorCode::IndexOutOfBounds, operation, "vector index out of bounds");
        if (input.kind() != lmcas::ExpressionKind::Vector)
            return result_error(MathErrorCode::Inconclusive, operation, "vector entries are unresolved");
        return result_ok(Value(kernel_take(input.child(static_cast<std::size_t>(index)), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_dot_product(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(project_result(require_value(kernel_take(lmcas::geometry::dot(
            math_argument(lhs), math_argument(rhs), math_context()), operation), operation), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_norm(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::norm(transport::column(math_argument(value), operation),
            la::Norm::Frobenius, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_cross(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(project_result(require_value(kernel_take(lmcas::geometry::cross(
            math_argument(lhs), math_argument(rhs), math_context()), operation), operation), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_vector_add(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(lhs), math_argument(rhs),
            la::Elementwise::Add, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_vector_subtract(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(lhs), math_argument(rhs),
            la::Elementwise::Subtract, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_vector_multiply(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(lhs), math_argument(rhs),
            la::Elementwise::Multiply, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_divide(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(lhs), math_argument(rhs),
            la::Elementwise::Divide, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_power(const LmValue* base, const LmValue* exponent) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(base), math_argument(exponent),
            la::Elementwise::Power, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_vector_add_scalar(const LmValue* value, const LmValue* scalar) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(value), math_argument(scalar),
            la::Elementwise::Add, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_vector_subtract_scalar(const LmValue* value, const LmValue* scalar) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(value), math_argument(scalar),
            la::Elementwise::Subtract, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_vector_multiply_scalar(const LmValue* value, const LmValue* scalar) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(value), math_argument(scalar),
            la::Elementwise::Multiply, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_vector_divide_scalar(const LmValue* value, const LmValue* scalar) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(value), math_argument(scalar),
            la::Elementwise::Divide, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_vector_power_scalar(const LmValue* value, const LmValue* scalar) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(value), math_argument(scalar),
            la::Elementwise::Power, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_vector_scale(const LmValue* value, const LmValue* scalar) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(value), math_argument(scalar),
            la::Elementwise::Multiply, math_context()), operation);
    });
}
