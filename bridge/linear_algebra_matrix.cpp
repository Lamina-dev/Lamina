#include "bridge/linear_algebra_internal.hpp"

using namespace lmx::bridge;
using lmx::runtime::math_context;
namespace la = lmcas::linear_algebra;
namespace transport = lmx::bridge::linear_algebra;

namespace {
AdtObj* table_field(const LmValue* value, const StringObj* key, lmcas::ShapeKind kind,
                   const char* operation) {
    const auto* table = checked_object<TableObj>(value);
    const auto* field = table->find(key->value());
    if (!field)
        return result_error(MathErrorCode::InvalidArgument, operation, "missing table field");
    transport::shape(lmx::runtime::numeric_expression(*field), kind, operation);
    return result_ok(*field);
}
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_matrix(const LmValue* rows) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(matrix_argument(rows, operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_row_count(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(transport::count(transport::shape(
            math_argument(value), lmcas::ShapeKind::Matrix, operation).rows, operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_column_count(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(transport::count(transport::shape(
            math_argument(value), lmcas::ShapeKind::Matrix, operation).cols, operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_element_at(const LmValue* value, LmInt row, LmInt column) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto input = math_argument(value);
        const auto dimensions = transport::shape(input, lmcas::ShapeKind::Matrix, operation);
        if (row < 0 || column < 0 || static_cast<std::uintmax_t>(row) >= dimensions.rows ||
            static_cast<std::uintmax_t>(column) >= dimensions.cols)
            return result_error(MathErrorCode::IndexOutOfBounds, operation, "matrix index out of bounds");
        if (input.kind() != lmcas::ExpressionKind::Matrix)
            return result_error(MathErrorCode::Inconclusive, operation, "matrix entries are unresolved");
        return result_ok(Value(kernel_take(input.child(
            static_cast<std::size_t>(row) * dimensions.cols + static_cast<std::size_t>(column)), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_table_size(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(transport::count(checked_object<TableObj>(value)->entries().size(), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_table_has(const LmValue* value, const StringObj* key) noexcept {
    return abi_result_call(__func__, [&] {
        const auto* table = checked_object<TableObj>(value);
        return result_ok(table->find(key->value()) != nullptr);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_table_vector(const LmValue* value, const StringObj* key) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return table_field(value, key, lmcas::ShapeKind::Vector, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_table_matrix(const LmValue* value, const StringObj* key) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return table_field(value, key, lmcas::ShapeKind::Matrix, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_matrix_norm(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::norm(math_argument(value), la::Norm::Frobenius, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_transpose(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(kernel_take(la::transpose(math_argument(value), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_multiply(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::multiply(math_argument(lhs), math_argument(rhs), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_matrix_vector_product(const LmValue* matrix, const LmValue* vector) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto product = require_value(kernel_take(la::multiply(math_argument(matrix),
            transport::column(math_argument(vector), operation), math_context()), operation), operation);
        return result_ok(Value(transport::vector(std::move(product), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_identity_matrix(LmInt size) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(kernel_take(la::identity(transport::index(size, operation), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_diagonal_matrix(const LmValue* diagonal) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(kernel_take(la::diagonal(math_argument(diagonal), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_add(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(lhs), math_argument(rhs),
            la::Elementwise::Add, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_subtract(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(lhs), math_argument(rhs),
            la::Elementwise::Subtract, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_elementwise_multiply(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(lhs), math_argument(rhs),
            la::Elementwise::Multiply, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_elementwise_divide(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(lhs), math_argument(rhs),
            la::Elementwise::Divide, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_elementwise_power(const LmValue* base, const LmValue* exponent) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(base), math_argument(exponent),
            la::Elementwise::Power, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_add_scalar(const LmValue* value, const LmValue* scalar) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(value), math_argument(scalar),
            la::Elementwise::Add, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_subtract_scalar(const LmValue* value, const LmValue* scalar) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(value), math_argument(scalar),
            la::Elementwise::Subtract, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_multiply_scalar(const LmValue* value, const LmValue* scalar) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(value), math_argument(scalar),
            la::Elementwise::Multiply, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_divide_scalar(const LmValue* value, const LmValue* scalar) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(value), math_argument(scalar),
            la::Elementwise::Divide, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_power_scalar(const LmValue* value, const LmValue* scalar) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(value), math_argument(scalar),
            la::Elementwise::Power, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_scale(const LmValue* value, const LmValue* scalar) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::elementwise(math_argument(value), math_argument(scalar),
            la::Elementwise::Multiply, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_integer_power(const LmValue* value, LmInt exponent) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::integer_power(math_argument(value), exponent, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_adjoint(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::adjoint(math_argument(value), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_inverse(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::inverse(math_argument(value), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_det(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::determinant(math_argument(value), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_trace(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::trace(math_argument(value), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_rank(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(transport::count(require_value(kernel_take(
            la::rank(math_argument(value), math_context()), operation), operation), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_rref(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::rref(math_argument(value), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_nullspace(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::nullspace(math_argument(value), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_solve_left(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::solve_left(math_argument(lhs), math_argument(rhs), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_solve_right(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::solve_right(math_argument(lhs), math_argument(rhs), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_shape(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto dimensions = transport::shape(math_argument(value), lmcas::ShapeKind::Matrix, operation);
        return result_ok(Value(kernel_take(lmcas::vector({
            kernel_take(lmcas::integer(transport::count(dimensions.rows, operation), math_context()), operation),
            kernel_take(lmcas::integer(transport::count(dimensions.cols, operation), math_context()), operation)},
            math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_one_norm(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::norm(math_argument(value), la::Norm::One, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_infinity_norm(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::norm(math_argument(value), la::Norm::Infinity, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_least_squares(const LmValue* matrix, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::least_squares(math_argument(matrix), math_argument(rhs), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_solve_triangular(const LmValue* matrix, const LmValue* rhs,
                                                                  bool upper, bool unit_diagonal) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::solve_triangular(math_argument(matrix), math_argument(rhs),
            upper, unit_diagonal, math_context()), operation);
    });
}
