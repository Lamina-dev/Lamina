#include "runtime/builtin.hpp"
#include "runtime/numeric.hpp"
#include "bridge/linear_algebra_internal.hpp"

using namespace lmx::bridge;
using lmx::runtime::math_context;
namespace la = lmcas::linear_algebra;
namespace transport = lmx::bridge::linear_algebra;

namespace {
Value square_solution(const Value* coefficients, const Value* rhs, bool right,
                        const char* operation) {
    auto scope = operand_scope(operation, *coefficients, rhs ? &*rhs : nullptr);
    std::optional<lmcas::Expression> values;
    if (rhs) values = math_argument(rhs);
    auto result = require_value(kernel_take(la::solve_square(math_argument(coefficients),
        std::move(values), right, math_context()), operation), operation);
    return project_result(result);
}

Value elementwise(const Value* lhs, const Value* rhs, la::Elementwise kind,
                    const char* operation) {
    auto scope = operand_scope(operation, *lhs, &*rhs);
    return transport::result(la::elementwise(math_argument(lhs), math_argument(rhs), kind, math_context()), operation);
}

Value table_field(const Value* value, const StringObj* key, lmcas::ShapeKind kind,
                   const char* operation) {
    const auto* table = checked_object<TableObj>(value);
    const auto* field = table->find(key->value());
    if (!field)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "missing table field"});
    transport::shape(lmx::runtime::numeric_expression(*field), kind, operation);
    return *field;
}
}

namespace lmx::runtime::builtins {
Value cas_symbolic_matrix_linear_algebra_matrix(BuiltinArgs args) {
    const auto* rows = &args[0];
    const char* operation = "from_rows";
    return Value(matrix_argument(rows, operation));
}

Value linalg_linear_algebra_row_count(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "row_count";
    return Value(transport::count(transport::shape(
        math_argument(value), lmcas::ShapeKind::Matrix, operation).rows, operation));
}

Value linalg_linear_algebra_column_count(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "column_count";
    return Value(transport::count(transport::shape(
        math_argument(value), lmcas::ShapeKind::Matrix, operation).cols, operation));
}

Value linalg_linear_algebra_element_at(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto row = concrete_integer(args[1], "element_at");
    const auto column = concrete_integer(args[2], "element_at");
    const char* operation = "element_at";
    const auto input = math_argument(value);
    const auto dimensions = transport::shape(input, lmcas::ShapeKind::Matrix, operation);
    if (row < 0 || column < 0 || static_cast<std::uintmax_t>(row) >= dimensions.rows ||
        static_cast<std::uintmax_t>(column) >= dimensions.cols)
        throw lmx::runtime::VmFault({MathErrorCode::IndexOutOfBounds, operation, "matrix index out of bounds"});
    if (input.kind() != lmcas::ExpressionKind::Matrix)
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "matrix entries are unresolved"});
    return Value(kernel_take(input.child(
        static_cast<std::size_t>(row) * dimensions.cols + static_cast<std::size_t>(column)), operation));
}

Value cas_computer_algebra_table_size(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "table_size";
    return Value(transport::count(checked_object<TableObj>(value)->entries().size(), operation));
}

Value cas_computer_algebra_table_has(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* key = checked_object<StringObj>(&args[1]);
    const auto* table = checked_object<TableObj>(value);
    return Value(table->find(key->value()) != nullptr);
}

Value cas_computer_algebra_table_vector(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* key = checked_object<StringObj>(&args[1]);
    const char* operation = "table_vector";
    return table_field(value, key, lmcas::ShapeKind::Vector, operation);
}

Value cas_computer_algebra_table_matrix(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* key = checked_object<StringObj>(&args[1]);
    const char* operation = "table_matrix";
    return table_field(value, key, lmcas::ShapeKind::Matrix, operation);
}

Value linalg_linear_algebra_matrix_norm(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "norm";
    auto scope = operand_scope(operation, *value);
    return transport::result(la::norm(math_argument(value), la::Norm::Frobenius, math_context()), operation);
}

Value linalg_linear_algebra_transpose(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "transpose";
    return Value(kernel_take(la::transpose(math_argument(value), math_context()), operation));
}

Value cas_symbolic_matrix_linear_algebra_multiply(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "multiply";
    auto scope = operand_scope(operation, *lhs, &*rhs);
    return transport::result(la::multiply(math_argument(lhs), math_argument(rhs), math_context()), operation);
}

Value linalg_linear_algebra_matrix_vector_product(BuiltinArgs args) {
    const auto* matrix = &args[0];
    const auto* vector = &args[1];
    const char* operation = "multiply";
    auto scope = operand_scope(operation, *matrix, &*vector);
    auto product = require_value(kernel_take(la::multiply(math_argument(matrix),
        transport::column(math_argument(vector), operation), math_context()), operation), operation);
    return Value(transport::vector(std::move(product), operation));
}

Value linalg_linear_algebra_identity_matrix(BuiltinArgs args) {
    const auto size = concrete_integer(args[0], "eye");
    const char* operation = "eye";
    return Value(kernel_take(la::identity(transport::index(size, operation), math_context()), operation));
}

Value linalg_linear_algebra_diagonal_matrix(BuiltinArgs args) {
    const auto* diagonal = &args[0];
    const char* operation = "diag";
    return Value(kernel_take(la::diagonal(math_argument(diagonal), math_context()), operation));
}

Value linalg_linear_algebra_add(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "add";
    return elementwise(lhs, rhs, la::Elementwise::Add, operation);
}

Value linalg_linear_algebra_subtract(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "subtract";
    return elementwise(lhs, rhs, la::Elementwise::Subtract, operation);
}

Value linalg_linear_algebra_elementwise_multiply(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "elementwise_multiply";
    return elementwise(lhs, rhs, la::Elementwise::Multiply, operation);
}

Value linalg_linear_algebra_elementwise_divide(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "elementwise_divide";
    return elementwise(lhs, rhs, la::Elementwise::Divide, operation);
}

Value linalg_linear_algebra_elementwise_power(BuiltinArgs args) {
    const auto* base = &args[0];
    const auto* exponent = &args[1];
    const char* operation = "elementwise_pow";
    return elementwise(base, exponent, la::Elementwise::Power, operation);
}

Value linalg_linear_algebra_add_scalar(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* scalar = &args[1];
    const char* operation = "add_scalar";
    return elementwise(value, scalar, la::Elementwise::Add, operation);
}

Value linalg_linear_algebra_subtract_scalar(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* scalar = &args[1];
    const char* operation = "subtract_scalar";
    return elementwise(value, scalar, la::Elementwise::Subtract, operation);
}

Value linalg_linear_algebra_multiply_scalar(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* scalar = &args[1];
    const char* operation = "multiply_scalar";
    return elementwise(value, scalar, la::Elementwise::Multiply, operation);
}

Value linalg_linear_algebra_divide_scalar(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* scalar = &args[1];
    const char* operation = "divide_scalar";
    return elementwise(value, scalar, la::Elementwise::Divide, operation);
}

Value linalg_linear_algebra_power_scalar(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* scalar = &args[1];
    const char* operation = "pow";
    return elementwise(value, scalar, la::Elementwise::Power, operation);
}

Value linalg_linear_algebra_scale(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* scalar = &args[1];
    const char* operation = "scale";
    return elementwise(value, scalar, la::Elementwise::Multiply, operation);
}

Value linalg_linear_algebra_integer_power(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto exponent = concrete_integer(args[1], "matrix_power");
    const char* operation = "matrix_power";
    auto scope = operand_scope(operation, *value);
    return transport::result(la::integer_power(math_argument(value), exponent, math_context()), operation);
}

Value linalg_linear_algebra_adjoint(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "adjoint";
    auto scope = operand_scope(operation, *value);
    return transport::result(la::adjoint(math_argument(value), math_context()), operation);
}

Value cas_symbolic_matrix_linear_algebra_inverse(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "inv";
    return square_solution(value, nullptr, false, operation);
}

Value cas_symbolic_matrix_linear_algebra_det(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "det";
    auto scope = operand_scope(operation, *value);
    return transport::result(la::determinant(math_argument(value), math_context()), operation);
}

Value cas_symbolic_matrix_linear_algebra_trace(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "trace";
    auto scope = operand_scope(operation, *value);
    return transport::result(la::trace(math_argument(value), math_context()), operation);
}

Value cas_symbolic_matrix_linear_algebra_rank(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "rank";
    auto scope = operand_scope(operation, *value);
    return Value(transport::count(require_value(kernel_take(
        la::rank(math_argument(value), math_context()), operation), operation), operation));
}

Value linalg_linear_algebra_rref(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "rref";
    auto scope = operand_scope(operation, *value);
    return transport::result(la::rref(math_argument(value), math_context()), operation);
}

Value linalg_linear_algebra_nullspace(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "nullspace";
    auto scope = operand_scope(operation, *value);
    return transport::result(la::nullspace(math_argument(value), math_context()), operation);
}

Value linalg_linear_algebra_hermite(BuiltinArgs args) {
    const char* operation = "hermite";
    auto scope = operand_scope(operation, args[0]);
    auto form = require_value(kernel_take(la::hermite(math_argument(&args[0]), math_context()), operation), operation);
    return tuple_value({Value(std::move(form.echelon)), Value(std::move(form.left))});
}

Value linalg_linear_algebra_smith(BuiltinArgs args) {
    const char* operation = "smith";
    auto scope = operand_scope(operation, args[0]);
    auto form = require_value(kernel_take(la::smith(math_argument(&args[0]), math_context()), operation), operation);
    return tuple_value({Value(std::move(form.diagonal)), Value(std::move(form.left)), Value(std::move(form.right))});
}

Value linalg_linear_algebra_solve_left(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "solve_left";
    return square_solution(lhs, rhs, false, operation);
}

Value linalg_linear_algebra_solve_right(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "solve_right";
    return square_solution(rhs, lhs, true, operation);
}

Value linalg_linear_algebra_shape(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "shape";
    const auto dimensions = transport::shape(math_argument(value), lmcas::ShapeKind::Matrix, operation);
    return Value(kernel_take(lmcas::vector({
        kernel_take(lmcas::integer(transport::count(dimensions.rows, operation), math_context()), operation),
        kernel_take(lmcas::integer(transport::count(dimensions.cols, operation), math_context()), operation)},
        math_context()), operation));
}

Value linalg_linear_algebra_one_norm(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "one_norm";
    auto scope = operand_scope(operation, *value);
    return transport::result(la::norm(math_argument(value), la::Norm::One, math_context()), operation);
}

Value linalg_linear_algebra_infinity_norm(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "infinity_norm";
    auto scope = operand_scope(operation, *value);
    return transport::result(la::norm(math_argument(value), la::Norm::Infinity, math_context()), operation);
}

Value linalg_linear_algebra_least_squares(BuiltinArgs args) {
    const auto* matrix = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "least_squares";
    auto scope = operand_scope(operation, *matrix, &*rhs);
    return transport::result(la::least_squares(math_argument(matrix), math_argument(rhs), math_context()), operation);
}

Value linalg_linear_algebra_solve_triangular(BuiltinArgs args) {
    const auto* matrix = &args[0];
    const auto* rhs = &args[1];
    const auto upper = lmx::runtime::condition_value(args[2]);
    const auto unit_diagonal = lmx::runtime::condition_value(args[3]);
    const char* operation = "solve_triangular";
    auto scope = operand_scope(operation, *matrix, &*rhs);
    return transport::result(la::solve_triangular(math_argument(matrix), math_argument(rhs),
        upper, unit_diagonal, math_context()), operation);
}
} // namespace lmx::runtime::builtins
