#include "runtime/builtin.hpp"
#include "bridge/linear_algebra_internal.hpp"
#include "runtime/object/sparse.hpp"
#include <lmcas/sparse.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;
using lmx::runtime::SparseMatrixObj;
namespace sparse = lmcas::sparse;
namespace transport = lmx::bridge::linear_algebra;

namespace {
const sparse::Matrix& matrix(const Value* value) {
    return checked_object<SparseMatrixObj>(value)->matrix();
}
Value sparse_result(std::optional<sparse::Matrix> value, const char* operation) {
    return Value(new SparseMatrixObj(require_value(std::move(value), operation)), ValueKind::Sparse);
}
}

namespace lmx::runtime::builtins {
Value sparse_sparse_linear_algebra_from_dense(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* epsilon = &args[1];
    const char* operation = "from_dense";
    auto scope = operand_scope(operation, *value, &*epsilon);
    return sparse_result(kernel_take(sparse::from_dense(
        math_argument(value), math_argument(epsilon), math_context()), operation), operation);
}

Value sparse_sparse_linear_algebra_from_triplets(BuiltinArgs args) {
    const auto rows = concrete_integer(args[0], "from_triplets");
    const auto cols = concrete_integer(args[1], "from_triplets");
    const auto* row_indices = &args[2];
    const auto* col_indices = &args[3];
    const auto* values = &args[4];
    const char* operation = "from_triplets";
    const auto row_count = transport::index(rows, operation, true);
    const auto column_count = transport::index(cols, operation, true);
    const auto row_values = transport::indices(row_indices, operation);
    const auto col_values = transport::indices(col_indices, operation);
    auto entries = array_expressions(checked_object<ArrayObj>(values), operation);
    if (row_values.size() != col_values.size() || row_values.size() != entries.size())
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "triplet array lengths differ"});
    std::vector<sparse::Triplet> triplets;
    triplets.reserve(entries.size());
    for (std::size_t i = 0; i < entries.size(); ++i)
        triplets.push_back({row_values[i], col_values[i], std::move(entries[i])});
    return sparse_result(kernel_take(sparse::from_triplets(
        row_count, column_count, std::move(triplets), math_context()), operation), operation);
}

Value sparse_sparse_linear_algebra_to_dense(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "to_dense";
    return Value(kernel_take(sparse::to_dense(matrix(value), math_context()), operation));
}

Value sparse_sparse_linear_algebra_row_count(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "row_count";
    return Value(transport::count(matrix(value).rows(), operation));
}

Value sparse_sparse_linear_algebra_column_count(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "column_count";
    return Value(transport::count(matrix(value).columns(), operation));
}

Value sparse_sparse_linear_algebra_stored_count(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "stored_count";
    return Value(transport::count(matrix(value).stored_entries(), operation));
}

Value sparse_sparse_linear_algebra_nonzero_count(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "nonzero_count";
    auto scope = operand_scope(operation, *value);
    const auto count = kernel_take(sparse::nonzero_count(matrix(value), math_context()), operation);
    if (!count) throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "sparse entry may be zero"});
    return Value(transport::count(*count, operation));
}

Value sparse_sparse_linear_algebra_transpose(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "transpose";
    return Value(new SparseMatrixObj(kernel_take(sparse::transpose(
        matrix(value), math_context()), operation)), ValueKind::Sparse);
}

Value sparse_sparse_linear_algebra_add(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "add";
    auto scope = operand_scope(operation, *lhs, &*rhs);
    return sparse_result(kernel_take(sparse::add(matrix(lhs), matrix(rhs), math_context()), operation), operation);
}

Value sparse_sparse_linear_algebra_multiply(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "multiply";
    auto scope = operand_scope(operation, *lhs, &*rhs);
    return sparse_result(kernel_take(sparse::multiply(matrix(lhs), matrix(rhs), math_context()), operation), operation);
}

Value sparse_sparse_linear_algebra_matrix_vector_product(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* vector = &args[1];
    const char* operation = "multiply";
    auto scope = operand_scope(operation, *value, &*vector);
    return transport::result(sparse::multiply(matrix(value), math_argument(vector), math_context()), operation);
}

Value sparse_sparse_linear_algebra_norm(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "norm";
    auto scope = operand_scope(operation, *value);
    return transport::result(sparse::norm(matrix(value), math_context()), operation);
}

Value sparse_sparse_linear_algebra_rank(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "rank";
    auto scope = operand_scope(operation, *value);
    const auto rank = require_value(kernel_take(sparse::rank(matrix(value), math_context()), operation), operation);
    return Value(transport::count(rank, operation));
}

Value sparse_sparse_linear_algebra_eigsh(BuiltinArgs args) {
    const char* operation = "eigsh";
    const auto& input = args[0];
    auto scope = operand_scope(operation, input);
    const auto count = transport::index(concrete_integer(args[1], operation), operation, true);
    const std::string_view which = checked_object<StringObj>(&args[2])->value();
    sparse::Spectrum target;
    if (which == "LA") target = sparse::Spectrum::LargestAlgebraic;
    else if (which == "SA") target = sparse::Spectrum::SmallestAlgebraic;
    else if (which == "LM") target = sparse::Spectrum::LargestMagnitude;
    else throw VmFault(MathError{MathErrorCode::InvalidArgument, operation, "expected LA, SA or LM"});
    const auto limit = transport::index(concrete_integer(args[3], operation), operation, true);
    auto result = kernel_take(sparse::eigsh(matrix(&input), count, target, limit,
        concrete_integer(args[4], operation), math_context()), operation);
    return tuple_value({inherit_math_info(Value(std::move(result.values)), input),
        inherit_math_info(Value(std::move(result.vectors)), input),
        inherit_math_info(Value(std::move(result.residual_norms)), input)});
}

Value sparse_sparse_linear_algebra_eigsh_shift(BuiltinArgs args) {
    const char* operation = "eigsh";
    const auto& input = args[0];
    const auto& sigma = args[2];
    auto scope = operand_scope(operation, input, &sigma);
    const auto count = transport::index(concrete_integer(args[1], operation), operation, true);
    const auto limit = transport::index(concrete_integer(args[3], operation), operation, true);
    auto result = kernel_take(sparse::eigsh(matrix(&input), count, math_argument(&sigma), limit,
        concrete_integer(args[4], operation), math_context()), operation);
    return tuple_value({inherit_math_info(Value(std::move(result.values)), input, sigma),
        inherit_math_info(Value(std::move(result.vectors)), input, sigma),
        inherit_math_info(Value(std::move(result.residual_norms)), input, sigma)});
}

Value sparse_sparse_linear_algebra_svd(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto maximum_sweeps = concrete_integer(args[1], "svd");
    const auto precision = concrete_integer(args[2], "svd");
    const char* operation = "svd";
    auto scope = operand_scope(operation, *value);
    auto factor = kernel_take(sparse::svd(matrix(value),
        transport::index(maximum_sweeps, operation, true), precision, math_context()), operation);
    auto tuple = make_owned_object<lmx::runtime::TupleObj>(3);
    const auto& input = *value;
    tuple->set(0, lmx::runtime::inherit_math_info(
        take_object_value(make_owned_object<SparseMatrixObj>(std::move(factor.left)), ValueKind::Sparse), input));
    tuple->set(1, lmx::runtime::inherit_math_info(Value(std::move(factor.singular_values)), input));
    tuple->set(2, lmx::runtime::inherit_math_info(
        take_object_value(make_owned_object<SparseMatrixObj>(std::move(factor.right_transpose)), ValueKind::Sparse), input));
    return Value(tuple.release(), ValueKind::Tuple);
}

Value sparse_sparse_linear_algebra_diagnostics(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* tolerance = &args[1];
    const auto maximum_sweeps = concrete_integer(args[2], "diagnostics");
    const auto precision = concrete_integer(args[3], "diagnostics");
    const char* operation = "diagnostics";
    auto scope = operand_scope(operation, *value, &*tolerance);
    auto result = kernel_take(sparse::diagnostics(matrix(value), math_argument(tolerance),
        transport::index(maximum_sweeps, operation, true), precision, math_context()), operation);
    auto tuple = make_owned_object<lmx::runtime::TupleObj>(3);
    const auto& input = *value;
    const auto& threshold = *tolerance;
    tuple->set(0, lmx::runtime::inherit_math_info(Value(transport::count(result.effective_rank, operation)), input, threshold));
    tuple->set(1, lmx::runtime::inherit_math_info(Value(std::move(result.cutoff)), input, threshold));
    tuple->set(2, lmx::runtime::inherit_math_info(Value(std::move(result.condition_number)), input, threshold));
    return Value(tuple.release(), ValueKind::Tuple);
}

Value sparse_sparse_linear_algebra_subtract(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "subtract";
    auto scope = operand_scope(operation, *lhs, &*rhs);
    return sparse_result(kernel_take(sparse::subtract(matrix(lhs), matrix(rhs), math_context()), operation), operation);
}

Value sparse_sparse_linear_algebra_scale(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* scalar = &args[1];
    const char* operation = "scale";
    auto scope = operand_scope(operation, *value, &*scalar);
    return sparse_result(kernel_take(sparse::scale(matrix(value), math_argument(scalar), math_context()), operation), operation);
}

Value sparse_sparse_linear_algebra_diagonal(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "diagonal";
    return Value(kernel_take(sparse::diagonal(matrix(value), math_context()), operation));
}

Value sparse_sparse_linear_algebra_matmul_dense(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* dense = &args[1];
    const char* operation = "matmul_dense";
    auto scope = operand_scope(operation, *value, &*dense);
    return transport::result(sparse::multiply(matrix(value), math_argument(dense), math_context()), operation);
}
} // namespace lmx::runtime::builtins
