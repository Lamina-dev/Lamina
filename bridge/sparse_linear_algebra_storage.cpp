#include "bridge/linear_algebra_internal.hpp"
#include "runtime/object/sparse.hpp"
#include <lmcas/sparse.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;
using lmx::runtime::SparseMatrixObj;
namespace sparse = lmcas::sparse;
namespace transport = lmx::bridge::linear_algebra;

namespace {
const sparse::Matrix& matrix(const LmValue* value) {
    return checked_object<SparseMatrixObj>(value)->matrix();
}
AdtObj* sparse_result(std::optional<sparse::Matrix> value, const char* operation) {
    return result_ok(new SparseMatrixObj(require_value(std::move(value), operation)), ValueKind::Sparse);
}
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_from_dense(const LmValue* value, const LmValue* epsilon) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return sparse_result(kernel_take(sparse::from_dense(
            math_argument(value), math_argument(epsilon), math_context()), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_from_triplets(
    LmInt rows, LmInt cols, const LmValue* row_indices, const LmValue* col_indices, const LmValue* values) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto row_count = transport::index(rows, operation, true);
        const auto column_count = transport::index(cols, operation, true);
        const auto row_values = transport::indices(row_indices, operation);
        const auto col_values = transport::indices(col_indices, operation);
        auto entries = array_expressions(checked_object<ArrayObj>(values), operation);
        if (row_values.size() != col_values.size() || row_values.size() != entries.size())
            return result_error(MathErrorCode::InvalidArgument, operation, "triplet array lengths differ");
        std::vector<sparse::Triplet> triplets;
        triplets.reserve(entries.size());
        for (std::size_t i = 0; i < entries.size(); ++i)
            triplets.push_back({row_values[i], col_values[i], std::move(entries[i])});
        return sparse_result(kernel_take(sparse::from_triplets(
            row_count, column_count, std::move(triplets), math_context()), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_to_dense(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(kernel_take(sparse::to_dense(matrix(value), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_row_count(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(transport::count(matrix(value).rows(), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_column_count(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(transport::count(matrix(value).columns(), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_nonzero_count(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(transport::count(matrix(value).stored_entries(), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_transpose(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(new SparseMatrixObj(kernel_take(sparse::transpose(
            matrix(value), math_context()), operation)), ValueKind::Sparse);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_add(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return sparse_result(kernel_take(sparse::add(matrix(lhs), matrix(rhs), math_context()), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_multiply(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return sparse_result(kernel_take(sparse::multiply(matrix(lhs), matrix(rhs), math_context()), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_matrix_vector_product(const LmValue* value, const LmValue* vector) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(sparse::multiply(matrix(value), math_argument(vector), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_norm(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(sparse::norm(matrix(value), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_subtract(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return sparse_result(kernel_take(sparse::subtract(matrix(lhs), matrix(rhs), math_context()), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_scale(const LmValue* value, const LmValue* scalar) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return sparse_result(kernel_take(sparse::scale(matrix(value), math_argument(scalar), math_context()), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_diagonal(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(kernel_take(sparse::diagonal(matrix(value), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_matmul_dense(const LmValue* value, const LmValue* dense) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(sparse::multiply(matrix(value), math_argument(dense), math_context()), operation);
    });
}
