#include "bridge/value.hpp"
#include "bridge/result.hpp"
#include <lmcas/linear_algebra.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_symbolic_matrix_lower_upper_decomposition(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto factor = kernel_take(lmcas::linear_algebra::lu(math_argument(value), math_context()), operation);
        if (!factor) return result_error(MathErrorCode::Inconclusive, operation, "LU factorization is unresolved");
        return result_ok(new AdtObj(adt_type::SymbolicLU, "SymbolicLU",
            {Value(std::move(factor->permutation)), Value(std::move(factor->lower)), Value(std::move(factor->upper))}),
            ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_symbolic_matrix_orthogonal_triangular_decomposition(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto factor = kernel_take(lmcas::linear_algebra::qr(math_argument(value), math_context()), operation);
        if (!factor) return result_error(MathErrorCode::Inconclusive, operation, "QR factorization is unresolved");
        return result_ok(new AdtObj(adt_type::SymbolicQR, "SymbolicQR",
            {Value(std::move(factor->orthogonal)), Value(std::move(factor->upper))}), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_symbolic_matrix_cholesky(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto lower = kernel_take(lmcas::linear_algebra::cholesky(math_argument(value), math_context()), operation);
        if (!lower) return result_error(MathErrorCode::Inconclusive, operation, "Cholesky factorization is unresolved");
        return result_ok(new AdtObj(adt_type::SymbolicCholesky, "SymbolicCholesky",
            {Value(std::move(*lower))}), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_symbolic_matrix_jordan(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto factor = kernel_take(lmcas::linear_algebra::jordan(math_argument(value), math_context()), operation);
        if (!factor) return result_error(MathErrorCode::Inconclusive, operation, "Jordan decomposition is unresolved");
        return result_ok(new AdtObj(adt_type::JordanForm, "JordanForm",
            {Value(std::move(factor->basis)), Value(std::move(factor->form))}), ValueKind::Obj);
    });
}
