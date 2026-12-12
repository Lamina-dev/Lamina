#include "bridge/linear_algebra_internal.hpp"
#include <lmcas/numeric_linear_algebra.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;
namespace la = lmcas::linear_algebra;
namespace decomposition = lmcas::decomposition;
namespace transport = lmx::bridge::linear_algebra;

static void append_status(std::vector<Value>& fields, std::size_t iterations,
                          std::uint32_t status, const char* operation) {
    auto& context = math_context();
    fields.emplace_back(kernel_take(lmcas::integer(transport::count(iterations, operation), context), operation));
    fields.emplace_back(kernel_take(lmcas::integer(status, context), operation));
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_lower_upper_factorization(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto factor = require_value(kernel_take(la::lu(math_argument(value), math_context()), operation), operation);
        return result_ok(new AdtObj(adt_type::LUFactor, "LUFactor", {
            Value(std::move(factor.permutation)), Value(std::move(factor.lower)), Value(std::move(factor.upper))}), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_solve_with_lower_upper_factorization(
    const LmValue* factor, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        la::LUFactorization input{
            lmx::runtime::numeric_expression(transport::field(factor, adt_type::LUFactor, 0, operation)),
            lmx::runtime::numeric_expression(transport::field(factor, adt_type::LUFactor, 1, operation)),
            lmx::runtime::numeric_expression(transport::field(factor, adt_type::LUFactor, 2, operation))};
        return transport::result(la::lu_solve(input, math_argument(rhs), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_cholesky_factor(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::cholesky(math_argument(value), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_cholesky_solve(const LmValue* factor, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::cholesky_solve(math_argument(factor), math_argument(rhs), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_orthogonal_triangular_factorization(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto factor = require_value(kernel_take(la::qr(math_argument(value), math_context()), operation), operation);
        return result_ok(new AdtObj(adt_type::QRFactor, "QRFactor", {
            Value(std::move(factor.orthogonal)), Value(std::move(factor.upper))}), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_solve_with_orthogonal_triangular_factorization(
    const LmValue* factor, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        la::QRFactorization input{
            lmx::runtime::numeric_expression(transport::field(factor, adt_type::QRFactor, 0, operation)),
            lmx::runtime::numeric_expression(transport::field(factor, adt_type::QRFactor, 1, operation))};
        return transport::result(la::qr_solve(input, math_argument(rhs), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linear_algebra_pseudoinverse(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::pseudoinverse(math_argument(value), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linalg_numeric_eigendecomposition(
    const LmValue* value, bool symmetric, bool vectors, LmInt maximum_iterations, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto kind = symmetric ? decomposition::EigenKind::Symmetric : decomposition::EigenKind::General;
        auto result = kernel_take(decomposition::eigen(math_argument(value), kind, vectors,
            transport::index(maximum_iterations, operation, true), precision, math_context()), operation);
        std::vector<Value> fields;
        fields.reserve(result.vectors ? 4 : 3);
        fields.emplace_back(std::move(result.values));
        if (result.vectors) fields.emplace_back(std::move(*result.vectors));
        append_status(fields, result.iterations, result.numeric_status, operation);
        return result_ok(new AdtObj(adt_type::EigenResult, result.vectors ? "EigenResult" : "Eigenvalues",
            std::move(fields)), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linalg_numeric_singular_value_decomposition(
    const LmValue* value, LmInt maximum_sweeps, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(decomposition::svd(math_argument(value),
            transport::index(maximum_sweeps, operation, true), precision, math_context()), operation);
        std::vector<Value> fields;
        fields.reserve(5);
        fields.emplace_back(std::move(result.left));
        fields.emplace_back(std::move(result.singular_values));
        fields.emplace_back(std::move(result.right_transpose));
        append_status(fields, result.iterations, result.numeric_status, operation);
        return result_ok(new AdtObj(adt_type::SvdResult, "SvdResult", std::move(fields)), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_linalg_numeric_pseudoinverse(
    const LmValue* value, const LmValue* tolerance, LmInt maximum_sweeps, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(kernel_take(decomposition::pseudoinverse(math_argument(value),
            math_argument(tolerance), transport::index(maximum_sweeps, operation, true), precision, math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_linalg_numeric_effective_rank(
    const LmValue* value, const LmValue* tolerance, LmInt maximum_sweeps, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto rank = kernel_take(decomposition::effective_rank(math_argument(value), math_argument(tolerance),
            transport::index(maximum_sweeps, operation, true), precision, math_context()), operation);
        return result_ok(transport::count(rank, operation));
    });
}
