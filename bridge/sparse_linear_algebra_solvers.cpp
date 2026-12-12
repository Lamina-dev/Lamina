#include "bridge/linear_algebra_internal.hpp"
#include "bridge/callback.hpp"
#include "runtime/object/sparse.hpp"
#include <lmcas/sparse_iterative.hpp>
#include <lmcas/numbers.hpp>
#include <array>
#include <exception>

using namespace lmx::bridge;
using lmx::runtime::math_context;
using lmx::runtime::SparseMatrixObj;
namespace sparse = lmcas::sparse;
namespace transport = lmx::bridge::linear_algebra;

namespace {
sparse::IterativeOptions options(const LmValue* value, const char* operation) {
    const auto& precond = transport::field(value, adt_type::IterativeOptions, 4, operation);
    if (precond.kind != ValueKind::Obj || !precond.obj ||
        precond.obj->get_kind() != lmx::runtime::ObjectKind::String)
        throw lmx::runtime::VmFault(MathError{
            MathErrorCode::InvalidArgument, operation, "invalid preconditioner"});
    const std::string_view name = static_cast<StringObj*>(precond.obj)->value();
    sparse::Preconditioner kind;
    if (name == "none") kind = sparse::Preconditioner::None;
    else if (name == "jacobi") kind = sparse::Preconditioner::Jacobi;
    else if (name == "ilu0") kind = sparse::Preconditioner::ILU0;
    else if (name == "ilut") kind = sparse::Preconditioner::ILUT;
    else throw lmx::runtime::VmFault(MathError{
        MathErrorCode::InvalidArgument, operation, "unknown preconditioner"});
    auto& context = math_context();
    auto expression = lmx::runtime::numeric_expression(
        transport::field(value, adt_type::IterativeOptions, 2, operation));
    auto converted = lmcas::numbers::to_uint64(expression, context);
    if (!converted && converted.error().code == lmcas::ErrorCode::NumericalRange) {
        auto signed_value = lmcas::numbers::to_int64(std::move(expression), context);
        if (signed_value && signed_value.value() && *signed_value.value() < 0)
            throw lmx::runtime::VmFault(MathError{
                MathErrorCode::InvalidArgument, operation, "invalid dimension or index"});
        if (!signed_value && signed_value.error().code != lmcas::ErrorCode::NumericalRange)
            kernel_take(std::move(signed_value), operation);
    }
    const auto maximum_iterations = kernel_take(std::move(converted), operation);
    if (!maximum_iterations)
        throw lmx::runtime::VmFault(MathError{
            MathErrorCode::Inconclusive, operation, "integer value is not concrete"});
    if (*maximum_iterations == 0)
        throw lmx::runtime::VmFault(MathError{
            MathErrorCode::InvalidArgument, operation, "invalid dimension or index"});
    if (*maximum_iterations > std::numeric_limits<std::size_t>::max())
        throw lmx::runtime::VmFault(MathError{
            MathErrorCode::NumericalRange, operation, "dimension or index exceeds size_t range"});
    return {
        lmx::runtime::numeric_expression(transport::field(value, adt_type::IterativeOptions, 0, operation)),
        lmx::runtime::numeric_expression(transport::field(value, adt_type::IterativeOptions, 1, operation)),
        static_cast<std::size_t>(*maximum_iterations),
        transport::index(lmx::runtime::concrete_integer(
            transport::field(value, adt_type::IterativeOptions, 3, operation), operation), operation, true),
        kind,
        lmx::runtime::numeric_expression(transport::field(value, adt_type::IterativeOptions, 5, operation)),
        transport::index(lmx::runtime::concrete_integer(
            transport::field(value, adt_type::IterativeOptions, 6, operation), operation), operation, true)
    };
}

AdtObj* iterative_result(sparse::IterativeResult result, const char* operation) {
    return result_ok(new AdtObj(adt_type::IterativeResult, "IterativeResult", {
        Value(std::move(result.solution)), Value(result.converged),
        Value(kernel_take(lmcas::numbers::from_unsigned(result.iterations, math_context()), operation)),
        Value(std::move(result.initial_residual_norm)), Value(std::move(result.final_residual_norm))}),
        ValueKind::Obj);
}

AdtObj* solve(sparse::IterativeMethod method, const LmValue* matrix, const LmValue* rhs,
              const LmValue* config, LmInt precision, const char* operation) {
    sparse::IterativeProblem problem{method, math_argument(rhs), options(config, operation)};
    return iterative_result(kernel_take(sparse::iterative_solve(
        checked_object<SparseMatrixObj>(matrix)->matrix(), problem, precision, math_context()), operation), operation);
}

struct OperatorCallbacks {
    const Value& forward;
    const Value* transpose;
    const char* operation;
    std::optional<MathError> error;
    std::exception_ptr exception;

    lmcas::Outcome<lmcas::Expression> invoke(const Value& function, const lmcas::Expression& input) {
        if (!error && !exception) {
            try {
                static constexpr uint8_t descriptor[] = {
                    7, 6, 0, 0, 0, 'v', 'e', 'c', 't', 'o', 'r',
                    1, 0, 0, 0, 2, 0, 0, 0, 1, 0};
                static const auto contract = lmx::runtime::native_numeric_contract(descriptor, sizeof(descriptor));
                std::array<Value, 1> arguments{Value(input)};
                lmx::runtime::declare_value_type(arguments[0], contract);
                return lmx::runtime::numeric_expression(invoke_callback(function, arguments, operation));
            } catch (const lmx::runtime::VmFault& fault) {
                const auto original = std::current_exception();
                try {
                    if (fault.math_error()) error = *fault.math_error();
                    else exception = original;
                } catch (...) {
                    exception = original;
                }
            } catch (...) {
                exception = std::current_exception();
            }
        }
        return lmcas::Failure{lmcas::ErrorCode::Cancelled, "Lamina sparse callback failed"};
    }

    static lmcas::Outcome<lmcas::Expression> apply(
        const lmcas::Expression& input, lmcas::Context&, void* user) {
        auto& self = *static_cast<OperatorCallbacks*>(user);
        return self.invoke(self.forward, input);
    }
    static lmcas::Outcome<lmcas::Expression> apply_transpose(
        const lmcas::Expression& input, lmcas::Context&, void* user) {
        auto& self = *static_cast<OperatorCallbacks*>(user);
        return self.invoke(*self.transpose, input);
    }
    void rethrow() const {
        if (error) throw lmx::runtime::VmFault(*error);
        if (exception) std::rethrow_exception(exception);
    }
};

AdtObj* solve_operator(sparse::IterativeMethod method, const LmValue* forward, const LmValue* transpose,
                       const LmValue* rhs, std::optional<std::size_t> columns,
                       const LmValue* config, LmInt precision, const char* operation) {
    auto right = math_argument(rhs);
    const auto rows = transport::shape(right, lmcas::ShapeKind::Vector, operation).rows;
    OperatorCallbacks callbacks{*checked_function(forward),
        transpose ? checked_function(transpose) : nullptr, operation, {}, {}};
    sparse::LinearOperator matrix{rows, columns.value_or(rows), OperatorCallbacks::apply,
        transpose ? OperatorCallbacks::apply_transpose : nullptr, &callbacks};
    sparse::IterativeProblem problem{method, std::move(right), options(config, operation)};
    auto result = sparse::iterative_solve(matrix, problem, precision, math_context());
    callbacks.rethrow();
    return iterative_result(kernel_take(std::move(result), operation), operation);
}
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_solve_with_lower_upper_factorization(
    const LmValue* matrix, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(sparse::solve(checked_object<SparseMatrixObj>(matrix)->matrix(),
            math_argument(rhs), sparse::DirectMethod::LU, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_cholesky_solve(const LmValue* matrix, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(sparse::solve(checked_object<SparseMatrixObj>(matrix)->matrix(),
            math_argument(rhs), sparse::DirectMethod::Cholesky, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_default_options(LmInt size) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto config = kernel_take(sparse::default_options(
            transport::index(size, operation, true), math_context()), operation);
        const char* preconditioner = "none";
        switch (config.preconditioner) {
            case sparse::Preconditioner::None: break;
            case sparse::Preconditioner::Jacobi: preconditioner = "jacobi"; break;
            case sparse::Preconditioner::ILU0: preconditioner = "ilu0"; break;
            case sparse::Preconditioner::ILUT: preconditioner = "ilut"; break;
        }
        return result_ok(new AdtObj(adt_type::IterativeOptions, "IterativeOptions", {
            Value(std::move(config.absolute_tolerance)), Value(std::move(config.relative_tolerance)),
            Value(kernel_take(lmcas::numbers::from_unsigned(config.maximum_iterations, math_context()), operation)),
            Value(transport::count(config.restart, operation)),
            take_object_value(make_owned_object<StringObj>(preconditioner)),
            Value(std::move(config.drop_tolerance)), Value(transport::count(config.maximum_fill, operation))}),
            ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_conjugate_gradient(
    const LmValue* matrix, const LmValue* rhs, const LmValue* options, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return solve(sparse::IterativeMethod::CG, matrix, rhs, options, precision, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_biconjugate_gradient_stabilized(
    const LmValue* matrix, const LmValue* rhs, const LmValue* options, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return solve(sparse::IterativeMethod::BiCGStab, matrix, rhs, options, precision, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_generalized_minimal_residual(
    const LmValue* matrix, const LmValue* rhs, const LmValue* options, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return solve(sparse::IterativeMethod::GMRES, matrix, rhs, options, precision, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_minimum_residual(
    const LmValue* matrix, const LmValue* rhs, const LmValue* options, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return solve(sparse::IterativeMethod::MINRES, matrix, rhs, options, precision, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_least_squares_orthogonal_triangular(
    const LmValue* matrix, const LmValue* rhs, const LmValue* options, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return solve(sparse::IterativeMethod::LSQR, matrix, rhs, options, precision, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_minres_operator(
    const LmValue* forward, const LmValue* rhs, const LmValue* options, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return solve_operator(sparse::IterativeMethod::MINRES, forward, nullptr,
            rhs, std::nullopt, options, precision, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_lsqr_operator(
    const LmValue* forward, const LmValue* transpose, const LmValue* rhs, LmInt solution_size,
    const LmValue* options, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return solve_operator(sparse::IterativeMethod::LSQR, forward, transpose, rhs,
            transport::index(solution_size, operation, true), options, precision, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_iterative_solution(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto& field = transport::field(value, adt_type::IterativeResult, 0, operation);
        transport::shape(lmx::runtime::numeric_expression(field), lmcas::ShapeKind::Vector, operation);
        return result_ok(field);
    });
}

extern "C" LM_API LmValue* lmx_kernel_sparse_linear_algebra_iterative_converged(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto& field = transport::field(value, adt_type::IterativeResult, 1, operation);
        if (field.kind != ValueKind::Bool)
            return result_error(MathErrorCode::InvalidArgument, operation, "invalid convergence field");
        return result_ok(field.bool_val);
    });
}
