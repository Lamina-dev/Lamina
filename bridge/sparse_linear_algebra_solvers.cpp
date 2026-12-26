#include "runtime/builtin.hpp"
#include "bridge/linear_algebra_internal.hpp"
#include "bridge/callback.hpp"
#include "runtime/object/sparse.hpp"
#include <lmcas/sparse_iterative.hpp>
#include <lmcas/numbers.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;
using lmx::runtime::SparseMatrixObj;
namespace sparse = lmcas::sparse;
namespace transport = lmx::bridge::linear_algebra;

namespace {
Value sparse_value(sparse::Matrix matrix, const Value* input) {
    return lmx::runtime::inherit_math_info(
        take_object_value(make_owned_object<SparseMatrixObj>(std::move(matrix)), ValueKind::Sparse), *input);
}

const sparse::Matrix& factor_field(const Value* factor, std::size_t index, const char* operation) {
    const auto& field = transport::field(factor, index, operation);
    return checked_object<SparseMatrixObj>(&field)->matrix();
}

sparse::IterativeOptions options(const Value* value, const char* operation) {
    const auto& precond = transport::field(value, 4, operation);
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
    auto expression = lmx::runtime::numeric_expression(transport::field(value, 2, operation));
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
        lmx::runtime::numeric_expression(transport::field(value, 0, operation)),
        lmx::runtime::numeric_expression(transport::field(value, 1, operation)),
        static_cast<std::size_t>(*maximum_iterations),
        transport::index(lmx::runtime::concrete_integer(transport::field(value, 3, operation), operation), operation, true),
        kind,
        lmx::runtime::numeric_expression(transport::field(value, 5, operation)),
        transport::index(lmx::runtime::concrete_integer(transport::field(value, 6, operation), operation), operation, true)
    };
}

Value iterative_result(sparse::IterativeResult result, const char* operation) {
    auto diagnostics = make_owned_object<lmx::runtime::TupleObj>(5);
    diagnostics->set(0, take_object_value(make_owned_object<StringObj>(sparse::termination_name(result.termination))));
    diagnostics->set(1, Value(std::move(result.solution_norm)));
    if (result.normal_residual_norm) diagnostics->set(2, Value(std::move(*result.normal_residual_norm)));
    if (result.operator_norm_estimate) diagnostics->set(3, Value(std::move(*result.operator_norm_estimate)));
    if (result.condition_estimate) diagnostics->set(4, Value(std::move(*result.condition_estimate)));
    return lmx::runtime::tuple_value({Value(std::move(result.solution)), Value(result.converged),
        Value(kernel_take(lmcas::numbers::from_unsigned(result.iterations, math_context()), operation)),
        Value(std::move(result.initial_residual_norm)), Value(std::move(result.final_residual_norm)),
        take_object_value(std::move(diagnostics), ValueKind::Tuple)});
}

Value solve(sparse::IterativeMethod method, const Value* matrix, const Value* rhs,
              const Value* config, LmInt precision, const char* operation) {
    sparse::IterativeProblem problem{method, math_argument(rhs), options(config, operation)};
    return iterative_result(kernel_take(sparse::iterative_solve(
        checked_object<SparseMatrixObj>(matrix)->matrix(), problem, precision, math_context()), operation), operation);
}

struct OperatorCallbacks {
    const Value& forward;
    const Value* transpose;
    NumericalCallbacks calls;

    static lmcas::Outcome<lmcas::Expression> apply(
        const lmcas::Expression& input, lmcas::Context&, void* user) {
        auto& self = *static_cast<OperatorCallbacks*>(user);
        return self.calls.apply(self.forward, input);
    }
    static lmcas::Outcome<lmcas::Expression> apply_transpose(
        const lmcas::Expression& input, lmcas::Context&, void* user) {
        auto& self = *static_cast<OperatorCallbacks*>(user);
        return self.calls.apply(*self.transpose, input);
    }
};

Value solve_operator(sparse::IterativeMethod method, const Value* forward, const Value* transpose,
                       const Value* rhs, std::optional<std::size_t> columns,
                       const Value* config, LmInt precision, const char* operation) {
    auto right = math_argument(rhs);
    const auto rows = transport::shape(right, lmcas::ShapeKind::Vector, operation).rows;
    OperatorCallbacks callbacks{*checked_function(forward),
        transpose ? checked_function(transpose) : nullptr, NumericalCallbacks(operation)};
    sparse::LinearOperator matrix{rows, columns.value_or(rows), OperatorCallbacks::apply,
        transpose ? OperatorCallbacks::apply_transpose : nullptr, &callbacks};
    sparse::IterativeProblem problem{method, std::move(right), options(config, operation)};
    auto result = sparse::iterative_solve(matrix, problem, precision, math_context());
    callbacks.calls.rethrow(result);
    return callbacks.calls.result(iterative_result(kernel_take(std::move(result), operation), operation));
}
}

namespace lmx::runtime::builtins {
Value sparse_sparse_linear_algebra_lower_upper_factorization(BuiltinArgs args) {
    const auto* matrix = &args[0];
    const char* operation = "lu";
    auto scope = operand_scope(operation, *matrix);
    auto factor = require_value(kernel_take(sparse::lu(
        checked_object<SparseMatrixObj>(matrix)->matrix(), math_context()), operation), operation);
    auto tuple = make_owned_object<lmx::runtime::TupleObj>(3);
    tuple->set(0, sparse_value(std::move(factor.permutation), matrix));
    tuple->set(1, sparse_value(std::move(factor.lower), matrix));
    tuple->set(2, sparse_value(std::move(factor.upper), matrix));
    return Value(tuple.release(), ValueKind::Tuple);
}

Value sparse_sparse_linear_algebra_orthogonal_triangular_factorization(BuiltinArgs args) {
    const auto* matrix = &args[0];
    const char* operation = "qr";
    auto scope = operand_scope(operation, *matrix);
    auto factor = require_value(kernel_take(sparse::qr(
        checked_object<SparseMatrixObj>(matrix)->matrix(), math_context()), operation), operation);
    auto tuple = make_owned_object<lmx::runtime::TupleObj>(2);
    tuple->set(0, sparse_value(std::move(factor.orthogonal), matrix));
    tuple->set(1, sparse_value(std::move(factor.upper), matrix));
    return Value(tuple.release(), ValueKind::Tuple);
}

Value sparse_sparse_linear_algebra_lu_factor_solve(BuiltinArgs args) {
    const auto* factor = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "lu_solve";
    auto scope = operand_scope(operation, *factor, &*rhs);
    sparse::LUFactorization input{factor_field(factor, 0, operation),
        factor_field(factor, 1, operation), factor_field(factor, 2, operation)};
    return transport::result(sparse::lu_solve(input, math_argument(rhs), math_context()), operation);
}

Value sparse_sparse_linear_algebra_qr_factor_solve(BuiltinArgs args) {
    const auto* factor = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "qr_solve";
    auto scope = operand_scope(operation, *factor, &*rhs);
    sparse::QRFactorization input{factor_field(factor, 0, operation), factor_field(factor, 1, operation)};
    return transport::result(sparse::qr_solve(input, math_argument(rhs), math_context()), operation);
}

Value sparse_sparse_linear_algebra_solve_with_lower_upper_factorization(BuiltinArgs args) {
    const auto* matrix = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "lu_solve";
    auto scope = operand_scope(operation, *matrix, &*rhs);
    return transport::result(sparse::solve(checked_object<SparseMatrixObj>(matrix)->matrix(),
        math_argument(rhs), sparse::DirectMethod::LU, math_context()), operation);
}

Value sparse_sparse_linear_algebra_qr_solve(BuiltinArgs args) {
    const auto* matrix = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "qr_solve";
    auto scope = operand_scope(operation, *matrix, &*rhs);
    return transport::result(sparse::solve(checked_object<SparseMatrixObj>(matrix)->matrix(),
        math_argument(rhs), sparse::DirectMethod::QR, math_context()), operation);
}

Value sparse_sparse_linear_algebra_cholesky_solve(BuiltinArgs args) {
    const auto* matrix = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "chol_solve";
    auto scope = operand_scope(operation, *matrix, &*rhs);
    return transport::result(sparse::solve(checked_object<SparseMatrixObj>(matrix)->matrix(),
        math_argument(rhs), sparse::DirectMethod::Cholesky, math_context()), operation);
}

Value sparse_sparse_linear_algebra_default_options(BuiltinArgs args) {
    const auto size = concrete_integer(args[0], "default_options");
    const char* operation = "default_options";
    auto config = kernel_take(sparse::default_options(
        transport::index(size, operation, true), math_context()), operation);
    const char* preconditioner = "none";
    switch (config.preconditioner) {
        case sparse::Preconditioner::None: break;
        case sparse::Preconditioner::Jacobi: preconditioner = "jacobi"; break;
        case sparse::Preconditioner::ILU0: preconditioner = "ilu0"; break;
        case sparse::Preconditioner::ILUT: preconditioner = "ilut"; break;
    }
    return tuple_value({Value(std::move(config.absolute_tolerance)), Value(std::move(config.relative_tolerance)),
        Value(kernel_take(lmcas::numbers::from_unsigned(config.maximum_iterations, math_context()), operation)),
        Value(transport::count(config.restart, operation)),
        take_object_value(make_owned_object<StringObj>(preconditioner)),
        Value(std::move(config.drop_tolerance)), Value(transport::count(config.maximum_fill, operation))});
}

Value sparse_sparse_linear_algebra_conjugate_gradient(BuiltinArgs args) {
    const auto* matrix = &args[0];
    const auto* rhs = &args[1];
    const auto* options = &args[2];
    const auto precision = concrete_integer(args[3], "cg");
    const char* operation = "cg";
    return solve(sparse::IterativeMethod::CG, matrix, rhs, options, precision, operation);
}

Value sparse_sparse_linear_algebra_biconjugate_gradient_stabilized(BuiltinArgs args) {
    const auto* matrix = &args[0];
    const auto* rhs = &args[1];
    const auto* options = &args[2];
    const auto precision = concrete_integer(args[3], "bicgstab");
    const char* operation = "bicgstab";
    return solve(sparse::IterativeMethod::BiCGStab, matrix, rhs, options, precision, operation);
}

Value sparse_sparse_linear_algebra_generalized_minimal_residual(BuiltinArgs args) {
    const auto* matrix = &args[0];
    const auto* rhs = &args[1];
    const auto* options = &args[2];
    const auto precision = concrete_integer(args[3], "gmres");
    const char* operation = "gmres";
    return solve(sparse::IterativeMethod::GMRES, matrix, rhs, options, precision, operation);
}

Value sparse_sparse_linear_algebra_minimum_residual(BuiltinArgs args) {
    const auto* matrix = &args[0];
    const auto* rhs = &args[1];
    const auto* options = &args[2];
    const auto precision = concrete_integer(args[3], "minres");
    const char* operation = "minres";
    return solve(sparse::IterativeMethod::MINRES, matrix, rhs, options, precision, operation);
}

Value sparse_sparse_linear_algebra_least_squares_orthogonal_triangular(BuiltinArgs args) {
    const auto* matrix = &args[0];
    const auto* rhs = &args[1];
    const auto* options = &args[2];
    const auto precision = concrete_integer(args[3], "lsqr");
    const char* operation = "lsqr";
    return solve(sparse::IterativeMethod::LSQR, matrix, rhs, options, precision, operation);
}

Value sparse_sparse_linear_algebra_lsmr(BuiltinArgs args) {
    const auto* matrix = &args[0];
    const auto* rhs = &args[1];
    const auto* options = &args[2];
    const auto precision = concrete_integer(args[3], "lsmr");
    const char* operation = "lsmr";
    return solve(sparse::IterativeMethod::LSMR, matrix, rhs, options, precision, operation);
}

Value sparse_sparse_linear_algebra_minres_operator(BuiltinArgs args) {
    const auto* forward = &args[0];
    const auto* rhs = &args[1];
    const auto* options = &args[2];
    const auto precision = concrete_integer(args[3], "minres_operator");
    const char* operation = "minres_operator";
    return solve_operator(sparse::IterativeMethod::MINRES, forward, nullptr,
        rhs, std::nullopt, options, precision, operation);
}

Value sparse_sparse_linear_algebra_lsqr_operator(BuiltinArgs args) {
    const auto* forward = &args[0];
    const auto* transpose = &args[1];
    const auto* rhs = &args[2];
    const auto solution_size = concrete_integer(args[3], "lsqr_operator");
    const auto* options = &args[4];
    const auto precision = concrete_integer(args[5], "lsqr_operator");
    const char* operation = "lsqr_operator";
    return solve_operator(sparse::IterativeMethod::LSQR, forward, transpose, rhs,
        transport::index(solution_size, operation, true), options, precision, operation);
}

Value sparse_sparse_linear_algebra_lsmr_operator(BuiltinArgs args) {
    const auto* forward = &args[0];
    const auto* transpose = &args[1];
    const auto* rhs = &args[2];
    const auto solution_size = concrete_integer(args[3], "lsmr_operator");
    const auto* options = &args[4];
    const auto precision = concrete_integer(args[5], "lsmr_operator");
    const char* operation = "lsmr_operator";
    return solve_operator(sparse::IterativeMethod::LSMR, forward, transpose, rhs,
        transport::index(solution_size, operation, true), options, precision, operation);
}
} // namespace lmx::runtime::builtins
