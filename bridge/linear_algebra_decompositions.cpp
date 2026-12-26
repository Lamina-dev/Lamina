#include "runtime/builtin.hpp"
#include "runtime/numeric.hpp"
#include "bridge/linear_algebra_internal.hpp"
#include <lmcas/numeric_linear_algebra.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;
namespace la = lmcas::linear_algebra;
namespace decomposition = lmcas::decomposition;
namespace transport = lmx::bridge::linear_algebra;

namespace lmx::runtime::builtins {
Value linalg_linear_algebra_lower_upper_factorization(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "lu";
    auto factor = require_value(kernel_take(la::lu(math_argument(value), math_context()), operation), operation);
    return tuple_value({Value(std::move(factor.permutation)), Value(std::move(factor.lower)),
        Value(std::move(factor.upper))});
}

Value linalg_linear_algebra_solve_with_lower_upper_factorization(BuiltinArgs args) {
    const auto* factor = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "lu_solve";
    la::LUFactorization input{
        numeric_expression(transport::field(factor, 0, operation)),
        numeric_expression(transport::field(factor, 1, operation)),
        numeric_expression(transport::field(factor, 2, operation))};
    return transport::result(la::lu_solve(input, math_argument(rhs), math_context()), operation);
}

Value linalg_linear_algebra_cholesky_factor(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "chol";
    return transport::result(la::cholesky(math_argument(value), math_context()), operation);
}

Value linalg_linear_algebra_cholesky_solve(BuiltinArgs args) {
    const auto* factor = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "chol_solve";
    return transport::result(la::cholesky_solve(math_argument(factor), math_argument(rhs), math_context()), operation);
}

Value linalg_linear_algebra_orthogonal_triangular_factorization(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "qr";
    auto factor = require_value(kernel_take(la::qr(math_argument(value), math_context()), operation), operation);
    return tuple_value({Value(std::move(factor.orthogonal)), Value(std::move(factor.upper))});
}

Value linalg_linear_algebra_solve_with_orthogonal_triangular_factorization(BuiltinArgs args) {
    const auto* factor = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "qr_solve";
    la::QRFactorization input{
        numeric_expression(transport::field(factor, 0, operation)),
        numeric_expression(transport::field(factor, 1, operation))};
    return transport::result(la::qr_solve(input, math_argument(rhs), math_context()), operation);
}

Value linalg_linear_algebra_pseudoinverse(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "pinv";
    return transport::result(la::pseudoinverse(math_argument(value), math_context()), operation);
}

Value linalg_linalg_numeric_eigendecomposition(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto symmetric = lmx::runtime::condition_value(args[1]);
    const auto vectors = lmx::runtime::condition_value(args[2]);
    const auto maximum_iterations = concrete_integer(args[3], "eig");
    const auto precision = concrete_integer(args[4], "eig");
    const char* operation = "eig";
    const auto kind = symmetric ? decomposition::EigenKind::Symmetric : decomposition::EigenKind::General;
    auto result = kernel_take(decomposition::eigen(math_argument(value), kind, vectors,
        transport::index(maximum_iterations, operation, true), precision, math_context()), operation);
    return tuple_value({Value(std::move(result.values)),
        result.vectors ? Value(std::move(*result.vectors)) : Value{}});
}

Value linalg_linalg_numeric_qz(BuiltinArgs args) {
    const char* operation = "qz";
    const auto maximum_iterations = concrete_integer(args[2], operation);
    const auto precision = concrete_integer(args[3], operation);
    auto result = kernel_take(decomposition::qz(math_argument(&args[0]), math_argument(&args[1]),
        transport::index(maximum_iterations, operation, true), precision, math_context()), operation);
    return tuple_value({Value(std::move(result.s)), Value(std::move(result.t)),
        Value(std::move(result.q)), Value(std::move(result.z))});
}
Value linalg_linalg_numeric_singular_value_decomposition(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto maximum_sweeps = concrete_integer(args[1], "svd");
    const auto precision = concrete_integer(args[2], "svd");
    const char* operation = "svd";
    auto result = kernel_take(decomposition::svd(math_argument(value),
        transport::index(maximum_sweeps, operation, true), precision, math_context()), operation);
    return tuple_value({Value(std::move(result.left)), Value(std::move(result.singular_values)),
        Value(std::move(result.right_transpose))});
}

Value linalg_linalg_numeric_matrix_exponential(BuiltinArgs args) {
    const char* operation = "expm";
    const auto precision = concrete_integer(args[1], operation);
    return Value(kernel_take(decomposition::expm(math_argument(&args[0]), precision, math_context()), operation));
}

Value linalg_linalg_numeric_pseudoinverse(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* tolerance = &args[1];
    const auto maximum_sweeps = concrete_integer(args[2], "pinv");
    const auto precision = concrete_integer(args[3], "pinv");
    const char* operation = "pinv";
    return Value(kernel_take(decomposition::pseudoinverse(math_argument(value),
        math_argument(tolerance), transport::index(maximum_sweeps, operation, true), precision, math_context()), operation));
}

Value linalg_linalg_numeric_effective_rank(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* tolerance = &args[1];
    const auto maximum_sweeps = concrete_integer(args[2], "effective_rank");
    const auto precision = concrete_integer(args[3], "effective_rank");
    const char* operation = "effective_rank";
    auto rank = kernel_take(decomposition::effective_rank(math_argument(value), math_argument(tolerance),
        transport::index(maximum_sweeps, operation, true), precision, math_context()), operation);
    return Value(transport::count(rank, operation));
}
} // namespace lmx::runtime::builtins
