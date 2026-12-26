#include "runtime/builtin.hpp"
#include "bridge/linear_algebra_internal.hpp"
#include "runtime/object/assumptions.hpp"
#include "runtime/object/tuple.hpp"

using namespace lmx::bridge;
using lmx::runtime::math_context;

namespace lmx::runtime::builtins {
namespace {
Value matrix_function(BuiltinArgs args, const char* operation, decltype(&lmcas::linear_algebra::natural_power) fn) {
    const auto& assumptions = checked_object<AssumptionsObj>(&args[0])->snapshot();
    MathScope domain(assumptions);
    auto scope = operand_scope(operation, args[1], &args[2]);
    auto result = linear_algebra::result(fn(math_argument(&args[1]), math_argument(&args[2]), math_context()), operation);
    if (assumptions) return with_conditions(std::move(result), assumptions->facts());
    return result;
}
}

Value cas_symbolic_matrix_natural_power(BuiltinArgs args) {
    return matrix_function(args, "natural_power", lmcas::linear_algebra::natural_power);
}

Value cas_symbolic_matrix_exponential(BuiltinArgs args) {
    return matrix_function(args, "exponential", lmcas::linear_algebra::exponential);
}

Value cas_symbolic_matrix_computer_algebra_symbolic_matrix_lower_upper_decomposition(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "lu";
    auto factor = kernel_take(lmcas::linear_algebra::lu(math_argument(value), math_context()), operation);
    if (!factor) throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "LU factorization is unresolved"});
    return tuple_value({Value(std::move(factor->permutation)), Value(std::move(factor->lower)),
        Value(std::move(factor->upper))});
}

Value cas_symbolic_matrix_computer_algebra_symbolic_matrix_orthogonal_triangular_decomposition(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "qr";
    auto factor = kernel_take(lmcas::linear_algebra::qr(math_argument(value), math_context()), operation);
    if (!factor) throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "QR factorization is unresolved"});
    return tuple_value({Value(std::move(factor->orthogonal)), Value(std::move(factor->upper))});
}

Value cas_symbolic_matrix_computer_algebra_symbolic_matrix_cholesky(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "chol";
    auto lower = kernel_take(lmcas::linear_algebra::cholesky(math_argument(value), math_context()), operation);
    if (!lower) throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "Cholesky factorization is unresolved"});
    return Value(std::move(*lower));
}

Value cas_symbolic_matrix_computer_algebra_symbolic_matrix_jordan(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "jordan";
    auto factor = kernel_take(lmcas::linear_algebra::jordan(math_argument(value), math_context()), operation);
    if (!factor) throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "Jordan decomposition is unresolved"});
    return tuple_value({Value(std::move(factor->basis)), Value(std::move(factor->form))});
}
} // namespace lmx::runtime::builtins
