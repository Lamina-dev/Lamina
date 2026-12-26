#include "runtime/builtin.hpp"
#include "bridge/result.hpp"
#include "bridge/value.hpp"
#include "bridge/conversions.hpp"
#include "runtime/math_context.hpp"

#include <lmcas/functions.hpp>
#include <lmcas/scalar_tasks.hpp>

using namespace lmx::bridge;

namespace {
Value unary(const Value* value, lmcas::Function function, const char* operation) {
    return Value(kernel_take(
        lmcas::apply(function, math_argument(value), lmx::runtime::math_context()), operation));
}

Value predicate(const Value* value, const char* operation, int kind) {
    auto classification = kernel_take(lmcas::scalar::classify(
        math_argument(value), lmx::runtime::math_context()), operation);
    if (!classification) {
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "number classification is unknown"});
    }
    if (kind == 0) return Value(*classification == lmcas::scalar::Classification::Finite);
    if (kind == 2) return Value(*classification == lmcas::scalar::Classification::Infinite);
    return Value(false);
}
}

namespace lmx::runtime::builtins {
Value special_jacobi_p(BuiltinArgs args) {
    return Value(kernel_take(lmcas::apply(lmcas::Function::JacobiP, {math_argument(&args[0]),
        math_argument(&args[1]), math_argument(&args[2]), math_argument(&args[3])}, math_context()), "special.jacobi_p"));
}

Value special_elliptic_f(BuiltinArgs args) {
    return Value(kernel_take(lmcas::apply(lmcas::Function::EllipticF,
        {math_argument(&args[0]), math_argument(&args[1])}, math_context()), "special.elliptic_f"));
}

Value special_elliptic_e_inc(BuiltinArgs args) {
    return Value(kernel_take(lmcas::apply(lmcas::Function::EllipticEIncomplete,
        {math_argument(&args[0]), math_argument(&args[1])}, math_context()), "special.elliptic_e"));
}

Value special_elliptic_pi(BuiltinArgs args) {
    return Value(kernel_take(lmcas::apply(lmcas::Function::EllipticPi, {math_argument(&args[0]),
        math_argument(&args[1]), math_argument(&args[2])}, math_context()), "special.elliptic_pi"));
}

Value special_bessel_j(BuiltinArgs args) {
    return Value(kernel_take(lmcas::apply(lmcas::Function::BesselJ,
        {math_argument(&args[0]), math_argument(&args[1])}, math_context()), "special.bessel_j"));
}

Value math_special_functions_hyperbolic_sine(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Sinh, "special.hyperbolic_sine");
}

Value math_special_functions_hyperbolic_cosine(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Cosh, "special.hyperbolic_cosine");
}

Value math_special_functions_hyperbolic_tangent(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Tanh, "special.hyperbolic_tangent");
}

Value math_special_functions_inverse_hyperbolic_sine(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Asinh, "special.inverse_hyperbolic_sine");
}

Value math_special_functions_inverse_hyperbolic_cosine(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Acosh, "special.inverse_hyperbolic_cosine");
}

Value math_special_functions_inverse_hyperbolic_tangent(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Atanh, "special.inverse_hyperbolic_tangent");
}

Value math_special_functions_exponential_minus_one(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Expm1, "special.exponential_minus_one");
}

Value math_special_functions_logarithm_one_plus(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Log1p, "special.logarithm_one_plus");
}

Value special_special_functions_gamma(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Gamma, "special.gamma");
}

Value special_special_functions_logarithmic_gamma(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::LogGamma, "special.logarithmic_gamma");
}

Value special_special_functions_digamma(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Digamma, "special.digamma");
}

Value special_special_functions_error_function(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Erf, "special.error_function");
}

Value special_special_functions_complementary_error_function(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Erfc, "special.complementary_error_function");
}

Value special_special_functions_sine_integral(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Si, "special.sine_integral");
}

Value special_special_functions_cosine_integral(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Ci, "special.cosine_integral");
}

Value special_special_functions_exponential_integral(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Ei, "special.exponential_integral");
}

Value special_special_functions_e1(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::E1, "special.E1");
}

Value special_special_functions_logarithmic_integral(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Li, "special.logarithmic_integral");
}

Value special_special_functions_zeta(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Zeta, "special.zeta");
}

Value special_special_functions_elliptic_e(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::EllipticE, "special.elliptic_e");
}

Value special_special_functions_elliptic_k(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::EllipticK, "special.elliptic_k");
}

Value special_special_functions_lambert_w(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::LambertW, "special.lambert_w");
}

Value special_special_functions_lambert_w_negative_one(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::LambertWMinusOne, "special.lambert_w_negative_one");
}

Value math_special_functions_two_argument_arctangent(BuiltinArgs args) {
    const auto* y = &args[0];
    const auto* x = &args[1];
    return Value(kernel_take(lmcas::apply(lmcas::Function::Atan2,
        {math_argument(y), math_argument(x)}, lmx::runtime::math_context()), "special.two_argument_arctangent"));
}

Value special_special_functions_beta(BuiltinArgs args) {
    const auto* first = &args[0];
    const auto* second = &args[1];
    return Value(kernel_take(lmcas::apply(lmcas::Function::Beta,
        {math_argument(first), math_argument(second)}, lmx::runtime::math_context()), "special.beta"));
}

Value math_special_functions_is_finite(BuiltinArgs args) {
    const auto* value = &args[0];
    return predicate(value, "special.is_finite", 0);
}

Value math_special_functions_is_not_a_number(BuiltinArgs args) {
    const auto* value = &args[0];
    return predicate(value, "special.is_not_a_number", 1);
}

Value math_special_functions_is_infinite(BuiltinArgs args) {
    const auto* value = &args[0];
    return predicate(value, "special.is_infinite", 2);
}

Value math_special_functions_approximately_equal(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const auto* epsilon = &args[2];
    auto result = kernel_take(lmcas::scalar::approximately_equal(
        math_argument(lhs), math_argument(rhs), math_argument(epsilon),
        lmx::runtime::math_context()), "special.approximately_equal");
    if (!result) {
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive,
            "special.approximately_equal", "comparison is unknown"});
    }
    return Value(*result);
}
} // namespace lmx::runtime::builtins
