#include "bridge/result.hpp"
#include "bridge/value.hpp"
#include "runtime/math_context.hpp"

#include <lmcas/functions.hpp>
#include <lmcas/scalar_tasks.hpp>

using namespace lmx::bridge;

namespace {
AdtObj* unary(const LmValue* value, lmcas::Function function, const char* operation) {
    return result_ok(Value(kernel_take(
        lmcas::apply(function, math_argument(value), lmx::runtime::math_context()), operation)));
}

AdtObj* predicate(const LmValue* value, const char* operation, int kind) {
    auto classification = kernel_take(lmcas::scalar::classify(
        math_argument(value), lmx::runtime::math_context()), operation);
    if (!classification) {
        return result_error(MathErrorCode::Inconclusive, operation, "number classification is unknown");
    }
    if (kind == 0) return result_ok(*classification == lmcas::scalar::Classification::Finite);
    if (kind == 2) return result_ok(*classification == lmcas::scalar::Classification::Infinite);
    return result_ok(false);
}
}

extern "C" LM_API LmValue* lmx_kernel_special_functions_hyperbolic_sine(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Sinh, "special.hyperbolic_sine"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_hyperbolic_cosine(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Cosh, "special.hyperbolic_cosine"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_hyperbolic_tangent(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Tanh, "special.hyperbolic_tangent"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_inverse_hyperbolic_sine(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Asinh, "special.inverse_hyperbolic_sine"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_inverse_hyperbolic_cosine(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Acosh, "special.inverse_hyperbolic_cosine"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_inverse_hyperbolic_tangent(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Atanh, "special.inverse_hyperbolic_tangent"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_exponential_minus_one(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Expm1, "special.exponential_minus_one"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_logarithm_one_plus(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Log1p, "special.logarithm_one_plus"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_gamma(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Gamma, "special.gamma"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_logarithmic_gamma(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::LogGamma, "special.logarithmic_gamma"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_digamma(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Digamma, "special.digamma"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_error_function(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Erf, "special.error_function"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_complementary_error_function(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Erfc, "special.complementary_error_function"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_sine_integral(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Si, "special.sine_integral"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_cosine_integral(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Ci, "special.cosine_integral"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_exponential_integral(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Ei, "special.exponential_integral"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_logarithmic_integral(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Li, "special.logarithmic_integral"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_zeta(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Zeta, "special.zeta"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_elliptic_e(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::EllipticE, "special.elliptic_e"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_elliptic_k(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::EllipticK, "special.elliptic_k"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_lambert_w(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::LambertW, "special.lambert_w"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_lambert_w_negative_one(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::LambertWMinusOne, "special.lambert_w_negative_one"); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_two_argument_arctangent(
    const LmValue* y, const LmValue* x) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::Atan2,
            {math_argument(y), math_argument(x)}, lmx::runtime::math_context()), "special.two_argument_arctangent")));
    });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_beta(
    const LmValue* first, const LmValue* second) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::apply(lmcas::Function::Beta,
            {math_argument(first), math_argument(second)}, lmx::runtime::math_context()), "special.beta")));
    });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_is_finite(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return predicate(value, "special.is_finite", 0); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_is_not_a_number(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return predicate(value, "special.is_not_a_number", 1); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_is_infinite(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return predicate(value, "special.is_infinite", 2); });
}
extern "C" LM_API LmValue* lmx_kernel_special_functions_approximately_equal(
    const LmValue* lhs, const LmValue* rhs, const LmValue* epsilon) noexcept {
    return abi_result_call(__func__, [&] {
        auto result = kernel_take(lmcas::scalar::approximately_equal(
            math_argument(lhs), math_argument(rhs), math_argument(epsilon),
            lmx::runtime::math_context()), "special.approximately_equal");
        if (!result) {
            return result_error(MathErrorCode::Inconclusive,
                "special.approximately_equal", "comparison is unknown");
        }
        return result_ok(*result);
    });
}
