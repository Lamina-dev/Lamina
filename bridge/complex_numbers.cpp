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
}

extern "C" LM_API LmValue* lmx_kernel_complex_numbers_from_cartesian(
    const LmValue* real, const LmValue* imag) noexcept {
    return abi_result_call(__func__, [&] {
        lmx::runtime::require_numeric_constraint(borrow_value(real), lmx::runtime::NumericConstraint::Real);
        lmx::runtime::require_numeric_constraint(borrow_value(imag), lmx::runtime::NumericConstraint::Real);
        return result_ok(Value(kernel_take(lmcas::complex(
            math_argument(real), math_argument(imag), lmx::runtime::math_context()), "complex.from_cartesian")));
    });
}
extern "C" LM_API LmValue* lmx_kernel_complex_numbers_from_polar(
    const LmValue* radius, const LmValue* angle) noexcept {
    return abi_result_call(__func__, [&] {
        auto result = kernel_take(lmcas::scalar::polar(
            math_argument(radius), math_argument(angle), lmx::runtime::math_context()), "complex.from_polar");
        if (!result) {
            return result_error(MathErrorCode::Inconclusive,
                "complex.from_polar", "required mathematical premise is unproved");
        }
        return result_ok(Value(std::move(*result)));
    });
}
extern "C" LM_API LmValue* lmx_kernel_complex_numbers_real_part(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::RealPart, "complex.real_part"); });
}
extern "C" LM_API LmValue* lmx_kernel_complex_numbers_imaginary_part(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::ImagPart, "complex.imaginary_part"); });
}
extern "C" LM_API LmValue* lmx_kernel_complex_numbers_conjugate(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Conjugate, "complex.conjugate"); });
}
extern "C" LM_API LmValue* lmx_kernel_complex_numbers_absolute_value(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Abs, "complex.absolute_value"); });
}
extern "C" LM_API LmValue* lmx_kernel_complex_numbers_exponential(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Exp, "complex.exponential"); });
}
extern "C" LM_API LmValue* lmx_kernel_complex_numbers_natural_logarithm(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Ln, "complex.natural_logarithm"); });
}
extern "C" LM_API LmValue* lmx_kernel_complex_numbers_square_root(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Sqrt, "complex.square_root"); });
}
extern "C" LM_API LmValue* lmx_kernel_complex_numbers_sine(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Sin, "complex.sine"); });
}
extern "C" LM_API LmValue* lmx_kernel_complex_numbers_cosine(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Cos, "complex.cosine"); });
}
extern "C" LM_API LmValue* lmx_kernel_complex_numbers_add(
    const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::add(
            math_argument(lhs), math_argument(rhs), lmx::runtime::math_context()), "complex.add")));
    });
}
extern "C" LM_API LmValue* lmx_kernel_complex_numbers_subtract(
    const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::subtract(
            math_argument(lhs), math_argument(rhs), lmx::runtime::math_context()), "complex.subtract")));
    });
}
extern "C" LM_API LmValue* lmx_kernel_complex_numbers_multiply(
    const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::multiply(
            math_argument(lhs), math_argument(rhs), lmx::runtime::math_context()), "complex.multiply")));
    });
}
extern "C" LM_API LmValue* lmx_kernel_complex_numbers_divide(
    const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::divide(
            math_argument(lhs), math_argument(rhs), lmx::runtime::math_context()), "complex.divide")));
    });
}
extern "C" LM_API LmValue* lmx_kernel_complex_numbers_power(
    const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::power(
            math_argument(lhs), math_argument(rhs), lmx::runtime::math_context()), "complex.power")));
    });
}
extern "C" LM_API LmValue* lmx_kernel_complex_numbers_argument(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Arg, "complex.argument"); });
}
