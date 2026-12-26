#include "runtime/builtin.hpp"
#include "bridge/result.hpp"
#include "bridge/value.hpp"
#include "runtime/math_context.hpp"

#include <lmcas/functions.hpp>
#include <lmcas/scalar_tasks.hpp>

using namespace lmx::bridge;

namespace {
Value unary(const Value* value, lmcas::Function function, const char* operation) {
    return Value(kernel_take(
        lmcas::apply(function, math_argument(value), lmx::runtime::math_context()), operation));
}
}

namespace lmx::runtime::builtins {
Value math_complex_numbers_from_cartesian(BuiltinArgs args) {
    const auto* real = &args[0];
    const auto* imag = &args[1];
    lmx::runtime::require_numeric_constraint(*real, lmx::runtime::NumericConstraint::Real);
    lmx::runtime::require_numeric_constraint(*imag, lmx::runtime::NumericConstraint::Real);
    return Value(kernel_take(lmcas::complex(
        math_argument(real), math_argument(imag), lmx::runtime::math_context()), "complex.from_cartesian"));
}

Value complex_complex_numbers_from_polar(BuiltinArgs args) {
    const auto* radius = &args[0];
    const auto* angle = &args[1];
    auto result = kernel_take(lmcas::scalar::polar(
        math_argument(radius), math_argument(angle), lmx::runtime::math_context()), "complex.from_polar");
    if (!result) {
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive,
            "complex.from_polar", "required mathematical premise is unproved"});
    }
    return Value(std::move(*result));
}

Value math_complex_numbers_real_part(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::RealPart, "complex.real_part");
}

Value math_complex_numbers_imaginary_part(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::ImagPart, "complex.imaginary_part");
}

Value math_complex_numbers_conjugate(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Conjugate, "complex.conjugate");
}

Value complex_complex_numbers_add(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    return Value(kernel_take(lmcas::add(
        math_argument(lhs), math_argument(rhs), lmx::runtime::math_context()), "complex.add"));
}

Value complex_complex_numbers_subtract(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    return Value(kernel_take(lmcas::subtract(
        math_argument(lhs), math_argument(rhs), lmx::runtime::math_context()), "complex.subtract"));
}

Value complex_complex_numbers_multiply(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    return Value(kernel_take(lmcas::multiply(
        math_argument(lhs), math_argument(rhs), lmx::runtime::math_context()), "complex.multiply"));
}

Value complex_complex_numbers_divide(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    return Value(kernel_take(lmcas::divide(
        math_argument(lhs), math_argument(rhs), lmx::runtime::math_context()), "complex.divide"));
}

Value complex_complex_numbers_argument(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Arg, "complex.argument");
}
} // namespace lmx::runtime::builtins
