#include "bridge/result.hpp"
#include "bridge/value.hpp"
#include "runtime/math_context.hpp"

#include <lmcas/functions.hpp>
#include <lmcas/scalar_tasks.hpp>
#include <string>

using namespace lmx::bridge;

namespace {
AdtObj* unary(const LmValue* value, lmcas::Function function, const char* operation) {
    return result_ok(Value(kernel_take(
        lmcas::apply(function, math_argument(value), lmx::runtime::math_context()), operation)));
}

AdtObj* logarithm(const LmValue* value, lmcas::Expression base, const char* operation) {
    auto& context = lmx::runtime::math_context();
    auto numerator = kernel_take(lmcas::apply(lmcas::Function::Ln, math_argument(value), context), operation);
    auto denominator = kernel_take(lmcas::apply(lmcas::Function::Ln, std::move(base), context), operation);
    return result_ok(Value(kernel_take(lmcas::divide(
        std::move(numerator), std::move(denominator), context), operation)));
}

AdtObj* required_result(lmcas::Outcome<std::optional<lmcas::Expression>> result, const char* operation) {
    auto value = kernel_take(std::move(result), operation);
    if (!value) {
        return result_error(MathErrorCode::Inconclusive, operation, "required mathematical premise is unproved");
    }
    return result_ok(Value(std::move(*value)));
}
}

extern "C" LM_API LmValue* lmx_kernel_math_hypot(const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        return required_result(lmcas::scalar::hypot(
            math_argument(lhs), math_argument(rhs), lmx::runtime::math_context()), "math.hypotenuse");
    });
}
extern "C" LM_API LmValue* lmx_kernel_math_log2(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::scalar::log2(
            math_argument(value), lmx::runtime::math_context()), "math.binary_logarithm")));
    });
}
extern "C" LM_API LmValue* lmx_kernel_math_exp2(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        auto& context = lmx::runtime::math_context();
        return result_ok(Value(kernel_take(lmcas::power(
            kernel_take(lmcas::integer(2, context), "math.binary_exponential"),
            math_argument(value), context), "math.binary_exponential")));
    });
}
extern "C" LM_API LmValue* lmx_kernel_math_pi() noexcept {
    return abi_result_call(__func__, [] {
        return result_ok(Value(kernel_take(lmcas::scalar::pi(lmx::runtime::math_context()), "math.pi")));
    });
}
extern "C" LM_API LmValue* lmx_kernel_math_e() noexcept {
    return abi_result_call(__func__, [] {
        return result_ok(Value(kernel_take(lmcas::scalar::euler_number(
            lmx::runtime::math_context()), "math.euler_number")));
    });
}
extern "C" LM_API LmValue* lmx_kernel_math_phi() noexcept {
    return abi_result_call(__func__, [] {
        return result_ok(Value(kernel_take(lmcas::scalar::golden_ratio(
            lmx::runtime::math_context()), "math.golden_ratio")));
    });
}
extern "C" LM_API LmValue* lmx_kernel_math_constants() noexcept {
    return abi_object_call(__func__, [] {
        auto result = make_owned_object<ArrayObj>();
        for (std::size_t index = 0; index < lmcas::scalar::constant_count(); ++index) {
            const auto* metadata = lmcas::scalar::constant_metadata(index);
            result->append(take_object_value(
                make_owned_object<StringObj>(std::string(metadata->name)), ValueKind::Obj));
        }
        return result.release();
    });
}
extern "C" LM_API LmValue* lmx_kernel_math_constant(const StringObj* name) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::scalar::constant(
            name->value(), lmx::runtime::math_context()), "math.constant")));
    });
}
extern "C" LM_API LmValue* lmx_kernel_math_constant_unit(const StringObj* name) noexcept {
    return abi_result_call(__func__, [&] {
        const auto* metadata = lmcas::scalar::find_constant(name->value());
        if (!metadata) {
            return result_error(MathErrorCode::InvalidArgument, "math.constant_unit", "unknown constant");
        }
        return result_ok(new StringObj(std::string(metadata->unit)), ValueKind::Obj);
    });
}
extern "C" LM_API LmValue* lmx_kernel_math_i() noexcept {
    return abi_result_call(__func__, [] {
        return result_ok(Value(kernel_take(lmcas::scalar::imaginary_unit(
            lmx::runtime::math_context()), "math.imaginary_unit")));
    });
}
extern "C" LM_API LmValue* lmx_kernel_math_sin(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Sin, "math.sine"); });
}
extern "C" LM_API LmValue* lmx_kernel_math_cos(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Cos, "math.cosine"); });
}
extern "C" LM_API LmValue* lmx_kernel_math_tan(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Tan, "math.tangent"); });
}
extern "C" LM_API LmValue* lmx_kernel_math_asin(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Asin, "math.inverse_sine"); });
}
extern "C" LM_API LmValue* lmx_kernel_math_acos(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Acos, "math.inverse_cosine"); });
}
extern "C" LM_API LmValue* lmx_kernel_math_atan(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Atan, "math.inverse_tangent"); });
}
extern "C" LM_API LmValue* lmx_kernel_math_sqrt(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Sqrt, "math.square_root"); });
}
extern "C" LM_API LmValue* lmx_kernel_math_exp(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Exp, "math.exponential"); });
}
extern "C" LM_API LmValue* lmx_kernel_math_ln(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Ln, "math.natural_logarithm"); });
}
extern "C" LM_API LmValue* lmx_kernel_math_log(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Ln, "math.log"); });
}
extern "C" LM_API LmValue* lmx_kernel_math_log10(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        return logarithm(value, kernel_take(lmcas::integer(
            10, lmx::runtime::math_context()), "math.common_logarithm"), "math.common_logarithm");
    });
}
extern "C" LM_API LmValue* lmx_kernel_math_abs(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] { return unary(value, lmcas::Function::Abs, "math.absolute_value"); });
}
extern "C" LM_API LmValue* lmx_kernel_math_floor(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        lmx::runtime::require_numeric_constraint(borrow_value(value), lmx::runtime::NumericConstraint::Real);
        return unary(value, lmcas::Function::Floor, "math.floor");
    });
}
extern "C" LM_API LmValue* lmx_kernel_math_ceil(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        lmx::runtime::require_numeric_constraint(borrow_value(value), lmx::runtime::NumericConstraint::Real);
        return unary(value, lmcas::Function::Ceil, "math.ceil");
    });
}
extern "C" LM_API LmValue* lmx_kernel_math_round(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        lmx::runtime::require_numeric_constraint(borrow_value(value), lmx::runtime::NumericConstraint::Real);
        return unary(value, lmcas::Function::Round, "math.round");
    });
}
extern "C" LM_API LmValue* lmx_kernel_math_pow(const LmValue* base, const LmValue* exponent) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::power(
            math_argument(base), math_argument(exponent), lmx::runtime::math_context()), "math.power")));
    });
}
extern "C" LM_API LmValue* lmx_kernel_math_log_base(const LmValue* value, const LmValue* base) noexcept {
    return abi_result_call(__func__, [&] { return logarithm(value, math_argument(base), "math.logarithm"); });
}
extern "C" LM_API LmValue* lmx_kernel_math_clamp(
    const LmValue* value, const LmValue* lower, const LmValue* upper) noexcept {
    return abi_result_call(__func__, [&] {
        return required_result(lmcas::scalar::clamp(math_argument(value), math_argument(lower),
            math_argument(upper), lmx::runtime::math_context()), "math.clamp");
    });
}
extern "C" LM_API LmValue* lmx_kernel_math_approximate(const LmValue* value, LmInt precision) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::approximate(
            math_argument(value), precision, lmx::runtime::math_context()), "math.approximate")));
    });
}
extern "C" LM_API LmValue* lmx_kernel_math_round_result(const LmValue* value, LmInt precision) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::round_result(
            math_argument(value), precision, lmx::runtime::math_context()), "math.round_result")));
    });
}
extern "C" LM_API LmValue* lmx_kernel_math_constant_value(const StringObj* name) noexcept {
    return abi_value_call(__func__, [&] {
        return Value(kernel_take(lmcas::scalar::constant(
            name->value(), lmx::runtime::math_context()), "math.constant_value"));
    });
}
