#include "runtime/builtin.hpp"
#include "bridge/result.hpp"
#include "bridge/value.hpp"
#include "runtime/math_context.hpp"
#include "runtime/object/tuple.hpp"

#include <lmcas/functions.hpp>
#include <lmcas/rational.hpp>
#include <lmcas/rules.hpp>
#include <lmcas/scalar_tasks.hpp>
#include <lmcas/semantics.hpp>
#include <string>

using namespace lmx::bridge;

namespace {
Value unary(const Value* value, lmcas::Function function, const char* operation) {
    return Value(kernel_take(
        lmcas::apply(function, math_argument(value), lmx::runtime::math_context()), operation));
}

Value real_image(const Value* value, lmcas::Function function, const char* operation) {
    auto& context = lmx::runtime::math_context();
    const auto argument = math_argument(value);
    const auto proof = kernel_take(lmcas::semantics::query(
        argument, lmcas::semantics::Property::Real, context), operation);
    if (kernel_take(lmcas::semantics::resolve(proof, context), operation) == lmcas::semantics::Verdict::Disproven)
        throw lmx::runtime::VmFault({MathErrorCode::DomainError, operation, "expected a real argument"});
    return Value(kernel_take(lmcas::apply(function, argument, context), operation));
}

Value normalized(lmcas::Outcome<lmcas::Expression> value, const char* operation) {
    return Value(kernel_take(lmcas::semantics::normalize(
        kernel_take(std::move(value), operation), lmx::runtime::math_context()), operation));
}

Value required_result(lmcas::Outcome<std::optional<lmcas::Expression>> result, const char* operation) {
    auto value = kernel_take(std::move(result), operation);
    if (!value) {
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "required mathematical premise is unproved"});
    }
    return Value(std::move(*value));
}
}

namespace lmx::runtime::builtins {
Value math_math_hypot(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    return required_result(lmcas::scalar::hypot(
        math_argument(lhs), math_argument(rhs), lmx::runtime::math_context()), "math.hypot");
}

Value math_math_log2(BuiltinArgs args) {
    const auto* value = &args[0];
    return Value(kernel_take(lmcas::scalar::log2(
        math_argument(value), lmx::runtime::math_context()), "math.log2"));
}

Value math_math_exp2(BuiltinArgs args) {
    const auto* value = &args[0];
    auto& context = lmx::runtime::math_context();
    return normalized(lmcas::power(kernel_take(lmcas::integer(2, context), "math.exp2"),
        math_argument(value), context), "math.exp2");
}

Value math_math_constants(BuiltinArgs) {
    auto result = make_owned_object<ArrayObj>();
    for (std::size_t index = 0; index < lmcas::scalar::constant_count(); ++index) {
        const auto* metadata = lmcas::scalar::constant_metadata(index);
        result->append(take_object_value(
            make_owned_object<StringObj>(std::string(metadata->name)), ValueKind::Obj));
    }
    return take_object_value(std::move(result));
}

Value math_math_constant_unit(BuiltinArgs args) {
    const auto* name = checked_object<StringObj>(&args[0]);
    const auto* metadata = lmcas::scalar::find_constant(name->value());
    if (!metadata) {
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "math.constant_unit", "unknown constant"});
    }
    return Value(new StringObj(std::string(metadata->unit)), ValueKind::Obj);
}

Value math_math_sin(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Sin, "math.sin");
}

Value math_math_cos(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Cos, "math.cos");
}

Value math_math_tan(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Tan, "math.tan");
}

Value math_math_asin(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Asin, "math.asin");
}

Value math_math_acos(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Acos, "math.acos");
}

Value math_math_atan(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Atan, "math.atan");
}

Value math_math_sqrt(BuiltinArgs args) {
    const auto* value = &args[0];
    return normalized(lmcas::apply(lmcas::Function::Sqrt, math_argument(value),
        lmx::runtime::math_context()), "math.sqrt");
}

Value math_isqrt(BuiltinArgs args) {
    return Value(kernel_take(lmcas::numbers::integer_sqrt(math_argument(&args[0]), math_context()), "math.isqrt"));
}

Value math_parse_rational(BuiltinArgs args) {
    const auto* text = checked_object<StringObj>(&args[0]);
    return Value(kernel_take(lmcas::numbers::parse_rational(text->value(), math_context()), "math.parse_rational"));
}

Value math_prime_factors(BuiltinArgs args) {
    constexpr auto operation = "math.prime_factors";
    auto& context = math_context();
    const auto n = require_value(kernel_take(lmcas::numbers::to_uint64(math_argument(&args[0]), context),
        operation), operation);
    const auto info = kernel_take(lmcas::numbers::small_divisors(n, context), operation);
    auto powers = make_owned_object<ArrayObj>(info.powers.size());
    LmInt index = 0;
    for (const auto& power : info.powers)
        powers->store(index++, tuple_value({Value(kernel_take(lmcas::numbers::from_unsigned(power.prime, context),
            operation)), Value(static_cast<LmInt>(power.exponent))}));
    return tuple_value({take_object_value(std::move(powers)), Value(static_cast<LmInt>(info.count))});
}

Value math_trailing_zeros(BuiltinArgs args) {
    constexpr auto operation = "math.trailing_zeros";
    auto& context = math_context();
    const auto radix = require_value(kernel_take(lmcas::numbers::to_uint64(math_argument(&args[1]), context),
        operation), operation);
    const auto count = kernel_take(lmcas::numbers::radix_trailing_zeros(math_argument(&args[0]), radix, context),
        operation);
    return Value(kernel_take(lmcas::numbers::from_unsigned(count, context), operation));
}

Value math_math_exp(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Exp, "math.exp");
}

Value math_math_log(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Ln, "math.log");
}

Value math_math_log10(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Log10, "math.log10");
}

Value math_math_abs(BuiltinArgs args) {
    const auto* value = &args[0];
    return unary(value, lmcas::Function::Abs, "math.abs");
}

Value math_math_floor(BuiltinArgs args) {
    return real_image(&args[0], lmcas::Function::Floor, "math.floor");
}

Value math_math_ceil(BuiltinArgs args) {
    return real_image(&args[0], lmcas::Function::Ceil, "math.ceil");
}

Value math_math_round(BuiltinArgs args) {
    return real_image(&args[0], lmcas::Function::Round, "math.round");
}

Value math_math_pow(BuiltinArgs args) {
    const auto* base = &args[0];
    const auto* exponent = &args[1];
    return normalized(lmcas::power(math_argument(base), math_argument(exponent),
        lmx::runtime::math_context()), "math.pow");
}

Value math_math_log_base(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* base = &args[1];
    return Value(kernel_take(lmcas::scalar::log(
        math_argument(value), math_argument(base), lmx::runtime::math_context()), "math.log"));
}

Value math_math_clamp(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* lower = &args[1];
    const auto* upper = &args[2];
    return required_result(lmcas::scalar::clamp(math_argument(value), math_argument(lower),
        math_argument(upper), lmx::runtime::math_context()), "math.clamp");
}

Value math_math_evalf(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto precision = concrete_integer(args[1], "evalf");
    const auto* mode = checked_object<StringObj>(&args[2]);
    if (mode->value() != "final" && mode->value() != "step")
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "math.evalf", "mode must be 'final' or 'step'"});
    auto& context = lmx::runtime::math_context();
    auto result = mode->value() == "final"
        ? lmcas::round_result(math_argument(value), precision, context)
        : lmcas::scalar::approximate_step(math_argument(value), precision, context);
    auto rounded = kernel_take(std::move(result), "math.evalf");
    if (rounded.kind() == lmcas::ExpressionKind::RoundResult &&
        kernel_take(lmcas::free_variables(rounded, context), "math.evalf").empty())
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, "math.evalf",
            "insufficient precision to determine the numeric result"});
    return Value(std::move(rounded));
}

Value math_math_constant_value(BuiltinArgs args) {
    const auto* name = checked_object<StringObj>(&args[0]);
    return Value(kernel_take(lmcas::scalar::constant(
        name->value(), lmx::runtime::math_context()), "math.constant"));
}
} // namespace lmx::runtime::builtins
