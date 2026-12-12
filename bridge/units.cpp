#include "bridge/value.hpp"
#include "bridge/result.hpp"
#include "bridge/conversions.hpp"
#include "runtime/math_context.hpp"
#include "runtime/object/StringObj.hpp"

#include <lmcas/quantity.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;

namespace {
lmcas::Expression quantity_argument(const LmValue* value) {
    auto expression = math_argument(value);
    if (!expression.quantity())
        throw lmx::runtime::VmFault(lmx::runtime::MathError{
            MathErrorCode::InvalidArgument, "units", "expected a dynamic quantity"});
    return expression;
}
} // namespace

extern "C" LM_API LmValue* lmx_kernel_units_from_cartesian(const LmValue* value, const StringObj* unit) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::units::display_quantity(
            math_argument(value), unit->value(), math_context()), "units.quantity")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_units_convert(const LmValue* value, const StringObj* unit) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::units::display_convert(
            quantity_argument(value), unit->value(), math_context()), "units.convert")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_units_value(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::units::strip_display(
            quantity_argument(value), math_context()), "units.value")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_units_strip(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::units::strip_base(
            quantity_argument(value), math_context()), "units.strip")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_units_unit(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        const auto expression = quantity_argument(value);
        return result_ok(new StringObj(expression.quantity()->display_unit), ValueKind::C_TextObj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_units_is_dimensionless(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        const auto expression = quantity_argument(value);
        return result_ok(expression.quantity()->unit.dimension().is_dimensionless());
    });
}

extern "C" LM_API LmValue* lmx_kernel_units_add(const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::units::display_arithmetic(
            lmcas::units::DisplayOperation::Add, quantity_argument(lhs), quantity_argument(rhs),
            math_context()), "units.add")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_units_subtract(const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::units::display_arithmetic(
            lmcas::units::DisplayOperation::Subtract, quantity_argument(lhs), quantity_argument(rhs),
            math_context()), "units.subtract")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_units_multiply(const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::units::display_arithmetic(
            lmcas::units::DisplayOperation::Multiply, quantity_argument(lhs), quantity_argument(rhs),
            math_context()), "units.multiply")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_units_divide(const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::units::display_arithmetic(
            lmcas::units::DisplayOperation::Divide, quantity_argument(lhs), quantity_argument(rhs),
            math_context()), "units.divide")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_units_power(const LmValue* value, LmInt exponent) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::units::display_arithmetic(
            lmcas::units::DisplayOperation::Power, quantity_argument(value),
            kernel_take(lmcas::integer(exponent, math_context()), "units.power"),
            math_context()), "units.power")));
    });
}
