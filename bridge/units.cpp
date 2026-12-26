#include "runtime/builtin.hpp"
#include "bridge/value.hpp"
#include "bridge/result.hpp"
#include "bridge/conversions.hpp"
#include "runtime/math_context.hpp"
#include "runtime/object/StringObj.hpp"

#include <lmcas/quantity.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;

namespace {
lmcas::Expression quantity_argument(const Value* value) {
    auto expression = math_argument(value);
    if (!expression.quantity())
        throw lmx::runtime::VmFault(lmx::runtime::MathError{
            MathErrorCode::InvalidArgument, "units", "expected a dynamic quantity"});
    return expression;
}
} // namespace

namespace lmx::runtime::builtins {
Value units_units_from_cartesian(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* unit = checked_object<StringObj>(&args[1]);
    return Value(kernel_take(lmcas::units::display_quantity(
        math_argument(value), unit->value(), math_context()), "units.quantity"));
}

Value units_units_convert(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* unit = checked_object<StringObj>(&args[1]);
    return Value(kernel_take(lmcas::units::display_convert(
        quantity_argument(value), unit->value(), math_context()), "units.convert"));
}

Value units_units_value(BuiltinArgs args) {
    const auto* value = &args[0];
    return Value(kernel_take(lmcas::units::strip_display(
        quantity_argument(value), math_context()), "units.value"));
}

Value units_units_strip(BuiltinArgs args) {
    const auto* value = &args[0];
    return Value(kernel_take(lmcas::units::strip_base(
        quantity_argument(value), math_context()), "units.strip"));
}

Value units_units_unit(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto expression = quantity_argument(value);
    return Value(new StringObj(expression.quantity()->display_unit), ValueKind::C_TextObj);
}

Value units_units_is_dimensionless(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto expression = quantity_argument(value);
    return Value(expression.quantity()->unit.dimension().is_dimensionless());
}

Value units_units_add(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    return Value(kernel_take(lmcas::units::display_arithmetic(
        lmcas::units::DisplayOperation::Add, quantity_argument(lhs), quantity_argument(rhs),
        math_context()), "units.add"));
}

Value units_units_subtract(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    return Value(kernel_take(lmcas::units::display_arithmetic(
        lmcas::units::DisplayOperation::Subtract, quantity_argument(lhs), quantity_argument(rhs),
        math_context()), "units.subtract"));
}

Value units_units_multiply(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    return Value(kernel_take(lmcas::units::display_arithmetic(
        lmcas::units::DisplayOperation::Multiply, quantity_argument(lhs), quantity_argument(rhs),
        math_context()), "units.multiply"));
}

Value units_units_divide(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    return Value(kernel_take(lmcas::units::display_arithmetic(
        lmcas::units::DisplayOperation::Divide, quantity_argument(lhs), quantity_argument(rhs),
        math_context()), "units.divide"));
}

Value units_units_power(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto exponent = concrete_integer(args[1], "pow");
    return Value(kernel_take(lmcas::units::display_arithmetic(
        lmcas::units::DisplayOperation::Power, quantity_argument(value),
        kernel_take(lmcas::integer(exponent, math_context()), "units.power"),
        math_context()), "units.power"));
}
} // namespace lmx::runtime::builtins
