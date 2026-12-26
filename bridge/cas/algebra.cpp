#include "runtime/builtin.hpp"
#include "runtime/object/tuple.hpp"
#include "bridge/calculus_internal.hpp"
#include "bridge/cas/solutions.hpp"
#include <lmcas/algebra.hpp>
#include <lmcas/factorization.hpp>
#include <lmcas/numbers.hpp>
#include <lmcas/functions.hpp>
#include <lmcas/multivariate_factor.hpp>
#include <lmcas/polynomial.hpp>
#include <lmcas/transcendental_factor.hpp>

using namespace lmx::bridge;
using namespace lmx::bridge::calculus_internal;
using lmx::runtime::math_context;

namespace {
Value polynomial_resultant(const Value* lhs, const Value* rhs, lmcas::Expression variable,
    const char* operation) {
    auto result = require_value(kernel_take(lmcas::algebra::resultant(math_argument(lhs), math_argument(rhs),
        std::move(variable), lmcas::algebra::CoefficientDomain::Symbolic, math_context()), operation), operation);
    return lmx::runtime::with_conditions(Value(std::move(result.expression)), result.conditions);
}

Value collect(const Value* value, lmcas::Expression variable, const char* operation) {
    constexpr auto domain = lmcas::algebra::CoefficientDomain::Symbolic;
    auto terms = kernel_take(lmcas::algebra::coefficients(math_argument(value), variable, domain, math_context()), operation);
    if (!terms) {
        auto fn = kernel_take(lmcas::symbolic_function("collect", 2, math_context()), operation);
        return lmx::runtime::with_conditions(Value(kernel_take(lmcas::apply(fn,
            {math_argument(value), variable}, math_context()), operation)), {}, true);
    }
    auto result = kernel_take(lmcas::algebra::polynomial(std::move(terms->coefficients),
        std::move(variable), domain, math_context()), operation);
    return lmx::runtime::with_conditions(lmx::runtime::with_conditions(
        Value(std::move(result.expression)), terms->conditions), result.conditions);
}

Value polynomial_coefficients(const Value* value, lmcas::Expression variable, const char* operation) {
    auto result = require_value(kernel_take(lmcas::algebra::coefficients(math_argument(value),
        std::move(variable), lmcas::algebra::CoefficientDomain::Symbolic, math_context()), operation), operation);
    return lmx::runtime::with_conditions(expressions_value(result.coefficients), result.conditions);
}

Value factor_transcendental(const Value* value, lmcas::Expression variable, const char* operation) {
    auto result = require_value(kernel_take(lmcas::algebra::factor_transcendental(
        math_argument(value), std::move(variable), math_context()), operation), operation);
    return lmx::runtime::with_conditions(expressions_value(result.factors), result.conditions);
}
}

namespace lmx::runtime::builtins {
Value cas_algebra_cas_factor(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "factor";
    return project_result(kernel_take(lmcas::algebra::factor(math_argument(value), math_context()), operation));
}

static Value field_factors(lmcas::algebra::PolynomialFactorization result, const char* operation) {
    auto factors = make_owned_object<ArrayObj>(result.factors.size());
    for (std::size_t i = 0; i < result.factors.size(); ++i) {
        auto& factor = result.factors[i];
        auto multiplicity = kernel_take(lmcas::numbers::from_unsigned(factor.multiplicity, math_context()), operation);
        factors->store(static_cast<LmInt>(i), tuple_value({
            Value(std::move(factor.expression)), Value(std::move(multiplicity))}));
    }
    return with_conditions(tuple_value({Value(std::move(result.coefficient)), take_object_value(std::move(factors))}),
        result.conditions);
}

static std::uint64_t field_prime(const Value& value, const char* operation) {
    const auto prime = concrete_integer(value, operation);
    if (prime < 2) throw VmFault({MathErrorCode::InvalidArgument, operation, "modulus must be prime"});
    return static_cast<std::uint64_t>(prime);
}

Value cas_algebra_cas_factor_mod(BuiltinArgs args) {
    constexpr auto operation = "factor_mod";
    return field_factors(require_value(kernel_take(lmcas::algebra::factor_mod(math_argument(&args[0]),
        checked_symbol(math_argument(&args[1]), operation), field_prime(args[2], operation), math_context()),
        operation), operation), operation);
}

Value cas_algebra_cas_factor_mod_extension(BuiltinArgs args) {
    constexpr auto operation = "factor_mod";
    return field_factors(require_value(kernel_take(lmcas::algebra::factor_mod_extension(math_argument(&args[0]),
        checked_symbol(math_argument(&args[1]), operation), field_prime(args[2], operation),
        checked_symbol(math_argument(&args[3]), operation), math_argument(&args[4]), math_context()),
        operation), operation), operation);
}

Value cas_algebra_cas_factor_extension(BuiltinArgs args) {
    constexpr auto operation = "factor_extension";
    return field_factors(require_value(kernel_take(lmcas::algebra::factor_extension(math_argument(&args[0]),
        checked_symbol(math_argument(&args[1]), operation), checked_symbol(math_argument(&args[2]), operation),
        math_argument(&args[3]), math_context()), operation), operation), operation);
}

Value cas_algebra_cas_cancel(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "cancel";
    return project_result(kernel_take(lmcas::algebra::cancel(math_argument(value), math_context()), operation));
}

Value cas_algebra_cas_real_partial_fractions(BuiltinArgs args) {
    const char* operation = "real_partial_fractions";
    auto result = require_value(kernel_take(lmcas::algebra::real_partial_fractions(math_argument(&args[0]),
        checked_symbol(math_argument(&args[1]), operation), math_context()), operation), operation);
    return with_conditions(Value(std::move(result.expression)), result.conditions);
}

Value cas_algebra_cas_div_mod(BuiltinArgs args) {
    const char* operation = "div_mod";
    auto result = require_value(kernel_take(lmcas::algebra::div_mod(math_argument(&args[0]), math_argument(&args[1]),
        checked_symbol(math_argument(&args[2]), operation), lmcas::algebra::CoefficientDomain::Symbolic,
        math_context()), operation), operation);
    return with_conditions(tuple_value({Value(std::move(result.quotient)), Value(std::move(result.remainder))}),
        result.conditions);
}

Value cas_algebra_cas_ordered_real_roots(BuiltinArgs args) {
    const char* operation = "ordered_real_roots";
    auto result = require_value(kernel_take(lmcas::algebra::ordered_real_roots(math_argument(&args[0]),
        checked_symbol(math_argument(&args[1]), operation), cas::inherited_conditions({&args[0], &args[1]}),
        math_context()), operation), operation);
    return with_conditions(expressions_value(result.values), result.conditions);
}

Value cas_algebra_cas_isolate_algebraic(BuiltinArgs args) {
    const char* operation = "isolate_algebraic";
    auto result = require_value(kernel_take(lmcas::algebra::isolate_algebraic(math_argument(&args[0]),
        checked_symbol(math_argument(&args[1]), operation), math_context()), operation), operation);
    return tuple_value({Value(std::move(result.minimal_polynomial)), Value(std::move(result.interval))});
}

Value cas_algebra_cas_simplify_trigonometric(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "trigsimp";
    return project_result(kernel_take(lmcas::algebra::simplify_trigonometric(math_argument(value), math_context()), operation));
}

Value cas_algebra_cas_factor_multivariate(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const char* operation = "factor_multivariate";
    auto result = require_value(kernel_take(lmcas::algebra::factor_multivariate(
        math_argument(value), symbols(variables, false, operation), lmcas::algebra::MonomialOrder::Lex,
        math_context()), operation), operation);
    auto factors = make_owned_object<ArrayObj>(result.factors.size());
    for (std::size_t i = 0; i < result.factors.size(); ++i) {
        auto& factor = result.factors[i];
        factors->store(static_cast<LmInt>(i), tuple_value({
            Value(std::move(factor.expression)), Value(std::move(factor.multiplicity))}));
    }
    return tuple_value({Value(std::move(result.coefficient)), take_object_value(std::move(factors)),
        Value(std::move(result.remaining_cofactor)),
        Value(result.completeness == lmcas::algebra::FactorizationCompleteness::Complete)});
}

Value cas_algebra_cas_multivariate_gcd(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const auto* variables = &args[2];
    const char* operation = "gcd";
    return Value(require_value(kernel_take(lmcas::algebra::multivariate_gcd(
        math_argument(lhs), math_argument(rhs), symbols(variables, false, operation),
        lmcas::algebra::MonomialOrder::Lex, math_context()), operation), operation));
}

Value cas_algebra_cas_polynomial_gcd(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "gcd";
    return project_result(kernel_take(lmcas::algebra::polynomial_gcd(
        math_argument(lhs), math_argument(rhs), math_context()), operation));
}

Value cas_algebra_cas_polynomial_resultant_by_name(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const auto* variable = checked_object<StringObj>(&args[2]);
    const char* operation = "resultant";
    return polynomial_resultant(lhs, rhs, named_symbol(variable->value(), operation), operation);
}

Value cas_algebra_cas_polynomial_resultant_by_symbol(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const auto* variable = &args[2];
    const char* operation = "resultant";
    return polynomial_resultant(lhs, rhs, checked_symbol(math_argument(variable), operation), operation);
}

Value cas_algebra_cas_polynomial_coefficients_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const char* operation = "coefficients";
    return polynomial_coefficients(value, named_symbol(variable->value(), operation), operation);
}

Value cas_algebra_cas_polynomial_coefficients_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const char* operation = "coefficients";
    return polynomial_coefficients(value, checked_symbol(math_argument(variable), operation), operation);
}

Value cas_algebra_cas_factor_transcendental_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const char* operation = "factor_transcendental";
    return factor_transcendental(value, named_symbol(variable->value(), operation), operation);
}

Value cas_algebra_cas_factor_transcendental_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const char* operation = "factor_transcendental";
    return factor_transcendental(value, checked_symbol(math_argument(variable), operation), operation);
}

Value cas_algebra_cas_collect_by_name(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const char* operation = "collect";
    return collect(value, named_symbol(variable->value(), operation), operation);
}

Value cas_algebra_cas_collect_by_symbol(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const char* operation = "collect";
    return collect(value, checked_symbol(math_argument(variable), operation), operation);
}
} // namespace lmx::runtime::builtins
