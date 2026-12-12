#include "bridge/calculus_internal.hpp"
#include <lmcas/algebra.hpp>
#include <lmcas/multivariate_factor.hpp>
#include <lmcas/polynomial.hpp>
#include <lmcas/transcendental_factor.hpp>

using namespace lmx::bridge;
using namespace lmx::bridge::calculus_internal;
using lmx::runtime::math_context;

namespace {
AdtObj* polynomial_resultant(const LmValue* lhs, const LmValue* rhs, lmcas::Expression variable,
    const char* operation) {
    auto result = require_value(kernel_take(lmcas::algebra::resultant(math_argument(lhs), math_argument(rhs),
        std::move(variable), lmcas::algebra::CoefficientDomain::Symbolic, math_context()), operation), operation);
    if (result.conditions.empty())
        return result_ok(new AdtObj(adt_type::ExpressionResult, "Value",
            {Value(std::move(result.expression))}), ValueKind::Obj);
    return result_ok(new AdtObj(adt_type::ExpressionResult, "Conditional",
        {Value(std::move(result.expression)), conditions_value(result.conditions)}), ValueKind::Obj);
}

AdtObj* polynomial_coefficients(const LmValue* value, lmcas::Expression variable, const char* operation) {
    auto result = require_value(kernel_take(lmcas::algebra::coefficients(math_argument(value),
        std::move(variable), lmcas::algebra::CoefficientDomain::Symbolic, math_context()), operation), operation);
    return result_ok(new AdtObj(adt_type::PolynomialCoefficients, "PolynomialCoefficients",
        {expressions_value(result.coefficients), conditions_value(result.conditions)}), ValueKind::Obj);
}

AdtObj* factor_transcendental(const LmValue* value, lmcas::Expression variable, const char* operation) {
    auto result = require_value(kernel_take(lmcas::algebra::factor_transcendental(
        math_argument(value), std::move(variable), math_context()), operation), operation);
    return result_ok(new AdtObj(adt_type::TranscendentalFactorization, "TranscendentalFactorization",
        {expressions_value(result.factors), conditions_value(result.conditions)}), ValueKind::Obj);
}
}

extern "C" LM_API LmValue* lmx_kernel_cas_factor(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(expression_result_value(kernel_take(lmcas::algebra::factor(math_argument(value), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_cancel(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(expression_result_value(kernel_take(lmcas::algebra::cancel(math_argument(value), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_simplify_trigonometric(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(expression_result_value(kernel_take(lmcas::algebra::simplify_trigonometric(math_argument(value), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_factor_multivariate(const LmValue* value, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::algebra::factor_multivariate(
            math_argument(value), symbols(variables, false, operation), lmcas::algebra::MonomialOrder::Lex,
            math_context()), operation), operation);
        auto factors = make_owned_object<ArrayObj>(result.factors.size());
        for (std::size_t i = 0; i < result.factors.size(); ++i) {
            auto& factor = result.factors[i];
            std::vector<Value> fields;
            fields.reserve(2);
            fields.emplace_back(std::move(factor.expression));
            fields.emplace_back(std::move(factor.multiplicity));
            factors->store(static_cast<LmInt>(i), take_object_value(make_owned_object<AdtObj>(
                adt_type::MultivariateFactor, "MultivariateFactor", std::move(fields))));
        }
        return result_ok(new AdtObj(adt_type::MultivariateFactorization, "MultivariateFactorization", {
            Value(std::move(result.coefficient)), take_object_value(std::move(factors), ValueKind::Obj),
            Value(std::move(result.remaining_cofactor)),
            Value(result.completeness == lmcas::algebra::FactorizationCompleteness::Complete)}), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_multivariate_gcd(const LmValue* lhs, const LmValue* rhs, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(require_value(kernel_take(lmcas::algebra::multivariate_gcd(
            math_argument(lhs), math_argument(rhs), symbols(variables, false, operation),
            lmcas::algebra::MonomialOrder::Lex, math_context()), operation), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_polynomial_gcd(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(expression_result_value(kernel_take(lmcas::algebra::polynomial_gcd(
            math_argument(lhs), math_argument(rhs), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_polynomial_resultant_by_name(const LmValue* lhs, const LmValue* rhs, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return polynomial_resultant(lhs, rhs, named_symbol(variable->value(), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_polynomial_resultant_by_symbol(const LmValue* lhs, const LmValue* rhs, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return polynomial_resultant(lhs, rhs, checked_symbol(math_argument(variable), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_polynomial_coefficients_by_name(const LmValue* value, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return polynomial_coefficients(value, named_symbol(variable->value(), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_polynomial_coefficients_by_symbol(const LmValue* value, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return polynomial_coefficients(value, checked_symbol(math_argument(variable), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_factor_transcendental_by_name(const LmValue* value, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return factor_transcendental(value, named_symbol(variable->value(), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_factor_transcendental_by_symbol(const LmValue* value, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return factor_transcendental(value, checked_symbol(math_argument(variable), operation), operation);
    });
}
