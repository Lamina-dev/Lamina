#include "bridge/result.hpp"
#include "bridge/conversions.hpp"
#include <lmcas/collections.hpp>
#include <lmcas/ideals.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;

namespace {
std::vector<lmcas::Expression> symbols(const LmValue* input, bool names, const char* operation) {
    if (!names) {
        const auto* array = checked_object<ArrayObj>(input);
        for (const auto& value : array->values()) {
            if (value.kind != ValueKind::Math || value.math_val.kind() != lmcas::ExpressionKind::Symbol)
                throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "expected a single symbol"});
        }
        return array_expressions(array, operation);
    }
    auto text = array_strings(checked_object<ArrayObj>(input), operation);
    std::vector<lmcas::Expression> values;
    values.reserve(text.size());
    for (const auto& name : text)
        values.push_back(kernel_take(lmcas::symbol(name, math_context()), operation));
    return values;
}

lmcas::algebra::GroebnerBasis basis(const LmValue* values, const LmValue* variables,
    bool names, const char* operation) {
    std::vector<lmcas::Expression> generators, unknowns;
    if (names) generators = array_expressions(checked_object<ArrayObj>(values), operation);
    unknowns = symbols(variables, names, operation);
    if (!names) generators = array_expressions(checked_object<ArrayObj>(values), operation);
    return require_value(kernel_take(lmcas::algebra::groebner_basis(
        std::move(generators), std::move(unknowns), lmcas::algebra::MonomialOrder::Lex,
        math_context()), operation), operation);
}

AdtObj* basis_result(const lmcas::algebra::GroebnerBasis& value, const char* operation) {
    return result_ok(Value(kernel_take(lmcas::collections::finite_set(value.polynomials(), math_context()), operation)));
}
}

extern "C" LM_API LmValue* lmx_kernel_cas_groebner_basis_by_names(const LmValue* polynomials, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto value = basis(polynomials, variables, true, operation);
        return basis_result(value, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_reduced_groebner_basis_by_names(const LmValue* polynomials, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto value = basis(polynomials, variables, true, operation);
        value = kernel_take(lmcas::algebra::reduce_basis(value, math_context()), operation);
        return basis_result(value, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_ideal_membership_by_names(const LmValue* polynomial, const LmValue* generators, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto value = basis(generators, variables, true, operation);
        auto proof = require_value(kernel_take(lmcas::algebra::ideal_membership(math_argument(polynomial), value, math_context()), operation), operation);
        auto verdict = lmx::runtime::numeric_verdict(proof, operation);
        if (verdict == lmcas::semantics::Verdict::Undetermined)
            return result_error(MathErrorCode::Inconclusive, operation, "ideal membership is unresolved");
        return result_ok(verdict == lmcas::semantics::Verdict::Proven);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_elimination_ideal_by_names(const LmValue* generators, const LmValue* variables, LmInt count) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        if (count < 0)
            return result_error(MathErrorCode::InvalidArgument, operation, "invalid elimination count");
        auto value = basis(generators, variables, true, operation);
        if (static_cast<std::uint64_t>(count) > value.variables().size())
            return result_error(MathErrorCode::InvalidArgument, operation, "invalid elimination count");
        return basis_result(kernel_take(lmcas::algebra::eliminate(value, static_cast<std::size_t>(count), math_context()), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_groebner_basis_by_symbols(const LmValue* polynomials, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto value = basis(polynomials, variables, false, operation);
        return basis_result(value, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_reduced_groebner_basis_by_symbols(const LmValue* polynomials, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto value = basis(polynomials, variables, false, operation);
        value = kernel_take(lmcas::algebra::reduce_basis(value, math_context()), operation);
        return basis_result(value, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_ideal_membership_by_symbols(const LmValue* polynomial, const LmValue* generators, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto value = basis(generators, variables, false, operation);
        auto proof = require_value(kernel_take(lmcas::algebra::ideal_membership(math_argument(polynomial), value, math_context()), operation), operation);
        auto verdict = lmx::runtime::numeric_verdict(proof, operation);
        if (verdict == lmcas::semantics::Verdict::Undetermined)
            return result_error(MathErrorCode::Inconclusive, operation, "ideal membership is unresolved");
        return result_ok(verdict == lmcas::semantics::Verdict::Proven);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_elimination_ideal_by_symbols(const LmValue* generators, const LmValue* variables, LmInt count) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto unknowns = symbols(variables, false, operation);
        if (count < 0)
            return result_error(MathErrorCode::InvalidArgument, operation, "invalid elimination count");
        auto generators_value = array_expressions(checked_object<ArrayObj>(generators), operation);
        if (static_cast<std::uint64_t>(count) > unknowns.size())
            return result_error(MathErrorCode::InvalidArgument, operation, "invalid elimination count");
        auto value = require_value(kernel_take(lmcas::algebra::groebner_basis(
            std::move(generators_value), std::move(unknowns), lmcas::algebra::MonomialOrder::Lex,
            math_context()), operation), operation);
        return basis_result(kernel_take(lmcas::algebra::eliminate(value, static_cast<std::size_t>(count), math_context()), operation), operation);
    });
}
