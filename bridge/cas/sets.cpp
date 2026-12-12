#include "bridge/value.hpp"
#include "bridge/result.hpp"
#include "bridge/conversions.hpp"
#include <lmcas/collections.hpp>
#include <lmcas/sets.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;

namespace {
lmcas::Expression finite_set(const LmValue* value, const char* operation) {
    return kernel_take(lmcas::collections::finite_set(
        array_expressions(checked_object<ArrayObj>(value), operation), math_context()), operation);
}

lmcas::Expression number_domain(const StringObj* name, const char* operation) {
    const std::string_view token = name->value();
    lmcas::NumberDomain domain;
    if (token == "Z" || token == "integer" || token == "integers") domain = lmcas::NumberDomain::Integers;
    else if (token == "Q" || token == "rational" || token == "rationals") domain = lmcas::NumberDomain::Rationals;
    else if (token == "R" || token == "real" || token == "reals") domain = lmcas::NumberDomain::Reals;
    else if (token == "C" || token == "complex" || token == "complexes") domain = lmcas::NumberDomain::Complexes;
    else if (token == "Expr" || token == "expression" || token == "expressions") domain = lmcas::NumberDomain::Expressions;
    else throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "unknown CAS number domain"});
    return kernel_take(lmcas::sets::number_domain(domain, math_context()), operation);
}

bool proof_bool(lmcas::semantics::Proof proof, const char* operation) {
    const auto verdict = lmx::runtime::numeric_verdict(proof, operation);
    if (verdict == lmcas::semantics::Verdict::Undetermined)
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "set relation is unresolved"});
    return verdict == lmcas::semantics::Verdict::Proven;
}

Value set_array(const lmcas::Expression& set, const char* operation) {
    auto result = make_owned_object<ArrayObj>();
    for (std::size_t i = 0; i < set.child_count(); ++i)
        result->append(Value(kernel_take(set.child(i), operation)));
    return take_object_value(std::move(result), ValueKind::Obj);
}
}

extern "C" LM_API LmValue* lmx_kernel_cas_set_contains(const LmValue* set, const LmValue* element) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(kernel_take(lmcas::collections::contains(finite_set(set, __func__), math_argument(element), math_context()), __func__));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_set_subset(const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(kernel_take(lmcas::collections::subset(finite_set(lhs, __func__), finite_set(rhs, __func__), math_context()), __func__));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_set_union(const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        auto set = kernel_take(lmcas::collections::unite(finite_set(lhs, __func__), finite_set(rhs, __func__), math_context()), __func__);
        return result_ok(set_array(set, __func__));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_set_intersection(const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        auto set = kernel_take(lmcas::collections::intersect(finite_set(lhs, __func__), finite_set(rhs, __func__), math_context()), __func__);
        return result_ok(set_array(set, __func__));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_set_difference(const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        auto set = kernel_take(lmcas::collections::difference(finite_set(lhs, __func__), finite_set(rhs, __func__), math_context()), __func__);
        return result_ok(set_array(set, __func__));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_set_symmetric_difference(const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        auto set = kernel_take(lmcas::collections::symmetric_difference(finite_set(lhs, __func__), finite_set(rhs, __func__), math_context()), __func__);
        return result_ok(set_array(set, __func__));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_set_to_array(const LmValue* set) noexcept {
    return abi_result_call(__func__, [&] {
        auto expression = math_argument(set);
        if (expression.kind() != lmcas::ExpressionKind::FiniteSet)
            throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, __func__, "expected finite mathematical set"});
        return result_ok(set_array(expression, __func__));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_domain_contains(const StringObj* domain, const LmValue* element) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(proof_bool(kernel_take(lmcas::sets::contains(number_domain(domain, __func__), math_argument(element), math_context()), __func__), __func__));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_domain_subset(const StringObj* lhs, const StringObj* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(proof_bool(kernel_take(lmcas::sets::subset(number_domain(lhs, __func__), number_domain(rhs, __func__), math_context()), __func__), __func__));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_set_subset_domain(const LmValue* set, const StringObj* domain) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(proof_bool(kernel_take(lmcas::sets::subset(finite_set(set, __func__), number_domain(domain, __func__), math_context()), __func__), __func__));
    });
}
