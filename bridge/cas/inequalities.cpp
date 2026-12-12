#include "bridge/cas/solutions.hpp"
#include "bridge/conversions.hpp"
#include <lmcas/inequalities.hpp>
#include <span>

using namespace lmx::bridge;
using lmx::runtime::math_context;

namespace {
lmcas::solve::InequalityRelation relation_type(std::string_view token, const char* operation) {
    if (token == "<") return lmcas::solve::InequalityRelation::Less;
    if (token == "<=") return lmcas::solve::InequalityRelation::LessEqual;
    if (token == ">") return lmcas::solve::InequalityRelation::Greater;
    if (token == ">=") return lmcas::solve::InequalityRelation::GreaterEqual;
    throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "unknown inequality relation"});
}

AdtObj* unsolved() {
    return result_ok(new AdtObj(adt_type::InequalitySolutions, "InequalityUnsolved", {}), ValueKind::Obj);
}

AdtObj* intervals(std::span<lmcas::solve::IntervalCase> cases) {
    auto values = make_owned_object<ArrayObj>(cases.size());
    LmInt index = 0;
    for (auto& item : cases)
        values->store(index++, take_object_value(make_owned_object<AdtObj>(adt_type::IntervalCase, "IntervalCase",
            std::vector<Value>{Value(std::move(item.intervals)), conditions_value(item.conditions)})));
    return result_ok(new AdtObj(adt_type::InequalitySolutions, "Intervals", {
        take_object_value(std::move(values))}), ValueKind::Obj);
}

AdtObj* interval_result(std::optional<lmcas::solve::IntervalCase> result, bool structured, const char* operation) {
    if (structured) return result ? intervals({&*result, 1}) : unsolved();
    if (!result) return result_error(MathErrorCode::Inconclusive, operation, "inequality is unresolved");
    require_conditions(result->conditions, operation);
    return result_ok(Value(std::move(result->intervals)));
}

AdtObj* inequality(lmcas::Expression expression, const StringObj* relation, lmcas::Expression variable,
    bool structured, const char* operation) {
    return interval_result(kernel_take(lmcas::solve::rational_inequality(std::move(expression), std::move(variable),
        relation_type(relation->value(), operation), math_context()), operation), structured, operation);
}

AdtObj* inequalities(const LmValue* expressions, const LmValue* relations,
    lmcas::Expression variable, bool structured, const char* operation) {
    auto values = array_expressions(checked_object<ArrayObj>(expressions), operation);
    auto names = array_strings(checked_object<ArrayObj>(relations), operation);
    if (values.size() != names.size())
        return result_error(MathErrorCode::InvalidArgument, operation, "inequality count mismatch");
    std::vector<lmcas::solve::Inequality> inputs;
    inputs.reserve(values.size());
    for (std::size_t i = 0; i < values.size(); ++i)
        inputs.push_back({std::move(values[i]), relation_type(names[i], operation)});
    return interval_result(kernel_take(lmcas::solve::inequalities(inputs, std::move(variable), math_context()), operation),
        structured, operation);
}

AdtObj* parametric_inequality(const LmValue* expression, const StringObj* relation, lmcas::Expression variable,
    const LmValue* parameters, bool names, const char* operation) {
    auto result = kernel_take(lmcas::solve::parametric_inequality(math_argument(expression), std::move(variable),
        cas::symbols(parameters, names, operation), relation_type(relation->value(), operation), math_context()), operation);
    return result ? intervals(*result) : unsolved();
}
}

extern "C" LM_API LmValue* lmx_kernel_cas_inequality(
    const LmValue* expression, const StringObj* relation, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return inequality(math_argument(expression), relation,
            kernel_take(lmcas::symbol(variable->value(), math_context()), operation), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_inequality_by_symbol(
    const LmValue* expression, const StringObj* relation, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return inequality(math_argument(expression), relation, checked_symbol(math_argument(variable), operation), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_inequality_result_by_name(
    const LmValue* expression, const StringObj* relation, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return inequality(math_argument(expression), relation,
            kernel_take(lmcas::symbol(variable->value(), math_context()), operation), true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_inequality_result_by_symbol(
    const LmValue* expression, const StringObj* relation, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return inequality(math_argument(expression), relation, checked_symbol(math_argument(variable), operation), true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_inequalities_by_name(
    const LmValue* expressions, const LmValue* relations, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return inequalities(expressions, relations, kernel_take(lmcas::symbol(variable->value(), math_context()), operation), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_inequalities_by_symbol(
    const LmValue* expressions, const LmValue* relations, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return inequalities(expressions, relations, checked_symbol(math_argument(variable), operation), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_inequalities_result_by_name(
    const LmValue* expressions, const LmValue* relations, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return inequalities(expressions, relations, kernel_take(lmcas::symbol(variable->value(), math_context()), operation), true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_inequalities_result_by_symbol(
    const LmValue* expressions, const LmValue* relations, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return inequalities(expressions, relations, checked_symbol(math_argument(variable), operation), true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_rational_inequality_by_name(
    const LmValue* numerator, const LmValue* denominator, const StringObj* relation, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto expression = kernel_take(lmcas::divide(math_argument(numerator), math_argument(denominator), math_context()), operation);
        return inequality(std::move(expression), relation,
            kernel_take(lmcas::symbol(variable->value(), math_context()), operation), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_rational_inequality_by_symbol(
    const LmValue* numerator, const LmValue* denominator, const StringObj* relation, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto expression = kernel_take(lmcas::divide(math_argument(numerator), math_argument(denominator), math_context()), operation);
        return inequality(std::move(expression), relation, checked_symbol(math_argument(variable), operation), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_rational_inequality_result_by_name(
    const LmValue* numerator, const LmValue* denominator, const StringObj* relation, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto expression = kernel_take(lmcas::divide(math_argument(numerator), math_argument(denominator), math_context()), operation);
        return inequality(std::move(expression), relation,
            kernel_take(lmcas::symbol(variable->value(), math_context()), operation), true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_rational_inequality_result_by_symbol(
    const LmValue* numerator, const LmValue* denominator, const StringObj* relation, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto expression = kernel_take(lmcas::divide(math_argument(numerator), math_argument(denominator), math_context()), operation);
        return inequality(std::move(expression), relation, checked_symbol(math_argument(variable), operation), true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_parametric_inequality_by_name(
    const LmValue* expression, const StringObj* relation, const StringObj* variable, const LmValue* parameters) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return parametric_inequality(expression, relation, kernel_take(lmcas::symbol(variable->value(), math_context()), operation),
            parameters, true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_parametric_inequality_by_symbol(
    const LmValue* expression, const StringObj* relation, const LmValue* variable, const LmValue* parameters) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return parametric_inequality(expression, relation, checked_symbol(math_argument(variable), operation), parameters, false, operation);
    });
}
