#include "bridge/cas/solutions.hpp"
#include "bridge/conversions.hpp"
#include "runtime/object/assumptions.hpp"
#include <algorithm>
#include <lmcas/parametric_system.hpp>
#include <lmcas/polynomial_system.hpp>
#include <lmcas/sets.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;

namespace lmx::bridge::cas {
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
    std::vector<lmcas::Expression> result;
    result.reserve(text.size());
    for (const auto& name : text)
        result.push_back(kernel_take(lmcas::symbol(name, math_context()), operation));
    return result;
}
}

namespace {
std::vector<lmcas::Expression> equations(const LmValue* input, const char* operation) {
    auto result = array_expressions(checked_object<ArrayObj>(input), operation);
    for (auto& value : result) {
        if (value.relation_op() == lmcas::RelationOp::Equal)
            value = kernel_take(lmcas::subtract(kernel_take(value.child(0), operation),
                kernel_take(value.child(1), operation), math_context()), operation);
    }
    return result;
}

Value solution_tables(std::vector<std::vector<lmcas::Expression>>& rows,
    const std::vector<lmcas::Expression>& variables, const char* operation) {
    auto result = make_owned_object<ArrayObj>(rows.size());
    LmInt index = 0;
    for (auto& row : rows) {
        if (row.size() != variables.size())
            throw lmx::runtime::VmFault({MathErrorCode::InternalError, operation, "solution coordinate count mismatch"});
        std::vector<TableObj::Entry> entries;
        entries.reserve(variables.size());
        for (std::size_t i = 0; i < variables.size(); ++i)
            entries.emplace_back(std::string(variables[i].symbol_name()), Value(std::move(row[i])));
        result->store(index++, take_object_value(make_owned_object<TableObj>(std::move(entries)), ValueKind::Table));
    }
    return take_object_value(std::move(result), ValueKind::Obj);
}

Value cases_value(std::vector<lmcas::solve::ParametricCase>& cases,
    const std::vector<lmcas::Expression>& variables, const char* operation) {
    auto result = make_owned_object<ArrayObj>(cases.size());
    LmInt index = 0;
    for (auto& item : cases)
        result->store(index++, take_object_value(make_owned_object<AdtObj>(adt_type::ParametricCase, "ParametricCase",
            std::vector<Value>{conditions_value(item.conditions), solution_tables(item.values, variables, operation)})));
    return take_object_value(std::move(result));
}

AdtObj* selected_rows(const lmcas::solve::ParametricSystemSolutions& result,
    const std::vector<lmcas::Expression>& variables, const char* operation) {
    auto rows = require_value(kernel_take(lmcas::solve::select_parametric_cases(result, math_context()), operation), operation);
    return result_ok(solution_tables(rows, variables, operation));
}

AdtObj* polynomial_result(const LmValue* input, const LmValue* variables, bool names,
    const StringObj* domain, const char* operation) {
    const auto property = lmcas::semantics::property_from_name(domain->value());
    if (property != lmcas::semantics::Property::Real && property != lmcas::semantics::Property::Complex)
        return result_error(MathErrorCode::InvalidArgument, operation, "expected Real or Complex domain");
    const bool real = property == lmcas::semantics::Property::Real;
    auto unknowns = cas::symbols(variables, names, operation);
    auto result = kernel_take(lmcas::solve::polynomial_system(equations(input, operation), unknowns,
        real ? lmcas::solve::RootDomain::Real : lmcas::solve::RootDomain::Complex, math_context()), operation);
    if (!result)
        return result_ok(new AdtObj(adt_type::PolynomialSystemSolutions, "PolynomialSystemUnsolved", {}), ValueKind::Obj);
    auto set = kernel_take(lmcas::sets::number_domain(
        real ? lmcas::NumberDomain::Reals : lmcas::NumberDomain::Complexes, math_context()), operation);
    return result_ok(new AdtObj(adt_type::PolynomialSystemSolutions, "PolynomialSystemSolutions", {
        Value(std::move(set)), solution_tables(result->values, unknowns, operation), conditions_value(result->conditions),
        cases_value(result->components, unknowns, operation)}), ValueKind::Obj);
}

AdtObj* system_result(const LmValue* input, const LmValue* variables,
    bool names, bool finite, const char* operation) {
    auto unknowns = cas::symbols(variables, names, operation);
    auto values = equations(input, operation);
    auto result = kernel_take(lmcas::solve::polynomial_system(values, unknowns,
        lmcas::solve::RootDomain::Complex, math_context()), operation);
    if (result) {
        require_conditions(result->conditions, operation);
        if (!result->components.empty()) {
            if (finite) return result_error(MathErrorCode::Inconclusive, operation, "solution set has parametric components");
            if (!result->values.empty()) result->components.push_back({{}, std::move(result->values)});
            return selected_rows({std::move(result->components)}, unknowns, operation);
        }
        return result_ok(solution_tables(result->values, unknowns, operation));
    }
    if (finite || std::any_of(values.begin(), values.end(), [](const auto& item) {
            return item.shape() && item.shape()->kind == lmcas::ShapeKind::Proposition;
        }))
        return result_error(MathErrorCode::Inconclusive, operation, "polynomial system is unresolved");
    return selected_rows(require_value(kernel_take(lmcas::solve::parametric_system(values, unknowns,
        {}, math_context()), operation), operation), unknowns, operation);
}

AdtObj* parametric_system(const LmValue* input, const LmValue* variables,
    const LmValue* parameters, bool names, bool piecewise, const char* operation) {
    auto unknowns = cas::symbols(variables, names, operation);
    auto parameter_values = cas::symbols(parameters, names, operation);
    auto result = kernel_take(lmcas::solve::parametric_system(
        equations(input, operation), unknowns, parameter_values, math_context()), operation);
    if (!piecewise)
        return selected_rows(require_value(std::move(result), operation), unknowns, operation);
    if (!result)
        return result_ok(new AdtObj(adt_type::ParametricPiecewise, "ParametricUnsolved", {}), ValueKind::Obj);
    return result_ok(new AdtObj(adt_type::ParametricPiecewise, "ParametricPiecewise", {
        cases_value(result->cases, unknowns, operation)}), ValueKind::Obj);
}
}

extern "C" LM_API LmValue* lmx_kernel_cas_system_by_names(const LmValue* equations, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return system_result(equations, variables, true, false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_polynomial_system_by_names(const LmValue* equations, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return system_result(equations, variables, true, true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_polynomial_system_result_by_names(
    const LmValue* equations, const LmValue* variables, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return polynomial_result(equations, variables, true, domain, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_parametric_system_by_names(const LmValue* equations, const LmValue* unknowns, const LmValue* parameters) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return parametric_system(equations, unknowns, parameters, true, false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_parametric_system_with_assumptions_by_names(
    const LmValue* context, const LmValue* equations, const LmValue* unknowns, const LmValue* parameters) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* assumptions = checked_object<lmx::runtime::AssumptionsObj>(context);
        lmx::runtime::MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return parametric_system(equations, unknowns, parameters, true, false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_parametric_piecewise_by_names(const LmValue* equations, const LmValue* unknowns, const LmValue* parameters) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return parametric_system(equations, unknowns, parameters, true, true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_system_by_symbols(const LmValue* equations, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return system_result(equations, variables, false, false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_polynomial_system_by_symbols(const LmValue* equations, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return system_result(equations, variables, false, true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_polynomial_system_result_by_symbols(
    const LmValue* equations, const LmValue* variables, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return polynomial_result(equations, variables, false, domain, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_parametric_system_by_symbols(const LmValue* equations, const LmValue* unknowns, const LmValue* parameters) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return parametric_system(equations, unknowns, parameters, false, false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_parametric_system_with_assumptions_by_symbols(
    const LmValue* context, const LmValue* equations, const LmValue* unknowns, const LmValue* parameters) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* assumptions = checked_object<lmx::runtime::AssumptionsObj>(context);
        lmx::runtime::MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return parametric_system(equations, unknowns, parameters, false, false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_parametric_piecewise_by_symbols(const LmValue* equations, const LmValue* unknowns, const LmValue* parameters) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return parametric_system(equations, unknowns, parameters, false, true, operation);
    });
}
