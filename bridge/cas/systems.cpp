#include "bridge/cas/solutions.hpp"
#include "runtime/builtin.hpp"
#include "bridge/conversions.hpp"
#include "runtime/object/assumptions.hpp"
#include <lmcas/parametric_system.hpp>
#include <lmcas/polynomial_system.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;
using lmx::runtime::tuple_value;

namespace lmx::bridge::cas {
std::vector<lmcas::Expression> symbols(const Value* input, bool names, const char* operation) {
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
std::vector<lmcas::Expression> equations(const Value* input, const char* operation) {
    auto result = array_expressions(checked_object<ArrayObj>(input), operation);
    for (auto& value : result) {
        if (value.relation_op() == lmcas::RelationOp::Equal)
            value = kernel_take(lmcas::subtract(kernel_take(value.child(0), operation),
                kernel_take(value.child(1), operation), math_context()), operation);
    }
    return result;
}

using cas::Conditions;

void append_rows(ArrayObj& result, std::vector<std::vector<lmcas::Expression>>& rows,
    const std::vector<lmcas::Expression>& variables, const char* operation, const Conditions& conditions,
    const Conditions& guards) {
    auto premises = with_conditions(with_conditions(Value(), conditions), guards);
    for (auto& row : rows) {
        if (row.size() != variables.size())
            throw lmx::runtime::VmFault({MathErrorCode::InternalError, operation, "solution coordinate count mismatch"});
        std::vector<TableObj::Entry> entries;
        entries.reserve(variables.size());
        for (std::size_t i = 0; i < variables.size(); ++i) {
            Value coordinate(std::move(row[i]));
            coordinate.math_info = premises.math_info;
            entries.emplace_back(std::string(variables[i].symbol_name()), std::move(coordinate));
        }
        auto table = take_object_value(make_owned_object<TableObj>(std::move(entries)), ValueKind::Table);
        table.math_info = premises.math_info;
        result.append(std::move(table));
    }
}

Value solution_tables(std::vector<lmcas::solve::ParametricCase>& cases,
    const std::vector<lmcas::Expression>& variables, const char* operation, const Conditions& conditions) {
    auto result = make_owned_object<ArrayObj>();
    for (auto& item : cases)
        append_rows(*result, item.values, variables, operation, conditions, item.conditions);
    return with_conditions(take_object_value(std::move(result)), conditions);
}

Value solve_system(const Value* input, const Value* variables, bool names, lmcas::NumberDomain domain,
    const char* operation, const Value* parameters = nullptr, bool piecewise = false) {
    auto unknowns = cas::symbols(variables, names, operation);
    std::optional<std::vector<lmcas::Expression>> coefficients;
    if (parameters) coefficients = cas::symbols(parameters, names, operation);
    auto result = kernel_take(lmcas::solve::system_solutions(
        array_expressions(checked_object<ArrayObj>(input), operation), unknowns, domain,
        std::move(coefficients), piecewise, cas::inherited_conditions({input, variables, parameters}),
        math_context()), operation);
    if (!piecewise)
        return lmx::runtime::solution_value(std::move(result.cases.front().solutions), std::move(result.conditions));
    auto output = make_owned_object<ArrayObj>(result.cases.size());
    bool held = false;
    LmInt index = 0;
    for (auto& item : result.cases) {
        auto set = lmx::runtime::solution_value(std::move(item.solutions), std::move(item.premises));
        const bool pending = set.math_info && set.math_info->unevaluated;
        held |= pending;
        output->store(index++, with_conditions(tuple_value({conditions_value(item.guards), std::move(set)}),
            result.conditions, pending));
    }
    return with_conditions(take_object_value(std::move(output)), result.conditions, held);
}

Value polynomial_result(const Value* input, const Value* variables, bool names,
    const StringObj* domain, const char* operation) {
    using lmcas::semantics::Property;
    const auto property = lmcas::semantics::property_from_name(domain->value());
    if (property != Property::Real && property != Property::Complex && property != Property::Integer)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "expected Real, Complex or Integer domain"});
    return solve_system(input, variables, names, property == Property::Real ? lmcas::NumberDomain::Reals :
        property == Property::Integer ? lmcas::NumberDomain::Integers : lmcas::NumberDomain::Complexes, operation);
}

Value system_result(const Value* input, const Value* variables,
    bool names, bool polynomial_only, const char* operation) {
    auto unknowns = cas::symbols(variables, names, operation);
    auto result = kernel_take(lmcas::solve::finite_system(equations(input, operation), unknowns, polynomial_only,
        cas::inherited_conditions({input, variables}), math_context()), operation);
    if (auto* solved = std::get_if<lmcas::solve::FiniteSystemSolutions>(&result))
        return solution_tables(solved->cases, unknowns, operation, solved->conditions);
    const auto issue = std::get<lmcas::solve::FiniteSystemIssue>(result);
    if (issue == lmcas::solve::FiniteSystemIssue::ParametricComponents)
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "solution set has parametric components"});
    if (issue == lmcas::solve::FiniteSystemIssue::FreeCoordinate)
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "solution set has a free coordinate"});
    throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "finite solution set is unresolved"});
}

Value parametric_system(const Value* input, const Value* variables,
    const Value* parameters, bool names, bool piecewise, const char* operation) {
    return solve_system(input, variables, names, lmcas::NumberDomain::Complexes, operation, parameters, piecewise);
}
}

namespace lmx::runtime::builtins {
Value cas_equation_solving_cas_system_by_names(BuiltinArgs args) {
    const auto* equations = &args[0];
    const auto* variables = &args[1];
    const char* operation = "system";
    return system_result(equations, variables, true, false, operation);
}

Value cas_equation_solving_cas_polynomial_system_by_names(BuiltinArgs args) {
    const auto* equations = &args[0];
    const auto* variables = &args[1];
    const char* operation = "polynomial_system";
    return system_result(equations, variables, true, true, operation);
}

Value cas_solve_system_names(BuiltinArgs args) {
    constexpr auto operation = "solve";
    const auto* equations = &args[0];
    const auto* variables = &args[1];
    const auto* domain = static_cast<const StringObj*>(args[2].obj);
    return polynomial_result(equations, variables, true, domain, operation);
}
}

namespace lmx::runtime::builtins {
Value cas_equation_solving_cas_parametric_system_by_names(BuiltinArgs args) {
    const auto* equations = &args[0];
    const auto* unknowns = &args[1];
    const auto* parameters = &args[2];
    const char* operation = "parametric_system";
    return parametric_system(equations, unknowns, parameters, true, false, operation);
}

Value cas_equation_solving_cas_parametric_system_with_assumptions_by_names(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* equations = &args[1];
    const auto* unknowns = &args[2];
    const auto* parameters = &args[3];
    const char* operation = "parametric_system";
    const auto* assumptions = checked_object<lmx::runtime::AssumptionsObj>(context);
    lmx::runtime::MathScope scope(assumptions->snapshot());
    return parametric_system(equations, unknowns, parameters, true, false, operation);
}

Value cas_equation_solving_cas_parametric_piecewise_by_names(BuiltinArgs args) {
    const auto* equations = &args[0];
    const auto* unknowns = &args[1];
    const auto* parameters = &args[2];
    const char* operation = "parametric_piecewise";
    return parametric_system(equations, unknowns, parameters, true, true, operation);
}

Value cas_equation_solving_cas_system_by_symbols(BuiltinArgs args) {
    const auto* equations = &args[0];
    const auto* variables = &args[1];
    const char* operation = "system";
    return system_result(equations, variables, false, false, operation);
}

Value cas_equation_solving_cas_polynomial_system_by_symbols(BuiltinArgs args) {
    const auto* equations = &args[0];
    const auto* variables = &args[1];
    const char* operation = "polynomial_system";
    return system_result(equations, variables, false, true, operation);
}

Value cas_solve_system_symbols(BuiltinArgs args) {
    constexpr auto operation = "solve";
    const auto* equations = &args[0];
    const auto* variables = &args[1];
    const auto* domain = static_cast<const StringObj*>(args[2].obj);
    return polynomial_result(equations, variables, false, domain, operation);
}
}

namespace lmx::runtime::builtins {
Value cas_equation_solving_cas_parametric_system_by_symbols(BuiltinArgs args) {
    const auto* equations = &args[0];
    const auto* unknowns = &args[1];
    const auto* parameters = &args[2];
    const char* operation = "parametric_system";
    return parametric_system(equations, unknowns, parameters, false, false, operation);
}

Value cas_equation_solving_cas_parametric_system_with_assumptions_by_symbols(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* equations = &args[1];
    const auto* unknowns = &args[2];
    const auto* parameters = &args[3];
    const char* operation = "parametric_system";
    const auto* assumptions = checked_object<lmx::runtime::AssumptionsObj>(context);
    lmx::runtime::MathScope scope(assumptions->snapshot());
    return parametric_system(equations, unknowns, parameters, false, false, operation);
}

Value cas_equation_solving_cas_parametric_piecewise_by_symbols(BuiltinArgs args) {
    const auto* equations = &args[0];
    const auto* unknowns = &args[1];
    const auto* parameters = &args[2];
    const char* operation = "parametric_piecewise";
    return parametric_system(equations, unknowns, parameters, false, true, operation);
}
} // namespace lmx::runtime::builtins
