#include "bridge/cas/solutions.hpp"
#include "runtime/builtin.hpp"
#include "bridge/conversions.hpp"
#include "runtime/object/assumptions.hpp"
#include <lmcas/numbers.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;
using lmx::runtime::SolutionData;

namespace lmx::bridge::cas {
Conditions inherited_conditions(std::initializer_list<const Value*> inputs) {
    Conditions inherited;
    for (const auto* input : inputs)
        if (input) runtime::collect_conditions(*input, inherited);
    return inherited;
}

Value region_solutions(lmcas::Expression variable, lmcas::solve::SolutionRegion region, Conditions premises,
    const char* operation, std::vector<lmcas::solve::RealSolutionFamily> families) {
    if (!region.predicate)
        return runtime::with_conditions(Value(std::move(region.domain)), premises);
    SolutionData data;
    data.restrictions = std::move(region.restrictions);
    data.families = std::move(families);
    data.branches = std::move(region.branches);
    return runtime::predicate_set(std::move(variable), std::move(region.domain), std::move(*region.predicate),
        std::move(data), std::move(premises), operation);
}
}

namespace {
Value solve(const Value* input, lmcas::Expression variable, bool equality, const char* operation,
    const Value* coordinate = nullptr) {
    auto expression = math_argument(input);
    if (equality && expression.relation_op() != lmcas::RelationOp::Equal)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "solve requires an equality relation"});
    auto result = kernel_take(lmcas::solve::equation(std::move(expression), std::move(variable), {},
        cas::inherited_conditions({input, coordinate}), math_context()), operation);
    if (auto* region = std::get_if<lmcas::solve::EquationRegion>(&result.solutions))
        return cas::region_solutions(std::move(region->variable), std::move(region->region),
            std::move(result.conditions), operation, std::move(region->families));

    auto& points = std::get<std::vector<lmcas::solve::SolutionPoint>>(result.solutions);
    auto set = require_value(kernel_take(lmcas::solve::point_set(std::move(points), math_context()), operation), operation);
    return lmx::runtime::solution_value(std::move(set), std::move(result.conditions));
}

lmcas::Expression symbol(const StringObj* variable, const char* operation) {
    return kernel_take(lmcas::symbol(variable->value(), math_context()), operation);
}

Value solve_with(const Value* context, const Value* expression, lmcas::Expression variable,
    bool equality, const char* operation, const Value* coordinate = nullptr) {
    const auto* assumptions = checked_object<lmx::runtime::AssumptionsObj>(context);
    lmx::runtime::MathScope scope(assumptions->snapshot());
    return solve(expression, std::move(variable), equality, operation, coordinate);
}
}

namespace lmx::runtime::builtins {
Value cas_solve_name(BuiltinArgs args) {
    constexpr auto operation = "solve";
    const auto* expression = &args[0];
    const auto* variable = static_cast<const StringObj*>(args[1].obj);
    return solve(expression, symbol(variable, operation), true, operation);
}
}

namespace lmx::runtime::builtins {
Value cas_solve_symbol(BuiltinArgs args) {
    constexpr auto operation = "solve";
    const auto* expression = &args[0];
    const auto* variable = &args[1];
    return solve(expression, math_argument(variable), true, operation, variable);
}
}

namespace lmx::runtime::builtins {
Value cas_solve_assuming_name(BuiltinArgs args) {
    constexpr auto operation = "solve";
    const auto* context = &args[0];
    const auto* expression = &args[1];
    const auto* variable = static_cast<const StringObj*>(args[2].obj);
    return solve_with(context, expression, symbol(variable, operation), true, operation);
}
}

namespace lmx::runtime::builtins {
Value cas_solve_assuming_symbol(BuiltinArgs args) {
    constexpr auto operation = "solve";
    const auto* context = &args[0];
    const auto* expression = &args[1];
    const auto* variable = &args[2];
    return solve_with(context, expression, math_argument(variable), true, operation, variable);
}
}

namespace lmx::runtime::builtins {
Value cas_integer_line(BuiltinArgs args) {
    constexpr auto operation = "integer_line";
    auto parameters = args[2].kind == ValueKind::Obj ? cas::symbols(&args[2], false, operation)
        : std::vector<lmcas::Expression>{math_argument(&args[2])};
    return project_result(kernel_take(lmcas::numbers::integer_line(
        array_expressions(checked_object<ArrayObj>(&args[0]), operation),
        cas::symbols(&args[1], false, operation), parameters,
        cas::inherited_conditions({&args[0], &args[1], &args[2]}), math_context()), operation));
}

Value cas_cas_roots_set_by_name(BuiltinArgs args) {
    const auto* expression = &args[0];
    const auto* variable = checked_object<StringObj>(&args[1]);
    const char* operation = "roots";
    return solve(expression, symbol(variable, operation), false, operation);
}

Value cas_cas_roots_set_by_symbol(BuiltinArgs args) {
    const auto* expression = &args[0];
    const auto* variable = &args[1];
    const char* operation = "roots";
    return solve(expression, math_argument(variable), false, operation, variable);
}

Value cas_cas_roots_set_with_assumptions_by_name(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* expression = &args[1];
    const auto* variable = checked_object<StringObj>(&args[2]);
    const char* operation = "roots";
    return solve_with(context, expression, symbol(variable, operation), false, operation);
}

Value cas_cas_roots_set_with_assumptions_by_symbol(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* expression = &args[1];
    const auto* variable = &args[2];
    const char* operation = "roots";
    return solve_with(context, expression, math_argument(variable), false, operation, variable);
}
} // namespace lmx::runtime::builtins
