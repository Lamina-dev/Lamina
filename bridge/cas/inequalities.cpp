#include "runtime/builtin.hpp"
#include "bridge/cas/solutions.hpp"
#include "bridge/conversions.hpp"
#include <lmcas/sets.hpp>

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

Value inequality_result(const std::vector<lmcas::solve::Inequality>& inputs, lmcas::Expression variable,
    cas::Conditions premises, const char* operation, const std::vector<lmcas::Expression>* parameters = nullptr) {
    auto region = kernel_take(lmcas::solve::inequality_region(inputs, variable, parameters, premises,
        math_context()), operation);
    return cas::region_solutions(std::move(variable), std::move(region), std::move(premises), operation);
}

Value inequality(lmcas::Expression expression, const StringObj* relation, lmcas::Expression variable,
    std::initializer_list<const Value*> arguments, const char* operation) {
    return inequality_result({{std::move(expression), relation_type(relation->value(), operation)}},
        std::move(variable), cas::inherited_conditions(arguments), operation);
}

Value inequalities(const Value* expressions, const Value* relations,
    lmcas::Expression variable, const char* operation, const Value* coordinate = nullptr) {
    return inequality_result(cas::inequality_arguments(expressions, relations, operation), std::move(variable),
        cas::inherited_conditions({expressions, coordinate}), operation);
}

Value parametric_inequality(const Value* expression, const StringObj* relation, lmcas::Expression variable,
    const Value* parameters, bool names, const char* operation, const Value* coordinate = nullptr) {
    const auto symbols = cas::symbols(parameters, names, operation);
    return inequality_result({{math_argument(expression), relation_type(relation->value(), operation)}},
        std::move(variable), cas::inherited_conditions({expression, parameters, coordinate}), operation, &symbols);
}
}

namespace lmx::bridge::cas {
std::vector<lmcas::solve::Inequality> inequality_arguments(const Value* expressions, const Value* relations,
    const char* operation) {
    auto values = array_expressions(checked_object<ArrayObj>(expressions), operation);
    auto names = array_strings(checked_object<ArrayObj>(relations), operation);
    if (values.size() != names.size())
        throw runtime::VmFault({MathErrorCode::InvalidArgument, operation, "inequality count mismatch"});
    std::vector<lmcas::solve::Inequality> inputs;
    inputs.reserve(values.size());
    for (std::size_t i = 0; i < values.size(); ++i)
        inputs.push_back({std::move(values[i]), relation_type(names[i], operation)});
    return inputs;
}
}

namespace lmx::runtime::builtins {
Value cas_equation_solving_real_domain(BuiltinArgs args) {
    const char* operation = "real_domain";
    auto variable = checked_symbol(math_argument(&args[1]), operation);
    auto premises = cas::inherited_conditions({&args[0], &args[1]});
    auto region = require_value(kernel_take(lmcas::solve::real_domain(math_argument(&args[0]),
        variable, premises, math_context()), operation), operation);
    return cas::region_solutions(std::move(variable), std::move(region), std::move(premises), operation);
}

Value cas_equation_solving_rational_range(BuiltinArgs args) {
    constexpr auto operation = "rational_range";
    auto variable = checked_symbol(math_argument(&args[1]), operation);
    auto domain = kernel_take(lmcas::sets::number_domain(lmcas::NumberDomain::Reals, math_context()), operation);
    auto image = require_value(kernel_take(lmcas::solve::rational_range(math_argument(&args[0]),
        std::move(variable), std::move(domain), math_context(), cas::inherited_conditions({&args[0], &args[1]})),
        operation), operation);
    return with_conditions(Value(std::move(image.intervals)), image.conditions);
}

Value cas_equation_solving_floor_partition(BuiltinArgs args) {
    constexpr auto operation = "floor_partition";
    auto variable = checked_symbol(math_argument(&args[1]), operation);
    auto index = checked_symbol(math_argument(&args[2]), operation);
    if (lmcas::same_structure(variable, index))
        throw VmFault({MathErrorCode::InvalidArgument, operation, "expected a distinct integer index"});
    auto conditions = kernel_take(lmcas::solve::solution_conditions({variable, index}, true,
        cas::inherited_conditions({&args[0], &args[1], &args[2]}), math_context()), operation);
    if (!conditions.restrictions.empty()) {
        auto domain = kernel_take(lmcas::sets::number_domain(lmcas::NumberDomain::Reals, math_context()), operation);
        std::vector<lmcas::solve::IntervalCase> branches;
        kernel_take(lmcas::solve::restrict_domain(variable, domain, conditions.restrictions, conditions.premises,
            branches, math_context()), operation);
        if (!conditions.restrictions.empty() || kernel_take(lmcas::sets::is_entire_line(domain, math_context()),
            operation).verdict() != lmcas::semantics::Verdict::Proven)
            throw VmFault({MathErrorCode::Inconclusive, operation, "restricted coordinate or index"});
    }
    auto cells = require_value(kernel_take(lmcas::solve::floor_partition(math_argument(&args[0]),
        std::move(variable), math_context()), operation), operation);
    sequence_budget(cells.size(), operation);
    auto result = make_owned_object<ArrayObj>(cells.size());
    auto guards = with_conditions(Value(), conditions.premises);
    guards = with_conditions(std::move(guards), {{index, lmcas::semantics::Property::Integer}});
    const auto& period = cells.back().upper;
    auto shift = kernel_take(lmcas::numeric_equal(period, kernel_take(lmcas::integer(1, math_context()), operation),
        math_context()), operation) ? index : kernel_take(lmcas::multiply(period, index, math_context()), operation);
    auto lower = shift;
    LmInt i = 0;
    for (auto& cell : cells) {
        auto upper = lmcas::same_structure(cell.lower, cell.upper) ? lower :
            kernel_take(lmcas::add(shift, std::move(cell.upper), math_context()), operation);
        auto span = kernel_take(lmcas::sets::interval(std::move(lower), upper, cell.lower_closed,
            cell.upper_closed, math_context()), operation);
        Value domain(kernel_take(lmcas::sets::interval_union({std::move(span)}, math_context()), operation));
        domain.math_info = guards.math_info;
        result->store(i++, tuple_value({with_conditions(Value(std::move(cell.value)), conditions.premises),
            std::move(domain)}));
        lower = std::move(upper);
    }
    auto value = take_object_value(std::move(result));
    value.math_info = std::move(guards.math_info);
    return value;
}

namespace {
template<class Predicate>
Value parameter_values(Predicate predicate, const Value& expression, const Value& coordinate, const Value& symbol,
    const Value& quantifier) {
    constexpr auto operation = "parameter_values";
    auto variable = checked_symbol(math_argument(&coordinate), operation);
    auto parameter = checked_symbol(math_argument(&symbol), operation);
    const auto& token = checked_object<StringObj>(&quantifier)->value();
    lmcas::QuantifierType type;
    if (token == "forall") type = lmcas::QuantifierType::ForAll;
    else if (token == "exists") type = lmcas::QuantifierType::Exists;
    else throw VmFault({MathErrorCode::InvalidArgument, operation, "unknown inequality quantifier"});
    auto values = require_value(kernel_take(lmcas::solve::parameter_values(std::move(predicate),
        std::move(variable), std::move(parameter), type, math_context(),
        cas::inherited_conditions({&expression, &coordinate, &symbol})), operation), operation);
    return with_conditions(Value(std::move(values.intervals)), values.conditions);
}
}

Value cas_equation_solving_parameter_values(BuiltinArgs args) {
    auto relation = relation_type(checked_object<StringObj>(&args[1])->value(), "parameter_values");
    return parameter_values(lmcas::solve::Inequality{math_argument(&args[0]), relation},
        args[0], args[2], args[3], args[4]);
}

Value cas_equation_solving_parameter_values_predicate(BuiltinArgs args) {
    return parameter_values(math_argument(&args[0]), args[0], args[1], args[2], args[3]);
}

Value cas_equation_solving_parametric_inequalities(BuiltinArgs args) {
    constexpr auto operation = "inequalities";
    auto variable = checked_symbol(math_argument(&args[2]), operation);
    const auto parameters = cas::symbols(&args[3], false, operation);
    return inequality_result(cas::inequality_arguments(&args[0], &args[1], operation), std::move(variable),
        cas::inherited_conditions({&args[0], &args[2], &args[3]}), operation, &parameters);
}

Value cas_equation_solving_cas_inequality_result_by_name(BuiltinArgs args) {
    const auto* expression = &args[0];
    const auto* relation = checked_object<StringObj>(&args[1]);
    const auto* variable = checked_object<StringObj>(&args[2]);
    const char* operation = "inequality";
    return inequality(math_argument(expression), relation,
        kernel_take(lmcas::symbol(variable->value(), math_context()), operation), {expression}, operation);
}

Value cas_equation_solving_cas_inequality_result_by_symbol(BuiltinArgs args) {
    const auto* expression = &args[0];
    const auto* relation = checked_object<StringObj>(&args[1]);
    const auto* variable = &args[2];
    const char* operation = "inequality";
    return inequality(math_argument(expression), relation, checked_symbol(math_argument(variable), operation),
        {expression, variable}, operation);
}

Value cas_equation_solving_cas_inequalities_result_by_name(BuiltinArgs args) {
    const auto* expressions = &args[0];
    const auto* relations = &args[1];
    const auto* variable = checked_object<StringObj>(&args[2]);
    const char* operation = "inequalities";
    return inequalities(expressions, relations, kernel_take(lmcas::symbol(variable->value(), math_context()), operation), operation);
}

Value cas_equation_solving_cas_inequalities_result_by_symbol(BuiltinArgs args) {
    const auto* expressions = &args[0];
    const auto* relations = &args[1];
    const auto* variable = &args[2];
    const char* operation = "inequalities";
    return inequalities(expressions, relations, checked_symbol(math_argument(variable), operation), operation, variable);
}

Value cas_equation_solving_cas_rational_inequality_result_by_name(BuiltinArgs args) {
    const auto* numerator = &args[0];
    const auto* denominator = &args[1];
    const auto* relation = checked_object<StringObj>(&args[2]);
    const auto* variable = checked_object<StringObj>(&args[3]);
    const char* operation = "rational_inequality";
    auto expression = kernel_take(lmcas::divide(math_argument(numerator), math_argument(denominator), math_context()), operation);
    return inequality(std::move(expression), relation,
        kernel_take(lmcas::symbol(variable->value(), math_context()), operation), {numerator, denominator}, operation);
}

Value cas_equation_solving_cas_rational_inequality_result_by_symbol(BuiltinArgs args) {
    const auto* numerator = &args[0];
    const auto* denominator = &args[1];
    const auto* relation = checked_object<StringObj>(&args[2]);
    const auto* variable = &args[3];
    const char* operation = "rational_inequality";
    auto expression = kernel_take(lmcas::divide(math_argument(numerator), math_argument(denominator), math_context()), operation);
    return inequality(std::move(expression), relation, checked_symbol(math_argument(variable), operation),
        {numerator, denominator, variable}, operation);
}

Value cas_equation_solving_cas_parametric_inequality_by_name(BuiltinArgs args) {
    const auto* expression = &args[0];
    const auto* relation = checked_object<StringObj>(&args[1]);
    const auto* variable = checked_object<StringObj>(&args[2]);
    const auto* parameters = &args[3];
    const char* operation = "parametric_inequality";
    return parametric_inequality(expression, relation, kernel_take(lmcas::symbol(variable->value(), math_context()), operation),
        parameters, true, operation);
}

Value cas_equation_solving_cas_parametric_inequality_by_symbol(BuiltinArgs args) {
    const auto* expression = &args[0];
    const auto* relation = checked_object<StringObj>(&args[1]);
    const auto* variable = &args[2];
    const auto* parameters = &args[3];
    const char* operation = "parametric_inequality";
    return parametric_inequality(expression, relation, checked_symbol(math_argument(variable), operation),
        parameters, false, operation, variable);
}
} // namespace lmx::runtime::builtins
