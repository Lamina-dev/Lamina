#include "runtime/builtin.hpp"
#include "bridge/calculus_internal.hpp"
#include "bridge/cas/conditions.hpp"
#include "runtime/math_result.hpp"
#include "runtime/object/assumptions.hpp"
#include "runtime/object/tuple.hpp"
#include <lmcas/ode_reduction.hpp>
#include <lmcas/ode_system.hpp>
#include <lmcas/ode_first_order.hpp>
#include <lmcas/ode_classification.hpp>
#include <lmcas/rules.hpp>
#include <lmcas/relations.hpp>
#include <algorithm>
#include <type_traits>
#include <unordered_set>

using namespace lmx::bridge;
using namespace lmx::bridge::calculus_internal;
using lmcas::Expression;
namespace ode = lmcas::ode;
using lmx::runtime::BuiltinArgs;
using lmx::runtime::math_context;
using lmx::runtime::ode_solution_value;
using lmcas::semantics::Condition;

namespace {
lmx::runtime::MathScope assumption_scope(const Value* context) {
    const auto* assumptions = checked_object<lmx::runtime::AssumptionsObj>(context);
    return lmx::runtime::MathScope(assumptions->snapshot());
}

std::vector<Expression> numbers(const Value* array, const char* operation) {
    return array_expressions(checked_object<ArrayObj>(array), operation);
}

lmcas::BindingDomain binding_domain(const StringObj* name, const char* operation) {
    return coordinate_domain(name, operation, "unknown ODE coordinate domain");
}

void distinct_variables(const lmcas::Expression& x, const lmcas::Expression& y, const char* operation) {
    if (lmcas::same_structure(x, y))
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "ODE variables must be distinct"});
}

std::vector<lmcas::Expression> parameters(const std::vector<lmcas::Expression>& inputs,
    std::size_t count, const char* operation,
    const std::vector<lmcas::semantics::Condition>& conditions = {},
    const std::vector<Expression>& basis = {}, const std::vector<ode::ExplicitSolution>& equilibria = {}) {
    if (!count) return {};
    std::unordered_set<std::string> names;
    const auto include = [&](const Expression& input) {
        for (const auto& variable : kernel_take(lmcas::free_variables(input, math_context()), operation))
            names.emplace(variable.symbol_name());
    };
    for (const auto& input : inputs) include(input);
    for (const auto& input : basis) include(input);
    const auto include_condition = [&](const lmcas::semantics::Condition& condition) {
        for (const auto& variable : kernel_take(lmcas::free_variables(condition.subject, math_context()), operation))
            if (!condition.scope || !lmcas::same_structure(variable, condition.scope->variable))
                names.emplace(variable.symbol_name());
        if (condition.scope)
            for (const auto& variable : kernel_take(lmcas::free_variables(condition.scope->interval, math_context()), operation))
                names.emplace(variable.symbol_name());
    };
    for (const auto& condition : conditions) include_condition(condition);
    for (const auto& branch : equilibria) {
        include(branch.value);
        for (const auto& parameter : branch.parameters) include(parameter);
        for (const auto& condition : branch.conditions) include_condition(condition);
    }
    if (const auto* assumptions = math_context().assumptions())
        for (const auto& condition : assumptions->facts()) include_condition(condition);
    std::vector<lmcas::Expression> output;
    output.reserve(count);
    std::size_t suffix = count == 1 ? 0 : 1;
    while (output.size() != count) {
        const auto name = suffix == 0 ? std::string("C") : "C" + std::to_string(suffix);
        ++suffix;
        if (names.insert(name).second) output.push_back(named_symbol(name, operation));
    }
    return output;
}

Value unsolved(const char* operation, BuiltinArgs args, std::size_t count) {
    return lmx::runtime::unsolved_ode(lmx::runtime::held_call(operation, args.end, count));
}

template<class T>
Value solution_result(std::optional<T> solution, const char* operation, BuiltinArgs args, std::size_t count) {
    if (!solution) return unsolved(operation, args, count);
    if constexpr (std::is_same_v<T, std::vector<ode::InitialCurve>>) {
        for (const auto& curve : *solution) {
            sequence_budget(curve.parameters.size(), "expression array");
            sequence_budget(curve.conditions.size(), "conditions");
        }
    }
    return ode_solution_value(std::move(*solution));
}

Value linear_value(ode::LinearFamily family, const Expression& x, const Expression& y,
    const char* operation) {
    auto constants = parameters({family.particular, x, y}, family.basis.size(), operation,
        family.conditions, family.basis, family.extensions);
    sequence_budget(family.particular.kind() == lmcas::ExpressionKind::Vector
        ? family.particular.child_count() : family.basis.size(), "expression array");
    sequence_budget(family.conditions.size() + constants.size(), "conditions");
    return ode_solution_value(ode::LinearSolution{std::move(family), std::move(constants)});
}

Value linear_result(std::optional<ode::LinearFamily> family, const Expression& x,
    const Expression& y, const char* operation, BuiltinArgs args, std::size_t count) {
    if (!family) return unsolved(operation, args, count);
    return linear_value(std::move(*family), x, y, operation);
}

Value fitted_result(const ode::LinearFamily& family, const Expression& x, Expression point,
    const std::vector<Expression>& data, lmcas::BindingDomain domain, const char* operation, BuiltinArgs args) {
    auto fit = kernel_take(ode::fit_initial_conditions(family, x, std::move(point), data, math_context(), domain), operation);
    if (!fit) return unsolved(operation, args, 6);
    if (auto* solution = std::get_if<ode::LinearFamily>(&*fit))
        return linear_value(std::move(*solution), x, x, operation);
    auto& conflict = std::get<ode::InconsistentInitialData>(*fit);
    sequence_budget(conflict.conditions.size(), "conditions");
    return ode_solution_value(std::move(conflict));
}

Value implicit_result(std::optional<ode::FirstIntegral> family,
    const Expression& x, const Expression& y, const char* operation, BuiltinArgs args, std::size_t count) {
    if (!family) return unsolved(operation, args, count);
    auto constant = parameters({family->value, x, y}, 1, operation, family->conditions, {}, family->equilibria).front();
    return ode_solution_value(ode::ImplicitSolution{std::move(*family), std::move(constant)});
}

Value classification_result(const char* name, const std::vector<Expression>& coefficients,
    const std::vector<Condition>& conditions) {
    sequence_budget(conditions.size(), "conditions");
    return lmx::runtime::with_conditions(lmx::runtime::tuple_value({
        take_object_value(make_owned_object<StringObj>(name)), expressions_value(coefficients)}), conditions);
}

Value first_order_result(const std::optional<ode::FirstOrderClassification>& result) {
    if (!result) return classification_result("unknown", {}, {});
    if (const auto* f = std::get_if<ode::SeparatedFactors>(&result->form))
        return classification_result("separable", {f->x_factor, f->y_factor}, result->conditions);
    if (const auto* f = std::get_if<ode::LinearCoefficients>(&result->form))
        return classification_result("linear1", {f->p, f->q}, result->conditions);
    if (const auto* f = std::get_if<ode::BernoulliCoefficients>(&result->form))
        return classification_result("bernoulli", {f->p, f->q, f->exponent}, result->conditions);
    return classification_result("homogeneous", {}, result->conditions);
}

Value higher_order_result(const std::optional<ode::HigherOrderClassification>& result) {
    if (!result) return classification_result("unknown", {}, {});
    const auto size = result->coefficients.size();
    const char* name = result->kind == ode::HigherOrderKind::Euler ? "euler" :
        size == 2 ? "linear1" : size == 3 ? "linear2_const_coeff" : "higher_order_const_coeff";
    return classification_result(name, result->coefficients, result->conditions);
}

template<class T>
const T& solution_argument(const Value& value, const char* operation, ValueKind kind = ValueKind::Math) {
    if (const auto* solution = lmx::runtime::ode_source(value); solution && value.kind == kind)
        if (const auto* family = std::get_if<T>(solution)) return *family;
    throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "invalid symbolic ODE fields"});
}

// A single branch projects its premises onto the scalar. Only facts supplied
// from outside the family belong to every alternative.
template<class Family, class Fit>
Value fit_family(const Value& value, const Family& family, std::span<const Expression> bindings, Fit fit) {
    bool projected = true;
    if constexpr (std::is_same_v<Family, ode::FirstIntegral>) projected = family.equilibria.empty();
    else projected = family.extensions.empty();
    std::optional<Family> restricted;
    for (const auto& condition : value.math_info->conditions) {
        if (projected && (lmx::runtime::is_parameter_condition(condition, bindings) ||
            std::ranges::any_of(family.conditions, [&](const auto& existing) {
                return lmcas::semantics::same_structure(existing, condition);
            }))) continue;
        if (!restricted) restricted = family;
        restricted->conditions.push_back(condition);
        if constexpr (std::is_same_v<Family, ode::FirstIntegral>)
            for (auto& branch : restricted->equilibria) branch.conditions.push_back(condition);
        else
            for (auto& branch : restricted->extensions) branch.conditions.push_back(condition);
    }
    return fit(restricted ? *restricted : family);
}
}

namespace lmx::bridge::cas {
std::optional<Value> substitute_ode(const Value& input, Substitution rules, const char* operation) {
    if (input.kind != ValueKind::Math) return {};
    if (const auto* source = runtime::ode_source(input)) {
        auto external = kernel_take(rules.specialize(input.math_info->conditions, math_context()), operation);
        auto solution = kernel_take(ode::specialize(*source, rules, math_context()), operation);
        return runtime::with_conditions(ode_solution_value(std::move(solution)), external, input.math_info->unevaluated);
    }
    if (!runtime::is_unsolved_ode(input)) return {};
    auto conditions = kernel_take(rules.specialize(input.math_info->conditions, math_context()), operation);
    Value result(kernel_take(rules.apply(input.math_val, math_context()), operation));
    return runtime::with_conditions(runtime::unsolved_ode(std::move(result)), conditions);
}
}

namespace lmx::runtime::builtins {
Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_solve_separable_by_names(BuiltinArgs args) {
    const auto* rhs = &args[0];
    const auto* independent = checked_object<StringObj>(&args[1]);
    const auto* dependent = checked_object<StringObj>(&args[2]);
    const auto* domain = checked_object<StringObj>(&args[3]);
    const char* operation = "solve_separable";
    auto x = named_symbol(independent->value(), operation);
    auto y = named_symbol(dependent->value(), operation);
    distinct_variables(x, y, operation);
    auto family = kernel_take(ode::separable(math_argument(rhs), x, y, math_context(), binding_domain(domain, operation)), operation);
    return implicit_result(std::move(family), x, y, operation, args, 4);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_solve_homogeneous_by_names(BuiltinArgs args) {
    const auto* rhs = &args[0];
    const auto* independent = checked_object<StringObj>(&args[1]);
    const auto* dependent = checked_object<StringObj>(&args[2]);
    const auto* domain = checked_object<StringObj>(&args[3]);
    const char* operation = "solve_homogeneous";
    auto x = named_symbol(independent->value(), operation);
    auto y = named_symbol(dependent->value(), operation);
    distinct_variables(x, y, operation);
    auto family = kernel_take(ode::homogeneous(math_argument(rhs), x, y, math_context(), binding_domain(domain, operation)), operation);
    return implicit_result(std::move(family), x, y, operation, args, 4);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_solve_exact_by_names(BuiltinArgs args) {
    const auto* m = &args[0];
    const auto* n = &args[1];
    const auto* independent = checked_object<StringObj>(&args[2]);
    const auto* dependent = checked_object<StringObj>(&args[3]);
    const auto* domain = checked_object<StringObj>(&args[4]);
    const char* operation = "solve_exact";
    auto x = named_symbol(independent->value(), operation);
    auto y = named_symbol(dependent->value(), operation);
    distinct_variables(x, y, operation);
    auto family = kernel_take(ode::exact_equation(math_argument(m), math_argument(n), x, y, math_context(), binding_domain(domain, operation)), operation);
    return implicit_result(std::move(family), x, y, operation, args, 5);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_solve_first_order_linear_by_names(BuiltinArgs args) {
    const auto* coefficient = &args[0];
    const auto* forcing = &args[1];
    const auto* independent = checked_object<StringObj>(&args[2]);
    const auto* dependent = checked_object<StringObj>(&args[3]);
    const auto* domain = checked_object<StringObj>(&args[4]);
    const char* operation = "solve_first_order_linear";
    auto x = named_symbol(independent->value(), operation);
    auto y = named_symbol(dependent->value(), operation);
    distinct_variables(x, y, operation);
    auto family = kernel_take(ode::linear_first_order(math_argument(coefficient), math_argument(forcing), x, math_context(), binding_domain(domain, operation)), operation);
    return linear_result(std::move(family), x, y, operation, args, 5);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_solve_higher_order_by_names(BuiltinArgs args) {
    const auto* coefficients = &args[0];
    const auto* forcing = &args[1];
    const auto* independent = checked_object<StringObj>(&args[2]);
    const auto* dependent = checked_object<StringObj>(&args[3]);
    const char* operation = "solve_higher_order";
    auto x = named_symbol(independent->value(), operation);
    auto y = named_symbol(dependent->value(), operation);
    distinct_variables(x, y, operation);
    auto family = kernel_take(ode::constant_coefficients(numbers(coefficients, operation), math_argument(forcing), x, math_context()), operation);
    return linear_result(std::move(family), x, y, operation, args, 4);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_solve_euler_by_names(BuiltinArgs args) {
    const auto* coefficients = &args[0];
    const auto* forcing = &args[1];
    const auto* independent = checked_object<StringObj>(&args[2]);
    const auto* dependent = checked_object<StringObj>(&args[3]);
    const char* operation = "solve_euler";
    auto x = named_symbol(independent->value(), operation);
    auto y = named_symbol(dependent->value(), operation);
    distinct_variables(x, y, operation);
    auto family = kernel_take(ode::euler_equation(numbers(coefficients, operation), math_argument(forcing), x, math_context()), operation);
    return linear_result(std::move(family), x, y, operation, args, 4);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_solve_second_order_linear_by_names(BuiltinArgs args) {
    const auto* a = &args[0];
    const auto* b = &args[1];
    const auto* c = &args[2];
    const auto* forcing = &args[3];
    const auto* independent = checked_object<StringObj>(&args[4]);
    const auto* dependent = checked_object<StringObj>(&args[5]);
    const char* operation = "solve_second_order_linear";
    auto x = named_symbol(independent->value(), operation);
    auto y = named_symbol(dependent->value(), operation);
    distinct_variables(x, y, operation);
    auto family = kernel_take(ode::constant_coefficients({math_argument(a), math_argument(b), math_argument(c)}, math_argument(forcing), x, math_context()), operation);
    return linear_result(std::move(family), x, y, operation, args, 6);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_solve_bernoulli_by_names(BuiltinArgs args) {
    const auto* p = &args[0];
    const auto* q = &args[1];
    const auto power = concrete_integer(args[2], "solve_bernoulli");
    const auto* independent = checked_object<StringObj>(&args[3]);
    const auto* dependent = checked_object<StringObj>(&args[4]);
    const auto* domain = checked_object<StringObj>(&args[5]);
    const char* operation = "solve_bernoulli";
    auto x = named_symbol(independent->value(), operation);
    auto y = named_symbol(dependent->value(), operation);
    distinct_variables(x, y, operation);
    auto pv = math_argument(p), qv = math_argument(q);
    auto constant = parameters({pv, qv, x, y}, 1, operation).front();
    auto family = kernel_take(ode::bernoulli_solution(
        std::move(pv), std::move(qv), power, x, std::move(constant), math_context(), binding_domain(domain, operation)), operation);
    return solution_result(std::move(family), operation, args, 6);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_classify_first_order_by_names(BuiltinArgs args) {
    const auto* rhs = &args[0];
    const auto* independent = checked_object<StringObj>(&args[1]);
    const auto* dependent = checked_object<StringObj>(&args[2]);
    const auto* domain = checked_object<StringObj>(&args[3]);
    const char* operation = "classify_first_order";
    auto x = named_symbol(independent->value(), operation);
    auto y = named_symbol(dependent->value(), operation);
    distinct_variables(x, y, operation);
    return first_order_result(kernel_take(ode::classify_first_order(math_argument(rhs), x, y,
        math_context(), binding_domain(domain, operation)), operation));
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_classify_higher_order_by_names(BuiltinArgs args) {
    const auto* coefficients = &args[0];
    const auto* forcing = &args[1];
    const auto* independent = checked_object<StringObj>(&args[2]);
    const auto* dependent = checked_object<StringObj>(&args[3]);
    const char* operation = "classify_higher_order";
    auto x = named_symbol(independent->value(), operation);
    auto y = named_symbol(dependent->value(), operation);
    distinct_variables(x, y, operation);
    auto result = kernel_take(ode::classify_higher_order(numbers(coefficients, operation), x, math_context()), operation);
    if (result) result->conditions.push_back({math_argument(forcing), lmcas::semantics::Property::Defined});
    return higher_order_result(result);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_solve_separable_by_symbols(BuiltinArgs args) {
    const auto* rhs = &args[0];
    const auto* independent = &args[1];
    const auto* dependent = &args[2];
    const auto* domain = checked_object<StringObj>(&args[3]);
    const char* operation = "solve_separable";
    auto x = checked_symbol(math_argument(independent), operation);
    auto y = checked_symbol(math_argument(dependent), operation);
    distinct_variables(x, y, operation);
    auto family = kernel_take(ode::separable(math_argument(rhs), x, y, math_context(), binding_domain(domain, operation)), operation);
    return implicit_result(std::move(family), x, y, operation, args, 4);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_solve_homogeneous_by_symbols(BuiltinArgs args) {
    const auto* rhs = &args[0];
    const auto* independent = &args[1];
    const auto* dependent = &args[2];
    const auto* domain = checked_object<StringObj>(&args[3]);
    const char* operation = "solve_homogeneous";
    auto x = checked_symbol(math_argument(independent), operation);
    auto y = checked_symbol(math_argument(dependent), operation);
    distinct_variables(x, y, operation);
    auto family = kernel_take(ode::homogeneous(math_argument(rhs), x, y, math_context(), binding_domain(domain, operation)), operation);
    return implicit_result(std::move(family), x, y, operation, args, 4);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_solve_exact_by_symbols(BuiltinArgs args) {
    const auto* m = &args[0];
    const auto* n = &args[1];
    const auto* independent = &args[2];
    const auto* dependent = &args[3];
    const auto* domain = checked_object<StringObj>(&args[4]);
    const char* operation = "solve_exact";
    auto x = checked_symbol(math_argument(independent), operation);
    auto y = checked_symbol(math_argument(dependent), operation);
    distinct_variables(x, y, operation);
    auto family = kernel_take(ode::exact_equation(math_argument(m), math_argument(n), x, y, math_context(), binding_domain(domain, operation)), operation);
    return implicit_result(std::move(family), x, y, operation, args, 5);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_solve_first_order_linear_by_symbols(BuiltinArgs args) {
    const auto* coefficient = &args[0];
    const auto* forcing = &args[1];
    const auto* independent = &args[2];
    const auto* dependent = &args[3];
    const auto* domain = checked_object<StringObj>(&args[4]);
    const char* operation = "solve_first_order_linear";
    auto x = checked_symbol(math_argument(independent), operation);
    auto y = checked_symbol(math_argument(dependent), operation);
    distinct_variables(x, y, operation);
    auto family = kernel_take(ode::linear_first_order(math_argument(coefficient), math_argument(forcing), x, math_context(), binding_domain(domain, operation)), operation);
    return linear_result(std::move(family), x, y, operation, args, 5);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_solve_higher_order_by_symbols(BuiltinArgs args) {
    const auto* coefficients = &args[0];
    const auto* forcing = &args[1];
    const auto* independent = &args[2];
    const auto* dependent = &args[3];
    const char* operation = "solve_higher_order";
    auto x = checked_symbol(math_argument(independent), operation);
    auto y = checked_symbol(math_argument(dependent), operation);
    distinct_variables(x, y, operation);
    auto family = kernel_take(ode::constant_coefficients(numbers(coefficients, operation), math_argument(forcing), x, math_context()), operation);
    return linear_result(std::move(family), x, y, operation, args, 4);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_solve_euler_by_symbols(BuiltinArgs args) {
    const auto* coefficients = &args[0];
    const auto* forcing = &args[1];
    const auto* independent = &args[2];
    const auto* dependent = &args[3];
    const char* operation = "solve_euler";
    auto x = checked_symbol(math_argument(independent), operation);
    auto y = checked_symbol(math_argument(dependent), operation);
    distinct_variables(x, y, operation);
    auto family = kernel_take(ode::euler_equation(numbers(coefficients, operation), math_argument(forcing), x, math_context()), operation);
    return linear_result(std::move(family), x, y, operation, args, 4);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_solve_second_order_linear_by_symbols(BuiltinArgs args) {
    const auto* a = &args[0];
    const auto* b = &args[1];
    const auto* c = &args[2];
    const auto* forcing = &args[3];
    const auto* independent = &args[4];
    const auto* dependent = &args[5];
    const char* operation = "solve_second_order_linear";
    auto x = checked_symbol(math_argument(independent), operation);
    auto y = checked_symbol(math_argument(dependent), operation);
    distinct_variables(x, y, operation);
    auto family = kernel_take(ode::constant_coefficients({math_argument(a), math_argument(b), math_argument(c)}, math_argument(forcing), x, math_context()), operation);
    return linear_result(std::move(family), x, y, operation, args, 6);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_solve_bernoulli_by_symbols(BuiltinArgs args) {
    const auto* p = &args[0];
    const auto* q = &args[1];
    const auto power = concrete_integer(args[2], "solve_bernoulli");
    const auto* independent = &args[3];
    const auto* dependent = &args[4];
    const auto* domain = checked_object<StringObj>(&args[5]);
    const char* operation = "solve_bernoulli";
    auto x = checked_symbol(math_argument(independent), operation);
    auto y = checked_symbol(math_argument(dependent), operation);
    distinct_variables(x, y, operation);
    auto pv = math_argument(p), qv = math_argument(q);
    auto constant = parameters({pv, qv, x, y}, 1, operation).front();
    auto family = kernel_take(ode::bernoulli_solution(
        std::move(pv), std::move(qv), power, x, std::move(constant), math_context(), binding_domain(domain, operation)), operation);
    return solution_result(std::move(family), operation, args, 6);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_classify_first_order_by_symbols(BuiltinArgs args) {
    const auto* rhs = &args[0];
    const auto* independent = &args[1];
    const auto* dependent = &args[2];
    const auto* domain = checked_object<StringObj>(&args[3]);
    const char* operation = "classify_first_order";
    auto x = checked_symbol(math_argument(independent), operation);
    auto y = checked_symbol(math_argument(dependent), operation);
    distinct_variables(x, y, operation);
    return first_order_result(kernel_take(ode::classify_first_order(math_argument(rhs), x, y,
        math_context(), binding_domain(domain, operation)), operation));
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_classify_higher_order_by_symbols(BuiltinArgs args) {
    const auto* coefficients = &args[0];
    const auto* forcing = &args[1];
    const auto* independent = &args[2];
    const auto* dependent = &args[3];
    const char* operation = "classify_higher_order";
    auto x = checked_symbol(math_argument(independent), operation);
    auto y = checked_symbol(math_argument(dependent), operation);
    distinct_variables(x, y, operation);
    auto result = kernel_take(ode::classify_higher_order(numbers(coefficients, operation), x, math_context()), operation);
    if (result) result->conditions.push_back({math_argument(forcing), lmcas::semantics::Property::Defined});
    return higher_order_result(result);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_solve_variation_of_parameters_by_name(BuiltinArgs args) {
    const auto* y1 = &args[0];
    const auto* y2 = &args[1];
    const auto* forcing = &args[2];
    const auto* independent = checked_object<StringObj>(&args[3]);
    const auto* domain = checked_object<StringObj>(&args[4]);
    const char* operation = "solve_variation_of_parameters";
    auto x = named_symbol(independent->value(), operation);
    auto family = kernel_take(ode::variation_of_parameters(
        math_argument(y1), math_argument(y2), math_argument(forcing), x, math_context(), binding_domain(domain, operation)), operation);
    return linear_result(std::move(family), x, x, operation, args, 5);
}

Value cas_ordinary_differential_equations_computer_algebra_ordinary_differential_equations_solve_variation_of_parameters_by_symbol(BuiltinArgs args) {
    const auto* y1 = &args[0];
    const auto* y2 = &args[1];
    const auto* forcing = &args[2];
    const auto* independent = &args[3];
    const auto* domain = checked_object<StringObj>(&args[4]);
    const char* operation = "solve_variation_of_parameters";
    auto x = checked_symbol(math_argument(independent), operation);
    auto family = kernel_take(ode::variation_of_parameters(
        math_argument(y1), math_argument(y2), math_argument(forcing), x, math_context(), binding_domain(domain, operation)), operation);
    return linear_result(std::move(family), x, x, operation, args, 5);
}

Value cas_ordinary_differential_equations_cas_ode_linear_equation(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* coefficients = &args[1];
    const auto* forcing = &args[2];
    const auto* independent = &args[3];
    const char* operation = "linear_equation";
    auto scope = assumption_scope(context);
    auto x = checked_symbol(math_argument(independent), operation);
    auto family = kernel_take(ode::linear_equation(numbers(coefficients, operation),
        math_argument(forcing), x, math_context()), operation);
    return linear_result(std::move(family), x, x, operation, args, 4);
}

Value cas_ordinary_differential_equations_cas_ode_linear_initial_value(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* coefficients = &args[1];
    const auto* forcing = &args[2];
    const auto* independent = &args[3];
    const auto* point = &args[4];
    const auto* data = &args[5];
    const char* operation = "linear_initial_value";
    auto scope = assumption_scope(context);
    auto x = checked_symbol(math_argument(independent), operation);
    auto at = math_argument(point);
    auto family = kernel_take(ode::linear_equation(numbers(coefficients, operation),
        math_argument(forcing), x, math_context(), at), operation);
    if (!family) return unsolved(operation, args, 6);
    return fitted_result(*family, x, std::move(at), numbers(data, operation), lmcas::BindingDomain::Real, operation, args);
}

Value cas_ordinary_differential_equations_cas_ode_fit_linear(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* family = &args[1];
    const auto* independent = &args[2];
    const auto* point = &args[3];
    const auto* data = &args[4];
    const auto* domain = checked_object<StringObj>(&args[5]);
    const char* operation = "fit_linear";
    auto scope = assumption_scope(context);
    const auto fit = [&](const ode::LinearFamily& source) {
        return fitted_result(source, checked_symbol(math_argument(independent), operation),
            math_argument(point), numbers(data, operation), binding_domain(domain, operation), operation, args);
    };
    const auto& source = solution_argument<ode::LinearSolution>(*family, operation);
    if (source.transform)
        throw VmFault({MathErrorCode::InvalidArgument, operation, "invalid symbolic ODE fields"});
    return fit_family(*family, source.family, source.parameters, fit);
}

Value cas_ordinary_differential_equations_cas_ode_fit_first_integral(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* family = &args[1];
    const auto* independent = &args[2];
    const auto* dependent = &args[3];
    const auto* point = &args[4];
    const auto* initial = &args[5];
    const auto* domain = checked_object<StringObj>(&args[6]);
    const char* operation = "fit_first_integral";
    auto scope = assumption_scope(context);
    const auto& source = solution_argument<ode::ImplicitSolution>(*family, operation);
    if (source.level.kind() != lmcas::ExpressionKind::Symbol)
        throw VmFault({MathErrorCode::InvalidArgument, operation, "invalid ODE parameter"});
    const auto fit = [&](const ode::FirstIntegral& integral) {
        auto curves = kernel_take(ode::fit_initial_conditions(integral,
            math_argument(independent), math_argument(dependent), math_argument(point), math_argument(initial),
            math_context(), binding_domain(domain, operation)), operation);
        return solution_result(std::move(curves), operation, args, 7);
    };
    return fit_family(*family, source.family, std::span(&source.level, 1), fit);
}

Value cas_ordinary_differential_equations_cas_ode_constant_system(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* matrix = &args[1];
    const auto* independent = &args[2];
    const char* operation = "constant_system";
    auto scope = assumption_scope(context);
    auto x = checked_symbol(math_argument(independent), operation);
    auto family = kernel_take(ode::constant_system(matrix_argument(matrix, operation), x, {}, {}, math_context()), operation);
    if (!family) return with_conditions(Value(new ArrayObj()), {}, true);
    return linear_value(std::move(*family), x, x, operation);
}

Value cas_ordinary_differential_equations_cas_ode_constant_system_ivp(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* matrix = &args[1];
    const auto* independent = &args[2];
    const auto* point = &args[3];
    const auto* state = &args[4];
    const char* operation = "constant_system";
    auto scope = assumption_scope(context);
    auto x = checked_symbol(math_argument(independent), operation);
    auto family = kernel_take(ode::constant_system(matrix_argument(matrix, operation), x,
        math_argument(point), vector_argument(state, operation), math_context()), operation);
    if (!family) return with_conditions(Value(new ArrayObj()), {}, true);
    return linear_value(std::move(*family), x, x, operation);
}

Value cas_ordinary_differential_equations_cas_ode_laplace_initial_value(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* coefficients = &args[1];
    const auto* forcing = &args[2];
    const auto* independent = &args[3];
    const auto* spectral = &args[4];
    const auto* point = &args[5];
    const auto* state = &args[6];
    const char* operation = "laplace_initial_value";
    auto scope = assumption_scope(context);
    auto x = checked_symbol(math_argument(independent), operation);
    auto solution = kernel_take(ode::laplace_initial_value(numbers(coefficients, operation), math_argument(forcing),
        x, math_argument(spectral), math_argument(point), vector_argument(state, operation), math_context()), operation);
    if (!solution) return unsolved(operation, args, 7);
    auto& family = solution->solution;
    auto constants = parameters({family.particular, x}, family.basis.size(), operation, family.conditions, family.basis);
    return ode_solution_value(ode::LinearSolution{
        std::move(family), std::move(constants), std::move(solution->transform)});
}

Value cas_ordinary_differential_equations_cas_ode_reduce_autonomous(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* rhs = &args[1];
    const auto* independent = &args[2];
    const auto* dependent = &args[3];
    const auto* velocity = &args[4];
    const char* operation = "reduce_autonomous";
    auto scope = assumption_scope(context);
    auto branches = kernel_take(ode::reduce_autonomous(math_argument(rhs), math_argument(independent),
        math_argument(dependent), math_argument(velocity), math_context()), operation);
    return solution_result(std::move(branches), operation, args, 5);
}

Value cas_ordinary_differential_equations_cas_ode_reduce_autonomous_ivp(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* rhs = &args[1];
    const auto* independent = &args[2];
    const auto* dependent = &args[3];
    const auto* velocity = &args[4];
    const auto* point = &args[5];
    const auto* data = &args[6];
    const char* operation = "reduce_autonomous";
    auto scope = assumption_scope(context);
    auto branches = kernel_take(ode::reduce_autonomous(math_argument(rhs), math_argument(independent),
        math_argument(dependent), math_argument(velocity), math_context(), math_argument(point),
        numbers(data, operation)), operation);
    return solution_result(std::move(branches), operation, args, 7);
}

Value cas_ordinary_differential_equations_cas_ode_integral_curves(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* m = &args[1];
    const auto* n = &args[2];
    const auto* independent = &args[3];
    const auto* dependent = &args[4];
    const auto* domain = checked_object<StringObj>(&args[5]);
    const char* operation = "integral_curves";
    auto scope = assumption_scope(context);
    auto curves = kernel_take(ode::integral_curves(math_argument(m), math_argument(n),
        math_argument(independent), math_argument(dependent), math_context(), {}, binding_domain(domain, operation)), operation);
    return solution_result(std::move(curves), operation, args, 6);
}

Value cas_ordinary_differential_equations_cas_ode_integral_curves_ivp(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* m = &args[1];
    const auto* n = &args[2];
    const auto* independent = &args[3];
    const auto* dependent = &args[4];
    const auto* point = &args[5];
    const auto* initial = &args[6];
    const auto* domain = checked_object<StringObj>(&args[7]);
    const char* operation = "integral_curves";
    auto scope = assumption_scope(context);
    auto curves = kernel_take(ode::integral_curves(math_argument(m), math_argument(n),
        math_argument(independent), math_argument(dependent), math_context(),
        std::make_pair(math_argument(point), math_argument(initial)), binding_domain(domain, operation)), operation);
    return solution_result(std::move(curves), operation, args, 8);
}

Value cas_ordinary_differential_equations_cas_ode_bernoulli(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* p = &args[1];
    const auto* q = &args[2];
    const auto exponent = concrete_integer(args[3], "bernoulli");
    const auto* independent = &args[4];
    const auto* dependent = &args[5];
    const auto* domain = checked_object<StringObj>(&args[6]);
    const char* operation = "bernoulli";
    auto scope = assumption_scope(context);
    auto x = math_argument(independent), y = math_argument(dependent);
    auto family = kernel_take(ode::bernoulli(math_argument(p), math_argument(q), exponent,
        x, y, math_context(), binding_domain(domain, operation)), operation);
    return implicit_result(std::move(family), x, y, operation, args, 7);
}

Value cas_ordinary_differential_equations_cas_ode_integrating_factor(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* m = &args[1];
    const auto* n = &args[2];
    const auto* independent = &args[3];
    const auto* dependent = &args[4];
    const auto* domain = checked_object<StringObj>(&args[5]);
    const char* operation = "integrating_factor";
    auto scope = assumption_scope(context);
    auto factor = kernel_take(ode::integrating_factor(math_argument(m), math_argument(n),
        math_argument(independent), math_argument(dependent), math_context(), binding_domain(domain, operation)), operation);
    return solution_result(std::move(factor), operation, args, 6);
}

Value cas_ordinary_differential_equations_cas_ode_recognize_exact(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* m = &args[1];
    const auto* n = &args[2];
    const auto* independent = &args[3];
    const auto* dependent = &args[4];
    const auto* domain = checked_object<StringObj>(&args[5]);
    const char* operation = "recognize_exact";
    auto scope = assumption_scope(context);
    auto result = kernel_take(ode::recognize_exact(math_argument(m), math_argument(n),
        math_argument(independent), math_argument(dependent), math_context(), binding_domain(domain, operation)), operation);
    if (!result) return classification_result("unknown", {}, {});
    return classification_result("exact", {}, result->conditions);
}

Value cas_ordinary_differential_equations_cas_ode_recognize_first_order(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* kind = checked_object<StringObj>(&args[1]);
    const auto* rhs = &args[2];
    const auto* independent = &args[3];
    const auto* dependent = &args[4];
    const auto* domain = checked_object<StringObj>(&args[5]);
    const char* operation = "recognize_first_order";
    auto scope = assumption_scope(context);
    ode::FirstOrderKind strategy;
    if (kind->value() == "separable") strategy = ode::FirstOrderKind::Separable;
    else if (kind->value() == "linear") strategy = ode::FirstOrderKind::Linear;
    else if (kind->value() == "homogeneous") strategy = ode::FirstOrderKind::Homogeneous;
    else if (kind->value() == "bernoulli") strategy = ode::FirstOrderKind::Bernoulli;
    else throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "unknown first-order ODE form"});
    return first_order_result(kernel_take(ode::recognize_first_order(strategy, math_argument(rhs),
        math_argument(independent), math_argument(dependent), math_context(), binding_domain(domain, operation)), operation));
}

Value cas_ordinary_differential_equations_cas_ode_recognize_higher_order(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* kind = checked_object<StringObj>(&args[1]);
    const auto* coefficients = &args[2];
    const auto* independent = &args[3];
    const char* operation = "recognize_higher_order";
    auto scope = assumption_scope(context);
    ode::HigherOrderKind strategy;
    if (kind->value() == "constant") strategy = ode::HigherOrderKind::ConstantCoefficient;
    else if (kind->value() == "euler") strategy = ode::HigherOrderKind::Euler;
    else throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "unknown higher-order ODE form"});
    return higher_order_result(kernel_take(ode::recognize_higher_order(strategy,
        numbers(coefficients, operation), math_argument(independent), math_context()), operation));
}
Value cas_ordinary_differential_equations_cas_ode_linear_parts(BuiltinArgs args) {
    const auto& source = solution_argument<ode::LinearSolution>(args[0], "linear_parts");
    if (source.transform) throw VmFault({MathErrorCode::InvalidArgument, "linear_parts", "invalid symbolic ODE fields"});
    // A parameter used as a substitution key must not impose the regular
    // chart's domain on a separate continuation.
    const auto& family = source.family;
    auto basis = expressions_value(family.basis);
    auto particular = Value(family.particular);
    if (!family.extensions.empty()) {
        basis = with_conditions(std::move(basis), family.conditions);
        particular = with_conditions(std::move(particular), family.conditions);
    }
    return tuple_value({std::move(basis), std::move(particular), expressions_value(source.parameters)});
}

Value cas_ordinary_differential_equations_cas_ode_system_parts(BuiltinArgs args) {
    const auto& source = solution_argument<ode::LinearSolution>(args[0], "system_parts", ValueKind::Obj);
    auto parameters = expressions_value(source.parameters);
    if (source.parameters.empty()) sequence_budget(source.family.particular.child_count(), "system_parts");
    auto basis = make_owned_object<ArrayObj>(source.family.basis.size());
    for (std::size_t i = 0; i < source.family.basis.size(); ++i)
        basis->store(static_cast<LmInt>(i), vector_value(source.family.basis[i], "system_parts"));
    return tuple_value({take_object_value(std::move(basis)), vector_value(source.family.particular, "system_parts"),
        std::move(parameters)});
}

Value cas_ordinary_differential_equations_cas_ode_laplace_parts(BuiltinArgs args) {
    const auto& source = solution_argument<ode::LinearSolution>(args[0], "laplace_parts");
    if (!source.transform) throw VmFault({MathErrorCode::InvalidArgument, "laplace_parts", "invalid symbolic ODE fields"});
    const auto& transform = *source.transform;
    auto time_domain = args[0];
    auto info = std::make_shared<MathInfo>(*time_domain.math_info);
    info->source = std::make_shared<MathSource>(ode::LinearSolution{source.family, source.parameters});
    time_domain.math_info = std::move(info);
    auto value = with_conditions(Value(transform.value), transform.conditions);
    value = with_conditions(std::move(value), transform.region);
    return tuple_value({value, conditions_value(transform.conditions), conditions_value(transform.region), time_domain});
}

Value cas_ordinary_differential_equations_cas_ode_curves(BuiltinArgs args) {
    const auto& solution = args[0];
    const char* operation = "curves";
    const auto* source = ode_source(solution);
    if (solution.kind != ValueKind::Math || (!source && !is_unsolved_ode(solution)))
        throw VmFault({MathErrorCode::InvalidArgument, operation, "expected an ODE solution"});
    const auto y = checked_symbol(math_argument(&args[1]), operation);
    auto output = make_owned_object<ArrayObj>();
    const auto append = [&](Expression equation, const std::vector<Expression>& constants,
                            const std::vector<Condition>& conditions, bool vertical) {
        auto relation = with_conditions(Value(std::move(equation)), conditions);
        relation = inherit_math_info(std::move(relation), solution);
        auto guards = conditions_value(relation.math_info ? relation.math_info->conditions : conditions);
        output->append(tuple_value({relation, expressions_value(constants), guards, Value(vertical)}));
    };
    const auto add = [&](Expression lhs, Expression rhs, const std::vector<Expression>& constants,
                         const std::vector<Condition>& conditions) {
        append(kernel_take(lmcas::relations::relation(lmcas::RelationOp::Equal,
            std::move(lhs), std::move(rhs), math_context()), operation), constants, conditions, false);
    };
    const auto explicit_branch = [&](const ode::ExplicitSolution& branch) {
        add(y, branch.value, branch.parameters, branch.conditions);
    };
    if (const auto* linear = std::get_if<ode::LinearSolution>(source)) {
        const auto& family = linear->family;
        if (family.extensions.empty()) {
            add(y, math_argument(&solution), linear->parameters, family.conditions);
        } else {
            auto guards = family.conditions;
            for (const auto& parameter : linear->parameters)
                guards.push_back({parameter, lmcas::semantics::Property::Finite});
            add(y, kernel_take(solution.math_val.child(0), operation), linear->parameters, guards);
            for (const auto& branch : family.extensions) explicit_branch(branch);
        }
    } else if (const auto* branch = std::get_if<ode::ExplicitSolution>(source)) {
        explicit_branch(*branch);
    } else if (const auto* implicit = std::get_if<ode::ImplicitSolution>(source)) {
        const auto& family = implicit->family;
        if (implicit->level.kind() == lmcas::ExpressionKind::Symbol) {
            auto conditions = family.conditions;
            conditions.push_back({implicit->level, lmcas::semantics::Property::Finite});
            add(family.value, implicit->level, {implicit->level}, conditions);
        } else add(family.value, implicit->level, {}, family.conditions);
        for (const auto& item : family.equilibria) explicit_branch(item);
    } else if (const auto* branches = std::get_if<std::vector<ode::ExplicitSolution>>(source)) {
        for (const auto& item : *branches) explicit_branch(item);
    } else if (const auto* curves = std::get_if<std::vector<ode::InitialCurve>>(source)) {
        for (const auto& curve : *curves) append(curve.equation, curve.parameters, curve.conditions, curve.vertical_tangent);
    } else if (source && !std::holds_alternative<ode::InconsistentInitialData>(*source)) {
        throw VmFault({MathErrorCode::InvalidArgument, operation, "expected a scalar solution family"});
    }
    return take_object_value(std::move(output));
}
} // namespace lmx::runtime::builtins
