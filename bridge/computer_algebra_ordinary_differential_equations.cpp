#include "bridge/calculus_internal.hpp"
#include "bridge/cas/conditions.hpp"
#include "runtime/object/assumptions.hpp"
#include <lmcas/ode_reduction.hpp>
#include <lmcas/ode_system.hpp>
#include <lmcas/ode_first_order.hpp>
#include <lmcas/ode_classification.hpp>
#include <lmcas/rules.hpp>
#include <unordered_set>

using namespace lmx::bridge;
using namespace lmx::bridge::calculus_internal;
using lmcas::Expression;
namespace ode = lmcas::ode;
using lmx::runtime::math_context;

namespace {
lmx::runtime::MathScope assumption_scope(const LmValue* context) {
    const auto* assumptions = checked_object<lmx::runtime::AssumptionsObj>(context);
    return {math_context().budget(), math_context().numerical(), assumptions->snapshot()};
}

std::vector<Expression> numbers(const LmValue* array, const char* operation) {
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
    const std::vector<Expression>& basis = {}) {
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

AdtObj* unsolved() {
    return result_ok(new AdtObj(adt_type::ODESolution, "ODEUnsolved", {}), ValueKind::Obj);
}

Value linear_value(ode::LinearFamily family, const Expression& x, const Expression& y,
    const char* operation, bool system = false) {
    auto constants = parameters({family.particular, x, y}, family.basis.size(), operation,
        family.conditions, family.basis);
    for (const auto& constant : constants)
        family.conditions.push_back({constant, lmcas::semantics::Property::Finite});
    if (system) {
        auto basis = make_owned_object<ArrayObj>();
        for (const auto& column : family.basis) basis->append(vector_value(column, operation));
        return take_object_value(make_owned_object<AdtObj>(adt_type::ODESolution, "SystemSolution",
            std::vector<Value>{take_object_value(std::move(basis)), vector_value(family.particular, operation),
                expressions_value(constants), conditions_value(family.conditions)}));
    }
    return take_object_value(make_owned_object<AdtObj>(adt_type::ODESolution, "LinearSolution",
        std::vector<Value>{expressions_value(family.basis), Value(std::move(family.particular)),
            expressions_value(constants), conditions_value(family.conditions)}));
}

AdtObj* linear_result(std::optional<ode::LinearFamily> family, const Expression& x,
    const Expression& y, const char* operation) {
    if (!family) return unsolved();
    return result_ok(linear_value(std::move(*family), x, y, operation));
}

AdtObj* fitted_result(const ode::LinearFamily& family, const Expression& x, Expression point,
    const std::vector<Expression>& data, lmcas::BindingDomain domain, const char* operation) {
    auto fit = kernel_take(ode::fit_initial_conditions(family, x, std::move(point), data, math_context(), domain), operation);
    if (!fit) return unsolved();
    if (auto* solution = std::get_if<ode::LinearFamily>(&*fit))
        return result_ok(linear_value(std::move(*solution), x, x, operation));
    return result_ok(new AdtObj(adt_type::ODESolution, "InconsistentInitialData", {
        conditions_value(std::get<ode::InconsistentInitialData>(*fit).conditions)}), ValueKind::Obj);
}

Value branches_value(std::vector<ode::ExplicitSolution> branches) {
    auto result = make_owned_object<ArrayObj>();
    for (auto& branch : branches)
        result->append(take_object_value(make_owned_object<AdtObj>(adt_type::ODEBranch, "ODEBranch",
            std::vector<Value>{Value(std::move(branch.value)), expressions_value(branch.parameters),
                conditions_value(branch.conditions)})));
    return take_object_value(std::move(result));
}

AdtObj* explicit_result(std::optional<std::vector<ode::ExplicitSolution>> branches) {
    if (!branches) return unsolved();
    return result_ok(new AdtObj(adt_type::ODESolution, "ExplicitSolutions", {
        branches_value(std::move(*branches))}), ValueKind::Obj);
}

AdtObj* curves_result(std::optional<std::vector<ode::InitialCurve>> curves) {
    if (!curves) return unsolved();
    auto result = make_owned_object<ArrayObj>();
    for (auto& curve : *curves)
        result->append(take_object_value(make_owned_object<AdtObj>(adt_type::ODECurve, "ODECurve",
            std::vector<Value>{Value(std::move(curve.equation)), expressions_value(curve.parameters),
                conditions_value(curve.conditions), Value(curve.vertical_tangent)})));
    return result_ok(new AdtObj(adt_type::ODESolution, "IntegralCurves", {
        take_object_value(std::move(result))}), ValueKind::Obj);
}

AdtObj* implicit_result(std::optional<ode::FirstIntegral> family,
    const Expression& x, const Expression& y, const char* operation) {
    if (!family) return unsolved();
    auto constant = parameters({family->value, x, y}, 1, operation, family->conditions).front();
    family->conditions.push_back({constant, lmcas::semantics::Property::Finite});
    return result_ok(new AdtObj(adt_type::ODESolution, "ImplicitSolution", {
        Value(std::move(family->value)), Value(std::move(constant)), conditions_value(family->conditions),
        branches_value(std::move(family->equilibria))}), ValueKind::Obj);
}

AdtObj* classification_result(const char* name, const std::vector<Expression>& coefficients,
    const std::vector<lmcas::semantics::Condition>& conditions) {
    return result_ok(new AdtObj(adt_type::ODEClassification, "ODEClassification", {
        take_object_value(make_owned_object<StringObj>(name)), expressions_value(coefficients),
        conditions_value(conditions)}), ValueKind::Obj);
}

AdtObj* first_order_result(const std::optional<ode::FirstOrderClassification>& result) {
    if (!result) return classification_result("unknown", {}, {});
    if (const auto* f = std::get_if<ode::SeparatedFactors>(&result->form))
        return classification_result("separable", {f->x_factor, f->y_factor}, result->conditions);
    if (const auto* f = std::get_if<ode::LinearCoefficients>(&result->form))
        return classification_result("linear1", {f->p, f->q}, result->conditions);
    if (const auto* f = std::get_if<ode::BernoulliCoefficients>(&result->form))
        return classification_result("bernoulli", {f->p, f->q, f->exponent}, result->conditions);
    return classification_result("homogeneous", {}, result->conditions);
}

AdtObj* higher_order_result(const std::optional<ode::HigherOrderClassification>& result) {
    if (!result) return classification_result("unknown", {}, {});
    const auto size = result->coefficients.size();
    const char* name = result->kind == ode::HigherOrderKind::Euler ? "euler" :
        size == 2 ? "linear1" : size == 3 ? "linear2_const_coeff" : "higher_order_const_coeff";
    return classification_result(name, result->coefficients, result->conditions);
}

const LmValue* argument(const Value& value) {
    return reinterpret_cast<const LmValue*>(&value);
}

const std::vector<Value>& ode_fields(const LmValue* value, const char* type,
    const char* constructor, std::size_t count, const char* operation) {
    const auto* object = checked_object<AdtObj>(value);
    if (object->type_name() != type || object->constructor() != constructor ||
        object->fields().size() != count)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "invalid symbolic ODE fields"});
    return object->fields();
}

std::vector<lmcas::semantics::Condition> premises(const Value& value, const char* operation) {
    const auto* array = checked_object<ArrayObj>(argument(value));
    std::vector<lmcas::semantics::Condition> output;
    output.reserve(array->values().size());
    for (const auto& condition : array->values())
        output.push_back(cas::condition_argument(argument(condition), operation));
    return output;
}

// The displayed parameter and its finiteness premise are not part of the kernel family.
void remove_parameter(std::vector<lmcas::semantics::Condition>& conditions,
    const Expression& parameter, const char* operation) {
    if (parameter.kind() != lmcas::ExpressionKind::Symbol || conditions.empty() ||
        !lmcas::semantics::same_structure(conditions.back(), {parameter, lmcas::semantics::Property::Finite}))
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "invalid ODE parameter"});
    conditions.pop_back();
}

ode::LinearFamily linear_argument(const LmValue* value, const char* operation) {
    const auto& fields = ode_fields(value, adt_type::ODESolution, "LinearSolution", 4, operation);
    auto basis = numbers(argument(fields[0]), operation);
    const auto constants = numbers(argument(fields[2]), operation);
    if (basis.size() != constants.size())
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "invalid ODE basis dimension"});
    auto conditions = premises(fields[3], operation);
    for (auto it = constants.rbegin(); it != constants.rend(); ++it)
        remove_parameter(conditions, *it, operation);
    return {std::move(basis), math_argument(argument(fields[1])), std::move(conditions)};
}

ode::FirstIntegral integral_argument(const LmValue* value, const char* operation) {
    const auto& fields = ode_fields(value, adt_type::ODESolution, "ImplicitSolution", 4, operation);
    auto conditions = premises(fields[2], operation);
    remove_parameter(conditions, math_argument(argument(fields[1])), operation);
    const auto* array = checked_object<ArrayObj>(argument(fields[3]));
    std::vector<ode::ExplicitSolution> equilibria;
    equilibria.reserve(array->values().size());
    for (const auto& entry : array->values()) {
        const auto& branch = ode_fields(argument(entry), adt_type::ODEBranch, "ODEBranch", 3, operation);
        equilibria.push_back({math_argument(argument(branch[0])), numbers(argument(branch[1]), operation),
            premises(branch[2], operation)});
    }
    return {math_argument(argument(fields[0])), std::move(conditions), std::move(equilibria)};
}
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_solve_separable_by_names(const LmValue* rhs, const StringObj* independent, const StringObj* dependent, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = named_symbol(independent->value(), operation);
        auto y = named_symbol(dependent->value(), operation);
        distinct_variables(x, y, operation);
        auto family = kernel_take(ode::separable(math_argument(rhs), x, y, math_context(), binding_domain(domain, operation)), operation);
        return implicit_result(std::move(family), x, y, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_solve_homogeneous_by_names(const LmValue* rhs, const StringObj* independent, const StringObj* dependent, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = named_symbol(independent->value(), operation);
        auto y = named_symbol(dependent->value(), operation);
        distinct_variables(x, y, operation);
        auto family = kernel_take(ode::homogeneous(math_argument(rhs), x, y, math_context(), binding_domain(domain, operation)), operation);
        return implicit_result(std::move(family), x, y, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_solve_exact_by_names(const LmValue* m, const LmValue* n, const StringObj* independent, const StringObj* dependent, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = named_symbol(independent->value(), operation);
        auto y = named_symbol(dependent->value(), operation);
        distinct_variables(x, y, operation);
        auto family = kernel_take(ode::exact_equation(math_argument(m), math_argument(n), x, y, math_context(), binding_domain(domain, operation)), operation);
        return implicit_result(std::move(family), x, y, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_solve_first_order_linear_by_names(const LmValue* coefficient, const LmValue* forcing, const StringObj* independent, const StringObj* dependent, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = named_symbol(independent->value(), operation);
        auto y = named_symbol(dependent->value(), operation);
        distinct_variables(x, y, operation);
        auto family = kernel_take(ode::linear_first_order(math_argument(coefficient), math_argument(forcing), x, math_context(), binding_domain(domain, operation)), operation);
        return linear_result(std::move(family), x, y, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_solve_higher_order_by_names(const LmValue* coefficients, const LmValue* forcing, const StringObj* independent, const StringObj* dependent) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = named_symbol(independent->value(), operation);
        auto y = named_symbol(dependent->value(), operation);
        distinct_variables(x, y, operation);
        auto family = kernel_take(ode::constant_coefficients(numbers(coefficients, operation), math_argument(forcing), x, math_context()), operation);
        return linear_result(std::move(family), x, y, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_solve_euler_by_names(const LmValue* coefficients, const LmValue* forcing, const StringObj* independent, const StringObj* dependent) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = named_symbol(independent->value(), operation);
        auto y = named_symbol(dependent->value(), operation);
        distinct_variables(x, y, operation);
        auto family = kernel_take(ode::euler_equation(numbers(coefficients, operation), math_argument(forcing), x, math_context()), operation);
        return linear_result(std::move(family), x, y, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_solve_second_order_linear_by_names(const LmValue* a, const LmValue* b, const LmValue* c, const LmValue* forcing, const StringObj* independent, const StringObj* dependent) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = named_symbol(independent->value(), operation);
        auto y = named_symbol(dependent->value(), operation);
        distinct_variables(x, y, operation);
        auto family = kernel_take(ode::constant_coefficients({math_argument(a), math_argument(b), math_argument(c)}, math_argument(forcing), x, math_context()), operation);
        return linear_result(std::move(family), x, y, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_solve_bernoulli_by_names(const LmValue* p, const LmValue* q, LmInt power, const StringObj* independent, const StringObj* dependent, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = named_symbol(independent->value(), operation);
        auto y = named_symbol(dependent->value(), operation);
        distinct_variables(x, y, operation);
        auto pv = math_argument(p), qv = math_argument(q);
        auto constant = parameters({pv, qv, x, y}, 1, operation).front();
        auto family = kernel_take(ode::bernoulli_solution(
            std::move(pv), std::move(qv), power, x, std::move(constant), math_context(), binding_domain(domain, operation)), operation);
        if (!family) return unsolved();
        return result_ok(new AdtObj(adt_type::ODESolution, "ExplicitSolution", {
            Value(std::move(family->value)), expressions_value(family->parameters), conditions_value(family->conditions)}), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_classify_first_order_by_names(const LmValue* rhs, const StringObj* independent, const StringObj* dependent, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = named_symbol(independent->value(), operation);
        auto y = named_symbol(dependent->value(), operation);
        distinct_variables(x, y, operation);
        return first_order_result(kernel_take(ode::classify_first_order(math_argument(rhs), x, y,
            math_context(), binding_domain(domain, operation)), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_classify_higher_order_by_names(const LmValue* coefficients, const LmValue* forcing, const StringObj* independent, const StringObj* dependent) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = named_symbol(independent->value(), operation);
        auto y = named_symbol(dependent->value(), operation);
        distinct_variables(x, y, operation);
        auto result = kernel_take(ode::classify_higher_order(numbers(coefficients, operation), x, math_context()), operation);
        if (result) result->conditions.push_back({math_argument(forcing), lmcas::semantics::Property::Defined});
        return higher_order_result(result);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_solve_separable_by_symbols(const LmValue* rhs, const LmValue* independent, const LmValue* dependent, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = checked_symbol(math_argument(independent), operation);
        auto y = checked_symbol(math_argument(dependent), operation);
        distinct_variables(x, y, operation);
        auto family = kernel_take(ode::separable(math_argument(rhs), x, y, math_context(), binding_domain(domain, operation)), operation);
        return implicit_result(std::move(family), x, y, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_solve_homogeneous_by_symbols(const LmValue* rhs, const LmValue* independent, const LmValue* dependent, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = checked_symbol(math_argument(independent), operation);
        auto y = checked_symbol(math_argument(dependent), operation);
        distinct_variables(x, y, operation);
        auto family = kernel_take(ode::homogeneous(math_argument(rhs), x, y, math_context(), binding_domain(domain, operation)), operation);
        return implicit_result(std::move(family), x, y, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_solve_exact_by_symbols(const LmValue* m, const LmValue* n, const LmValue* independent, const LmValue* dependent, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = checked_symbol(math_argument(independent), operation);
        auto y = checked_symbol(math_argument(dependent), operation);
        distinct_variables(x, y, operation);
        auto family = kernel_take(ode::exact_equation(math_argument(m), math_argument(n), x, y, math_context(), binding_domain(domain, operation)), operation);
        return implicit_result(std::move(family), x, y, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_solve_first_order_linear_by_symbols(const LmValue* coefficient, const LmValue* forcing, const LmValue* independent, const LmValue* dependent, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = checked_symbol(math_argument(independent), operation);
        auto y = checked_symbol(math_argument(dependent), operation);
        distinct_variables(x, y, operation);
        auto family = kernel_take(ode::linear_first_order(math_argument(coefficient), math_argument(forcing), x, math_context(), binding_domain(domain, operation)), operation);
        return linear_result(std::move(family), x, y, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_solve_higher_order_by_symbols(const LmValue* coefficients, const LmValue* forcing, const LmValue* independent, const LmValue* dependent) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = checked_symbol(math_argument(independent), operation);
        auto y = checked_symbol(math_argument(dependent), operation);
        distinct_variables(x, y, operation);
        auto family = kernel_take(ode::constant_coefficients(numbers(coefficients, operation), math_argument(forcing), x, math_context()), operation);
        return linear_result(std::move(family), x, y, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_solve_euler_by_symbols(const LmValue* coefficients, const LmValue* forcing, const LmValue* independent, const LmValue* dependent) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = checked_symbol(math_argument(independent), operation);
        auto y = checked_symbol(math_argument(dependent), operation);
        distinct_variables(x, y, operation);
        auto family = kernel_take(ode::euler_equation(numbers(coefficients, operation), math_argument(forcing), x, math_context()), operation);
        return linear_result(std::move(family), x, y, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_solve_second_order_linear_by_symbols(const LmValue* a, const LmValue* b, const LmValue* c, const LmValue* forcing, const LmValue* independent, const LmValue* dependent) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = checked_symbol(math_argument(independent), operation);
        auto y = checked_symbol(math_argument(dependent), operation);
        distinct_variables(x, y, operation);
        auto family = kernel_take(ode::constant_coefficients({math_argument(a), math_argument(b), math_argument(c)}, math_argument(forcing), x, math_context()), operation);
        return linear_result(std::move(family), x, y, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_solve_bernoulli_by_symbols(const LmValue* p, const LmValue* q, LmInt power, const LmValue* independent, const LmValue* dependent, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = checked_symbol(math_argument(independent), operation);
        auto y = checked_symbol(math_argument(dependent), operation);
        distinct_variables(x, y, operation);
        auto pv = math_argument(p), qv = math_argument(q);
        auto constant = parameters({pv, qv, x, y}, 1, operation).front();
        auto family = kernel_take(ode::bernoulli_solution(
            std::move(pv), std::move(qv), power, x, std::move(constant), math_context(), binding_domain(domain, operation)), operation);
        if (!family) return unsolved();
        return result_ok(new AdtObj(adt_type::ODESolution, "ExplicitSolution", {
            Value(std::move(family->value)), expressions_value(family->parameters), conditions_value(family->conditions)}), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_classify_first_order_by_symbols(const LmValue* rhs, const LmValue* independent, const LmValue* dependent, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = checked_symbol(math_argument(independent), operation);
        auto y = checked_symbol(math_argument(dependent), operation);
        distinct_variables(x, y, operation);
        return first_order_result(kernel_take(ode::classify_first_order(math_argument(rhs), x, y,
            math_context(), binding_domain(domain, operation)), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_classify_higher_order_by_symbols(const LmValue* coefficients, const LmValue* forcing, const LmValue* independent, const LmValue* dependent) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = checked_symbol(math_argument(independent), operation);
        auto y = checked_symbol(math_argument(dependent), operation);
        distinct_variables(x, y, operation);
        auto result = kernel_take(ode::classify_higher_order(numbers(coefficients, operation), x, math_context()), operation);
        if (result) result->conditions.push_back({math_argument(forcing), lmcas::semantics::Property::Defined});
        return higher_order_result(result);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_solve_variation_of_parameters_by_name(const LmValue* y1, const LmValue* y2, const LmValue* forcing, const StringObj* independent, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = named_symbol(independent->value(), operation);
        auto family = kernel_take(ode::variation_of_parameters(
            math_argument(y1), math_argument(y2), math_argument(forcing), x, math_context(), binding_domain(domain, operation)), operation);
        return linear_result(std::move(family), x, x, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_ordinary_differential_equations_solve_variation_of_parameters_by_symbol(const LmValue* y1, const LmValue* y2, const LmValue* forcing, const LmValue* independent, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto x = checked_symbol(math_argument(independent), operation);
        auto family = kernel_take(ode::variation_of_parameters(
            math_argument(y1), math_argument(y2), math_argument(forcing), x, math_context(), binding_domain(domain, operation)), operation);
        return linear_result(std::move(family), x, x, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_ode_linear_equation(const LmValue* context,
    const LmValue* coefficients, const LmValue* forcing, const LmValue* independent) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto scope = assumption_scope(context);
        auto x = checked_symbol(math_argument(independent), operation);
        auto family = kernel_take(ode::linear_equation(numbers(coefficients, operation),
            math_argument(forcing), x, math_context()), operation);
        return linear_result(std::move(family), x, x, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_ode_linear_initial_value(const LmValue* context,
    const LmValue* coefficients, const LmValue* forcing, const LmValue* independent,
    const LmValue* point, const LmValue* data) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto scope = assumption_scope(context);
        auto x = checked_symbol(math_argument(independent), operation);
        auto at = math_argument(point);
        auto family = kernel_take(ode::linear_equation(numbers(coefficients, operation),
            math_argument(forcing), x, math_context(), at), operation);
        if (!family) return unsolved();
        return fitted_result(*family, x, std::move(at), numbers(data, operation), lmcas::BindingDomain::Real, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_ode_fit_linear(const LmValue* context, const LmValue* family,
    const LmValue* independent, const LmValue* point, const LmValue* data, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto scope = assumption_scope(context);
        return fitted_result(linear_argument(family, operation), checked_symbol(math_argument(independent), operation),
            math_argument(point), numbers(data, operation), binding_domain(domain, operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_ode_fit_first_integral(const LmValue* context, const LmValue* family,
    const LmValue* independent, const LmValue* dependent, const LmValue* point,
    const LmValue* initial, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto scope = assumption_scope(context);
        return curves_result(kernel_take(ode::fit_initial_conditions(integral_argument(family, operation),
            math_argument(independent), math_argument(dependent), math_argument(point), math_argument(initial),
            math_context(), binding_domain(domain, operation)), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_ode_constant_system(const LmValue* context,
    const LmValue* matrix, const LmValue* independent) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto scope = assumption_scope(context);
        auto x = checked_symbol(math_argument(independent), operation);
        auto family = kernel_take(ode::constant_system(matrix_argument(matrix, operation), x, {}, {}, math_context()), operation);
        if (!family) return unsolved();
        return result_ok(linear_value(std::move(*family), x, x, operation, true));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_ode_constant_system_ivp(const LmValue* context,
    const LmValue* matrix, const LmValue* independent, const LmValue* point, const LmValue* state) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto scope = assumption_scope(context);
        auto x = checked_symbol(math_argument(independent), operation);
        auto family = kernel_take(ode::constant_system(matrix_argument(matrix, operation), x,
            math_argument(point), vector_argument(state, operation), math_context()), operation);
        if (!family) return unsolved();
        return result_ok(linear_value(std::move(*family), x, x, operation, true));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_ode_laplace_initial_value(const LmValue* context,
    const LmValue* coefficients, const LmValue* forcing, const LmValue* independent,
    const LmValue* spectral, const LmValue* point, const LmValue* state) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto scope = assumption_scope(context);
        auto x = checked_symbol(math_argument(independent), operation);
        auto solution = kernel_take(ode::laplace_initial_value(numbers(coefficients, operation), math_argument(forcing),
            x, math_argument(spectral), math_argument(point), vector_argument(state, operation), math_context()), operation);
        if (!solution) return unsolved();
        auto& transform = solution->transform;
        return result_ok(new AdtObj(adt_type::ODESolution, "LaplaceSolution", {
            Value(std::move(transform.value)), conditions_value(transform.conditions), conditions_value(transform.region),
            linear_value(std::move(solution->solution), x, x, operation)}), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_ode_reduce_autonomous(const LmValue* context, const LmValue* rhs,
    const LmValue* independent, const LmValue* dependent, const LmValue* velocity) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto scope = assumption_scope(context);
        return explicit_result(kernel_take(ode::reduce_autonomous(math_argument(rhs), math_argument(independent),
            math_argument(dependent), math_argument(velocity), math_context()), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_ode_reduce_autonomous_ivp(const LmValue* context, const LmValue* rhs,
    const LmValue* independent, const LmValue* dependent, const LmValue* velocity,
    const LmValue* point, const LmValue* data) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto scope = assumption_scope(context);
        return explicit_result(kernel_take(ode::reduce_autonomous(math_argument(rhs), math_argument(independent),
            math_argument(dependent), math_argument(velocity), math_context(), math_argument(point),
            numbers(data, operation)), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_ode_integral_curves(const LmValue* context, const LmValue* m,
    const LmValue* n, const LmValue* independent, const LmValue* dependent, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto scope = assumption_scope(context);
        return curves_result(kernel_take(ode::integral_curves(math_argument(m), math_argument(n),
            math_argument(independent), math_argument(dependent), math_context(), {}, binding_domain(domain, operation)), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_ode_integral_curves_ivp(const LmValue* context, const LmValue* m,
    const LmValue* n, const LmValue* independent, const LmValue* dependent,
    const LmValue* point, const LmValue* initial, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto scope = assumption_scope(context);
        return curves_result(kernel_take(ode::integral_curves(math_argument(m), math_argument(n),
            math_argument(independent), math_argument(dependent), math_context(),
            std::make_pair(math_argument(point), math_argument(initial)), binding_domain(domain, operation)), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_ode_bernoulli(const LmValue* context, const LmValue* p,
    const LmValue* q, LmInt exponent, const LmValue* independent, const LmValue* dependent,
    const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto scope = assumption_scope(context);
        auto x = math_argument(independent), y = math_argument(dependent);
        auto family = kernel_take(ode::bernoulli(math_argument(p), math_argument(q), exponent,
            x, y, math_context(), binding_domain(domain, operation)), operation);
        return implicit_result(std::move(family), x, y, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_ode_integrating_factor(const LmValue* context, const LmValue* m,
    const LmValue* n, const LmValue* independent, const LmValue* dependent, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto scope = assumption_scope(context);
        auto factor = kernel_take(ode::integrating_factor(math_argument(m), math_argument(n),
            math_argument(independent), math_argument(dependent), math_context(), binding_domain(domain, operation)), operation);
        if (!factor) return unsolved();
        return result_ok(new AdtObj(adt_type::ODESolution, "IntegratingFactor", {
            Value(std::move(factor->value)), conditions_value(factor->conditions)}), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_ode_recognize_exact(const LmValue* context, const LmValue* m,
    const LmValue* n, const LmValue* independent, const LmValue* dependent, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto scope = assumption_scope(context);
        auto result = kernel_take(ode::recognize_exact(math_argument(m), math_argument(n),
            math_argument(independent), math_argument(dependent), math_context(), binding_domain(domain, operation)), operation);
        if (!result) return classification_result("unknown", {}, {});
        return classification_result("exact", {}, result->conditions);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_ode_recognize_first_order(const LmValue* context, const StringObj* kind,
    const LmValue* rhs, const LmValue* independent, const LmValue* dependent, const StringObj* domain) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto scope = assumption_scope(context);
        ode::FirstOrderKind strategy;
        if (kind->value() == "separable") strategy = ode::FirstOrderKind::Separable;
        else if (kind->value() == "linear") strategy = ode::FirstOrderKind::Linear;
        else if (kind->value() == "homogeneous") strategy = ode::FirstOrderKind::Homogeneous;
        else if (kind->value() == "bernoulli") strategy = ode::FirstOrderKind::Bernoulli;
        else return result_error(MathErrorCode::InvalidArgument, operation, "unknown first-order ODE form");
        return first_order_result(kernel_take(ode::recognize_first_order(strategy, math_argument(rhs),
            math_argument(independent), math_argument(dependent), math_context(), binding_domain(domain, operation)), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_ode_recognize_higher_order(const LmValue* context, const StringObj* kind,
    const LmValue* coefficients, const LmValue* independent) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto scope = assumption_scope(context);
        ode::HigherOrderKind strategy;
        if (kind->value() == "constant") strategy = ode::HigherOrderKind::ConstantCoefficient;
        else if (kind->value() == "euler") strategy = ode::HigherOrderKind::Euler;
        else return result_error(MathErrorCode::InvalidArgument, operation, "unknown higher-order ODE form");
        return higher_order_result(kernel_take(ode::recognize_higher_order(strategy,
            numbers(coefficients, operation), math_argument(independent), math_context()), operation));
    });
}
