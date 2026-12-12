#include "bridge/cas/solutions.hpp"
#include "bridge/conversions.hpp"
#include "runtime/object/assumptions.hpp"
#include <algorithm>
#include <lmcas/collections.hpp>
#include <lmcas/sets.hpp>
#include <lmcas/relations.hpp>
#include <lmcas/rules.hpp>
#include <lmcas/solve.hpp>
#include <lmcas/transcendental.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;

namespace {
Value solution(const char* type, const char* constructor, std::vector<Value> fields = {}) {
    return take_object_value(make_owned_object<AdtObj>(type, constructor, std::move(fields)), ValueKind::Obj);
}

AdtObj* finite_result(std::vector<lmcas::Expression> roots, const char* operation) {
    return result_ok(Value(kernel_take(lmcas::collections::finite_set(std::move(roots), math_context()), operation)));
}

AdtObj* empty_result(const std::vector<lmcas::semantics::Condition>& conditions,
    bool structured, const char* operation) {
    if (structured)
        return result_ok(solution(adt_type::SolutionSet, "Empty", {conditions_value(conditions)}));
    require_conditions(conditions, operation);
    return finite_result({}, operation);
}

AdtObj* conditional_result(lmcas::Expression expression, lmcas::Expression variable,
    lmcas::NumberDomain domain, const std::vector<lmcas::semantics::Condition>& conditions,
    bool structured, const char* operation, std::optional<lmcas::Expression> region = {}) {
    if (!structured) return result_error(MathErrorCode::Inconclusive, operation, "solution set is unresolved");
    if (expression.relation_op() != lmcas::RelationOp::Equal)
        expression = kernel_take(lmcas::relations::relation(lmcas::RelationOp::Equal,
            std::move(expression), kernel_take(lmcas::integer(0, math_context()), operation),
            math_context()), operation);
    return result_ok(solution(adt_type::SolutionSet, "Conditional", {
        solution(adt_type::ConditionSet, "ConditionSet", {
            Value(std::move(variable)),
            Value(region ? std::move(*region) : kernel_take(lmcas::sets::number_domain(domain, math_context()), operation)),
            Value(std::move(expression)), conditions_value(conditions)})}));
}

AdtObj* universal_result(lmcas::Expression expression, lmcas::Expression variable, lmcas::NumberDomain domain,
    std::vector<lmcas::semantics::Condition> conditions, const std::vector<lmcas::semantics::Condition>& restrictions,
    bool structured, const char* operation) {
    if (!structured) return result_error(MathErrorCode::Inconclusive, operation, "solution set is not finite");
    if (!restrictions.empty()) {
        conditions.insert(conditions.end(), restrictions.begin(), restrictions.end());
        return conditional_result(std::move(expression), std::move(variable), domain, conditions, true, operation);
    }
    return result_ok(solution(adt_type::SolutionSet, "Universal", {
        Value(kernel_take(lmcas::sets::number_domain(domain, math_context()), operation)), conditions_value(conditions)}));
}
}

namespace lmx::bridge::cas {
AdtObj* solve(lmcas::Expression expression, lmcas::Expression variable,
    bool equality, bool structured, const char* operation) {
    variable = checked_symbol(std::move(variable), operation);
    if (equality && expression.relation_op() != lmcas::RelationOp::Equal)
        return result_error(MathErrorCode::InvalidArgument, operation, "solve requires an equality relation");
    const bool real = lmx::runtime::numeric_verdict(kernel_take(lmcas::semantics::query(
        variable, lmcas::semantics::Property::Real, math_context()), operation), operation)
        == lmcas::semantics::Verdict::Proven;
    const auto domain = real ? lmcas::NumberDomain::Reals : lmcas::NumberDomain::Complexes;
    std::vector<lmcas::semantics::Condition> restrictions;
    if (const auto* assumptions = math_context().assumptions(); assumptions && !assumptions->facts().empty()) {
        const auto depends = [&](const lmcas::Expression& subject) {
            for (const auto& symbol : kernel_take(lmcas::free_variables(subject, math_context()), operation))
                if (lmcas::same_structure(symbol, variable)) return true;
            return false;
        };
        const auto base = kernel_take(lmcas::Assumptions::empty(math_context()), operation);
        const auto implied = kernel_take(base->with_facts({{variable, real ? lmcas::semantics::Property::Real :
            lmcas::semantics::Property::Complex}}, math_context()), operation);
        for (const auto& fact : assumptions->facts()) {
            if (std::any_of(implied->facts().begin(), implied->facts().end(), [&](const auto& item) {
                    return lmcas::semantics::same_structure(fact, item);
                })) continue;
            if (((!fact.scope || !lmcas::same_structure(fact.scope->variable, variable)) && depends(fact.subject)) ||
                (fact.scope && depends(fact.scope->interval)))
                restrictions.push_back(fact);
        }
    }
    const auto constrain = [&](const lmcas::Expression& value,
        std::vector<lmcas::semantics::Condition>& conditions) {
        if (restrictions.empty()) return true;
        const auto replacement = kernel_take(lmcas::rule(variable, value, math_context()), operation);
        for (const auto& fact : restrictions) {
            auto condition = kernel_take(lmcas::semantics::substitute(fact, replacement, math_context()), operation);
            const auto verdict = lmx::runtime::numeric_verdict(
                kernel_take(lmcas::semantics::query(condition, math_context()), operation), operation);
            if (verdict == lmcas::semantics::Verdict::Disproven) return false;
            if (verdict == lmcas::semantics::Verdict::Undetermined)
                conditions.push_back(std::move(condition));
        }
        return true;
    };
    auto polynomial = expression;
    if (expression.relation_op() == lmcas::RelationOp::Equal)
        polynomial = kernel_take(lmcas::subtract(kernel_take(expression.child(0), operation),
            kernel_take(expression.child(1), operation), math_context()), operation);
    auto roots = kernel_take(lmcas::solve::polynomial(polynomial, variable,
        real ? lmcas::solve::RootDomain::Real : lmcas::solve::RootDomain::Complex, math_context()), operation);
    if (roots) {
        if (auto* finite = std::get_if<lmcas::solve::FinitePolynomialSolutions>(&*roots)) {
            if (!structured) {
                require_conditions(finite->conditions, operation);
                std::vector<lmcas::Expression> values;
                values.reserve(finite->roots.size());
                for (auto& root : finite->roots) {
                    std::vector<lmcas::semantics::Condition> conditions;
                    if (!constrain(root.value, conditions)) continue;
                    require_conditions(conditions, operation);
                    values.push_back(std::move(root.value));
                }
                return finite_result(std::move(values), operation);
            }
            auto values = make_owned_object<ArrayObj>();
            for (auto& root : finite->roots) {
                std::vector<lmcas::semantics::Condition> conditions;
                if (!constrain(root.value, conditions)) continue;
                values->append(solution(adt_type::FiniteSolution, "FiniteSolution", {
                    Value(std::move(root.value)), Value(static_cast<LmInt>(root.multiplicity)), conditions_value(conditions)}));
            }
            if (values->len() == 0) return empty_result(finite->conditions, true, operation);
            return result_ok(solution(adt_type::SolutionSet, "Finite", {
                take_object_value(std::move(values)), conditions_value(finite->conditions)}));
        }
        if (auto* all = std::get_if<lmcas::solve::AllPolynomialSolutions>(&*roots))
            return universal_result(std::move(expression), std::move(variable), domain, std::move(all->conditions),
                restrictions, structured, operation);
        return empty_result(std::get<lmcas::solve::NoPolynomialSolutions>(*roots).conditions, structured, operation);
    }
    if (!real)
        return conditional_result(expression, variable, domain, restrictions, structured, operation);
    auto result = kernel_take(lmcas::solve::transcendental(expression, variable, math_context()), operation);
    if (auto* families = std::get_if<lmcas::solve::RealSolutionFamilies>(&result)) {
        families->values.erase(std::remove_if(families->values.begin(), families->values.end(),
            [&](auto& family) { return !constrain(family.value, family.conditions); }), families->values.end());
        if (families->values.empty())
            return empty_result({}, structured, operation);
        if (!structured) {
            std::vector<lmcas::Expression> values;
            values.reserve(families->values.size());
            for (auto& family : families->values) {
                if (!family.integer_parameters.empty())
                    return result_error(MathErrorCode::Inconclusive, operation, "solution set is not finite");
                require_conditions(family.conditions, operation);
                values.push_back(std::move(family.value));
            }
            return finite_result(std::move(values), operation);
        }
        bool parametric = false;
        for (const auto& family : families->values)
            parametric = parametric || !family.integer_parameters.empty();
        auto values = make_owned_object<ArrayObj>();
        for (auto& family : families->values) {
            if (parametric)
                values->append(solution(adt_type::ParametricSolution, "ParametricSolution", {
                    Value(std::move(family.value)), expressions_value(family.integer_parameters), conditions_value(family.conditions)}));
            else
                values->append(solution(adt_type::FiniteSolution, "FiniteSolution", {
                    Value(std::move(family.value)), Value(LmInt{1}), conditions_value(family.conditions)}));
        }
        if (parametric)
            return result_ok(solution(adt_type::SolutionSet, "Parametric", {take_object_value(std::move(values))}));
        return result_ok(solution(adt_type::SolutionSet, "Finite", {
            take_object_value(std::move(values)), conditions_value({})}));
    }
    if (auto* preimage = std::get_if<lmcas::solve::RealPreimage>(&result))
        return conditional_result(std::move(preimage->predicate), std::move(preimage->variable),
            domain, restrictions, structured, operation);
    if (auto* all = std::get_if<lmcas::solve::AllRealSolutions>(&result))
        return universal_result(std::move(expression), std::move(variable), domain, std::move(all->conditions),
            restrictions, structured, operation);
    if (auto* interval = std::get_if<lmcas::solve::IntervalCase>(&result)) {
        if (!structured) return result_error(MathErrorCode::Inconclusive, operation, "solution set is not finite");
        if (!restrictions.empty()) {
            interval->conditions.insert(interval->conditions.end(), restrictions.begin(), restrictions.end());
            return conditional_result(std::move(expression), std::move(variable), domain, interval->conditions,
                true, operation, std::move(interval->intervals));
        }
        return result_ok(solution(adt_type::SolutionSet, "Interval", {
            Value(std::move(interval->intervals)), conditions_value(interval->conditions)}));
    }
    return empty_result(std::get<lmcas::solve::NoRealSolutions>(result).conditions, structured, operation);
}
}

extern "C" LM_API LmValue* lmx_kernel_cas_solve_by_name(const LmValue* expression, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return cas::solve(math_argument(expression), kernel_take(lmcas::symbol(variable->value(), math_context()), operation), true, false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_solve_by_symbol(const LmValue* expression, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return cas::solve(math_argument(expression), math_argument(variable), true, false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_roots_by_name(const LmValue* expression, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return cas::solve(math_argument(expression), kernel_take(lmcas::symbol(variable->value(), math_context()), operation), false, false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_roots_by_symbol(const LmValue* expression, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return cas::solve(math_argument(expression), math_argument(variable), false, false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_solve_set_by_name(const LmValue* expression, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return cas::solve(math_argument(expression), kernel_take(lmcas::symbol(variable->value(), math_context()), operation), true, true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_solve_set_by_symbol(const LmValue* expression, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return cas::solve(math_argument(expression), math_argument(variable), true, true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_solve_set_with_assumptions_by_name(
    const LmValue* context, const LmValue* expression, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* assumptions = checked_object<lmx::runtime::AssumptionsObj>(context);
        lmx::runtime::MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return cas::solve(math_argument(expression), kernel_take(lmcas::symbol(variable->value(), math_context()), operation),
            true, true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_solve_set_with_assumptions_by_symbol(
    const LmValue* context, const LmValue* expression, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* assumptions = checked_object<lmx::runtime::AssumptionsObj>(context);
        lmx::runtime::MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return cas::solve(math_argument(expression), math_argument(variable), true, true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_roots_set_by_name(const LmValue* expression, const StringObj* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return cas::solve(math_argument(expression), kernel_take(lmcas::symbol(variable->value(), math_context()), operation), false, true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_roots_set_by_symbol(const LmValue* expression, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return cas::solve(math_argument(expression), math_argument(variable), false, true, operation);
    });
}
