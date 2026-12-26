#include "runtime/builtin.hpp"
#include "bridge/value.hpp"
#include "bridge/result.hpp"
#include "bridge/conversions.hpp"
#include "runtime/math_set.hpp"
#include <lmcas/collections.hpp>
#include <lmcas/relations.hpp>
#include <lmcas/sets.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;

namespace {
namespace Opcode = lmx::runtime::Opcode;

Value finite_set(const Value* value, const char* operation) {
    return lmx::runtime::math_finite_set(checked_object<ArrayObj>(value)->values(), operation);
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

Value set_array(const lmcas::Expression& set, const char* operation, const Value& source) {
    auto result = make_owned_object<ArrayObj>(set.child_count());
    for (std::size_t i = 0; i < set.child_count(); ++i) {
        Value item(kernel_take(set.child(i), operation));
        if (source.math_info) {
            if (const auto* point = lmx::runtime::solution_point(source, item.math_val))
                item = with_conditions(std::move(item), point->conditions);
            item = with_conditions(std::move(item), source.math_info->conditions);
        }
        result->store(static_cast<LmInt>(i), std::move(item));
    }
    return take_object_value(std::move(result), ValueKind::Obj);
}

Value array_operation(Opcode::Opcode op, const Value* lhs, const Value* rhs, const char* operation) {
    auto result = math_set_operation(op, finite_set(lhs, operation), finite_set(rhs, operation));
    return set_array(result.math_val, operation, result);
}

lmcas::Expression enumerate(lmcas::Expression set, const char* operation) {
    using Kind = lmcas::ExpressionKind;
    if (set.kind() == Kind::FiniteSet) return set;
    if (set.kind() == Kind::SetBuilder && kernel_take(set.child(1), operation).kind() != Kind::FiniteSet)
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "set cannot be enumerated"});
    auto normalized = kernel_take(lmcas::sets::normalize(std::move(set), math_context()), operation);
    if (normalized && normalized->kind() == Kind::FiniteSet) return std::move(*normalized);
    if (!normalized || normalized->kind() != Kind::IntervalUnion)
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "set cannot be enumerated"});
    std::vector<lmcas::Expression> elements;
    elements.reserve(normalized->child_count());
    for (std::size_t i = 0; i < normalized->child_count(); ++i) {
        auto interval = kernel_take(normalized->child(i), operation);
        auto lower = kernel_take(interval.child(0), operation);
        auto upper = kernel_take(interval.child(1), operation);
        if (!lmcas::same_structure(lower, upper)) {
            auto equal = kernel_take(lmcas::relations::relation(lmcas::RelationOp::Equal,
                lower, upper, math_context()), operation);
            if (!proof_bool(kernel_take(lmcas::relations::truth(std::move(equal), math_context()), operation), operation))
                throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "set is not finite"});
        }
        elements.push_back(std::move(lower));
    }
    return kernel_take(lmcas::collections::finite_set(std::move(elements), math_context()), operation);
}
}

namespace lmx::runtime::builtins {
Value cas_cas_set_contains(BuiltinArgs args) {
    const auto* set = &args[0];
    const auto* element = &args[1];
    auto predicate = math_membership(finite_set(set, "set_contains"), *element, false);
    return Value(lmx::runtime::condition_value(predicate));
}

Value cas_cas_set_subset(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    return math_set_operation(Opcode::SetSubset, finite_set(lhs, "set_subset"), finite_set(rhs, "set_subset"));
}

Value cas_cas_set_union(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    return array_operation(Opcode::SetUnion, lhs, rhs, "set_union");
}

Value cas_cas_set_intersection(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    return array_operation(Opcode::SetIntersection, lhs, rhs, "set_intersection");
}

Value cas_cas_set_difference(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    return array_operation(Opcode::SetDifference, lhs, rhs, "set_difference");
}

Value cas_cas_set_symmetric_difference(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    return array_operation(Opcode::SetSymmetricDifference, lhs, rhs, "set_symmetric_difference");
}

Value cas_cas_set_to_array(BuiltinArgs args) {
    const auto* set = &args[0];
    const char* operation = "set_to_array";
    const auto& value = *set;
    return set_array(enumerate(math_argument(set), operation), operation, value);
}

Value cas_cas_multiplicity(BuiltinArgs args) {
    const auto* set = &args[0];
    const auto* root = &args[1];
    return root_multiplicity(*set, *root);
}

Value cas_cas_set_predicate(BuiltinArgs args) {
    const auto* set = &args[0];
    const char* operation = "set_predicate";
    const auto& value = *set;
    const auto* data = lmx::runtime::solution_data(value);
    if (data && data->system) {
        const auto& system = *data->system;
        return lmx::runtime::tuple_value({expressions_value(system.variables), Value(system.domain),
            with_conditions(Value(system.predicate), data->restrictions), expressions_value(system.parameters)});
    }
    if (!data || !data->preimage)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "expected a predicate solution set"});
    return lmx::runtime::tuple_value({Value(data->preimage->variable),
        Value(kernel_take(value.math_val.child(1), operation)),
        with_conditions(Value(data->preimage->predicate), data->restrictions)});
}

Value cas_cas_families(BuiltinArgs args) {
    const auto* set = &args[0];
    const auto& value = *set;
    const auto* data = lmx::runtime::solution_data(value);
    if (data && data->system) {
        const auto& system = *data->system;
        using Property = lmcas::semantics::Property;
        const auto property = system.domain.number_domain() == lmcas::NumberDomain::Integers ? Property::Integer :
            system.domain.number_domain() == lmcas::NumberDomain::Reals ? Property::Real : Property::Complex;
        auto result = make_owned_object<ArrayObj>(system.families.size());
        LmInt index = 0;
        for (const auto& family : system.families) {
            auto formula = with_conditions(Value(family.value), family.conditions);
            for (const auto& parameter : family.parameters)
                formula = with_conditions(std::move(formula), {{parameter, property}});
            result->store(index++, tuple_value({with_conditions(std::move(formula), value.math_info->conditions),
                expressions_value(family.parameters), conditions_value(family.conditions)}));
        }
        return take_object_value(std::move(result));
    }
    auto result = make_owned_object<ArrayObj>(data ? data->families.size() : 0);
    if (data) {
        LmInt index = 0;
        for (const auto& family : data->families) {
            auto formula = with_conditions(Value(family.value), family.conditions);
            for (const auto& parameter : family.integer_parameters)
                formula = with_conditions(std::move(formula), {{parameter, lmcas::semantics::Property::Integer}});
            formula = with_conditions(std::move(formula), value.math_info->conditions);
            result->store(index++, lmx::runtime::tuple_value({std::move(formula),
                expressions_value(family.integer_parameters), conditions_value(family.conditions)}));
        }
    }
    return Value(result.release(), ValueKind::Obj);
}

Value cas_cas_branches(BuiltinArgs args) {
    const auto* set = &args[0];
    const auto& value = *set;
    const auto* data = lmx::runtime::solution_data(value);
    auto result = make_owned_object<ArrayObj>(data && !data->branches.empty() ? data->branches.size() : 1);
    if (data && !data->branches.empty()) {
        LmInt index = 0;
        for (const auto& branch : data->branches) {
            auto item = with_conditions(Value(branch.intervals), branch.conditions);
            if (!data->restrictions.empty()) {
                lmx::runtime::SolutionData restricted;
                restricted.restrictions = data->restrictions;
                item = lmx::runtime::predicate_set(data->preimage->variable, branch.intervals,
                    data->preimage->predicate, std::move(restricted), branch.conditions, "branches");
            }
            result->store(index++, with_conditions(std::move(item), value.math_info->conditions));
        }
    } else {
        result->store(0, value);
    }
    return Value(result.release(), ValueKind::Obj);
}

Value cas_cas_domain_contains(BuiltinArgs args) {
    const auto* domain = checked_object<StringObj>(&args[0]);
    const auto* element = &args[1];
    return Value(proof_bool(kernel_take(lmcas::sets::contains(number_domain(domain, "domain_contains"), math_argument(element), math_context()), "domain_contains"), "domain_contains"));
}

Value cas_cas_domain_subset(BuiltinArgs args) {
    const auto* lhs = checked_object<StringObj>(&args[0]);
    const auto* rhs = checked_object<StringObj>(&args[1]);
    return Value(proof_bool(kernel_take(lmcas::sets::subset(number_domain(lhs, "domain_subset"), number_domain(rhs, "domain_subset"), math_context()), "domain_subset"), "domain_subset"));
}

Value cas_cas_set_subset_domain(BuiltinArgs args) {
    const auto* set = &args[0];
    const auto* domain = checked_object<StringObj>(&args[1]);
    return math_set_operation(Opcode::SetSubset, finite_set(set, "set_subset_domain"),
        Value(number_domain(domain, "set_subset_domain")));
}
} // namespace lmx::runtime::builtins
