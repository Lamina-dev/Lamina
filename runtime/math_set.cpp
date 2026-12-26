#include "math_set.hpp"
#include "error.hpp"
#include "math_context.hpp"
#include "native_format.hpp"
#include "numeric.hpp"
#include <algorithm>
#include <cctype>
#include <limits>
#include <lmcas/collections.hpp>
#include <lmcas/relations.hpp>

namespace lmx::runtime {
namespace {
using lmcas::Expression;
using Kind = lmcas::ExpressionKind;
using lmcas::semantics::Condition;
using Point = lmcas::solve::SolutionPoint;
using lmcas::semantics::Verdict;

template<class T>
T take(lmcas::Outcome<T> result, const char* operation) {
    if (!result) throw VmFault(math_error(result.error(), operation));
    return std::move(result).value();
}

[[noreturn]] void unresolved(const char* operation) {
    throw VmFault({MathErrorCode::Inconclusive, operation, "set relation is unresolved"});
}

lmcas::solve::SolutionSet solution_set(const Value& value) {
    return {value.math_val, value.math_info ? value.math_info->solutions : nullptr};
}

std::string endpoint(const Expression& value) {
    if (const auto number = value.number_properties(); number && !number->finite)
        return number->signbit ? "-∞" : "+∞";
    return display_value(Value(value));
}

std::size_t token_position(std::string_view text, std::string_view token, std::size_t pos = 0) {
    const auto identifier = [](unsigned char ch) { return std::isalnum(ch) || ch == '_'; };
    while ((pos = text.find(token, pos)) != std::string_view::npos) {
        const auto end = pos + token.size();
        if ((!pos || !identifier(text[pos - 1])) && (end == text.size() || !identifier(text[end]))) break;
        pos = end;
    }
    return pos;
}

void replace_token(std::string& text, std::string_view token, std::string_view replacement) {
    if (token_position(text, replacement) != std::string_view::npos) return;
    for (std::size_t pos = 0; (pos = token_position(text, token, pos)) != std::string_view::npos;) {
        text.replace(pos, token.size(), replacement);
        pos += replacement.size();
    }
}

std::string family_text(const lmcas::solve::RealSolutionFamily& family) {
    auto body = display_value(Value(family.value));
    if (family.value.kind() == Kind::Multiply && body.starts_with('(') && body.ends_with(')'))
        body = body.substr(1, body.size() - 2);
    std::string text = "{" + body;
    bool first = true;
    for (const auto& parameter : family.integer_parameters) {
        text += first ? " | " : ", ";
        text += parameter.symbol_name();
        text += " ∈ Z";
        first = false;
    }
    for (const auto& condition : family.conditions) {
        text += first ? " | " : ", ";
        text += display_condition(condition);
        first = false;
    }
    text += '}';
    replace_token(text, "acos(-1)", "pi");
    if (family.integer_parameters.size() == 1 && family.integer_parameters.front().symbol_name() == "k_local")
        replace_token(text, "k_local", "k");
    return text;
}
}

Value solution_value(lmcas::solve::SolutionSet set, std::vector<Condition> conditions, bool unevaluated) {
    if (set.data && set.data->system) unevaluated = set.data->system->families.empty();
    if (set.data && set.data->preimage) unevaluated = set.data->families.empty() && set.data->branches.empty();
    Value value(std::move(set.value));
    if (!set.data && conditions.empty() && !unevaluated) return value;
    auto info = std::make_shared<MathInfo>();
    info->conditions = std::move(conditions);
    info->unevaluated = unevaluated;
    info->solutions = std::move(set.data);
    value.math_info = std::move(info);
    return value;
}

const SolutionData* solution_data(const Value& set) {
    return set.math_info ? set.math_info->solutions.get() : nullptr;
}

const Point* solution_point(const Value& set, const Expression& value) {
    return lmcas::solve::solution_point(solution_data(set), value);
}

bool same_solution_structure(const Value& left, const Value& right) {
    return lmcas::solve::same_solution_data(solution_data(left), solution_data(right));
}

Value math_finite_set(std::span<const Value> elements, const char* operation) {
    if (elements.size() > math_context().budget().max_output_nodes)
        throw VmFault({MathErrorCode::ResourceLimit, operation, "set exceeds the execution budget"});
    std::vector<Expression> values;
    std::vector<Point> points;
    values.reserve(elements.size());
    const std::vector<Condition> unconditional;
    for (const auto& element : elements) {
        auto item = numeric_expression(element);
        const auto& guards = element.math_info ? element.math_info->conditions : unconditional;
        if ((!guards.empty() || !points.empty()) && std::any_of(values.begin(), values.end(),
                [&](const auto& other) { return lmcas::same_structure(item, other); })) {
            const auto point = std::find_if(points.begin(), points.end(),
                [&](const auto& p) { return lmcas::same_structure(p.value, item); });
            if (point == points.end()) continue;
            if (!take(lmcas::solve::unite_guards(point->conditions, guards, math_context()), operation))
                unresolved(operation);
            if (point->conditions.empty()) points.erase(point);
            continue;
        }
        if (!guards.empty()) points.push_back({item, 1, guards});
        values.push_back(std::move(item));
    }
    return finite_solutions(std::move(values), std::move(points), {}, operation);
}

Value root_multiplicity(const Value& set, const Value& member) {
    const auto answer = take(lmcas::solve::root_order(solution_set(set), numeric_expression(member),
        math_context()), "multiplicity");
    if (!answer) unresolved("multiplicity");
    const auto order = answer->multiplicity;
    if (order > static_cast<std::size_t>(std::numeric_limits<LmInt>::max()))
        throw VmFault({MathErrorCode::NumericalRange, "multiplicity", "root multiplicity out of range"});
    auto result = with_conditions(Value(static_cast<LmInt>(order)), answer->conditions);
    return inherit_math_info(std::move(result), set, member);
}

Value finite_solutions(std::vector<Expression> values, std::vector<Point> points,
    std::vector<Condition> conditions, const char* operation) {
    auto set = take(lmcas::collections::finite_set(std::move(values), math_context()), operation);
    std::shared_ptr<SolutionData> data;
    if (!points.empty()) {
        data = std::make_shared<SolutionData>();
        data->points = std::move(points);
    }
    return solution_value({std::move(set), std::move(data)}, std::move(conditions));
}

Value predicate_set(Expression variable, Expression domain, Expression predicate, SolutionData data,
    std::vector<Condition> conditions, const char* operation) {
    auto set = take(lmcas::set_builder(variable, std::move(domain), predicate, math_context()), operation);
    // Binding promotes the kernel symbol to Value. The user-facing predicate
    // retains the original scalar symbol so substitution by that symbol works.
    data.preimage.emplace(std::move(variable), std::move(predicate));
    const bool unevaluated = data.branches.empty() && data.families.empty();
    return solution_value({std::move(set), std::make_shared<SolutionData>(std::move(data))},
                          std::move(conditions), unevaluated);
}

Value math_membership(const Value& set, const Value& member, bool negate) {
    auto predicate = take(lmcas::solve::membership(solution_set(set), numeric_expression(member),
        math_context()), "membership");
    if (!predicate) unresolved("membership");
    if (negate) *predicate = take(lmcas::relations::logical_not(std::move(*predicate), math_context()), "membership");
    return inherit_math_info(Value(std::move(*predicate)), set, member);
}

Verdict math_set_equivalence(const Value& left, const Value& right) {
    return take(lmcas::solve::equivalent(solution_set(left), solution_set(right), math_context()), "set equality");
}

Value math_set_equal(const Value& left, const Value& right, bool negate) {
    auto predicate = take(lmcas::solve::set_equality(solution_set(left), solution_set(right), negate,
        math_context()), "set equality");
    if (!predicate) unresolved("set equality");
    return inherit_math_info(Value(std::move(*predicate)), left, right);
}

Value math_set_operation(Opcode::Opcode op, const Value& left, const Value& right) {
    using lmcas::solve::SetOperation;
    const auto a = solution_set(left), b = solution_set(right);
    if (op == Opcode::SetSubset) {
        const auto verdict = take(lmcas::solve::subset(a, b, math_context()), "subset");
        if (verdict == Verdict::Undetermined) unresolved("subset");
        return inherit_math_info(Value(verdict == Verdict::Proven), left, right);
    }
    const auto operation = op == Opcode::SetUnion ? SetOperation::Union :
        op == Opcode::SetIntersection ? SetOperation::Intersection :
        op == Opcode::SetDifference ? SetOperation::Difference : SetOperation::SymmetricDifference;
    auto set = take(lmcas::solve::set_operation(operation, a, b, math_context()), "set operation");
    if (!set) unresolved("set operation");
    auto result = solution_value(std::move(*set));
    if (left.math_info) result = with_conditions(std::move(result), left.math_info->conditions);
    if (right.math_info) result = with_conditions(std::move(result), right.math_info->conditions);
    return result;
}

std::string display_math_set(const Value& value) {
    const auto& set = value.math_val;
    const auto* data = solution_data(value);
    std::string text;
    if (data && data->system) {
        const auto& system = *data->system;
        const auto domain = display_math_set(Value(system.domain));
        for (const auto& family : system.families) {
            if (!text.empty()) text += " ∪ ";
            text += "{" + display_value(Value(family.value));
            for (const auto& parameter : family.parameters)
                text += " | " + std::string(parameter.symbol_name()) + " ∈ " + domain;
            for (const auto& fact : family.conditions) text += " | " + display_condition(fact);
            text += '}';
        }
        if (!text.empty()) return text;
        text = "{(";
        for (const auto& variable : system.variables) {
            if (text.size() > 2) text += ", ";
            text += variable.symbol_name();
        }
        text += ") ∈ " + domain + "^" + std::to_string(system.variables.size()) + " | ";
        text += display_value(Value(system.predicate));
        for (const auto& fact : data->restrictions) text += " and " + display_condition(fact);
        return text + '}';
    }
    if (data && !data->families.empty()) {
        for (const auto& family : data->families) {
            if (!text.empty()) text += " ∪ ";
            text += family_text(family);
        }
        return text;
    }
    if (data && !data->branches.empty()) {
        for (const auto& branch : data->branches) {
            if (!text.empty()) text += "; ";
            if (!data->restrictions.empty()) {
                text += "{" + std::string(data->preimage->variable.symbol_name()) + " ∈ " +
                    display_value(Value(branch.intervals));
                for (const auto& fact : data->restrictions) text += " | " + display_condition(fact);
                text += '}';
                for (const auto& fact : branch.conditions) text += " where " + display_condition(fact);
            } else text += display_value(with_conditions(Value(branch.intervals), branch.conditions));
        }
        return text;
    }
    const auto child = [&](std::size_t index) { return take(set.child(index), "display"); };
    switch (set.kind()) {
    case Kind::FiniteSet:
        text = "{";
        for (std::size_t i = 0; i < set.child_count(); ++i) {
            if (i) text += ", ";
            auto item = child(i);
            const auto* point = solution_point(value, item);
            text += display_value(point ? with_conditions(Value(item), point->conditions) : Value(item));
        }
        return text + '}';
    case Kind::Interval: {
        const auto closure = *set.interval_closure();
        return (closure.lower_closed ? "[" : "(") + endpoint(child(0)) + ", " + endpoint(child(1)) +
            (closure.upper_closed ? "]" : ")");
    }
    case Kind::IntervalUnion:
        for (std::size_t i = 0; i < set.child_count(); ++i) {
            if (i) text += " ∪ ";
            text += display_math_set(Value(child(i)));
        }
        return text.empty() ? "{}" : text;
    case Kind::NumberDomain:
        switch (*set.number_domain()) {
        case lmcas::NumberDomain::Integers: return "Z";
        case lmcas::NumberDomain::Rationals: return "Q";
        case lmcas::NumberDomain::Reals: return "R";
        case lmcas::NumberDomain::Complexes: return "C";
        case lmcas::NumberDomain::Expressions: return "Expr";
        case lmcas::NumberDomain::NumericExpressions: return "num";
        }
        break;
    case Kind::SetBuilder:
        text = "{";
        text += data && data->preimage ? data->preimage->variable.symbol_name() : set.binding_scope()->variable;
        text += " ∈ " + display_math_set(Value(child(1))) + " | ";
        text += display_value(Value(data && data->preimage ? data->preimage->predicate : child(0)));
        if (data) for (const auto& fact : data->restrictions) text += " and " + display_condition(fact);
        return text + '}';
    default: break;
    }
    return value.to_string();
}

}
