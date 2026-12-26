#include "math_result.hpp"

#include "../bridge/adt_types.hpp"
#include "math_context.hpp"
#include "native_format.hpp"
#include "numeric.hpp"
#include "object/array.hpp"
#include "object/StringObj.hpp"
#include <lmcas/functions.hpp>
#include <lmcas/relations.hpp>
#include <algorithm>

namespace lmx::runtime {
namespace {
namespace type = bridge::adt_type;
namespace ode = lmcas::ode;
using lmcas::semantics::Condition;
using lmcas::semantics::Property;
using lmcas::Expression;

const std::vector<Value>& elements(const Value& value) {
    return static_cast<const ArrayObj*>(value.obj)->values();
}

const std::string& text(const Value& value) {
    return static_cast<const StringObj*>(value.obj)->value();
}

Expression take(lmcas::Outcome<Expression> result) {
    if (!result) throw VmFault(math_error(result.error(), "expression"));
    return std::move(result).value();
}

Expression call(std::string_view name, std::vector<Expression> args) {
    auto function = lmcas::symbolic_function(name, args.size(), math_context());
    if (!function) throw VmFault(math_error(function.error(), "expression"));
    return take(lmcas::apply(function.value(), std::move(args), math_context()));
}

Value system_value(const ode::LinearSolution& solution) {
    const auto& family = solution.family;
    const auto size = family.particular.child_count();
    auto result = std::make_unique<ArrayObj>(size);
    for (size_t i = 0; i < size; ++i) {
        Value value(take(family.particular.child(i)));
        for (size_t j = 0; j < family.basis.size(); ++j)
            value += Value(solution.parameters[j]) * Value(take(family.basis[j].child(i)));
        result->store(static_cast<LmInt>(i), std::move(value));
    }
    return Value(result.release());
}

} // namespace

Value held_call(std::string_view operation, const Value* end, size_t count) {
    operation = operation.substr(operation.find_last_of('.') + 1);
    std::vector<Expression> args;
    for (size_t i = 0; i < count; ++i) {
        const auto& arg = *(end - i - 1);
        if (arg.kind == ValueKind::Math) args.push_back(arg.math_val);
        else if (arg.kind == ValueKind::Obj && arg.obj->get_kind() == ObjectKind::String)
            args.push_back(take(lmcas::symbol(text(arg), math_context())));
        else if (arg.kind == ValueKind::Obj && arg.obj->get_kind() == ObjectKind::Array)
            for (const auto& item : elements(arg)) args.push_back(numeric_expression(item));
    }
    return with_conditions(Value(call(operation, std::move(args))), {}, true);
}

bool is_parameter_condition(const Condition& condition, std::span<const Expression> parameters) {
    return condition.property == Property::Finite && condition.truth && !condition.scope &&
        std::ranges::any_of(parameters, [&](const auto& symbol) {
            return symbol.kind() == lmcas::ExpressionKind::Symbol && lmcas::same_structure(condition.subject, symbol);
        });
}

Value unsolved_ode(Value value) {
    static const auto info = std::make_shared<const MathInfo>(
        MathInfo{{}, true, std::make_shared<MathSource>(UnsolvedOde{}), {}});
    value.math_info = info;
    return value;
}

Value ode_solution_value(ode::SymbolicSolution solution) {
    auto info = std::make_shared<MathInfo>();
    const auto project = [&](Value value, const std::vector<Condition>& conditions) {
        info->conditions = conditions;
        return value;
    };
    const auto scalar = [&]() -> Value {
        if (const auto* linear = std::get_if<ode::LinearSolution>(&solution)) {
            const auto& family = linear->family;
            if (family.extensions.empty()) {
                info->conditions.reserve(family.conditions.size() + linear->parameters.size());
                info->conditions = family.conditions;
                for (const auto& parameter : linear->parameters)
                    info->conditions.push_back({parameter, Property::Finite});
            }
            if (family.particular.kind() == lmcas::ExpressionKind::Vector) return system_value(*linear);
            auto value = Value(family.particular);
            for (size_t i = 0; i < linear->parameters.size(); ++i)
                value += Value(linear->parameters[i]) * Value(family.basis[i]);
            if (family.extensions.empty()) return value;
            std::vector<Expression> alternatives{value.math_val};
            for (const auto& branch : family.extensions) alternatives.push_back(branch.value);
            return Value(call("solutions", std::move(alternatives)));
        }
        if (const auto* item = std::get_if<ode::ExplicitSolution>(&solution))
            return project(Value(item->value), item->conditions);
        if (const auto* factor = std::get_if<ode::IntegratingFactor>(&solution))
            return project(Value(factor->value), factor->conditions);
        if (const auto* conflict = std::get_if<ode::InconsistentInitialData>(&solution))
            return project(Value(call("solutions", {})), conflict->conditions);
        std::vector<Expression> alternatives;
        if (const auto* implicit = std::get_if<ode::ImplicitSolution>(&solution)) {
            const auto& family = implicit->family;
            if (family.equilibria.empty()) {
                info->conditions = family.conditions;
                if (implicit->level.kind() == lmcas::ExpressionKind::Symbol) {
                    info->conditions.push_back({implicit->level, Property::Finite});
                    return Value(family.value);
                }
            }
            auto equation = take(lmcas::relations::relation(lmcas::RelationOp::Equal,
                family.value, implicit->level, math_context()));
            if (family.equilibria.empty()) return Value(std::move(equation));
            alternatives.reserve(1 + family.equilibria.size());
            alternatives.push_back(std::move(equation));
            for (const auto& branch : family.equilibria) alternatives.push_back(branch.value);
        } else if (const auto* branches = std::get_if<std::vector<ode::ExplicitSolution>>(&solution)) {
            if (branches->size() == 1) return project(Value(branches->front().value), branches->front().conditions);
            alternatives.reserve(branches->size());
            for (const auto& branch : *branches) alternatives.push_back(branch.value);
        } else {
            const auto& curves = std::get<std::vector<ode::InitialCurve>>(solution);
            if (curves.size() == 1) return project(Value(curves.front().equation), curves.front().conditions);
            alternatives.reserve(curves.size());
            for (const auto& curve : curves) alternatives.push_back(curve.equation);
        }
        return Value(call("solutions", std::move(alternatives)));
    };
    auto value = scalar();
    info->source = std::make_shared<MathSource>(std::move(solution));
    value.math_info = std::move(info);
    return value;
}

Value series_value(lmcas::analysis::SeriesExpansion series) {
    Value result(take(lmcas::add(series.value, call("O", {series.remainder}), math_context())));
    auto info = std::make_shared<MathInfo>();
    info->source = std::make_shared<MathSource>(SeriesSource{std::move(series.value), std::move(series.remainder)});
    result.math_info = std::move(info);
    return with_conditions(std::move(result), series.conditions);
}

std::string display_math_record(const AdtObj& item) {
    if (item.type_name() == type::Condition) {
        Value value(const_cast<AdtObj&>(item).get());
        return display_condition(as_condition(value, "display"));
    }
    return item.constructor();
}

std::string display_math_source(const Value& value) {
    if (const auto* series = series_source(value)) {
        return display_value(Value(series->value)) + " + O(" + display_value(Value(series->remainder)) + ")";
    } else if (const auto* solution = ode_source(value); solution && value.kind == ValueKind::Math) {
        if (std::holds_alternative<ode::InconsistentInitialData>(*solution)) return "{}";
        std::string out;
        const auto append_conditions = [&](const auto& conditions, const Expression* level = nullptr) {
            bool first = true;
            const auto append = [&](const Condition& premise) {
                out += first ? " | " : ", ";
                out += display_condition(premise);
                first = false;
            };
            for (const auto& condition : conditions) append(condition);
            if (level && level->kind() == lmcas::ExpressionKind::Symbol) append({*level, Property::Finite});
        };
        const auto append = [&](const Expression& expression, const auto& conditions, bool show) {
            if (!out.empty()) out += ", ";
            out += display_value(Value(expression));
            if (show) append_conditions(conditions);
        };
        if (const auto* linear = std::get_if<ode::LinearSolution>(solution)) {
            if (linear->family.extensions.empty()) return value.to_string();
            append(take(value.math_val.child(0)), linear->family.conditions, true);
            for (const auto& branch : linear->family.extensions) append(branch.value, branch.conditions, true);
        } else if (const auto* implicit = std::get_if<ode::ImplicitSolution>(solution)) {
            const auto& family = implicit->family;
            out = display_value(Value(family.value)) + " = " + display_value(Value(implicit->level));
            if (family.equilibria.empty()) return out;
            append_conditions(family.conditions, &implicit->level);
            for (const auto& branch : family.equilibria) append(branch.value, branch.conditions, true);
        } else if (const auto* branches = std::get_if<std::vector<ode::ExplicitSolution>>(solution)) {
            for (const auto& branch : *branches) append(branch.value, branch.conditions, branches->size() > 1);
        } else if (const auto* curves = std::get_if<std::vector<ode::InitialCurve>>(solution)) {
            for (const auto& curve : *curves) append(curve.equation, curve.conditions, curves->size() > 1);
        } else return value.to_string();
        return "{" + out + "}";
    }
    if (value.kind != ValueKind::Math) {
        auto plain = value;
        plain.math_info.reset();
        return display_value(plain);
    }
    return value.to_string();
}

} // namespace lmx::runtime
