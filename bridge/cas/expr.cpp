#include "bridge/value.hpp"
#include "runtime/builtin.hpp"
#include "bridge/result.hpp"
#include "bridge/conversions.hpp"
#include "bridge/cas/conditions.hpp"
#include "runtime/math_context.hpp"
#include "runtime/math_result.hpp"
#include "runtime/math_set.hpp"
#include "runtime/numeric.hpp"
#include "runtime/object/assumptions.hpp"
#include "runtime/object/rule.hpp"
#include <lmcas/text.hpp>
#include <algorithm>
#include <lmcas/functions.hpp>
#include <lmcas/rules.hpp>
#include <charconv>
#include <limits>

using namespace lmx::bridge;
using lmx::runtime::AssumptionsObj;
using lmx::runtime::MathScope;
using lmx::runtime::math_context;
namespace ode = lmcas::ode;

namespace {
Value symbolic_function(const StringObj* name, LmInt arity, const char* operation) {
    if (arity < 0 || static_cast<std::uint64_t>(arity) > std::numeric_limits<std::size_t>::max())
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "invalid symbolic function arity"});
    auto function = kernel_take(lmcas::symbolic_function(name->value(),
        static_cast<std::size_t>(arity), math_context()), operation);
    return take_object_value(make_owned_object<lmx::runtime::SymbolicFunctionObj>(
        std::move(function)), ValueKind::Obj);
}

const lmcas::Rule& saved_rule(const Value& value, const char* operation) {
    if (value.kind != ValueKind::Rule || !value.obj ||
        value.obj->get_kind() != lmx::runtime::ObjectKind::Rule)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "expected replacement rule"});
    return static_cast<const lmx::runtime::RuleObj*>(value.obj)->rule();
}

lmcas::Expression parse_text(const StringObj* source, const char* operation) {
    auto parsed = lmcas::parse(source->value(), math_context());
    if (!parsed && parsed.error().code == lmcas::ErrorCode::InvalidArgument) {
        auto error = lmx::runtime::math_error(parsed.error(), operation);
        error.code = MathErrorCode::ParseError;
        throw lmx::runtime::VmFault(std::move(error));
    }
    return kernel_take(std::move(parsed), operation);
}

Value parsed_value(lmcas::Expression expression, lmcas::ShapeKind expected,
    const char* operation, bool interval = false) {
    if (expected == lmcas::ShapeKind::Scalar) {
        auto value = Value(std::move(expression));
        lmx::runtime::require_numeric_constraint(value, lmx::runtime::NumericConstraint::Any);
        return value;
    }
    const auto shape = expression.shape();
    if (!shape)
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "parsed value shape is unresolved"});
    if (shape->kind != expected || (expected == lmcas::ShapeKind::Set &&
        (expression.kind() == lmcas::ExpressionKind::Interval) != interval))
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "parsed value has the wrong mathematical shape"});
    return Value(std::move(expression));
}

// Plain expressions retain the kernel graph encoding. A condition is not a
// hypothesis: frame its graphs separately, without closing an assumptions set.
constexpr std::string_view math_header = "LMX-MATH/1;";

std::string encode_value(const Value& value, const char* operation) {
    const auto& info = value.math_info;
    const auto* series = lmx::runtime::series_source(value);
    const auto* solution = lmx::runtime::ode_source(value);
    const auto* data = lmx::runtime::solution_data(value);
    if (!info || (!info->unevaluated && info->conditions.empty() && !data && !series && !solution))
        return kernel_take(lmcas::encode(lmx::runtime::numeric_expression(value), math_context()), operation);

    std::string output(math_header);
    const auto frame = [&](std::string_view bytes) {
        output += std::to_string(bytes.size());
        output += ':';
        output += bytes;
    };
    const auto graph = [&](const lmcas::Expression& node) {
        frame(kernel_take(lmcas::encode(node, math_context()), operation));
    };
    const auto count = [&](size_t n) { frame(std::to_string(n)); };
    const auto premise = [&](const lmcas::semantics::Condition& condition) {
        output += condition.truth ? '1' : '0';
        output += condition.scope ? '1' : '0';
        frame(lmcas::semantics::property_name(condition.property));
        graph(condition.subject);
        if (condition.scope) {
            graph(condition.scope->variable);
            graph(condition.scope->interval);
        }
    };
    const auto premises = [&](const auto& conditions) {
        count(conditions.size());
        for (const auto& condition : conditions) premise(condition);
    };
    output += info->unevaluated ? '1' : '0';
    premises(info->conditions);
    if (series) {
        output += 'S';
        graph(series->value);
        graph(series->remainder);
    } else if (lmx::runtime::is_unsolved_ode(value)) {
        output += 'O';
        frame("ODEUnsolved");
        graph(value.math_val);
    } else if (solution) {
        if (value.kind != ValueKind::Math)
            throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "expected a scalar ODE solution"});
        output += 'O';
        const auto graphs = [&](const auto& entries) {
            count(entries.size());
            for (const auto& entry : entries) graph(entry);
        };
        // LMX-MATH/1 also presents the declared bindings as finite premises.
        const auto bound = [&](const auto& conditions, std::span<const lmcas::Expression> parameters) {
            count(conditions.size() + parameters.size());
            for (const auto& condition : conditions) premise(condition);
            for (const auto& parameter : parameters) premise({parameter, lmcas::semantics::Property::Finite});
        };
        const auto branch = [&](const ode::ExplicitSolution& item) {
            graph(item.value);
            graphs(item.parameters);
            premises(item.conditions);
        };
        const auto branches = [&](const auto& items) {
            count(items.size());
            for (const auto& item : items) branch(item);
        };
        if (const auto* linear = std::get_if<ode::LinearSolution>(solution)) {
            frame(linear->transform ? "LaplaceSolution" :
                linear->family.extensions.empty() ? "LinearSolution" : "LinearBranches");
            if (linear->transform) {
                graph(linear->transform->value);
                premises(linear->transform->conditions);
                premises(linear->transform->region);
            }
            graphs(linear->family.basis);
            graph(linear->family.particular);
            graphs(linear->parameters);
            bound(linear->family.conditions, linear->parameters);
            if (!linear->family.extensions.empty()) branches(linear->family.extensions);
        } else if (const auto* item = std::get_if<ode::ExplicitSolution>(solution)) {
            frame("ExplicitSolution");
            branch(*item);
        } else if (const auto* factor = std::get_if<ode::IntegratingFactor>(solution)) {
            frame("IntegratingFactor");
            graph(factor->value);
            premises(factor->conditions);
        } else if (const auto* conflict = std::get_if<ode::InconsistentInitialData>(solution)) {
            frame("InconsistentInitialData");
            premises(conflict->conditions);
        } else if (const auto* implicit = std::get_if<ode::ImplicitSolution>(solution)) {
            frame("ImplicitSolution");
            graph(implicit->family.value);
            graph(implicit->level);
            bound(implicit->family.conditions, std::span(&implicit->level,
                implicit->level.kind() == lmcas::ExpressionKind::Symbol ? 1u : 0u));
            branches(implicit->family.equilibria);
        } else if (const auto* items = std::get_if<std::vector<ode::ExplicitSolution>>(solution)) {
            frame("ExplicitSolutions");
            branches(*items);
        } else {
            frame("IntegralCurves");
            const auto& curves = std::get<std::vector<ode::InitialCurve>>(*solution);
            count(curves.size());
            for (const auto& curve : curves) {
                graph(curve.equation);
                graphs(curve.parameters);
                premises(curve.conditions);
                output += curve.vertical_tangent ? '1' : '0';
            }
        }
    } else if (data && data->system) {
        output += 'V';
        const auto symbols = [&](const auto& variables) {
            count(variables.size());
            for (const auto& variable : variables) graph(variable);
        };
        const auto& system = *data->system;
        symbols(system.variables);
        graph(system.domain);
        graph(system.predicate);
        symbols(system.parameters);
        premises(data->restrictions);
        count(system.families.size());
        for (const auto& family : system.families) {
            graph(family.value);
            symbols(family.parameters);
            premises(family.conditions);
        }
    } else if (data && data->preimage) {
        const bool extended = !data->restrictions.empty() ||
            std::any_of(data->families.begin(), data->families.end(),
                [](const auto& family) { return family.multiplicity != 0; });
        output += extended ? 'R' : 'P';
        graph(data->preimage->variable);
        graph(kernel_take(value.math_val.child(1), operation));
        graph(data->preimage->predicate);
        if (extended) premises(data->restrictions);
        count(data->families.size());
        for (const auto& family : data->families) {
            graph(family.value);
            count(family.integer_parameters.size());
            for (const auto& parameter : family.integer_parameters) graph(parameter);
            premises(family.conditions);
            if (extended) count(family.multiplicity);
        }
        count(data->branches.size());
        for (const auto& branch : data->branches) {
            graph(branch.intervals);
            premises(branch.conditions);
        }
    } else {
        output += data ? 'F' : 'E';
        graph(lmx::runtime::numeric_expression(value));
        if (data) {
            count(data->points.size());
            for (const auto& point : data->points) {
                graph(point.value);
                count(point.multiplicity);
                premises(point.conditions);
            }
        }
    }
    return output;
}

Value decode_value(std::string_view input, lmcas::ShapeKind expected,
    const char* operation, bool interval = false) {
    auto& context = math_context();
    if (!input.starts_with(math_header))
        return parsed_value(kernel_take(lmcas::decode(input, context), operation), expected, operation, interval);
    if (input.size() > context.budget().max_input_bytes)
        throw lmx::runtime::VmFault({MathErrorCode::ResourceLimit, operation, "encoded value exceeds input limit"});
    input.remove_prefix(math_header.size());
    const auto invalid = [&] {
        throw lmx::runtime::VmFault({MathErrorCode::ParseError, operation, "invalid encoded mathematical value"});
    };
    const auto flag = [&] {
        if (input.empty() || (input.front() != '0' && input.front() != '1')) invalid();
        const bool result = input.front() == '1';
        input.remove_prefix(1);
        return result;
    };
    const auto frame = [&] {
        size_t length{};
        const auto* end = input.data() + input.size();
        const auto [ptr, error] = std::from_chars(input.data(), end, length);
        if (error != std::errc{} || ptr == end || *ptr != ':' || input.front() == '0') invalid();
        input.remove_prefix(static_cast<size_t>(ptr + 1 - input.data()));
        if (length > input.size()) invalid();
        const auto bytes = input.substr(0, length);
        input.remove_prefix(length);
        return bytes;
    };
    const auto graph = [&] { return kernel_take(lmcas::decode(frame(), context), operation); };
    const auto count = [&] {
        const auto digits = frame();
        size_t n{};
        const auto end = digits.data() + digits.size();
        const auto [ptr, error] = std::from_chars(digits.data(), end, n);
        if (error != std::errc{} || ptr != end) invalid();
        return n;
    };
    const auto premises = [&] {
        std::vector<lmcas::semantics::Condition> conditions;
        for (size_t n = count(); n; --n) {
            if (conditions.size() >= context.budget().max_output_nodes)
                throw lmx::runtime::VmFault({MathErrorCode::ResourceLimit, operation, "condition limit exceeded"});
            const bool truth = flag();
            const bool scoped = flag();
            const auto property = lmcas::semantics::property_from_name(frame());
            if (!property) invalid();
            lmcas::semantics::Condition condition{graph(), *property, truth};
            if (scoped) condition.scope = lmcas::semantics::FunctionalScope{graph(), graph()};
            lmx::runtime::condition_constructor(condition, operation);
            conditions.push_back(std::move(condition));
        }
        return conditions;
    };
    const bool unevaluated = flag();
    auto conditions = premises();
    if (input.empty()) invalid();
    const char kind = input.front();
    input.remove_prefix(1);
    Value result;
    if (kind == 'S' && expected == lmcas::ShapeKind::Scalar) {
        result = lmx::runtime::series_value({parsed_value(graph(), expected, operation).math_val,
            parsed_value(graph(), expected, operation).math_val, {}});
    } else if (kind == 'O' && expected == lmcas::ShapeKind::Scalar) {
        const auto name = frame();
        const auto scalar = [&] { return parsed_value(graph(), expected, operation).math_val; };
        const auto size = [&] {
            const auto n = count();
            if (n > context.budget().max_output_nodes)
                throw lmx::runtime::VmFault({MathErrorCode::ResourceLimit, operation, "ODE sequence limit exceeded"});
            return n;
        };
        const auto graphs = [&](bool parameters) {
            std::vector<lmcas::Expression> values;
            for (size_t n = size(); n; --n)
                values.push_back(parameters ? checked_symbol(graph(), operation) : scalar());
            return values;
        };
        const auto restrictions = [&](std::span<const lmcas::Expression> parameters) {
            auto guards = premises();
            std::erase_if(guards, [&](const auto& condition) {
                return lmx::runtime::is_parameter_condition(condition, parameters);
            });
            return guards;
        };
        const auto branch = [&] {
            return ode::ExplicitSolution{scalar(), graphs(true), premises()};
        };
        const auto branches = [&] {
            std::vector<ode::ExplicitSolution> items;
            for (size_t n = size(); n; --n) items.push_back(branch());
            return items;
        };
        using lmx::runtime::ode_solution_value;
        if (name == "LinearSolution" || name == "LaplaceSolution" || name == "LinearBranches") {
            std::optional<lmcas::analysis::Transform> transform;
            if (name == "LaplaceSolution") transform = lmcas::analysis::Transform{scalar(), premises(), premises()};
            auto basis = graphs(false);
            auto particular = scalar();
            auto constants = graphs(true);
            if (basis.size() != constants.size()) invalid();
            ode::LinearFamily family{std::move(basis), std::move(particular), restrictions(constants)};
            if (name == "LinearBranches") {
                family.extensions = branches();
                if (family.extensions.size() != 1 || !family.extensions.front().parameters.empty()) invalid();
            }
            result = ode_solution_value(ode::LinearSolution{
                std::move(family), std::move(constants), std::move(transform)});
        } else if (name == "ExplicitSolution") result = ode_solution_value(branch());
        else if (name == "IntegratingFactor") result = ode_solution_value(ode::IntegratingFactor{scalar(), premises()});
        else if (name == "InconsistentInitialData") result = ode_solution_value(ode::InconsistentInitialData{premises()});
        else if (name == "ODEUnsolved") {
            if (!unevaluated) invalid();
            result = lmx::runtime::unsolved_ode(Value(scalar()));
        } else if (name == "ImplicitSolution") {
            auto value = scalar();
            auto level = scalar();
            result = ode_solution_value(ode::ImplicitSolution{
                {std::move(value), restrictions(std::span(&level, 1)), branches()}, std::move(level)});
        } else if (name == "ExplicitSolutions") result = ode_solution_value(branches());
        else if (name == "IntegralCurves") {
            std::vector<ode::InitialCurve> curves;
            for (size_t n = size(); n; --n) {
                ode::InitialCurve curve{scalar(), graphs(true), premises()};
                if (curve.equation.relation_op() != lmcas::RelationOp::Equal) invalid();
                curve.vertical_tangent = flag();
                curves.push_back(std::move(curve));
            }
            result = ode_solution_value(std::move(curves));
        } else invalid();
    } else if (kind == 'V' && expected == lmcas::ShapeKind::Set && !interval) {
        const auto size = [&] {
            const auto n = count();
            if (n > context.budget().max_output_nodes)
                throw lmx::runtime::VmFault({MathErrorCode::ResourceLimit, operation, "system sequence limit exceeded"});
            return n;
        };
        const auto symbols = [&] {
            std::vector<lmcas::Expression> variables;
            for (size_t n = size(); n; --n) variables.push_back(checked_symbol(graph(), operation));
            return variables;
        };
        lmcas::solve::SystemRegion system{symbols(), graph(), graph(), symbols(), {}};
        auto restrictions = premises();
        for (size_t n = size(); n; --n)
            system.families.push_back({graph(), symbols(), premises()});
        if (unevaluated != system.families.empty()) invalid();
        result = lmx::runtime::solution_value(kernel_take(lmcas::solve::system_region(
            std::move(system), std::move(restrictions), context), operation));
    } else if ((kind == 'P' || kind == 'R') && expected == lmcas::ShapeKind::Set && !interval) {
        auto variable = checked_symbol(graph(), operation);
        auto domain = graph();
        auto predicate = graph();
        lmx::runtime::SolutionData data;
        if (kind == 'R') data.restrictions = premises();
        for (size_t n = count(); n; --n) {
            auto value = graph();
            std::vector<lmcas::Expression> parameters;
            for (size_t i = count(); i; --i) parameters.push_back(checked_symbol(graph(), operation));
            data.families.push_back({std::move(value), std::move(parameters), premises()});
            if (kind == 'R') data.families.back().multiplicity = count();
        }
        for (size_t n = count(); n; --n) {
            auto region = graph();
            if (region.kind() != lmcas::ExpressionKind::IntervalUnion) invalid();
            data.branches.push_back({std::move(region), premises()});
        }
        result = lmx::runtime::predicate_set(std::move(variable), std::move(domain), std::move(predicate),
            std::move(data), std::move(conditions), operation);
    } else if (kind == 'F' && expected == lmcas::ShapeKind::Set && !interval) {
        auto set = graph();
        if (set.kind() != lmcas::ExpressionKind::FiniteSet) invalid();
        auto data = std::make_shared<lmx::runtime::SolutionData>();
        for (size_t n = count(); n; --n) {
            auto point = graph();
            auto multiplicity = count();
            data->points.push_back({std::move(point), multiplicity, premises()});
        }
        result = lmx::runtime::solution_value({std::move(set), std::move(data)});
    } else if (kind == 'E') {
        result = parsed_value(graph(), expected, operation, interval);
    } else invalid();
    if (!input.empty()) invalid();
    return with_conditions(std::move(result), conditions, unevaluated);
}
}

namespace lmx::bridge::cas {
Value substitute_set(const Value& input, Substitution rules, const char* operation) {
    lmcas::solve::SolutionSet set{input.math_val, nullptr};
    lmcas::solve::Conditions conditions;
    if (input.math_info) {
        conditions = kernel_take(rules.specialize(input.math_info->conditions, math_context()), operation);
        set.data = input.math_info->solutions;
    }
    auto specialized = require_value(kernel_take(lmcas::solve::specialize(set, rules, math_context()), operation), operation);
    return runtime::solution_value(std::move(specialized), std::move(conditions),
                                   input.math_info && input.math_info->unevaluated);
}
} // namespace lmx::bridge::cas

namespace lmx::runtime::builtins {
Value cas_cas_symbol(BuiltinArgs args) {
    const auto* name = checked_object<StringObj>(&args[0]);
    return Value(kernel_take(lmcas::symbol(name->value(), math_context()), "symbol"));
}

Value cas_cas_parse(BuiltinArgs args) {
    const auto* source = checked_object<StringObj>(&args[0]);
    return parsed_value(parse_text(source, "parse"), lmcas::ShapeKind::Scalar, "parse");
}

Value cas_cas_serialize_expr(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "serialize_expr";
    return Value(new StringObj(encode_value(*value, operation)), ValueKind::Obj);
}

Value cas_cas_parse_serialized_expr(BuiltinArgs args) {
    const auto* source = checked_object<StringObj>(&args[0]);
    const char* operation = "parse_serialized_expr";
    return decode_value(source->value(), lmcas::ShapeKind::Scalar, operation);
}

Value cas_cas_conditions_of(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto& info = value->math_info;
    return info ? conditions_value(info->conditions) : conditions_value({});
}

Value cas_cas_is_unevaluated(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto& info = value->math_info;
    return Value(info && info->unevaluated);
}

Value cas_cas_symbolic_function_result(BuiltinArgs args) {
    const auto* name = checked_object<StringObj>(&args[0]);
    const auto arity = concrete_integer(args[1], "symbolic_function");
    const char* operation = "symbolic_function";
    return symbolic_function(name, arity, operation);
}

Value cas_cas_symbolic_arity(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto& function = *value;
    if (function.kind != ValueKind::Obj || !function.obj ||
        function.obj->get_kind() != lmx::runtime::ObjectKind::SymbolicFunction)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "symbolic_arity", "expected symbolic function"});
    const auto arity = static_cast<const lmx::runtime::SymbolicFunctionObj*>(function.obj)->function().arity();
    if (arity > static_cast<std::uint64_t>(std::numeric_limits<LmInt>::max()))
        throw lmx::runtime::VmFault({MathErrorCode::NumericalRange, "symbolic_arity", "symbolic function arity exceeds native range"});
    return Value(static_cast<LmInt>(arity));
}

Value cas_cas_free_variables(BuiltinArgs args) {
    const auto* value = &args[0];
    return expressions_value(kernel_take(lmcas::free_variables(math_argument(value), math_context()), "free_variables"));
}

Value cas_cas_equivalence_proof(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    auto proof = kernel_take(lmcas::semantics::equivalent(math_argument(lhs), math_argument(rhs), math_context()), "equivalence_proof");
    return with_conditions(equivalence_status(*lhs, *rhs, proof), proof.conditions());
}

Value cas_cas_equivalence_proof_with_assumptions(BuiltinArgs args) {
    const auto* context = &args[0];
    const auto* lhs = &args[1];
    const auto* rhs = &args[2];
    const auto* assumptions = checked_object<AssumptionsObj>(context);
    MathScope scope(assumptions->snapshot());
    auto proof = kernel_take(lmcas::semantics::equivalent(math_argument(lhs), math_argument(rhs), math_context()), "equivalence_proof");
    return with_conditions(equivalence_status(*lhs, *rhs, proof), proof.conditions());
}

Value cas_subs_rule(BuiltinArgs args) {
    constexpr auto operation = "subs";
    const auto* expr = &args[0];
    const auto* replacement = &args[1];
    return cas::substitute_value(expr, saved_rule(*replacement, operation), replacement, operation);
}
}

namespace lmx::runtime::builtins {
Value cas_subs_rules(BuiltinArgs args) {
    constexpr auto operation = "subs";
    const auto* expr = &args[0];
    const auto* replacements = &args[1];
    const auto* set = checked_object<lmx::runtime::LiteralObj>(replacements);
    if (set->literal_kind() != lmx::runtime::LiteralObj::Kind::Set)
        throw VmFault({MathErrorCode::InvalidArgument, operation, "expected replacement rule set"});
    std::vector<lmcas::Rule> rules;
    rules.reserve(set->elements().size());
    for (const auto& value : set->elements()) rules.push_back(saved_rule(value, operation));
    return cas::substitute_value(expr, rules, set->elements(), operation);
}
}

namespace lmx::runtime::builtins {
Value cas_cas_rewrite(BuiltinArgs args) {
    const auto* expr = &args[0];
    const auto* replacement = &args[1];
    const auto* variables = &args[2];
    if (math_argument(variables).kind() != lmcas::ExpressionKind::FiniteSet)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidPatternVariables, "rewrite", "expected finite pattern-variable set"});
    return Value(kernel_take(lmcas::rewrite(math_argument(expr),
        saved_rule(*replacement, "rewrite"), expression_elements(variables, "rewrite"),
        math_context()), "rewrite"));
}

Value cas_cas_parse_set(BuiltinArgs args) {
    const auto* source = checked_object<StringObj>(&args[0]);
    return parsed_value(parse_text(source, "parse_set"),
        lmcas::ShapeKind::Set, "parse_set");
}

Value cas_cas_parse_serialized_set(BuiltinArgs args) {
    const auto* source = checked_object<StringObj>(&args[0]);
    const char* operation = "parse_serialized_set";
    return decode_value(source->value(), lmcas::ShapeKind::Set, operation);
}

Value cas_cas_parse_interval(BuiltinArgs args) {
    const auto* source = checked_object<StringObj>(&args[0]);
    return parsed_value(parse_text(source, "parse_interval"),
        lmcas::ShapeKind::Set, "parse_interval", true);
}

Value cas_cas_parse_serialized_interval(BuiltinArgs args) {
    const auto* source = checked_object<StringObj>(&args[0]);
    const char* operation = "parse_serialized_interval";
    return decode_value(source->value(), lmcas::ShapeKind::Set, operation, true);
}

Value cas_cas_parse_vector(BuiltinArgs args) {
    const auto* source = checked_object<StringObj>(&args[0]);
    return parsed_value(parse_text(source, "parse_vector"),
        lmcas::ShapeKind::Vector, "parse_vector");
}

Value cas_cas_parse_serialized_vector(BuiltinArgs args) {
    const auto* source = checked_object<StringObj>(&args[0]);
    const char* operation = "parse_serialized_vector";
    return decode_value(source->value(), lmcas::ShapeKind::Vector, operation);
}

Value cas_cas_parse_matrix(BuiltinArgs args) {
    const auto* source = checked_object<StringObj>(&args[0]);
    return parsed_value(parse_text(source, "parse_matrix"),
        lmcas::ShapeKind::Matrix, "parse_matrix");
}

Value cas_cas_parse_serialized_matrix(BuiltinArgs args) {
    const auto* source = checked_object<StringObj>(&args[0]);
    const char* operation = "parse_serialized_matrix";
    return decode_value(source->value(), lmcas::ShapeKind::Matrix, operation);
}
} // namespace lmx::runtime::builtins
