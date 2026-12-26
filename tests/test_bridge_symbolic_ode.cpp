#include "bridge/conversions.hpp"
#include "bridge/result.hpp"
#include "runtime/builtin.hpp"
#include "runtime/math_result.hpp"
#include "runtime/object/assumptions.hpp"
#include "runtime/object/tuple.hpp"
#include <lmcas/functions.hpp>
#include <lmcas/relations.hpp>
#include <lmcas/rules.hpp>
#include <lmcas/text.hpp>

#include <algorithm>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace lmx::bridge {

namespace {
using runtime::math_context;
namespace ode = lmcas::ode;

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

Value parsed(std::string_view text) {
    return Value(kernel_take(lmcas::parse(text, math_context()), "ODE bridge test"));
}

Value array(std::vector<Value> values) {
    auto output = make_owned_object<ArrayObj>();
    for (auto& value : values) output->append(std::move(value));
    return take_object_value(std::move(output));
}

const ArrayObj* entries(const Value& value) {
    return checked_object<ArrayObj>(&value);
}

template<class T>
const T& solution(const Value& value) {
    const auto* source = runtime::ode_source(value);
    const auto* item = source ? std::get_if<T>(source) : nullptr;
    require(value.kind == ValueKind::Math && item, "ODE solution identity");
    return *item;
}

Value invoke(std::string_view key, std::initializer_list<Value> stack) {
    const auto* builtin = runtime::find_builtin(key);
    require(builtin != nullptr, "missing symbolic ODE builtin");
    return builtin->invoke({stack.end()});
}

template<class F>
void error_code(F call, MathErrorCode code, std::string_view operation) {
    try {
        call();
    } catch (const runtime::VmFault& fault) {
        require(fault.math_error() && fault.math_error()->code == code, "ODE argument error code");
        require(fault.math_error()->operation == operation, "ODE argument error operation");
        return;
    }
    throw std::runtime_error("invalid ODE request succeeded");
}

Value linear(const Value& context, const Value& coefficients, const Value& forcing, const Value& t) {
    return invoke("@cas.ordinary_differential_equations.cas_ode_linear_equation",
        {t, forcing, coefficients, context});
}

Value fit(const Value& context, const Value& family, const Value& t, const Value& point, const Value& data) {
    return invoke("@cas.ordinary_differential_equations.cas_ode_fit_linear",
        {Value(new StringObj("real")), data, point, t, family, context});
}

bool calculus_free(const lmcas::Expression& value) {
    using Kind = lmcas::ExpressionKind;
    if (value.kind() == Kind::Integral || value.kind() == Kind::Derivative ||
        value.kind() == Kind::Primitive || value.kind() == Kind::Limit) return false;
    for (std::size_t i = 0; i < value.child_count(); ++i)
        if (!calculus_free(kernel_take(value.child(i), "ODE bridge test"))) return false;
    return true;
}

void check_polynomial(const Value& fitted) {
    const auto& family = solution<ode::LinearSolution>(fitted);
    require(family.family.basis.empty() && family.parameters.empty(), "fitted ODE retained free parameters");
    const auto& value = fitted.math_val;
    require(lmcas::same_structure(value, family.family.particular), "wrong fitted ODE projection");
    require(calculus_free(value), "ODE retained a calculus obligation");
    auto proof = kernel_take(lmcas::semantics::equivalent(value, parsed("t^3+2").math_val,
        math_context()), "ODE bridge test");
    require(proof.verdict() == lmcas::semantics::Verdict::Proven && proof.conditions().empty(),
        "incorrect fitted polynomial");
}

void solved_and_fitted(const Value& context) {
    const auto t = parsed("t"), forcing = parsed("3*t^2"), zero = parsed("0");
    const auto coefficients = array({parsed("1"), zero}), data = array({parsed("2")});
    const auto direct = invoke("@cas.ordinary_differential_equations.cas_ode_linear_initial_value",
        {data, zero, t, forcing, coefficients, context});
    check_polynomial(direct);
    const auto family = linear(context, coefficients, forcing, t);
    const auto& source = solution<ode::LinearSolution>(family);
    require(source.family.basis.size() == 1 && source.parameters.size() == 1 &&
        source.parameters[0].kind() == lmcas::ExpressionKind::Symbol, "ODE family lost its basis or parameter");
    require(std::ranges::any_of(family.math_info->conditions, [&](const auto& condition) {
        return runtime::is_parameter_condition(condition, source.parameters);
    }), "ODE family lost its binding condition");
    check_polynomial(fit(context, family, t, zero, data));
    const auto conflict = fit(context, family, t, zero, array({parsed("2"), parsed("3")}));
    solution<ode::InconsistentInitialData>(conflict);
    require(!conflict.math_info->unevaluated, "inconsistent data reported as unresolved");
    error_code([&] { fit(context, family, t, zero, array({t})); }, MathErrorCode::InvalidArgument, "fit_linear");
}

std::string graph(std::string_view expression) {
    const auto bytes = kernel_take(lmcas::encode(parsed(expression).math_val, math_context()), "ODE bridge test");
    return std::to_string(bytes.size()) + ":" + bytes;
}

Value decode(const std::string& bytes) {
    return invoke("@cas.cas_parse_serialized_expr", {Value(new StringObj(bytes))});
}

void unresolved(const Value& context) {
    const auto t = parsed("t"), zero = parsed("0"), one = parsed("1");
    const auto held = linear(context, array({one, zero, t}), zero, t);
    require(held.kind == ValueKind::Math && held.math_info && held.math_info->unevaluated,
        "unsolved equation is not a held expression");
    const auto* function = held.math_val.symbolic_function();
    require(function && function->name() == "linear_equation" && held.math_val.child_count() == 5,
        "unsolved equation lost its operation or arguments");
    std::size_t index = 0;
    for (const auto& argument : {one, zero, t, zero, t})
        require(lmcas::same_structure(kernel_take(held.math_val.child(index++), "ODE bridge test"), argument.math_val),
            "held ODE argument order");
    const auto bytes = invoke("@cas.cas_serialize_expr", {held});
    const auto& text = checked_object<StringObj>(&bytes)->value();
    require(text.starts_with("LMX-MATH/1;11:0O11:ODEUnsolved"), "lost saved ODE identity");
    const auto restored = decode(text);
    require(restored.math_info && restored.math_info->unevaluated &&
        lmcas::same_structure(restored.math_val, held.math_val), "lost held equation");
    require(!entries(invoke("@cas.ordinary_differential_equations.cas_ode_curves",
        {parsed("u"), restored}))->len(), "unsolved equation has curves");
}

void stored_parameters(const Value& context) {
    const auto t = parsed("t"), zero = parsed("0"), data = array({parsed("2")});
    const auto header = "LMX-MATH/1;01:0O14:LinearSolution1:1" + graph("1") +
        graph("t^3") + "1:1" + graph("C");
    const auto coordinate = "104:Real" + graph("t");
    const auto finite = "106:Finite" + graph("C");
    for (const auto& guards : {"1:2" + finite + coordinate, "1:1" + coordinate}) {
        const auto family = decode(header + guards);
        check_polynomial(fit(context, family, t, zero, data));
        require(family.math_info && family.math_info->conditions.size() == 2,
            "display binding lost a premise or duplicated finiteness");
    }
}

void fitted_curve(const Value& context) {
    const auto t = parsed("t"), u = parsed("u"), zero = parsed("0");
    auto growth = kernel_take(ode::separable(u.math_val, t.math_val, u.math_val, math_context()), "ODE bridge test");
    require(growth && !growth->equilibria.empty(), "missing equilibrium");
    const lmcas::semantics::Condition guard{parsed("a").math_val, lmcas::semantics::Property::Nonzero};
    const auto family = runtime::with_conditions(runtime::ode_solution_value(
        ode::ImplicitSolution{std::move(*growth), parsed("C").math_val}), {guard});
    const auto stationary = invoke("@cas.ordinary_differential_equations.cas_ode_fit_first_integral",
        {Value(new StringObj("real")), zero, parsed("1"), u, t, family, context});
    const auto& branches = solution<std::vector<ode::InitialCurve>>(stationary);
    require(branches.size() == 1 && std::ranges::any_of(branches.front().conditions, [&](const auto& condition) {
        return lmcas::semantics::same_structure(condition, guard);
    }), "equilibrium fit lost the external premise");

    const auto curves = invoke("@cas.ordinary_differential_equations.cas_ode_integral_curves_ivp",
        {Value(new StringObj("real")), parsed("1"), parsed("1"), parsed("u"), parsed("t"),
         parsed("2*(t^2-t*u^2)"), parsed("u^3"), context});
    const auto& items = solution<std::vector<ode::InitialCurve>>(curves);
    require(items.size() == 1 && items.front().vertical_tangent, "lost vertical integral curve");
    const auto& curve = items.front();
    require(curve.parameters.empty() && !curve.conditions.empty() &&
        curves.math_info->conditions.size() == curve.conditions.size(), "invalid fitted integral curve");
    auto relation = curves.math_val;
    require(lmcas::same_structure(relation, curve.equation), "incorrect integral curve projection");
    require(relation.kind() == lmcas::ExpressionKind::Relation &&
        relation.relation_op() == lmcas::RelationOp::Equal && calculus_free(relation),
        "integral curve is not an equality");
    auto at = [&](const char* name, LmInt value) {
        auto rule = kernel_take(lmcas::rule(parsed(name).math_val, Value(value).math_val,
            math_context()), "ODE bridge test");
        return kernel_take(lmcas::substitute(relation, rule, math_context()), "ODE bridge test");
    };
    relation = at("u", 1);
    for (LmInt value : {1, 2}) {
        auto proof = kernel_take(lmcas::semantics::query(at("t", value),
            lmcas::semantics::Property::Truth, math_context()), "ODE bridge test");
        require((proof.verdict() == lmcas::semantics::Verdict::Proven) == (value == 1),
            "integral curve does not match the initial point");
    }
}

void classification(const Value& context) {
    const auto t = parsed("t"), u = parsed("u");
    const auto result = invoke("@cas.ordinary_differential_equations.cas_ode_recognize_exact",
        {Value(new StringObj("real")), u, t, t, u, context});
    const auto* fields = checked_object<runtime::TupleObj>(&result);
    require(result.kind == ValueKind::Tuple && fields->size() == 2 &&
        checked_object<StringObj>(&fields->get(0))->value() == "exact" && !entries(fields->get(1))->len(),
        "incorrect ODE classification");
    for (const auto& coordinate : {t, u})
        require(result.math_info && std::ranges::any_of(result.math_info->conditions, [&](const auto& condition) {
            return condition.truth && condition.property == lmcas::semantics::Property::Real &&
                lmcas::same_structure(condition.subject, coordinate.math_val);
        }), "ODE classification lost a coordinate restriction");
}

void system_solution(const Value& context) {
    const auto t = parsed("t"), zero = parsed("0"), one = parsed("1");
    const auto system = invoke("@cas.ordinary_differential_equations.cas_ode_constant_system",
        {t, parsed("matrix(2,2,0,1,-1,0)"), context});
    const auto* components = entries(system);
    const auto parts = invoke("@cas.ordinary_differential_equations.cas_ode_system_parts", {system});
    const auto* fields = checked_object<runtime::TupleObj>(&parts);
    require(components->len() == 2 && fields->size() == 3 && entries(fields->get(0))->len() == 2 &&
        entries(fields->get(1))->len() == 2 && entries(fields->get(2))->len() == 2, "wrong system dimensions");
    const auto* parameters = entries(fields->get(2));
    const std::vector<lmcas::Rule> rules{
        kernel_take(lmcas::rule(parameters->at(0).math_val, zero.math_val, math_context()), "ODE bridge test"),
        kernel_take(lmcas::rule(parameters->at(1).math_val, one.math_val, math_context()), "ODE bridge test")};
    LmInt index = 0;
    for (const auto& expected : {parsed("sin(t)"), parsed("cos(t)")}) {
        const auto component = kernel_take(lmcas::substitute(components->at(index++).math_val, rules,
            math_context()), "ODE bridge test");
        const auto proof = kernel_take(lmcas::semantics::equivalent(component, expected.math_val,
            math_context()), "ODE bridge test");
        require(proof.verdict() == lmcas::semantics::Verdict::Proven, "wrong system basis orientation");
    }
    error_code([&] { fit(context, system, t, zero, array({one})); }, MathErrorCode::InvalidArgument, "fit_linear");
}

void malformed_requests(const Value& context) {
    const auto t = parsed("t"), zero = parsed("0"), data = array({parsed("2")});
    const auto invalid = [&](const Value& input) {
        error_code([&] { fit(context, input, t, zero, data); }, MathErrorCode::InvalidArgument, "fit_linear");
    };
    invalid(t);
    invalid(array({t}));
    invalid(decode("LMX-MATH/1;01:0O16:ImplicitSolution" + graph("t") + graph("C") + "1:01:0"));
    const auto malformed = [](const std::string& bytes, MathErrorCode code = MathErrorCode::ParseError) {
        error_code([&] { decode("LMX-MATH/1;01:0O" + bytes); }, code, "parse_serialized_expr");
    };
    malformed("15:other::Solution");
    malformed("11:ODEUnsolved" + graph("t"));
    malformed("14:LinearSolution");
    const auto family = "14:LinearSolution1:1" + graph("1") + graph("t");
    malformed(family + "1:01:0");
    malformed(family + "1:1" + graph("1") + "1:0", MathErrorCode::InvalidArgument);
    const auto bound = family + "1:1" + graph("C");
    malformed(bound);
    malformed(bound + "1:1106:Finite");
    malformed(bound + "1:1107:Unknown" + graph("C"));
    lmcas::Budget budget;
    budget.max_output_nodes = 1;
    runtime::MathScope limited(budget, {});
    malformed("14:LinearSolution1:2", MathErrorCode::ResourceLimit);
}

void cancelled_requests(const Value& context) {
    const auto t = parsed("t"), zero = parsed("0"), data = array({parsed("2")});
    const auto coefficients = array({parsed("1"), zero});
    const auto family = linear(context, coefficients, zero, t);
    runtime::MathScope cancelled({}, {});
    cancelled.context().cancel();
    error_code([&] { linear(context, coefficients, zero, t); }, MathErrorCode::Cancelled, "linear_equation");
    error_code([&] { fit(context, family, t, zero, data); }, MathErrorCode::Cancelled, "fit_linear");
}

} // namespace

extern "C" int lmx_test_symbolic_ode_bridge() noexcept {
    try {
        runtime::MathScope scope({}, {});
        const auto snapshot = kernel_take(lmcas::Assumptions::empty(math_context()), "ODE bridge test");
        const auto context = take_object_value(make_owned_object<runtime::AssumptionsObj>(snapshot),
            ValueKind::Assumptions);
        solved_and_fitted(context);
        unresolved(context);
        stored_parameters(context);
        fitted_curve(context);
        classification(context);
        system_solution(context);
        malformed_requests(context);
        cancelled_requests(context);
        require(checked_object<runtime::AssumptionsObj>(&context)->snapshot() == snapshot &&
            snapshot->facts().empty(), "ODE bridge mutated its assumptions");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "symbolic ODE bridge: " << error.what() << '\n';
        return 1;
    } catch (...) {
        return 1;
    }
}
} // namespace lmx::bridge
