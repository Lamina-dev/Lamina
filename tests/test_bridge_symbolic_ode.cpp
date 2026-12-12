#include "bridge/conversions.hpp"
#include "bridge/result.hpp"
#include "runtime/object/assumptions.hpp"
#include <lmcas/relations.hpp>
#include <lmcas/rules.hpp>
#include <lmcas/text.hpp>

#include <iostream>
#include <stdexcept>
#include <string_view>

namespace lmx::bridge {
extern "C" LmValue* lmx_kernel_cas_ode_linear_equation(const LmValue*, const LmValue*,
    const LmValue*, const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_cas_ode_linear_initial_value(const LmValue*, const LmValue*,
    const LmValue*, const LmValue*, const LmValue*, const LmValue*) noexcept;
extern "C" LmValue* lmx_kernel_cas_ode_fit_linear(const LmValue*, const LmValue*,
    const LmValue*, const LmValue*, const LmValue*, const StringObj*) noexcept;
extern "C" LmValue* lmx_kernel_cas_ode_integral_curves_ivp(const LmValue*, const LmValue*,
    const LmValue*, const LmValue*, const LmValue*, const LmValue*, const LmValue*, const StringObj*) noexcept;

namespace {
using runtime::math_context;

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

const LmValue* borrow(const Value& value) {
    return reinterpret_cast<const LmValue*>(&value);
}

Value parsed(std::string_view text) {
    return Value(kernel_take(lmcas::parse(text, math_context()), "ODE bridge test"));
}

Value array(std::vector<Value> values) {
    auto output = make_owned_object<ArrayObj>();
    for (auto& value : values) output->append(std::move(value));
    return take_object_value(std::move(output));
}

Value adt(const char* type, const char* constructor, std::vector<Value> fields) {
    return take_object_value(make_owned_object<AdtObj>(type, constructor, std::move(fields)));
}

const AdtObj* object(const Value& value) {
    return checked_object<AdtObj>(borrow(value));
}

const ArrayObj* entries(const Value& value) {
    return checked_object<ArrayObj>(borrow(value));
}

Value solution(const Value& result, const char* constructor, std::size_t count) {
    const auto* outer = object(result);
    require(outer->type_name() == "Result" && outer->constructor() == "Ok" &&
        outer->fields().size() == 1, "ODE bridge returned an error");
    const auto* value = object(*outer->field(0));
    require(value->type_name() == adt_type::ODESolution && value->constructor() == constructor &&
        value->fields().size() == count, "ODE solution identity");
    return *outer->field(0);
}

void error_code(const Value& result, const char* code) {
    const auto* outer = object(result);
    require(outer->constructor() == "Err", "invalid ODE request succeeded");
    const auto* error = object(*outer->field(0));
    require(error->type_name() == adt_type::MathError &&
        object(*error->field(0))->constructor() == code, "ODE argument error code");
}

Value linear(const Value& context, const Value& coefficients, const Value& forcing, const Value& t) {
    return take_value(lmx_kernel_cas_ode_linear_equation(
        borrow(context), borrow(coefficients), borrow(forcing), borrow(t)));
}

Value fit(const Value& context, const Value& family, const Value& t, const Value& point, const Value& data) {
    auto domain = make_owned_object<StringObj>("real");
    return take_value(lmx_kernel_cas_ode_fit_linear(borrow(context), borrow(family), borrow(t),
        borrow(point), borrow(data), domain.get()));
}

bool calculus_free(const lmcas::Expression& value) {
    using Kind = lmcas::ExpressionKind;
    if (value.kind() == Kind::Integral || value.kind() == Kind::Derivative ||
        value.kind() == Kind::Primitive || value.kind() == Kind::Limit) return false;
    for (std::size_t i = 0; i < value.child_count(); ++i)
        if (!calculus_free(kernel_take(value.child(i), "ODE bridge test"))) return false;
    return true;
}

void check_polynomial(const Value& solution) {
    const auto* family = object(solution);
    require(entries(*family->field(0))->len() == 0 && entries(*family->field(2))->len() == 0,
        "fitted ODE retained free parameters");
    auto value = runtime::numeric_expression(*family->field(1));
    require(calculus_free(value), "ODE retained a calculus obligation");
    auto proof = kernel_take(lmcas::semantics::equivalent(value, parsed("t^3+2").math_val,
        math_context()), "ODE bridge test");
    require(proof.verdict() == lmcas::semantics::Verdict::Proven && proof.conditions().empty(),
        "incorrect fitted polynomial");
}

void solved_and_fitted(const Value& context) {
    const auto t = parsed("t"), forcing = parsed("3*t^2"), zero = parsed("0");
    const auto coefficients = array({parsed("1"), zero}), data = array({parsed("2")});
    const auto direct = take_value(lmx_kernel_cas_ode_linear_initial_value(borrow(context),
        borrow(coefficients), borrow(forcing), borrow(t), borrow(zero), borrow(data)));
    check_polynomial(solution(direct, "LinearSolution", 4));
    const auto family = solution(linear(context, coefficients, forcing, t), "LinearSolution", 4);
    require(entries(*object(family)->field(0))->len() == 1 && entries(*object(family)->field(2))->len() == 1,
        "ODE family lost its basis or parameter");
    check_polynomial(solution(fit(context, family, t, zero, data), "LinearSolution", 4));
    const auto conflict = fit(context, family, t, zero, array({parsed("2"), parsed("3")}));
    solution(conflict, "InconsistentInitialData", 1);
    solution(linear(context, array({parsed("1"), zero, t}), zero, t), "ODEUnsolved", 0);
    error_code(fit(context, family, t, zero, array({t})), "InvalidArgument");
}

void fitted_curve(const Value& context) {
    auto domain = make_owned_object<StringObj>("real");
    const auto curves = solution(take_value(lmx_kernel_cas_ode_integral_curves_ivp(borrow(context),
        borrow(parsed("u^3")), borrow(parsed("2*(t^2-t*u^2)")), borrow(parsed("t")), borrow(parsed("u")),
        borrow(parsed("1")), borrow(parsed("1")), domain.get())), "IntegralCurves", 1);
    const auto* items = entries(*object(curves)->field(0));
    require(items->len() == 1, "lost vertical integral curve");
    const auto* curve = object(items->at(0));
    require(curve->type_name() == adt_type::ODECurve && curve->constructor() == "ODECurve" &&
        curve->fields().size() == 4 && !entries(*curve->field(1))->len() && entries(*curve->field(2))->len(),
        "invalid fitted integral curve");
    auto relation = runtime::numeric_expression(*curve->field(0));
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

void malformed_requests(const Value& context) {
    const auto t = parsed("t"), zero = parsed("0"), data = array({parsed("2")});
    const auto family = solution(linear(context, array({parsed("1"), zero}), zero, t), "LinearSolution", 4);
    const auto invalid = [&](const Value& input) {
        error_code(fit(context, input, t, zero, data), "InvalidArgument");
    };
    auto fields = object(family)->fields();
    invalid(adt("other::ODESolution", "LinearSolution", fields));
    invalid(adt(adt_type::ODESolution, "ImplicitSolution", fields));
    invalid(adt(adt_type::ODESolution, "LinearSolution", {}));
    fields[3] = array({adt("other::Condition", "Condition", {parsed("C"),
        take_object_value(make_owned_object<StringObj>("Finite")), Value(true)})});
    invalid(adt(adt_type::ODESolution, "LinearSolution", fields));
    fields[3] = array({adt(adt_type::Condition, "Condition", {parsed("C")})});
    invalid(adt(adt_type::ODESolution, "LinearSolution", fields));
    fields[3] = array({});
    invalid(adt(adt_type::ODESolution, "LinearSolution", fields));
    fields[2] = array({});
    invalid(adt(adt_type::ODESolution, "LinearSolution", fields));
}

void cancelled_requests(const Value& context) {
    const auto t = parsed("t"), zero = parsed("0"), data = array({parsed("2")});
    const auto coefficients = array({parsed("1"), zero});
    const auto family = solution(linear(context, coefficients, zero, t), "LinearSolution", 4);
    runtime::MathScope cancelled({}, {});
    cancelled.context().cancel();
    error_code(linear(context, coefficients, zero, t), "Cancelled");
    error_code(fit(context, family, t, zero, data), "Cancelled");
}

} // namespace

extern "C" int lmx_test_symbolic_ode_bridge() noexcept {
    try {
        runtime::MathScope scope({}, {});
        const auto snapshot = kernel_take(lmcas::Assumptions::empty(math_context()), "ODE bridge test");
        const auto context = take_object_value(make_owned_object<runtime::AssumptionsObj>(snapshot),
            ValueKind::Assumptions);
        solved_and_fitted(context);
        fitted_curve(context);
        malformed_requests(context);
        cancelled_requests(context);
        require(checked_object<runtime::AssumptionsObj>(borrow(context))->snapshot() == snapshot &&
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
