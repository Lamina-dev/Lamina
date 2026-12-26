#include "runtime/builtin.hpp"
#include "runtime/numeric.hpp"
#include "bridge/result.hpp"
#include "bridge/conversions.hpp"
#include "bridge/cas/conditions.hpp"
#include "runtime/object/assumptions.hpp"
#include <lmcas/relations.hpp>

using namespace lmx::bridge;
using lmx::runtime::AssumptionsObj;
using lmx::runtime::condition_property;
using lmx::runtime::MathScope;
using lmx::runtime::math_context;

namespace lmx::bridge::cas {

lmcas::semantics::Condition condition_argument(const Value* handle, const char* operation) {
    return lmx::runtime::as_condition(*handle, operation);
}
}

namespace {

Value truth_result(lmcas::semantics::Proof proof, const Value* input, const char* operation) {
    const auto& info = input->math_info;
    if (info)
        proof = kernel_take(lmcas::semantics::conditioned(std::move(proof), info->conditions, math_context()), operation);
    return with_conditions(Value(proof.verdict()), proof.conditions());
}

Value extend(const AssumptionsObj* value, lmcas::semantics::Condition fact,
    const char* operation) {
    auto result = adopt_object(value->copy());
    auto snapshot = value->snapshot();
    if (!snapshot) snapshot = kernel_take(lmcas::Assumptions::empty(math_context()), operation);
    result->replace(kernel_take(snapshot->with_facts({std::move(fact)}, math_context()), operation));
    return Value(result.release(), ValueKind::Assumptions);
}
}

namespace lmx::runtime::builtins {
Value cas_assumptions_cas_assumptions_empty(BuiltinArgs) {
    return Value(new AssumptionsObj(kernel_take(lmcas::Assumptions::empty(math_context()), "empty")), ValueKind::Assumptions);
}

Value cas_assumptions_cas_assumptions_push(BuiltinArgs args) {
    const auto* value = &args[0];
    auto result = adopt_object(checked_object<AssumptionsObj>(value)->copy());
    result->push();
    return Value(result.release(), ValueKind::Assumptions);
}

Value cas_assumptions_cas_assumptions_pop(BuiltinArgs args) {
    const auto* value = &args[0];
    auto result = adopt_object(checked_object<AssumptionsObj>(value)->copy());
    result->pop();
    return Value(result.release(), ValueKind::Assumptions);
}

Value cas_assumptions_cas_assumptions_with_domain(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* symbol = checked_object<StringObj>(&args[1]);
    const auto* domain = checked_object<StringObj>(&args[2]);
    const auto* assumptions = checked_object<AssumptionsObj>(value);
    MathScope scope(assumptions->snapshot());
    const auto selected = condition_property(domain->value(), "with_domain");
    using lmcas::semantics::Property;
    if (selected != Property::Complex && selected != Property::Real &&
        selected != Property::Algebraic && selected != Property::Rational &&
        selected != Property::Integer && selected != Property::Natural &&
        selected != Property::PositiveInteger)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "with_domain", "unknown assumption domain"});
    auto subject = kernel_take(lmcas::symbol(symbol->value(), math_context()), "with_domain");
    return extend(assumptions, {std::move(subject), selected, true}, "with_domain");
}

Value cas_assumptions_cas_assumptions_with_sign(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* symbol = checked_object<StringObj>(&args[1]);
    const auto* sign = checked_object<StringObj>(&args[2]);
    const auto* assumptions = checked_object<AssumptionsObj>(value);
    MathScope scope(assumptions->snapshot());
    const auto selected = condition_property(sign->value(), "with_sign");
    using lmcas::semantics::Property;
    if (selected != Property::Positive && selected != Property::Negative &&
        selected != Property::Nonnegative && selected != Property::Nonpositive &&
        selected != Property::Zero && selected != Property::Nonzero)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "with_sign", "unknown assumption sign"});
    auto subject = kernel_take(lmcas::symbol(symbol->value(), math_context()), "with_sign");
    return extend(assumptions, {std::move(subject), selected, true}, "with_sign");
}

Value cas_assumptions_cas_assumptions_with_relation(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* relation = &args[1];
    const auto* assumptions = checked_object<AssumptionsObj>(value);
    MathScope scope(assumptions->snapshot());
    return extend(assumptions, {math_argument(relation), lmcas::semantics::Property::Truth, true}, "with_relation");
}

Value cas_assumptions_cas_assumptions_with_conditional(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* condition = &args[1];
    const auto* conclusion = &args[2];
    const auto* assumptions = checked_object<AssumptionsObj>(value);
    MathScope scope(assumptions->snapshot());
    auto proposition = kernel_take(lmcas::relations::logical_implies(math_argument(condition), math_argument(conclusion), math_context()), "with_conditional");
    return extend(assumptions, {std::move(proposition), lmcas::semantics::Property::Truth, true}, "with_conditional");
}

Value cas_assumptions_cas_assumptions_query(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* expression = &args[1];
    const auto* property_name = checked_object<StringObj>(&args[2]);
    const auto* assumptions = checked_object<AssumptionsObj>(value);
    MathScope scope(assumptions->snapshot());
    return truth_result(kernel_take(lmcas::semantics::query(math_argument(expression),
        condition_property(property_name->value(), "query"), math_context()), "query"), expression, "query");
}

Value cas_assumptions_cas_assumptions_query_periodic(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* expression = &args[1];
    const auto* variable = checked_object<StringObj>(&args[2]);
    const auto* assumptions = checked_object<AssumptionsObj>(value);
    MathScope scope(assumptions->snapshot());
    auto variable_value = kernel_take(lmcas::symbol(variable->value(), math_context()), "query_periodic");
    auto result = kernel_take(lmcas::semantics::periodicity(math_argument(expression), variable_value, math_context()), "query_periodic");
    return truth_result(std::move(result.proof), expression, "query_periodic");
}

Value cas_assumptions_cas_assumptions_period(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* expression = &args[1];
    const auto* variable = checked_object<StringObj>(&args[2]);
    const auto* assumptions = checked_object<AssumptionsObj>(value);
    MathScope scope(assumptions->snapshot());
    auto variable_value = kernel_take(lmcas::symbol(variable->value(), math_context()), "period");
    auto result = kernel_take(lmcas::semantics::periodicity(math_argument(expression), variable_value, math_context()), "period");
    return with_conditions(Value(require_value(std::move(result.period), "period")),
        result.proof.conditions());
}

Value cas_assumptions_cas_assumptions_serialize(BuiltinArgs args) {
    const auto* value = &args[0];
    auto snapshot = checked_object<AssumptionsObj>(value)->snapshot();
    if (!snapshot) snapshot = kernel_take(lmcas::Assumptions::empty(math_context()), "serialize");
    return Value(new StringObj(kernel_take(snapshot->encode(math_context()), "serialize")), ValueKind::Obj);
}

Value cas_assumptions_cas_assumptions_parse(BuiltinArgs args) {
    const auto* source = checked_object<StringObj>(&args[0]);
    return Value(new AssumptionsObj(kernel_take(lmcas::Assumptions::decode(source->value(), math_context()), "parse")), ValueKind::Assumptions);
}

Value cas_assumptions_cas_assumptions_condition(BuiltinArgs args) {
    const auto* subject = &args[0];
    const auto* name = checked_object<StringObj>(&args[1]);
    const auto truth = lmx::runtime::condition_value(args[2]);
    const char* operation = "condition";
    return bridge::condition_value({
        math_argument(subject), condition_property(name->value(), operation), truth});
}

Value cas_assumptions_cas_assumptions_scoped_condition(BuiltinArgs args) {
    const auto* subject = &args[0];
    const auto* name = checked_object<StringObj>(&args[1]);
    const auto truth = lmx::runtime::condition_value(args[2]);
    const auto* variable = &args[3];
    const auto* interval = &args[4];
    const char* operation = "scoped_condition";
    return bridge::condition_value({
        math_argument(subject), condition_property(name->value(), operation), truth,
        lmcas::semantics::FunctionalScope{math_argument(variable), math_argument(interval)}});
}

Value cas_assumptions_cas_assumptions_scalar_fact(BuiltinArgs args) {
    const auto* condition = &args[0];
    const char* operation = "scalar_fact";
    const auto fact = cas::condition_argument(condition, operation);
    const auto shape = fact.subject.shape();
    if (fact.scope || (shape->kind != lmcas::ShapeKind::Scalar &&
                       shape->kind != lmcas::ShapeKind::Proposition))
        return Value{};
    auto tuple = make_owned_object<TupleObj>(3);
    const auto& fields = checked_object<AdtObj>(condition)->fields();
    for (size_t i = 0; i < 3; ++i) tuple->set(i, fields[i]);
    return Value(tuple.release(), ValueKind::Tuple);
}

Value cas_assumptions_cas_assumptions_with_condition(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* condition = &args[1];
    const auto* assumptions = checked_object<AssumptionsObj>(value);
    MathScope scope(assumptions->snapshot());
    return extend(assumptions, cas::condition_argument(condition, "with_condition"), "with_condition");
}

Value cas_assumptions_cas_assumptions_query_condition(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* condition = &args[1];
    const auto* assumptions = checked_object<AssumptionsObj>(value);
    MathScope scope(assumptions->snapshot());
    return truth_result(kernel_take(lmcas::semantics::query(
        cas::condition_argument(condition, "query"), math_context()), "query"), condition, "query");
}

Value cas_assumptions_cas_assumptions_facts(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto& snapshot = checked_object<AssumptionsObj>(value)->snapshot();
    return snapshot ? conditions_value(snapshot->facts()) : conditions_value({});
}
} // namespace lmx::runtime::builtins
