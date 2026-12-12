#include "bridge/result.hpp"
#include "bridge/conversions.hpp"
#include "bridge/cas/solutions.hpp"
#include "bridge/cas/conditions.hpp"
#include "runtime/object/assumptions.hpp"
#include <lmcas/relations.hpp>

using namespace lmx::bridge;
using lmx::runtime::AssumptionsObj;
using lmx::runtime::MathScope;
using lmx::runtime::math_context;

namespace {
lmcas::semantics::Property property(std::string_view name, const char* operation) {
    const auto parsed = lmcas::semantics::property_from_name(name);
    if (!parsed)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "unknown assumption property"});
    return *parsed;
}
}

namespace lmx::bridge::cas {

lmcas::semantics::Condition condition_argument(const LmValue* handle, const char* operation) {
    const auto* object = checked_object<AdtObj>(handle);
    const auto& type = object->type_name();
    const auto& constructor = object->constructor();
    const auto& fields = object->fields();
    const bool scoped = constructor == "ScopedCondition";
    if (type != adt_type::Condition ||
        fields.size() != (scoped ? 5 : 3))
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "expected mathematical condition"});
    auto subject = lmx::runtime::numeric_expression(fields[0]);
    const auto shape = subject.shape();
    if (!shape)
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "condition subject shape is unresolved"});
    bool matches = false;
    switch (shape->kind) {
    case lmcas::ShapeKind::Scalar:
        matches = constructor == "Condition" || scoped;
        break;
    case lmcas::ShapeKind::Proposition:
        matches = constructor == "Condition";
        break;
    case lmcas::ShapeKind::Vector:
        matches = constructor == "VectorCondition";
        break;
    case lmcas::ShapeKind::Matrix:
        matches = constructor == "MatrixCondition";
        break;
    case lmcas::ShapeKind::Set:
        matches = constructor == (subject.kind() == lmcas::ExpressionKind::Interval
            ? "IntervalCondition" : "SetCondition");
        break;
    case lmcas::ShapeKind::Tensor:
        matches = constructor == "TensorCondition";
        break;
    }
    if (!matches || fields[1].kind != ValueKind::Obj || !fields[1].obj ||
        fields[1].obj->get_kind() != lmx::runtime::ObjectKind::String ||
        fields[2].kind != ValueKind::Bool)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "invalid mathematical condition fields"});
    const auto* name = static_cast<const StringObj*>(fields[1].obj);
    lmcas::semantics::Condition result{
        std::move(subject), property(name->value(), operation), fields[2].bool_val};
    if (scoped)
        result.scope = lmcas::semantics::FunctionalScope{
            lmx::runtime::numeric_expression(fields[3]), lmx::runtime::numeric_expression(fields[4])};
    return result;
}
}

namespace {

AdtObj* truth_result(lmcas::semantics::Proof proof, const char* operation) {
    const auto verdict = lmx::runtime::numeric_verdict(proof, operation);
    return result_ok(truth_value(verdict));
}

AdtObj* extend(const AssumptionsObj* value, lmcas::semantics::Condition fact,
    const char* operation) {
    auto result = adopt_object(value->copy());
    auto snapshot = value->snapshot();
    if (!snapshot) snapshot = kernel_take(lmcas::Assumptions::empty(math_context()), operation);
    result->replace(kernel_take(snapshot->with_facts({std::move(fact)}, math_context()), operation));
    return result_ok(result.release(), ValueKind::Assumptions);
}
}

extern "C" LM_API LmValue* lmx_kernel_cas_assumptions_empty() noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(new AssumptionsObj(kernel_take(lmcas::Assumptions::empty(math_context()), __func__)), ValueKind::Assumptions);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_assumptions_push(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        auto result = adopt_object(checked_object<AssumptionsObj>(value)->copy());
        result->push();
        return result_ok(result.release(), ValueKind::Assumptions);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_assumptions_pop(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        auto result = adopt_object(checked_object<AssumptionsObj>(value)->copy());
        result->pop();
        return result_ok(result.release(), ValueKind::Assumptions);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_assumptions_with_domain(const LmValue* value, const StringObj* symbol, const StringObj* domain) noexcept {
    return abi_result_call(__func__, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(value);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        const auto selected = property(domain->value(), __func__);
        using lmcas::semantics::Property;
        if (selected != Property::Complex && selected != Property::Real &&
            selected != Property::Algebraic && selected != Property::Rational &&
            selected != Property::Integer && selected != Property::Natural &&
            selected != Property::PositiveInteger)
            return result_error(MathErrorCode::InvalidArgument, __func__, "unknown assumption domain");
        auto subject = kernel_take(lmcas::symbol(symbol->value(), math_context()), __func__);
        return extend(assumptions, {std::move(subject), selected, true}, __func__);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_assumptions_with_sign(const LmValue* value, const StringObj* symbol, const StringObj* sign) noexcept {
    return abi_result_call(__func__, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(value);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        const auto selected = property(sign->value(), __func__);
        using lmcas::semantics::Property;
        if (selected != Property::Positive && selected != Property::Negative &&
            selected != Property::Nonnegative && selected != Property::Nonpositive &&
            selected != Property::Zero && selected != Property::Nonzero)
            return result_error(MathErrorCode::InvalidArgument, __func__, "unknown assumption sign");
        auto subject = kernel_take(lmcas::symbol(symbol->value(), math_context()), __func__);
        return extend(assumptions, {std::move(subject), selected, true}, __func__);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_assumptions_with_relation(const LmValue* value, const LmValue* relation) noexcept {
    return abi_result_call(__func__, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(value);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return extend(assumptions, {math_argument(relation), lmcas::semantics::Property::Truth, true}, __func__);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_assumptions_with_conditional(const LmValue* value, const LmValue* condition, const LmValue* conclusion) noexcept {
    return abi_result_call(__func__, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(value);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        auto proposition = kernel_take(lmcas::relations::logical_implies(math_argument(condition), math_argument(conclusion), math_context()), __func__);
        return extend(assumptions, {std::move(proposition), lmcas::semantics::Property::Truth, true}, __func__);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_assumptions_query(const LmValue* value, const LmValue* expression, const StringObj* property_name) noexcept {
    return abi_result_call(__func__, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(value);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return truth_result(kernel_take(lmcas::semantics::query(math_argument(expression),
            property(property_name->value(), __func__), math_context()), __func__), __func__);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_assumptions_query_periodic(const LmValue* value, const LmValue* expression, const StringObj* variable) noexcept {
    return abi_result_call(__func__, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(value);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        auto variable_value = kernel_take(lmcas::symbol(variable->value(), math_context()), __func__);
        auto result = kernel_take(lmcas::semantics::periodicity(math_argument(expression), variable_value, math_context()), __func__);
        return truth_result(std::move(result.proof), __func__);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_assumptions_period(const LmValue* value, const LmValue* expression, const StringObj* variable) noexcept {
    return abi_result_call(__func__, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(value);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        auto variable_value = kernel_take(lmcas::symbol(variable->value(), math_context()), __func__);
        auto result = kernel_take(lmcas::semantics::periodicity(math_argument(expression), variable_value, math_context()), __func__);
        require_conditions(result.proof.conditions(), __func__);
        return result_ok(Value(require_value(std::move(result.period), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_assumptions_serialize(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        auto snapshot = checked_object<AssumptionsObj>(value)->snapshot();
        if (!snapshot) snapshot = kernel_take(lmcas::Assumptions::empty(math_context()), __func__);
        return result_ok(new StringObj(kernel_take(snapshot->encode(math_context()), __func__)), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_assumptions_parse(const StringObj* source) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(new AssumptionsObj(kernel_take(lmcas::Assumptions::decode(source->value(), math_context()), __func__)), ValueKind::Assumptions);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_solve_with_assumptions(const LmValue* value, const LmValue* equation, const StringObj* variable) noexcept {
    return abi_result_call(__func__, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(value);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        auto symbol = kernel_take(lmcas::symbol(variable->value(), math_context()), __func__);
        auto result = adopt_object(cas::solve(math_argument(equation), std::move(symbol), true, false, __func__));
        if (result->constructor() == "Err") return result.release();
        auto set = lmx::runtime::numeric_expression(*result->field(0));
        auto values = make_owned_object<ArrayObj>();
        for (std::size_t i = 0; i < set.child_count(); ++i)
            values->append(Value(kernel_take(set.child(i), __func__)));
        return result_ok(values.release(), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_assumptions_with_condition(
    const LmValue* value, const LmValue* condition) noexcept {
    return abi_result_call(__func__, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(value);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return extend(assumptions, cas::condition_argument(condition, __func__), __func__);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_assumptions_query_condition(
    const LmValue* value, const LmValue* condition) noexcept {
    return abi_result_call(__func__, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(value);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        return truth_result(kernel_take(lmcas::semantics::query(
            cas::condition_argument(condition, __func__), math_context()), __func__), __func__);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_assumptions_facts(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        const auto& snapshot = checked_object<AssumptionsObj>(value)->snapshot();
        return result_ok(snapshot ? conditions_value(snapshot->facts()) : conditions_value({}));
    });
}
