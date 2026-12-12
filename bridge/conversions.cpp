#include "bridge/conversions.hpp"
#include "bridge/result.hpp"

#include <limits>

namespace lmx::bridge {
namespace {
void sequence_budget(std::size_t count, const char* operation) {
    const auto& context = runtime::math_context();
    if (count > context.budget().max_output_nodes ||
        count > static_cast<std::size_t>(std::numeric_limits<LmInt>::max()) ||
        (context.budget().max_steps != lmcas::Budget::unlimited &&
         (context.steps_used() > context.budget().max_steps ||
          count > context.budget().max_steps - context.steps_used())))
        throw runtime::VmFault(runtime::MathError{
            MathErrorCode::ResourceLimit, operation, "sequence exceeds the execution budget"});
}

[[noreturn]] void invalid(const char* operation, const char* message) {
    throw runtime::VmFault(runtime::MathError{MathErrorCode::InvalidArgument, operation, message});
}

}

std::vector<lmcas::Expression> array_expressions(const ArrayObj* array, const char* operation) {
    if (!array) invalid(operation, "null array");
    sequence_budget(array->values().size(), operation);
    std::vector<lmcas::Expression> result;
    result.reserve(array->values().size());
    for (const auto& value : array->values())
        result.push_back(runtime::numeric_expression(value));
    return result;
}

std::vector<lmcas::Expression> expression_elements(const LmValue* handle, const char* operation) {
    const auto& value = borrow_value(handle);
    if (runtime::is_object_value_kind(value.kind) && value.obj) {
        if (value.obj->get_kind() == runtime::ObjectKind::Array)
            return array_expressions(static_cast<const ArrayObj*>(value.obj), operation);
        if (value.obj->get_kind() == runtime::ObjectKind::Tuple) {
            const auto& tuple = *static_cast<const TupleObj*>(value.obj);
            sequence_budget(tuple.size(), operation);
            std::vector<lmcas::Expression> result;
            result.reserve(tuple.size());
            for (std::size_t i = 0; i < tuple.size(); ++i)
                result.push_back(runtime::numeric_expression(tuple.get(i)));
            return result;
        }
    }
    if (value.kind != ValueKind::Math) invalid(operation, "expected mathematical sequence");
    const auto& expression = value.math_val;
    if (expression.kind() != lmcas::ExpressionKind::Vector &&
        expression.kind() != lmcas::ExpressionKind::Matrix &&
        expression.kind() != lmcas::ExpressionKind::FiniteSet)
        invalid(operation, "expected an explicit mathematical sequence");
    sequence_budget(expression.child_count(), operation);
    std::vector<lmcas::Expression> result;
    result.reserve(expression.child_count());
    for (std::size_t i = 0; i < expression.child_count(); ++i)
        result.push_back(kernel_take(expression.child(i), operation));
    return result;
}

std::vector<std::string> array_strings(const ArrayObj* array, const char* operation) {
    if (!array) invalid(operation, "null array");
    sequence_budget(array->values().size(), operation);
    std::vector<std::string> result;
    result.reserve(array->values().size());
    for (const auto& value : array->values()) {
        if (value.kind != ValueKind::Obj || !value.obj ||
            value.obj->get_kind() != runtime::ObjectKind::String)
            invalid(operation, "array contains a non-text value");
        result.push_back(static_cast<const StringObj*>(value.obj)->to_string());
    }
    return result;
}

lmcas::Expression checked_symbol(lmcas::Expression value, const char* operation) {
    if (value.kind() != lmcas::ExpressionKind::Symbol)
        invalid(operation, "expected a single symbol");
    return value;
}

lmcas::Expression matrix_argument(const LmValue* handle, const char* operation) {
    const auto& value = borrow_value(handle);
    if (value.kind == ValueKind::Math) {
        const auto shape = value.math_val.shape();
        if (!shape)
            throw runtime::VmFault(runtime::MathError{
                MathErrorCode::Inconclusive, operation, "matrix shape is unresolved"});
        if (shape->kind != lmcas::ShapeKind::Matrix) invalid(operation, "expected matrix");
        return value.math_val;
    }
    const auto* rows = checked_object<const ArrayObj>(handle);
    const auto row_count = rows->values().size();
    const auto as_row = [&](const Value& row) -> const ArrayObj& {
        if (row.kind != ValueKind::Obj || !row.obj ||
            row.obj->get_kind() != runtime::ObjectKind::Array)
            invalid(operation, "matrix row must be an array");
        return *static_cast<const ArrayObj*>(row.obj);
    };
    const auto columns = row_count ? as_row(rows->values()[0]).values().size() : 0;
    if (columns && row_count > std::numeric_limits<std::size_t>::max() / columns)
        throw runtime::VmFault(runtime::MathError{
            MathErrorCode::ResourceLimit, operation, "matrix size overflow"});
    sequence_budget(row_count * columns, operation);
    std::vector<lmcas::Expression> elements;
    elements.reserve(row_count * columns);
    for (const auto& row : rows->values()) {
        const auto& cells = as_row(row).values();
        if (cells.size() != columns)
            throw runtime::VmFault(runtime::MathError{
                MathErrorCode::DimensionMismatch, operation, "matrix rows have different lengths"});
        for (const auto& cell : cells)
            elements.push_back(runtime::numeric_expression(cell));
    }
    return kernel_take(lmcas::matrix(row_count, columns, std::move(elements),
        runtime::math_context()), operation);
}

Value expressions_value(const std::vector<lmcas::Expression>& expressions) {
    sequence_budget(expressions.size(), "expression array");
    auto result = make_owned_object<ArrayObj>(expressions.size());
    for (std::size_t i = 0; i < expressions.size(); ++i)
        result->store(static_cast<LmInt>(i), Value(expressions[i]));
    return take_object_value(std::move(result));
}

Value conditions_value(const std::vector<lmcas::semantics::Condition>& conditions) {
    sequence_budget(conditions.size(), "conditions");
    auto result = make_owned_object<ArrayObj>(conditions.size());
    for (std::size_t i = 0; i < conditions.size(); ++i) {
        const auto& condition = conditions[i];
        const auto shape = condition.subject.shape();
        if (!shape) invalid("condition", "condition subject shape is unknown");
        const char* constructor = "Condition";
        switch (shape->kind) {
        case lmcas::ShapeKind::Scalar:
        case lmcas::ShapeKind::Proposition: break;
        case lmcas::ShapeKind::Vector: constructor = "VectorCondition"; break;
        case lmcas::ShapeKind::Matrix: constructor = "MatrixCondition"; break;
        case lmcas::ShapeKind::Set:
            constructor = condition.subject.kind() == lmcas::ExpressionKind::Interval
                ? "IntervalCondition" : "SetCondition";
            break;
        case lmcas::ShapeKind::Tensor: constructor = "TensorCondition"; break;
        }
        if (condition.scope) {
            if (shape->kind != lmcas::ShapeKind::Scalar ||
                condition.scope->variable.kind() != lmcas::ExpressionKind::Symbol ||
                condition.scope->interval.kind() != lmcas::ExpressionKind::Interval)
                invalid("condition", "invalid functional condition scope");
            constructor = "ScopedCondition";
        }
        const auto name = lmcas::semantics::property_name(condition.property);
        if (name.empty()) invalid("condition", "unknown mathematical property");
        std::vector<Value> fields;
        fields.reserve(condition.scope ? 5 : 3);
        fields.emplace_back(condition.subject);
        fields.push_back(take_object_value(make_owned_object<StringObj>(
            std::string(name))));
        fields.emplace_back(condition.truth);
        if (condition.scope) {
            fields.emplace_back(condition.scope->variable);
            fields.emplace_back(condition.scope->interval);
        }
        result->store(static_cast<LmInt>(i), take_object_value(
            make_owned_object<AdtObj>(adt_type::Condition, constructor, std::move(fields))));
    }
    return take_object_value(std::move(result));
}

} // namespace lmx::bridge
