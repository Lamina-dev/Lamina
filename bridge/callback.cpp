#include "bridge/callback.hpp"
#include "bridge/value.hpp"
#include "runtime/math_context.hpp"
#include "runtime/numeric.hpp"
#include "runtime/vm.hpp"

namespace lmx::bridge {
namespace {
using runtime::Value;

Value callback_vector(lmcas::Expression input) {
    static constexpr uint8_t descriptor[] = {
        7, 6, 0, 0, 0, 'v', 'e', 'c', 't', 'o', 'r',
        1, 0, 0, 0, 2, 0, 0, 0, 1, 0};
    static const auto contract = runtime::native_numeric_contract(descriptor, sizeof(descriptor));
    Value value(std::move(input));
    runtime::declare_value_type(value, contract);
    return value;
}

Value callback_vector(const std::vector<lmcas::Expression>& input,
                      lmcas::Context& context, const char* operation) {
    return callback_vector(kernel_take(lmcas::vector(input, context), operation));
}

std::vector<lmcas::Expression> callback_elements(
    const lmcas::Expression& expression, std::size_t dimension, bool matrix, const char* operation,
    std::size_t* residual_count = nullptr) {
    const auto shape = expression.shape();
    if (residual_count && !matrix && !*residual_count)
        *residual_count = expression.child_count();
    const auto rows = residual_count ? *residual_count : dimension;
    if (!shape || !rows || (matrix
        ? expression.kind() != lmcas::ExpressionKind::Matrix ||
          shape->rows != rows || shape->cols != dimension
        : expression.kind() != lmcas::ExpressionKind::Vector ||
          expression.child_count() != rows)) {
        throw runtime::VmFault(runtime::MathError{
            runtime::MathErrorCode::DimensionMismatch, operation,
            "callback returned an invalid dimension"});
    }
    std::vector<lmcas::Expression> result;
    result.reserve(expression.child_count());
    for (std::size_t i = 0; i < expression.child_count(); ++i)
        result.emplace_back(kernel_take(expression.child(i), operation));
    return result;
}

runtime::Value invoke_callback(const runtime::Value& function,
                              std::span<const runtime::Value> arguments,
                              const char* operation) {
    if (function.kind == runtime::ValueKind::Obj && function.obj &&
        function.obj->get_kind() == runtime::ObjectKind::SymbolicFunction)
        return runtime::symbolic_call(function, arguments.data() + arguments.size(),
                                      arguments.size());
    auto* vm = runtime::LaminaVM::current();
    if (!vm)
        throw runtime::VmFault(runtime::MathError{
            runtime::MathErrorCode::CallbackFailure, operation,
            "Lamina callback invoked outside an active VM"});
    auto result = vm->invoke(function, arguments);
    if (!result) throw runtime::VmFault(std::move(result.error()));
    return std::move(*result);
}

} // namespace

lmcas::Expression NumericalCallbacks::evaluate(
    const runtime::Value& function, std::span<const runtime::Value> arguments) {
    auto value = invoke_callback(function, arguments, operation_);
    auto expression = runtime::numeric_expression(value);
    runtime::collect_conditions(value, conditions_);
    return expression;
}

lmcas::Outcome<lmcas::Expression> NumericalCallbacks::apply(
    const runtime::Value& function, const lmcas::Expression& input) {
    return invoke<lmcas::Expression>([&] {
        const Value argument = callback_vector(input);
        return evaluate(function, std::span(&argument, 1));
    });
}

lmcas::numeric::Callback NumericalCallbacks::scalar(runtime::Value function) {
    return [this, function = std::move(function)](
        const lmcas::Expression& input, lmcas::Context&) {
        return invoke<lmcas::Expression>([&] {
            const Value argument(input);
            return evaluate(function, std::span(&argument, 1));
        });
    };
}

lmcas::optimization::ScalarCallback NumericalCallbacks::objective(runtime::Value function) {
    return [this, function = std::move(function)](
        const std::vector<lmcas::Expression>& input, lmcas::Context& context) {
        return invoke<lmcas::Expression>([&] {
            const Value argument = callback_vector(input, context, operation_);
            return evaluate(function, std::span(&argument, 1));
        });
    };
}

lmcas::optimization::VectorCallback NumericalCallbacks::vector(
    runtime::Value function, bool matrix, bool least_squares) {
    return [this, function = std::move(function), matrix, least_squares](
        const std::vector<lmcas::Expression>& input, lmcas::Context& context) {
        return invoke<std::vector<lmcas::Expression>>([&] {
            const Value argument = callback_vector(input, context, operation_);
            return callback_elements(evaluate(function, std::span(&argument, 1)),
                input.size(), matrix, operation_, least_squares ? &residual_count_ : nullptr);
        });
    };
}

lmcas::ode::Callback NumericalCallbacks::ode(runtime::Value function, bool matrix) {
    return [this, function = std::move(function), matrix](
        const lmcas::Expression& time, const std::vector<lmcas::Expression>& input,
        lmcas::Context& context) {
        return invoke<std::vector<lmcas::Expression>>([&] {
            const Value arguments[] = {
                Value(time), callback_vector(input, context, operation_)
            };
            return callback_elements(evaluate(function, arguments),
                                     input.size(), matrix, operation_);
        });
    };
}

lmcas::ode::Callback NumericalCallbacks::ode_event(runtime::Value function) {
    return [this, function = std::move(function)](
        const lmcas::Expression& time, const std::vector<lmcas::Expression>& input,
        lmcas::Context& context) {
        return invoke<std::vector<lmcas::Expression>>([&] {
            const Value arguments[] = {
                Value(time), callback_vector(input, context, operation_)
            };
            return std::vector<lmcas::Expression>{evaluate(function, arguments)};
        });
    };
}

} // namespace lmx::bridge
