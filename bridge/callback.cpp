#include "bridge/callback.hpp"
#include "bridge/value.hpp"
#include "runtime/math_context.hpp"
#include "runtime/numeric.hpp"
#include "runtime/vm.hpp"

namespace lmx::bridge {
namespace {
using runtime::Value;

Value callback_vector(const std::vector<lmcas::Expression>& input,
                      lmcas::Context& context, const char* operation) {
    static constexpr uint8_t descriptor[] = {
        7, 6, 0, 0, 0, 'v', 'e', 'c', 't', 'o', 'r',
        1, 0, 0, 0, 2, 0, 0, 0, 1, 0};
    static const auto contract = runtime::native_numeric_contract(descriptor, sizeof(descriptor));
    Value value(kernel_take(lmcas::vector(input, context), operation));
    runtime::declare_value_type(value, contract);
    return value;
}

std::vector<lmcas::Expression> callback_elements(
    Value value, std::size_t dimension, bool matrix, const char* operation) {
    auto expression = runtime::numeric_expression(value);
    const auto shape = expression.shape();
    if (!shape || (matrix
        ? expression.kind() != lmcas::ExpressionKind::Matrix ||
          shape->rows != dimension || shape->cols != dimension
        : expression.kind() != lmcas::ExpressionKind::Vector ||
          expression.child_count() != dimension)) {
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
} // namespace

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

void NumericalCallbacks::rethrow() const {
    if (error_) throw runtime::VmFault(*error_);
    if (exception_) std::rethrow_exception(exception_);
}

lmcas::numeric::Callback NumericalCallbacks::scalar(runtime::Value function) {
    return [this, function = std::move(function)](
        const lmcas::Expression& input, lmcas::Context&) {
        return invoke<lmcas::Expression>([&] {
            const Value argument(input);
            return runtime::numeric_expression(
                invoke_callback(function, std::span(&argument, 1), operation_));
        });
    };
}

lmcas::optimization::ScalarCallback NumericalCallbacks::objective(runtime::Value function) {
    return [this, function = std::move(function)](
        const std::vector<lmcas::Expression>& input, lmcas::Context& context) {
        return invoke<lmcas::Expression>([&] {
            const Value argument = callback_vector(input, context, operation_);
            return runtime::numeric_expression(
                invoke_callback(function, std::span(&argument, 1), operation_));
        });
    };
}

lmcas::optimization::VectorCallback NumericalCallbacks::vector(
    runtime::Value function, bool matrix) {
    return [this, function = std::move(function), matrix](
        const std::vector<lmcas::Expression>& input, lmcas::Context& context) {
        return invoke<std::vector<lmcas::Expression>>([&] {
            const Value argument = callback_vector(input, context, operation_);
            return callback_elements(
                invoke_callback(function, std::span(&argument, 1), operation_),
                input.size(), matrix, operation_);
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
            return callback_elements(invoke_callback(function, arguments, operation_),
                                     input.size(), matrix, operation_);
        });
    };
}

} // namespace lmx::bridge
