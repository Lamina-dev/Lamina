#include "runtime/builtin.hpp"
#include "bridge/value.hpp"
#include "bridge/conversions.hpp"
#include "bridge/result.hpp"
#include "runtime/math_context.hpp"
#include <lmcas/fft.hpp>

using namespace lmx::bridge;

namespace {
Value fft_transform(const char* operation, const Value* values,
                      lmcas::fft::Direction direction, LmInt precision) {
    auto& context = lmx::runtime::math_context();
    auto elements = array_expressions(checked_object<ArrayObj>(values), operation);
    if (elements.empty())
        throw lmx::runtime::VmFault({MathErrorCode::EmptyInput, operation, "fft: input must not be empty"});
    auto input = kernel_take(lmcas::vector(std::move(elements), context), operation);
    auto output = kernel_take(lmcas::fft::transform(
        std::move(input), direction, precision, context), operation);
    auto result = make_owned_object<ArrayObj>();
    for (std::size_t i = 0; i < output.child_count(); ++i)
        result->append(Value(kernel_take(output.child(i), operation)));
    return Value(result.release(), ValueKind::Obj);
}
} // namespace

namespace lmx::runtime::builtins {
Value fft_fast_fourier_transform_forward(BuiltinArgs args) {
    const auto* values = &args[0];
    const auto precision = concrete_integer(args[1], "fft");
    const char* operation = "fft";
    return fft_transform(operation, values, lmcas::fft::Direction::Forward, precision);
}

Value fft_fast_fourier_transform_inverse(BuiltinArgs args) {
    const auto* values = &args[0];
    const auto precision = concrete_integer(args[1], "ifft");
    const char* operation = "ifft";
    return fft_transform(operation, values, lmcas::fft::Direction::Inverse, precision);
}
} // namespace lmx::runtime::builtins
