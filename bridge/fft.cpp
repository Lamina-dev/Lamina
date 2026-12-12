#include "bridge/value.hpp"
#include "bridge/conversions.hpp"
#include "bridge/result.hpp"
#include "runtime/math_context.hpp"
#include <lmcas/fft.hpp>

using namespace lmx::bridge;

namespace {
AdtObj* fft_transform(const char* operation, const LmValue* values,
                      lmcas::fft::Direction direction, LmInt precision) {
    auto& context = lmx::runtime::math_context();
    auto elements = array_expressions(checked_object<ArrayObj>(values), operation);
    if (elements.empty())
        return result_error(MathErrorCode::EmptyInput, operation, "fft: input must not be empty");
    auto input = kernel_take(lmcas::vector(std::move(elements), context), operation);
    auto output = kernel_take(lmcas::fft::transform(
        std::move(input), direction, precision, context), operation);
    auto result = make_owned_object<ArrayObj>();
    for (std::size_t i = 0; i < output.child_count(); ++i)
        result->append(Value(kernel_take(output.child(i), operation)));
    return result_ok(result.release(), ValueKind::Obj);
}
} // namespace

extern "C" LM_API LmValue* lmx_kernel_fast_fourier_transform_forward(
    const LmValue* values, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return fft_transform(operation, values, lmcas::fft::Direction::Forward, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_fast_fourier_transform_inverse(
    const LmValue* values, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return fft_transform(operation, values, lmcas::fft::Direction::Inverse, precision);
    });
}
