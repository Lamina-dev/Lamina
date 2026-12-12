#include "bridge/value.hpp"
#include "bridge/result.hpp"
#include "runtime/math_context.hpp"
#include <lmcas/interpolation.hpp>

using namespace lmx::bridge;

namespace {
AdtObj* interpolate_1d(const char* operation, lmcas::interpolation::Method method,
                     const LmValue* x, const LmValue* y, const LmValue* query,
                     LmInt precision) {
    auto& context = lmx::runtime::math_context();
    lmcas::interpolation::Problem problem{
        method, {lmcas::interpolation::Boundary::Natural, std::nullopt, std::nullopt,
                 std::nullopt, std::nullopt},
        math_argument(x), math_argument(y), math_argument(query)};
    if (method == lmcas::interpolation::Method::Akima)
        problem.controls.akima_tolerance = kernel_take(lmcas::exact("1e-30", context), operation);
    return result_ok(Value(kernel_take(lmcas::interpolation::evaluate(problem, precision, context), operation)));
}

AdtObj* interpolate_2d(const char* operation, lmcas::interpolation::GridMethod method,
                     const LmValue* x, const LmValue* y, const LmValue* values,
                     const LmValue* query_x, const LmValue* query_y, LmInt precision) {
    lmcas::interpolation::GridProblem problem{
        method, math_argument(x), math_argument(y), math_argument(values),
        math_argument(query_x), math_argument(query_y)};
    return result_ok(Value(kernel_take(lmcas::interpolation::evaluate_grid(
        problem, precision, lmx::runtime::math_context()), operation)));
}
} // namespace

extern "C" LM_API LmValue* lmx_kernel_interpolation_linear(
    const LmValue* x, const LmValue* y, const LmValue* query, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return interpolate_1d(operation, lmcas::interpolation::Method::Linear, x, y, query, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_interpolation_lagrange(
    const LmValue* x, const LmValue* y, const LmValue* query, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return interpolate_1d(operation, lmcas::interpolation::Method::Lagrange, x, y, query, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_interpolation_cubic_spline(
    const LmValue* x, const LmValue* y, const LmValue* query, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return interpolate_1d(operation, lmcas::interpolation::Method::CubicSpline, x, y, query, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_interpolation_piecewise_cubic_hermite(
    const LmValue* x, const LmValue* y, const LmValue* query, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return interpolate_1d(operation, lmcas::interpolation::Method::PCHIP, x, y, query, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_interpolation_akima(
    const LmValue* x, const LmValue* y, const LmValue* query, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return interpolate_1d(operation, lmcas::interpolation::Method::Akima, x, y, query, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_interpolation_bilinear(
    const LmValue* x, const LmValue* y, const LmValue* values,
    const LmValue* query_x, const LmValue* query_y, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return interpolate_2d(operation, lmcas::interpolation::GridMethod::Bilinear,
                              x, y, values, query_x, query_y, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_interpolation_bicubic(
    const LmValue* x, const LmValue* y, const LmValue* values,
    const LmValue* query_x, const LmValue* query_y, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return interpolate_2d(operation, lmcas::interpolation::GridMethod::Bicubic,
                              x, y, values, query_x, query_y, precision);
    });
}
