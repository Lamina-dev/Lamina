#include "runtime/builtin.hpp"
#include "bridge/value.hpp"
#include "bridge/result.hpp"
#include "runtime/math_context.hpp"
#include <lmcas/interpolation.hpp>

using namespace lmx::bridge;

namespace {
Value interpolate_1d(const char* operation, lmcas::interpolation::Method method,
                     const Value* x, const Value* y, const Value* query,
                     LmInt precision) {
    auto& context = lmx::runtime::math_context();
    lmcas::interpolation::Problem problem{
        method, {lmcas::interpolation::Boundary::Natural, std::nullopt, std::nullopt,
                 std::nullopt, std::nullopt},
        math_argument(x), math_argument(y), math_argument(query)};
    if (method == lmcas::interpolation::Method::Akima)
        problem.controls.akima_tolerance = kernel_take(lmcas::integer(0, context), operation);
    return Value(kernel_take(lmcas::interpolation::evaluate(problem, precision, context), operation));
}

Value interpolate_2d(const char* operation, lmcas::interpolation::GridMethod method,
                     const Value* x, const Value* y, const Value* values,
                     const Value* query_x, const Value* query_y, LmInt precision) {
    lmcas::interpolation::GridProblem problem{
        method, math_argument(x), math_argument(y), math_argument(values),
        math_argument(query_x), math_argument(query_y)};
    return Value(kernel_take(lmcas::interpolation::evaluate_grid(
        problem, precision, lmx::runtime::math_context()), operation));
}
} // namespace

namespace lmx::runtime::builtins {
Value interpolate_interpolation_linear(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* y = &args[1];
    const auto* query = &args[2];
    const auto precision = concrete_integer(args[3], "linear");
    const char* operation = "linear";
    return interpolate_1d(operation, lmcas::interpolation::Method::Linear, x, y, query, precision);
}

Value interpolate_interpolation_lagrange(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* y = &args[1];
    const auto* query = &args[2];
    const auto precision = concrete_integer(args[3], "lagrange");
    const char* operation = "lagrange";
    return interpolate_1d(operation, lmcas::interpolation::Method::Lagrange, x, y, query, precision);
}

Value interpolate_interpolation_cubic_spline(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* y = &args[1];
    const auto* query = &args[2];
    const auto precision = concrete_integer(args[3], "cubic_spline");
    const char* operation = "cubic_spline";
    return interpolate_1d(operation, lmcas::interpolation::Method::CubicSpline, x, y, query, precision);
}

Value interpolate_interpolation_piecewise_cubic_hermite(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* y = &args[1];
    const auto* query = &args[2];
    const auto precision = concrete_integer(args[3], "pchip");
    const char* operation = "pchip";
    return interpolate_1d(operation, lmcas::interpolation::Method::PCHIP, x, y, query, precision);
}

Value interpolate_interpolation_akima(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* y = &args[1];
    const auto* query = &args[2];
    const auto precision = concrete_integer(args[3], "akima");
    const char* operation = "akima";
    return interpolate_1d(operation, lmcas::interpolation::Method::Akima, x, y, query, precision);
}

Value interpolate_interpolation_bilinear(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* y = &args[1];
    const auto* values = &args[2];
    const auto* query_x = &args[3];
    const auto* query_y = &args[4];
    const auto precision = concrete_integer(args[5], "bilinear");
    const char* operation = "bilinear";
    return interpolate_2d(operation, lmcas::interpolation::GridMethod::Bilinear,
                          x, y, values, query_x, query_y, precision);
}

Value interpolate_interpolation_bicubic(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* y = &args[1];
    const auto* values = &args[2];
    const auto* query_x = &args[3];
    const auto* query_y = &args[4];
    const auto precision = concrete_integer(args[5], "bicubic");
    const char* operation = "bicubic";
    return interpolate_2d(operation, lmcas::interpolation::GridMethod::Bicubic,
                          x, y, values, query_x, query_y, precision);
}
} // namespace lmx::runtime::builtins
