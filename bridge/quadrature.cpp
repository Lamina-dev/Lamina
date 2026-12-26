#include "runtime/builtin.hpp"
#include "bridge/value.hpp"
#include "bridge/result.hpp"
#include "bridge/callback.hpp"
#include "bridge/conversions.hpp"
#include "runtime/math_context.hpp"
#include "runtime/numeric.hpp"
#include "runtime/object/tuple.hpp"
#include <lmcas/numeric_quadrature.hpp>
#include <lmcas/numbers.hpp>
#include <limits>

using namespace lmx::bridge;

namespace {
Value integrate(
    const char* operation, lmcas::numeric::QuadratureMethod method,
    const Value* function, const Value* lower, const Value* upper,
    const Value* absolute_tolerance, const Value* relative_tolerance,
    LmInt count, LmInt precision, bool estimate, const Value* points = nullptr) {
    using Method = lmcas::numeric::QuadratureMethod;
    if (count <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation,
                            "integrate: invalid count"});
    if (static_cast<std::uintmax_t>(count) > std::numeric_limits<std::size_t>::max())
        throw lmx::runtime::VmFault({MathErrorCode::NumericalRange, operation,
                            "integrate: count exceeds size_t range"});
    auto& context = lmx::runtime::math_context();
    const auto size = static_cast<std::size_t>(count);
    lmcas::numeric::QuadratureControls controls{
        size, size, std::nullopt, std::nullopt, size,
        method == Method::TanhSinh ? lmcas::Budget::unlimited : size,
        method == Method::TanhSinh ? size : lmcas::Budget::unlimited};
    if (absolute_tolerance) controls.absolute_tolerance = math_argument(absolute_tolerance);
    if (relative_tolerance) controls.relative_tolerance = math_argument(relative_tolerance);
    else if (estimate) controls.relative_tolerance = kernel_take(lmcas::integer(0, context), operation);
    if (points) controls.breakpoints = array_expressions(checked_object<ArrayObj>(points), operation);
    NumericalCallbacks callbacks(operation);
    lmcas::numeric::QuadratureProblem problem{
        method, std::move(controls), callbacks.scalar(*function),
        std::nullopt, std::nullopt};
    if (lower) problem.lower = math_argument(lower);
    if (upper) problem.upper = math_argument(upper);
    auto outcome = lmcas::numeric::quadrature(problem, precision, context);
    callbacks.rethrow(outcome);
    auto output = kernel_take(std::move(outcome), operation);
    using Stop = lmcas::numeric::QuadratureStop;
    const char* reason = "ok";
    switch (output.stop) {
    case Stop::Complete: break;
    case Stop::DepthLimit: reason = "warning_max_depth"; break;
    case Stop::EvaluationLimit: reason = "evaluation_limit"; break;
    case Stop::LevelLimit: reason = "level_limit"; break;
    case Stop::RoundoffLimit: reason = "roundoff_limit"; break;
    }
    if (!output.value || (estimate && !output.absolute_error))
        throw lmx::runtime::VmFault({MathErrorCode::ConvergenceFailure, operation,
                            output.stop == Stop::Complete ? "integrate: no completed estimate" : reason});
    if (!estimate) return callbacks.result(Value(std::move(*output.value)));
    return callbacks.result(lmx::runtime::tuple_value({
        Value(std::move(*output.value)), Value(std::move(*output.absolute_error)),
        Value(kernel_take(lmcas::numbers::from_unsigned(output.evaluations, context), operation)),
        take_object_value(make_owned_object<StringObj>(reason))}));
}
} // namespace

namespace lmx::runtime::builtins {
static Value adaptive(BuiltinArgs args, const Value* points) {
    const auto max_depth = concrete_integer(args[5], "adaptive");
    const auto precision = concrete_integer(args[6], "adaptive");
    return integrate("adaptive", lmcas::numeric::QuadratureMethod::GaussKronrod,
        &args[0], &args[1], &args[2], &args[3], &args[4], max_depth, precision, true, points);
}

Value integrate_integration_adaptive(BuiltinArgs args) { return adaptive(args, nullptr); }
Value integrate_integration_adaptive_points(BuiltinArgs args) { return adaptive(args, &args[7]); }

Value integrate_integration_trapezoid(BuiltinArgs args) {
    const auto* function = &args[0];
    const auto* lower = &args[1];
    const auto* upper = &args[2];
    const auto intervals = concrete_integer(args[3], "trapezoid");
    const auto precision = concrete_integer(args[4], "trapezoid");
    const char* operation = "trapezoid";
    return integrate(operation, lmcas::numeric::QuadratureMethod::Trapezoid,
        function, lower, upper, nullptr, nullptr,
        intervals, precision, false);
}

Value integrate_integration_simpson(BuiltinArgs args) {
    const auto* function = &args[0];
    const auto* lower = &args[1];
    const auto* upper = &args[2];
    const auto intervals = concrete_integer(args[3], "simpson");
    const auto precision = concrete_integer(args[4], "simpson");
    const char* operation = "simpson";
    return integrate(operation, lmcas::numeric::QuadratureMethod::Simpson,
        function, lower, upper, nullptr, nullptr,
        intervals, precision, false);
}

Value integrate_integration_gauss_legendre(BuiltinArgs args) {
    const auto* function = &args[0];
    const auto* lower = &args[1];
    const auto* upper = &args[2];
    const auto order = concrete_integer(args[3], "gauss_legendre");
    const auto precision = concrete_integer(args[4], "gauss_legendre");
    const char* operation = "gauss_legendre";
    return integrate(operation, lmcas::numeric::QuadratureMethod::Legendre,
        function, lower, upper, nullptr, nullptr,
        order, precision, false);
}

Value integrate_integration_gauss_hermite(BuiltinArgs args) {
    const auto* function = &args[0];
    const auto order = concrete_integer(args[1], "gauss_hermite");
    const auto precision = concrete_integer(args[2], "gauss_hermite");
    const char* operation = "gauss_hermite";
    return integrate(operation, lmcas::numeric::QuadratureMethod::Hermite,
        function, nullptr, nullptr, nullptr, nullptr,
        order, precision, false);
}

Value integrate_integration_gauss_laguerre(BuiltinArgs args) {
    const auto* function = &args[0];
    const auto order = concrete_integer(args[1], "gauss_laguerre");
    const auto precision = concrete_integer(args[2], "gauss_laguerre");
    const char* operation = "gauss_laguerre";
    return integrate(operation, lmcas::numeric::QuadratureMethod::Laguerre,
        function, nullptr, nullptr, nullptr, nullptr,
        order, precision, false);
}

Value integrate_integration_romberg(BuiltinArgs args) {
    const auto* function = &args[0];
    const auto* lower = &args[1];
    const auto* upper = &args[2];
    const auto* tolerance = &args[3];
    const auto max_iterations = concrete_integer(args[4], "romberg");
    const auto precision = concrete_integer(args[5], "romberg");
    const char* operation = "romberg";
    return integrate(operation, lmcas::numeric::QuadratureMethod::Romberg,
        function, lower, upper, tolerance, nullptr,
        max_iterations, precision, true);
}

Value integrate_integration_tanh_sinh(BuiltinArgs args) {
    const auto* function = &args[0];
    const auto* lower = &args[1];
    const auto* upper = &args[2];
    const auto* tolerance = &args[3];
    const auto max_nodes = concrete_integer(args[4], "tanh_sinh");
    const auto precision = concrete_integer(args[5], "tanh_sinh");
    const char* operation = "tanh_sinh";
    return integrate(operation, lmcas::numeric::QuadratureMethod::TanhSinh,
        function, lower, upper, tolerance, nullptr,
        max_nodes, precision, true);
}
} // namespace lmx::runtime::builtins
