#include "runtime/builtin.hpp"
#include "bridge/value.hpp"
#include "bridge/calculus_internal.hpp"
#include "bridge/callback.hpp"
#include "runtime/math_context.hpp"
#include "runtime/numeric.hpp"
#include "runtime/object/tuple.hpp"
#include <lmcas/numeric_root.hpp>
#include <lmcas/numbers.hpp>
#include <algorithm>
#include <string>

using namespace lmx::bridge;

namespace {
Value run_root_solver(
    const char* operation, lmcas::numeric::RootMethod method,
    const Value* function, const Value* derivative,
    const Value* first, const Value* second,
    const Value* abs_tol, const Value* rel_tol,
    LmInt max_iterations, LmInt precision, const Value* residual_tol = nullptr) {
    if (max_iterations <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation,
                            "nonlinear: iteration count must be positive"});
    auto& context = lmx::runtime::math_context();
    NumericalCallbacks callbacks(operation);
    auto zero = kernel_take(lmcas::integer(0, context), operation);
    const auto absolute = math_argument(abs_tol);
    lmcas::numeric::RootControls controls{
        method == lmcas::numeric::RootMethod::Bisection ? zero : residual_tol ? math_argument(residual_tol) : absolute,
        absolute, math_argument(rel_tol), zero, std::nullopt, static_cast<std::size_t>(max_iterations)};
    controls.relative_residual = !residual_tol && method != lmcas::numeric::RootMethod::Bisection;
    if (method == lmcas::numeric::RootMethod::Newton && !derivative) {
        // Balance the centered difference's O(h^2) error against roundoff divided by h.
        const auto digits = std::max<LmInt>(1, precision / 3);
        controls.derivative_step = kernel_take(lmcas::exact("1e-" + std::to_string(digits), context), operation);
    }
    lmcas::numeric::RootProblem problem{
        method, std::move(controls), callbacks.scalar(*function),
        derivative ? callbacks.scalar(*derivative) : lmcas::numeric::Callback{},
        std::nullopt, std::nullopt, std::nullopt, std::nullopt};
    if (method == lmcas::numeric::RootMethod::Bisection) {
        problem.lower = math_argument(first);
        problem.upper = math_argument(second);
    } else {
        problem.initial = math_argument(first);
        if (second) problem.second_initial = math_argument(second);
    }
    auto outcome = lmcas::numeric::root(problem, precision, context);
    callbacks.rethrow(outcome);
    auto output = kernel_take(std::move(outcome), operation);
    if (!output.point)
        throw lmx::runtime::VmFault({MathErrorCode::ConvergenceFailure, operation,
                            "nonlinear: no completed iterate"});
    using Stop = lmcas::numeric::RootStop;
    const char* reason = nullptr;
    switch (output.stop) {
    case Stop::ResidualTolerance: reason = "residual_tolerance"; break;
    case Stop::BracketTolerance: reason = "bracket_tolerance"; break;
    case Stop::StepTolerance: reason = "step_tolerance"; break;
    case Stop::IterationLimit: reason = "iteration_limit"; break;
    case Stop::DerivativeLimit: reason = "derivative_limit"; break;
    case Stop::StepSizeLimit: reason = "step_size_limit"; break;
    case Stop::SecantLimit: reason = "secant_limit"; break;
    case Stop::RoundoffLimit: reason = "roundoff_limit"; break;
    case Stop::Stagnation: reason = "stagnation"; break;
    }
    return callbacks.result(lmx::runtime::tuple_value({Value(output.converged()),
        Value(kernel_take(lmcas::numbers::from_unsigned(output.iterations, context), operation)),
        Value(std::move(output.point->value)), Value(std::move(output.point->function_value)),
        Value(std::move(output.point->absolute_residual)), take_object_value(make_owned_object<StringObj>(reason))}));
}
} // namespace

namespace lmx::runtime::builtins {
Value nonlinear_isolate(BuiltinArgs args) {
    constexpr auto operation = "isolate";
    auto variable = checked_symbol(math_argument(&args[1]), operation);
    auto lower = math_argument(&args[2]), upper = math_argument(&args[3]);
    auto premises = calculus_internal::interval_conditions(args[0], variable, lower, upper, operation);
    const auto depth = calculus_internal::index(concrete_integer(args[5], operation), operation);
    auto isolation = kernel_take(lmcas::numeric::isolate_roots(math_argument(&args[0]),
        std::move(variable), std::move(lower), std::move(upper), {math_argument(&args[4]), depth},
        concrete_integer(args[6], operation), math_context()), operation);
    auto intervals = make_owned_object<ArrayObj>(isolation.intervals.size());
    for (std::size_t i = 0; i < isolation.intervals.size(); ++i) {
        auto& interval = isolation.intervals[i];
        intervals->store(static_cast<LmInt>(i), tuple_value({
            Value(std::move(interval.lower)), Value(std::move(interval.upper)), Value(interval.unique)}));
    }
    auto result = tuple_value({take_object_value(std::move(intervals), ValueKind::Obj), Value(isolation.complete)});
    return with_conditions(with_conditions(std::move(result), isolation.conditions), premises);
}

Value nonlinear_nonlinear_equations_bisection(BuiltinArgs args) {
    const auto* function = &args[0];
    const auto* left = &args[1];
    const auto* right = &args[2];
    const auto* abs_tol = &args[3];
    const auto* rel_tol = &args[4];
    const auto max_iterations = concrete_integer(args[5], "bisection");
    const auto precision = concrete_integer(args[6], "bisection");
    const char* operation = "bisection";
    return run_root_solver(operation, lmcas::numeric::RootMethod::Bisection,
        function, nullptr, left, right, abs_tol, rel_tol, max_iterations, precision);
}

Value nonlinear_nonlinear_equations_newton(BuiltinArgs args) {
    const auto* function = &args[0];
    const auto* initial = &args[1];
    const auto* abs_tol = &args[2];
    const auto* rel_tol = &args[3];
    const auto max_iterations = concrete_integer(args[4], "newton");
    const auto precision = concrete_integer(args[5], "newton");
    const char* operation = "newton";
    return run_root_solver(operation, lmcas::numeric::RootMethod::Newton,
        function, nullptr, initial, nullptr, abs_tol, rel_tol, max_iterations, precision);
}

Value nonlinear_nonlinear_equations_newton_with_derivative(BuiltinArgs args) {
    const auto* function = &args[0];
    const auto* derivative = &args[1];
    const auto* initial = &args[2];
    const auto* abs_tol = &args[3];
    const auto* rel_tol = &args[4];
    const auto max_iterations = concrete_integer(args[5], "newton");
    const auto precision = concrete_integer(args[6], "newton");
    const char* operation = "newton";
    return run_root_solver(operation, lmcas::numeric::RootMethod::Newton,
        function, derivative, initial, nullptr, abs_tol, rel_tol, max_iterations, precision);
}

Value nonlinear_nonlinear_equations_secant(BuiltinArgs args) {
    const auto* function = &args[0];
    const auto* first = &args[1];
    const auto* second = &args[2];
    const auto* abs_tol = &args[3];
    const auto* rel_tol = &args[4];
    const auto max_iterations = concrete_integer(args[5], "secant");
    const auto precision = concrete_integer(args[6], "secant");
    const char* operation = "secant";
    return run_root_solver(operation, lmcas::numeric::RootMethod::Secant,
        function, nullptr, first, second, abs_tol, rel_tol, max_iterations, precision);
}

Value nonlinear_newton_residual(BuiltinArgs args) {
    return run_root_solver("newton", lmcas::numeric::RootMethod::Newton,
        &args[0], nullptr, &args[1], nullptr, &args[2], &args[3],
        concrete_integer(args[5], "newton"), concrete_integer(args[6], "newton"), &args[4]);
}

Value nonlinear_newton_derivative_residual(BuiltinArgs args) {
    return run_root_solver("newton", lmcas::numeric::RootMethod::Newton,
        &args[0], &args[1], &args[2], nullptr, &args[3], &args[4],
        concrete_integer(args[6], "newton"), concrete_integer(args[7], "newton"), &args[5]);
}

Value nonlinear_secant_residual(BuiltinArgs args) {
    return run_root_solver("secant", lmcas::numeric::RootMethod::Secant,
        &args[0], nullptr, &args[1], &args[2], &args[3], &args[4],
        concrete_integer(args[6], "secant"), concrete_integer(args[7], "secant"), &args[5]);
}
} // namespace lmx::runtime::builtins
