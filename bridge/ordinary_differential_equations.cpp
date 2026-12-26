#include "runtime/builtin.hpp"
#include "runtime/numeric.hpp"
#include "bridge/value.hpp"
#include "bridge/conversions.hpp"
#include "bridge/result.hpp"
#include "bridge/callback.hpp"
#include "runtime/math_context.hpp"
#include <lmcas/numeric_ode.hpp>
#include <lmcas/numbers.hpp>

using namespace lmx::bridge;

namespace {
Value run_ode_solver(
    const char* operation, lmcas::ode::Method method,
    const Value* rhs, const Value* jacobian, const Value* initial,
    const Value* start, const Value* end, const Value* step,
    const Value* abs_tol, const Value* rel_tol, LmInt max_steps,
    LmInt precision, bool dense = false, const Value* event = nullptr,
    LmInt direction = 0, bool terminal = false) {
    if (direction < -1 || direction > 1)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation,
                            "ode: event direction must be -1, 0 or 1"});
    if (max_steps <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation,
                            "ode: step count must be positive"});
    if (math_argument(initial).kind() != lmcas::ExpressionKind::Vector)
        throw lmx::runtime::VmFault({MathErrorCode::DimensionMismatch, operation,
                            "ode: initial state must be a vector"});
    auto& context = lmx::runtime::math_context();
    const auto magnitude = math_argument(step);
    const bool adaptive = method == lmcas::ode::Method::CashKarp ||
        method == lmcas::ode::Method::SDIRK4 || method == lmcas::ode::Method::GRK4T;
    NumericalCallbacks callbacks(operation);
    lmcas::ode::IVP problem{
        math_argument(start), expression_elements(initial, operation),
        dense ? expression_elements(end, operation) : std::vector<lmcas::Expression>{math_argument(end)}, method,
        {magnitude, kernel_take(lmcas::integer(0, context), operation), math_argument(abs_tol),
         math_argument(rel_tol), static_cast<std::size_t>(max_steps), lmcas::Budget::unlimited,
         adaptive ? std::optional{magnitude} : std::nullopt},
        callbacks.ode(*rhs),
        jacobian ? callbacks.ode(*jacobian, true) : lmcas::ode::Callback{}, {}, dense,
        event ? callbacks.ode_event(*event) : lmcas::ode::Callback{}, static_cast<int>(direction), terminal};
    auto outcome = lmcas::ode::solve_ivp(problem, precision, context);
    callbacks.rethrow(outcome);
    auto output = kernel_take(std::move(outcome), operation);
    using Stop = lmcas::ode::Stop;
    const char* failure = "none";
    switch (output.stop) {
    case Stop::Complete: break;
    case Stop::Event: failure = "event"; break;
    case Stop::StepLimit: failure = "step_limit"; break;
    case Stop::StepSizeLimit: failure = "step_size_limit"; break;
    case Stop::RoundoffLimit: failure = "roundoff_limit"; break;
    case Stop::NewtonLimit: failure = "newton_limit"; break;
    case Stop::SingularJacobian: failure = "singular_jacobian"; break;
    case Stop::Stagnation: failure = "stagnation"; break;
    }
    auto state = [&](lmcas::ode::Sample& sample) {
        return Value(kernel_take(lmcas::vector(std::move(sample.state), context), operation));
    };
    auto last = lmx::runtime::tuple_value({
        state(output.last), Value(output.stop == Stop::Complete || output.stop == Stop::Event),
        Value(kernel_take(lmcas::numbers::from_unsigned(output.accepted_steps, context), operation)),
        Value(kernel_take(lmcas::numbers::from_unsigned(output.rhs_evaluations, context), operation)),
        Value(std::move(output.last.time)), take_object_value(make_owned_object<StringObj>(failure))});
    if (!dense) return callbacks.result(std::move(last));
    sequence_budget(output.events.size(), operation);
    auto samples = make_owned_object<ArrayObj>(output.samples.size());
    auto events = make_owned_object<ArrayObj>(output.events.size());
    for (std::size_t i = 0; i < output.samples.size(); ++i)
        samples->store(static_cast<LmInt>(i), state(output.samples[i]));
    for (std::size_t i = 0; i < output.events.size(); ++i) {
        auto& hit = output.events[i];
        events->store(static_cast<LmInt>(i), lmx::runtime::tuple_value({
            Value(std::move(hit.time)), state(hit)}));
    }
    return callbacks.result(lmx::runtime::tuple_value({
        take_object_value(std::move(samples)), take_object_value(std::move(events)), std::move(last)}));
}

Value solve_grid(lmx::runtime::BuiltinArgs args, bool with_event) {
    using Method = lmcas::ode::Method;
    const auto& name = checked_object<StringObj>(&args[0])->value();
    Method method;
    if (name == "euler") method = Method::Euler;
    else if (name == "rk4") method = Method::RK4;
    else if (name == "rk45") method = Method::CashKarp;
    else if (name == "implicit_euler") method = Method::ImplicitEuler;
    else if (name == "trapezoidal") method = Method::Trapezoidal;
    else if (name == "sdirk4") method = Method::SDIRK4;
    else if (name == "rosenbrock_grk4t") method = Method::GRK4T;
    else throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "solve_ivp", "ode: unknown method"});
    return run_ode_solver("solve_ivp", method, &args[1], nullptr,
        &args[2], &args[3], &args[4], &args[5], &args[6], &args[7],
        concrete_integer(args[8], "solve_ivp"), concrete_integer(args[9], "solve_ivp"), true,
        with_event ? &args[10] : nullptr, with_event ? concrete_integer(args[11], "solve_ivp") : 0,
        with_event && lmx::runtime::condition_value(args[12]));
}
} // namespace

namespace lmx::runtime::builtins {
Value ode_ordinary_differential_equations_solve_ivp(BuiltinArgs args) {
    return solve_grid(args, false);
}

Value ode_ordinary_differential_equations_solve_ivp_with_event(BuiltinArgs args) {
    return solve_grid(args, true);
}

Value ode_ordinary_differential_equations_euler(BuiltinArgs args) {
    const auto* rhs = &args[0];
    const auto* initial = &args[1];
    const auto* start = &args[2];
    const auto* end = &args[3];
    const auto* step = &args[4];
    const auto* abs_tol = &args[5];
    const auto* rel_tol = &args[6];
    const auto max_steps = concrete_integer(args[7], "euler");
    const auto precision = concrete_integer(args[8], "euler");
    const char* operation = "euler";
    return run_ode_solver(operation, lmcas::ode::Method::Euler,
        rhs, nullptr, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
}

Value ode_ordinary_differential_equations_runge_kutta_fourth_order(BuiltinArgs args) {
    const auto* rhs = &args[0];
    const auto* initial = &args[1];
    const auto* start = &args[2];
    const auto* end = &args[3];
    const auto* step = &args[4];
    const auto* abs_tol = &args[5];
    const auto* rel_tol = &args[6];
    const auto max_steps = concrete_integer(args[7], "rk4");
    const auto precision = concrete_integer(args[8], "rk4");
    const char* operation = "rk4";
    return run_ode_solver(operation, lmcas::ode::Method::RK4,
        rhs, nullptr, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
}

Value ode_ordinary_differential_equations_runge_kutta_fourth_fifth_order(BuiltinArgs args) {
    const auto* rhs = &args[0];
    const auto* initial = &args[1];
    const auto* start = &args[2];
    const auto* end = &args[3];
    const auto* step = &args[4];
    const auto* abs_tol = &args[5];
    const auto* rel_tol = &args[6];
    const auto max_steps = concrete_integer(args[7], "rk45");
    const auto precision = concrete_integer(args[8], "rk45");
    const char* operation = "rk45";
    return run_ode_solver(operation, lmcas::ode::Method::CashKarp,
        rhs, nullptr, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
}

Value ode_ordinary_differential_equations_implicit_euler(BuiltinArgs args) {
    const auto* rhs = &args[0];
    const auto* initial = &args[1];
    const auto* start = &args[2];
    const auto* end = &args[3];
    const auto* step = &args[4];
    const auto* abs_tol = &args[5];
    const auto* rel_tol = &args[6];
    const auto max_steps = concrete_integer(args[7], "implicit_euler");
    const auto precision = concrete_integer(args[8], "implicit_euler");
    const char* operation = "implicit_euler";
    return run_ode_solver(operation, lmcas::ode::Method::ImplicitEuler,
        rhs, nullptr, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
}

Value ode_ordinary_differential_equations_implicit_euler_with_jacobian(BuiltinArgs args) {
    const auto* rhs = &args[0];
    const auto* jacobian = &args[1];
    const auto* initial = &args[2];
    const auto* start = &args[3];
    const auto* end = &args[4];
    const auto* step = &args[5];
    const auto* abs_tol = &args[6];
    const auto* rel_tol = &args[7];
    const auto max_steps = concrete_integer(args[8], "implicit_euler");
    const auto precision = concrete_integer(args[9], "implicit_euler");
    const char* operation = "implicit_euler";
    return run_ode_solver(operation, lmcas::ode::Method::ImplicitEuler,
        rhs, jacobian, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
}

Value ode_ordinary_differential_equations_trapezoidal(BuiltinArgs args) {
    const auto* rhs = &args[0];
    const auto* initial = &args[1];
    const auto* start = &args[2];
    const auto* end = &args[3];
    const auto* step = &args[4];
    const auto* abs_tol = &args[5];
    const auto* rel_tol = &args[6];
    const auto max_steps = concrete_integer(args[7], "trapezoidal");
    const auto precision = concrete_integer(args[8], "trapezoidal");
    const char* operation = "trapezoidal";
    return run_ode_solver(operation, lmcas::ode::Method::Trapezoidal,
        rhs, nullptr, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
}

Value ode_ordinary_differential_equations_trapezoidal_with_jacobian(BuiltinArgs args) {
    const auto* rhs = &args[0];
    const auto* jacobian = &args[1];
    const auto* initial = &args[2];
    const auto* start = &args[3];
    const auto* end = &args[4];
    const auto* step = &args[5];
    const auto* abs_tol = &args[6];
    const auto* rel_tol = &args[7];
    const auto max_steps = concrete_integer(args[8], "trapezoidal");
    const auto precision = concrete_integer(args[9], "trapezoidal");
    const char* operation = "trapezoidal";
    return run_ode_solver(operation, lmcas::ode::Method::Trapezoidal,
        rhs, jacobian, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
}

Value ode_ordinary_differential_equations_singly_diagonally_implicit_runge_kutta_fourth_order(BuiltinArgs args) {
    const auto* rhs = &args[0];
    const auto* initial = &args[1];
    const auto* start = &args[2];
    const auto* end = &args[3];
    const auto* step = &args[4];
    const auto* abs_tol = &args[5];
    const auto* rel_tol = &args[6];
    const auto max_steps = concrete_integer(args[7], "sdirk4");
    const auto precision = concrete_integer(args[8], "sdirk4");
    const char* operation = "sdirk4";
    return run_ode_solver(operation, lmcas::ode::Method::SDIRK4,
        rhs, nullptr, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
}

Value ode_ordinary_differential_equations_singly_diagonally_implicit_runge_kutta_fourth_order_with_jacobian(BuiltinArgs args) {
    const auto* rhs = &args[0];
    const auto* jacobian = &args[1];
    const auto* initial = &args[2];
    const auto* start = &args[3];
    const auto* end = &args[4];
    const auto* step = &args[5];
    const auto* abs_tol = &args[6];
    const auto* rel_tol = &args[7];
    const auto max_steps = concrete_integer(args[8], "sdirk4");
    const auto precision = concrete_integer(args[9], "sdirk4");
    const char* operation = "sdirk4";
    return run_ode_solver(operation, lmcas::ode::Method::SDIRK4,
        rhs, jacobian, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
}

Value ode_ordinary_differential_equations_rosenbrock_generalized_runge_kutta_fourth_order(BuiltinArgs args) {
    const auto* rhs = &args[0];
    const auto* initial = &args[1];
    const auto* start = &args[2];
    const auto* end = &args[3];
    const auto* step = &args[4];
    const auto* abs_tol = &args[5];
    const auto* rel_tol = &args[6];
    const auto max_steps = concrete_integer(args[7], "rosenbrock_grk4t");
    const auto precision = concrete_integer(args[8], "rosenbrock_grk4t");
    const char* operation = "rosenbrock_grk4t";
    return run_ode_solver(operation, lmcas::ode::Method::GRK4T,
        rhs, nullptr, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
}

Value ode_ordinary_differential_equations_rosenbrock_generalized_runge_kutta_fourth_order_with_jacobian(BuiltinArgs args) {
    const auto* rhs = &args[0];
    const auto* jacobian = &args[1];
    const auto* initial = &args[2];
    const auto* start = &args[3];
    const auto* end = &args[4];
    const auto* step = &args[5];
    const auto* abs_tol = &args[6];
    const auto* rel_tol = &args[7];
    const auto max_steps = concrete_integer(args[8], "rosenbrock_grk4t");
    const auto precision = concrete_integer(args[9], "rosenbrock_grk4t");
    const char* operation = "rosenbrock_grk4t";
    return run_ode_solver(operation, lmcas::ode::Method::GRK4T,
        rhs, jacobian, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
}
} // namespace lmx::runtime::builtins
