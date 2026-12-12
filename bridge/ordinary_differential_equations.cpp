#include "bridge/value.hpp"
#include "bridge/conversions.hpp"
#include "bridge/result.hpp"
#include "bridge/callback.hpp"
#include "runtime/math_context.hpp"
#include <lmcas/numeric_ode.hpp>
#include <lmcas/numbers.hpp>

using namespace lmx::bridge;

namespace {
AdtObj* run_ode_solver(
    const char* operation, lmcas::ode::Method method,
    const LmValue* rhs, const LmValue* jacobian, const LmValue* initial,
    const LmValue* start, const LmValue* end, const LmValue* step,
    const LmValue* abs_tol, const LmValue* rel_tol, LmInt max_steps,
    LmInt precision) {
    if (max_steps <= 0)
        return result_error(MathErrorCode::InvalidArgument, operation,
                            "ode: step count must be positive");
    if (math_argument(initial).kind() != lmcas::ExpressionKind::Vector)
        return result_error(MathErrorCode::DimensionMismatch, operation,
                            "ode: initial state must be a vector");
    auto& context = lmx::runtime::math_context();
    auto first = math_argument(start);
    auto last = math_argument(end);
    if (kernel_take(lmcas::numeric_compare(first, last, context), operation) >= 0)
        return result_error(MathErrorCode::InvalidArgument, operation,
                            "ode: end must be greater than start");
    auto span = kernel_take(lmcas::subtract(last, first, context), operation);
    auto minimum_step = kernel_take(lmcas::multiply(span,
        kernel_take(lmcas::exact("1e-10", context), operation), context), operation);
    auto maximum_step = kernel_take(lmcas::multiply(span,
        kernel_take(lmcas::exact("0.1", context), operation), context), operation);
    NumericalCallbacks callbacks(operation);
    lmcas::ode::IVP problem{
        std::move(first), expression_elements(initial, operation), {std::move(last)}, method,
        {math_argument(step), std::move(minimum_step), math_argument(abs_tol),
         math_argument(rel_tol), static_cast<std::size_t>(max_steps),
         lmcas::Budget::unlimited,
         std::move(maximum_step), kernel_take(lmcas::exact("0.9", context), operation)},
        callbacks.ode(borrow_value(rhs)),
        jacobian ? callbacks.ode(borrow_value(jacobian), true) : lmcas::ode::Callback{}, {}};
    auto outcome = lmcas::ode::solve_ivp(problem, precision, context);
    callbacks.rethrow();
    auto output = kernel_take(std::move(outcome), operation);
    using Stop = lmcas::ode::Stop;
    const char* failure = "none";
    switch (output.stop) {
    case Stop::Complete: break;
    case Stop::StepLimit: failure = "max steps reached"; break;
    case Stop::StepSizeLimit: failure = "invalid step"; break;
    case Stop::RoundoffLimit:
    case Stop::NewtonLimit: failure = "numerical issue"; break;
    }
    if (output.stop != Stop::Complete) {
        const auto code = output.stop == Stop::RoundoffLimit ||
            (output.stop == Stop::NewtonLimit && method != lmcas::ode::Method::SDIRK4)
            ? MathErrorCode::NumericalFailure : MathErrorCode::ConvergenceFailure;
        return result_error(code, operation, failure);
    }
    std::vector<Value> fields;
    fields.emplace_back(kernel_take(lmcas::vector(std::move(output.last.state), context), operation));
    fields.emplace_back(output.stop == Stop::Complete);
    fields.emplace_back(kernel_take(lmcas::numbers::from_unsigned(output.accepted_steps, context), operation));
    fields.emplace_back(kernel_take(lmcas::numbers::from_unsigned(output.rhs_evaluations, context), operation));
    fields.emplace_back(std::move(output.last.time));
    fields.emplace_back(take_object_value(make_owned_object<StringObj>(failure), ValueKind::Obj));
    return result_ok(new AdtObj(adt_type::OdeResult, "OdeResult", std::move(fields)), ValueKind::Obj);
}
} // namespace

extern "C" LM_API LmValue* lmx_kernel_ordinary_differential_equations_euler(
    const LmValue* rhs, const LmValue* initial,
    const LmValue* start, const LmValue* end, const LmValue* step,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_steps, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_ode_solver(operation, lmcas::ode::Method::Euler,
            rhs, nullptr, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_ordinary_differential_equations_runge_kutta_fourth_order(
    const LmValue* rhs, const LmValue* initial,
    const LmValue* start, const LmValue* end, const LmValue* step,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_steps, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_ode_solver(operation, lmcas::ode::Method::RK4,
            rhs, nullptr, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_ordinary_differential_equations_runge_kutta_fourth_fifth_order(
    const LmValue* rhs, const LmValue* initial,
    const LmValue* start, const LmValue* end, const LmValue* step,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_steps, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_ode_solver(operation, lmcas::ode::Method::CashKarp,
            rhs, nullptr, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_ordinary_differential_equations_implicit_euler(
    const LmValue* rhs, const LmValue* initial,
    const LmValue* start, const LmValue* end, const LmValue* step,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_steps, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_ode_solver(operation, lmcas::ode::Method::ImplicitEuler,
            rhs, nullptr, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_ordinary_differential_equations_implicit_euler_with_jacobian(
    const LmValue* rhs, const LmValue* jacobian, const LmValue* initial,
    const LmValue* start, const LmValue* end, const LmValue* step,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_steps, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_ode_solver(operation, lmcas::ode::Method::ImplicitEuler,
            rhs, jacobian, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_ordinary_differential_equations_trapezoidal(
    const LmValue* rhs, const LmValue* initial,
    const LmValue* start, const LmValue* end, const LmValue* step,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_steps, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_ode_solver(operation, lmcas::ode::Method::Trapezoidal,
            rhs, nullptr, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_ordinary_differential_equations_trapezoidal_with_jacobian(
    const LmValue* rhs, const LmValue* jacobian, const LmValue* initial,
    const LmValue* start, const LmValue* end, const LmValue* step,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_steps, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_ode_solver(operation, lmcas::ode::Method::Trapezoidal,
            rhs, jacobian, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_ordinary_differential_equations_singly_diagonally_implicit_runge_kutta_fourth_order(
    const LmValue* rhs, const LmValue* initial,
    const LmValue* start, const LmValue* end, const LmValue* step,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_steps, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_ode_solver(operation, lmcas::ode::Method::SDIRK4,
            rhs, nullptr, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_ordinary_differential_equations_singly_diagonally_implicit_runge_kutta_fourth_order_with_jacobian(
    const LmValue* rhs, const LmValue* jacobian, const LmValue* initial,
    const LmValue* start, const LmValue* end, const LmValue* step,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_steps, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_ode_solver(operation, lmcas::ode::Method::SDIRK4,
            rhs, jacobian, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_ordinary_differential_equations_rosenbrock_generalized_runge_kutta_fourth_order(
    const LmValue* rhs, const LmValue* initial,
    const LmValue* start, const LmValue* end, const LmValue* step,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_steps, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_ode_solver(operation, lmcas::ode::Method::GRK4T,
            rhs, nullptr, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_ordinary_differential_equations_rosenbrock_generalized_runge_kutta_fourth_order_with_jacobian(
    const LmValue* rhs, const LmValue* jacobian, const LmValue* initial,
    const LmValue* start, const LmValue* end, const LmValue* step,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_steps, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_ode_solver(operation, lmcas::ode::Method::GRK4T,
            rhs, jacobian, initial, start, end, step, abs_tol, rel_tol, max_steps, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_ordinary_differential_equations_final_state(const LmValue* result) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* field = checked_object<AdtObj>(result)->field(0);
        if (!field || field->kind != ValueKind::Math ||
            field->math_val.kind() != lmcas::ExpressionKind::Vector)
            return result_error(MathErrorCode::InvalidArgument, operation, "ode: invalid OdeResult");
        return result_ok(*field);
    });
}
