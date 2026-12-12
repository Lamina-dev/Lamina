#include "bridge/value.hpp"
#include "bridge/result.hpp"
#include "bridge/callback.hpp"
#include "runtime/math_context.hpp"
#include "runtime/numeric.hpp"
#include <lmcas/numeric_root.hpp>
#include <lmcas/numbers.hpp>

using namespace lmx::bridge;

namespace {
AdtObj* run_root_solver(
    const char* operation, lmcas::numeric::RootMethod method,
    const LmValue* function, const LmValue* derivative,
    const LmValue* first, const LmValue* second,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_iterations, LmInt precision) {
    if (max_iterations <= 0)
        return result_error(MathErrorCode::InvalidArgument, operation,
                            "nonlinear: iteration count must be positive");
    auto& context = lmx::runtime::math_context();
    NumericalCallbacks callbacks(operation);
    auto threshold = kernel_take(lmcas::exact("1e-14", context), operation);
    lmcas::numeric::RootControls controls{
        math_argument(abs_tol), math_argument(abs_tol), math_argument(rel_tol),
        threshold, std::nullopt, static_cast<std::size_t>(max_iterations),
        std::move(threshold),
        lmcas::numeric::RootStepTolerance::SumWithUnitScale};
    if (method == lmcas::numeric::RootMethod::Newton && !derivative)
        controls.derivative_step = kernel_take(lmcas::exact("1e-6", context), operation);
    lmcas::numeric::RootProblem problem{
        method, std::move(controls), callbacks.scalar(borrow_value(function)),
        derivative ? callbacks.scalar(borrow_value(derivative)) : lmcas::numeric::Callback{},
        std::nullopt, std::nullopt, std::nullopt, std::nullopt};
    if (method == lmcas::numeric::RootMethod::Bisection) {
        problem.lower = math_argument(first);
        problem.upper = math_argument(second);
    } else {
        problem.initial = math_argument(first);
        if (second) problem.second_initial = math_argument(second);
    }
    auto outcome = lmcas::numeric::root(problem, precision, context);
    callbacks.rethrow();
    auto output = kernel_take(std::move(outcome), operation);
    if (!output.point)
        return result_error(MathErrorCode::ConvergenceFailure, operation,
                            "nonlinear: no completed iterate");
    using Stop = lmcas::numeric::RootStop;
    const bool converged = output.stop == Stop::ResidualTolerance ||
                           output.stop == Stop::BracketTolerance ||
                           output.stop == Stop::StepTolerance;
    const char* failure = "none";
    switch (output.stop) {
    case Stop::ResidualTolerance:
    case Stop::BracketTolerance:
    case Stop::StepTolerance: break;
    case Stop::IterationLimit: failure = "max iterations reached"; break;
    case Stop::DerivativeLimit: failure = "zero derivative"; break;
    case Stop::StepSizeLimit:
    case Stop::SecantLimit: failure = "singular step"; break;
    case Stop::RoundoffLimit: failure = "numerical issue"; break;
    }
    if (!converged)
        return result_error(MathErrorCode::NumericalFailure, operation, failure);
    std::vector<Value> fields;
    fields.emplace_back(converged);
    fields.emplace_back(kernel_take(lmcas::numbers::from_unsigned(output.iterations, context), operation));
    fields.emplace_back(std::move(output.point->value));
    fields.emplace_back(std::move(output.point->function_value));
    fields.emplace_back(std::move(output.point->absolute_residual));
    fields.emplace_back(take_object_value(make_owned_object<StringObj>(failure), ValueKind::Obj));
    return result_ok(new AdtObj(adt_type::RootResult, "RootResult", std::move(fields)), ValueKind::Obj);
}
} // namespace

extern "C" LM_API LmValue* lmx_kernel_nonlinear_equations_bisection(
    const LmValue* function, const LmValue* left, const LmValue* right,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_iterations, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_root_solver(operation, lmcas::numeric::RootMethod::Bisection,
            function, nullptr, left, right, abs_tol, rel_tol, max_iterations, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_nonlinear_equations_newton(
    const LmValue* function, const LmValue* initial,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_iterations, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_root_solver(operation, lmcas::numeric::RootMethod::Newton,
            function, nullptr, initial, nullptr, abs_tol, rel_tol, max_iterations, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_nonlinear_equations_newton_with_derivative(
    const LmValue* function, const LmValue* derivative, const LmValue* initial,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_iterations, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        (void)borrow_value(derivative);
        return run_root_solver(operation, lmcas::numeric::RootMethod::Newton,
            function, derivative, initial, nullptr, abs_tol, rel_tol, max_iterations, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_nonlinear_equations_secant(
    const LmValue* function, const LmValue* first, const LmValue* second,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_iterations, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_root_solver(operation, lmcas::numeric::RootMethod::Secant,
            function, nullptr, first, second, abs_tol, rel_tol, max_iterations, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_nonlinear_equations_root(const LmValue* result) noexcept {
    const char* operation = __func__;
    return abi_value_call(operation, [&] {
        const auto* value = checked_object<AdtObj>(result)->field(2);
        if (!value)
            throw lmx::runtime::VmFault(lmx::runtime::MathError{
                MathErrorCode::InvalidArgument, operation, "nonlinear: invalid RootResult"});
        return Value(lmx::runtime::numeric_expression(*value));
    });
}
