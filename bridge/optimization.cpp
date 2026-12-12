#include "bridge/value.hpp"
#include "bridge/conversions.hpp"
#include "bridge/result.hpp"
#include "bridge/callback.hpp"
#include "runtime/math_context.hpp"
#include <lmcas/numeric_optimization.hpp>
#include <lmcas/numbers.hpp>

using namespace lmx::bridge;

namespace {
AdtObj* run_optimizer(
    const char* operation, lmcas::optimization::Method method,
    const LmValue* function, const LmValue* jacobian,
    const LmValue* objective, const LmValue* gradient, const LmValue* initial,
    const LmValue* abs_tol, const LmValue* rel_tol, LmInt max_iterations,
    LmInt precision) {
    if (max_iterations <= 0)
        return result_error(MathErrorCode::InvalidArgument, operation,
                            "optimize: iteration count must be positive");
    if (math_argument(initial).kind() != lmcas::ExpressionKind::Vector)
        return result_error(MathErrorCode::DimensionMismatch, operation,
                            "optimize: initial state must be a vector");
    auto& context = lmx::runtime::math_context();
    NumericalCallbacks callbacks(operation);
    const bool minimization = method == lmcas::optimization::Method::LBFGS ||
                              method == lmcas::optimization::Method::GradientDescent;
    lmcas::optimization::Problem problem{
        expression_elements(initial, operation), method,
        {math_argument(abs_tol), math_argument(rel_tol),
         static_cast<std::size_t>(max_iterations),
         lmcas::Budget::unlimited,
         10, std::nullopt},
        function ? callbacks.vector(borrow_value(function)) : lmcas::optimization::VectorCallback{},
        jacobian ? callbacks.vector(borrow_value(jacobian), true) : lmcas::optimization::VectorCallback{},
        gradient ? callbacks.vector(borrow_value(gradient)) : lmcas::optimization::VectorCallback{},
        objective ? callbacks.objective(borrow_value(objective)) : lmcas::optimization::ScalarCallback{}};
    if (method == lmcas::optimization::Method::LevenbergMarquardt)
        problem.controls.initial_damping = kernel_take(lmcas::exact("1e-3", context), operation);
    auto outcome = lmcas::optimization::solve(problem, precision, context);
    callbacks.rethrow();
    auto output = kernel_take(std::move(outcome), operation);
    auto& residual = minimization ? output.gradient_norm : output.residual;
    if (!residual)
        return result_error(MathErrorCode::ConvergenceFailure, operation,
                            "optimize: no completed residual");
    using Stop = lmcas::optimization::Stop;
    const char* failure = "none";
    switch (output.stop) {
    case Stop::Converged: break;
    case Stop::IterationLimit: failure = "max_iter"; break;
    case Stop::LineSearchFailed: failure = "line_search_failed"; break;
    case Stop::SingularJacobian: failure = "singular_jacobian"; break;
    case Stop::RoundoffLimit: failure = "numerical_issue"; break;
    }
    std::vector<Value> fields;
    fields.emplace_back(kernel_take(lmcas::vector(std::move(output.state), context), operation));
    fields.emplace_back(output.stop == Stop::Converged);
    fields.emplace_back(kernel_take(lmcas::numbers::from_unsigned(output.iterations, context), operation));
    fields.emplace_back(std::move(*residual));
    fields.emplace_back(take_object_value(make_owned_object<StringObj>(failure), ValueKind::Obj));
    return result_ok(new AdtObj(adt_type::OptimizeResult, "OptimizeResult", std::move(fields)), ValueKind::Obj);
}
} // namespace

extern "C" LM_API LmValue* lmx_kernel_optimization_newton_system(
    const LmValue* function, const LmValue* initial,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_iterations, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_optimizer(operation, lmcas::optimization::Method::Newton,
            function, nullptr, nullptr, nullptr, initial,
            abs_tol, rel_tol, max_iterations, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_optimization_newton_system_with_jacobian(
    const LmValue* function, const LmValue* jacobian, const LmValue* initial,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_iterations, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_optimizer(operation, lmcas::optimization::Method::Newton,
            function, jacobian, nullptr, nullptr, initial,
            abs_tol, rel_tol, max_iterations, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_optimization_broyden(
    const LmValue* function, const LmValue* initial,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_iterations, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_optimizer(operation, lmcas::optimization::Method::Broyden,
            function, nullptr, nullptr, nullptr, initial,
            abs_tol, rel_tol, max_iterations, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_optimization_limited_memory_broyden_fletcher_goldfarb_shanno(
    const LmValue* objective, const LmValue* gradient, const LmValue* initial,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_iterations, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_optimizer(operation, lmcas::optimization::Method::LBFGS,
            nullptr, nullptr, objective, gradient, initial,
            abs_tol, rel_tol, max_iterations, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_optimization_levenberg_marquardt(
    const LmValue* residual, const LmValue* initial,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_iterations, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_optimizer(operation, lmcas::optimization::Method::LevenbergMarquardt,
            residual, nullptr, nullptr, nullptr, initial,
            abs_tol, rel_tol, max_iterations, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_optimization_levenberg_marquardt_with_jacobian(
    const LmValue* residual, const LmValue* jacobian, const LmValue* initial,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_iterations, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_optimizer(operation, lmcas::optimization::Method::LevenbergMarquardt,
            residual, jacobian, nullptr, nullptr, initial,
            abs_tol, rel_tol, max_iterations, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_optimization_gradient_descent(
    const LmValue* objective, const LmValue* gradient, const LmValue* initial,
    const LmValue* abs_tol, const LmValue* rel_tol,
    LmInt max_iterations, LmInt precision) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return run_optimizer(operation, lmcas::optimization::Method::GradientDescent,
            nullptr, nullptr, objective, gradient, initial,
            abs_tol, rel_tol, max_iterations, precision);
    });
}

extern "C" LM_API LmValue* lmx_kernel_optimization_solution(const LmValue* result) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto* field = checked_object<AdtObj>(result)->field(0);
        if (!field || field->kind != ValueKind::Math ||
            field->math_val.kind() != lmcas::ExpressionKind::Vector)
            return result_error(MathErrorCode::InvalidArgument, operation,
                                "optimize: invalid OptimizeResult");
        return result_ok(*field);
    });
}
