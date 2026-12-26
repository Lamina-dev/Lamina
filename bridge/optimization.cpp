#include "runtime/builtin.hpp"
#include "bridge/value.hpp"
#include "bridge/conversions.hpp"
#include "bridge/result.hpp"
#include "bridge/callback.hpp"
#include "runtime/math_context.hpp"
#include <lmcas/numeric_optimization.hpp>
#include <lmcas/numbers.hpp>

using namespace lmx::bridge;

namespace {
Value run_optimizer(
    const char* operation, lmcas::optimization::Method method,
    const Value* function, const Value* jacobian,
    const Value* objective, const Value* gradient, const Value* initial,
    const Value* abs_tol, const Value* rel_tol, LmInt max_iterations,
    LmInt precision, const Value* lower = nullptr, const Value* upper = nullptr) {
    if (max_iterations <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation,
                            "optimize: iteration count must be positive"});
    if (math_argument(initial).kind() != lmcas::ExpressionKind::Vector)
        throw lmx::runtime::VmFault({MathErrorCode::DimensionMismatch, operation,
                            "optimize: initial state must be a vector"});
    auto& context = lmx::runtime::math_context();
    NumericalCallbacks callbacks(operation);
    const bool minimization = method == lmcas::optimization::Method::LBFGS ||
                              method == lmcas::optimization::Method::GradientDescent;
    const bool lm = method == lmcas::optimization::Method::LevenbergMarquardt;
    lmcas::optimization::Problem problem{
        expression_elements(initial, operation), method,
        {math_argument(abs_tol), math_argument(rel_tol),
         static_cast<std::size_t>(max_iterations),
         lmcas::Budget::unlimited,
         10, std::nullopt},
        function ? callbacks.vector(*function, false, lm) : lmcas::optimization::VectorCallback{},
        jacobian ? callbacks.vector(*jacobian, true, lm) : lmcas::optimization::VectorCallback{},
        gradient ? callbacks.vector(*gradient) : lmcas::optimization::VectorCallback{},
        objective ? callbacks.objective(*objective) : lmcas::optimization::ScalarCallback{}};
    if (lower && upper) {
        if (math_argument(lower).kind() != lmcas::ExpressionKind::Vector ||
            math_argument(upper).kind() != lmcas::ExpressionKind::Vector ||
            math_argument(lower).child_count() != problem.initial_state.size() ||
            math_argument(upper).child_count() != problem.initial_state.size())
            throw lmx::runtime::VmFault({MathErrorCode::DimensionMismatch, operation,
                                "optimize: bounds must match the initial state"});
        problem.controls.lower_bounds = expression_elements(lower, operation);
        problem.controls.upper_bounds = expression_elements(upper, operation);
    }
    if (lm)
        problem.controls.initial_damping = kernel_take(lmcas::exact("1e-3", context), operation);
    auto outcome = lmcas::optimization::solve(problem, precision, context);
    callbacks.rethrow(outcome);
    auto output = kernel_take(std::move(outcome), operation);
    auto& residual = minimization ? output.gradient_norm : output.residual;
    if (!residual)
        throw lmx::runtime::VmFault({MathErrorCode::ConvergenceFailure, operation,
                            "optimize: no completed residual"});
    using Stop = lmcas::optimization::Stop;
    const char* failure = "none";
    switch (output.stop) {
    case Stop::Converged: break;
    case Stop::IterationLimit: failure = "max_iter"; break;
    case Stop::LineSearchFailed: failure = "line_search_failed"; break;
    case Stop::SingularJacobian: failure = "singular_jacobian"; break;
    case Stop::RoundoffLimit: failure = "roundoff_limit"; break;
    case Stop::Stagnation: failure = "stagnation"; break;
    case Stop::NumericalFailure: failure = "numerical_failure"; break;
    }
    return callbacks.result(lmx::runtime::tuple_value({
        Value(kernel_take(lmcas::vector(std::move(output.state), context), operation)),
        Value(output.stop == Stop::Converged),
        Value(kernel_take(lmcas::numbers::from_unsigned(output.iterations, context), operation)),
        Value(std::move(*residual)), take_object_value(make_owned_object<StringObj>(failure))}));
}

lmcas::NumberDomain linear_domain(const Value& value, const char* operation) {
    const auto domain = lmcas::semantics::property_from_name(checked_object<StringObj>(&value)->value());
    if (domain == lmcas::semantics::Property::Real) return lmcas::NumberDomain::Reals;
    if (domain == lmcas::semantics::Property::Integer) return lmcas::NumberDomain::Integers;
    throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "expected Real or Integer domain"});
}
} // namespace

namespace lmx::runtime::builtins {
Value optimize_maximize_linear_system(BuiltinArgs args) {
    const char* operation = "optimize.maximize_linear";
    const auto& objective = math_argument(&args[0]);
    const auto& matrix = math_argument(&args[1]);
    const auto& bounds = math_argument(&args[2]);
    if (objective.kind() != lmcas::ExpressionKind::Vector || matrix.kind() != lmcas::ExpressionKind::Matrix ||
        bounds.kind() != lmcas::ExpressionKind::Vector || matrix.shape()->cols != objective.child_count() ||
        matrix.shape()->rows != bounds.child_count())
        throw VmFault({MathErrorCode::DimensionMismatch, operation, "expected compatible objective, matrix and bounds"});
    auto maximum = kernel_take(lmcas::optimization::maximize_linear(
        expression_elements(&args[0], operation), expression_elements(&args[1], operation),
        expression_elements(&args[2], operation), linear_domain(args[3], operation), math_context()), operation);
    if (!maximum) return Value();
    return tuple_value({Value(std::move(maximum->value)),
        Value(kernel_take(lmcas::vector(std::move(maximum->point), math_context()), operation))});
}
Value optimize_maximize_linear(BuiltinArgs args) {
    const char* operation = "optimize.maximize_linear";
    const auto& objective = *checked_object<TupleObj>(&args[0]);
    if (objective.size() != 2)
        throw VmFault({MathErrorCode::DimensionMismatch, operation, "expected two objective coefficients"});
    auto maximum = kernel_take(lmcas::optimization::maximize_linear(
        {math_argument(&objective[0]), math_argument(&objective[1])},
        expression_triples<lmcas::optimization::HalfPlane>(&args[1], operation),
        linear_domain(args[2], operation), math_context()), operation);
    if (!maximum) return Value();
    sequence_budget(maximum->points.size(), operation);
    auto points = make_owned_object<ArrayObj>(maximum->points.size());
    LmInt index = 0;
    for (auto& point : maximum->points)
        points->store(index++, tuple_value({Value(std::move(point[0])), Value(std::move(point[1]))}));
    return tuple_value({Value(std::move(maximum->value)), take_object_value(std::move(points))});
}

Value optimize_optimization_newton_system(BuiltinArgs args) {
    const auto* function = &args[0];
    const auto* initial = &args[1];
    const auto* abs_tol = &args[2];
    const auto* rel_tol = &args[3];
    const auto max_iterations = concrete_integer(args[4], "newton_system");
    const auto precision = concrete_integer(args[5], "newton_system");
    const char* operation = "newton_system";
    return run_optimizer(operation, lmcas::optimization::Method::Newton,
        function, nullptr, nullptr, nullptr, initial,
        abs_tol, rel_tol, max_iterations, precision);
}

Value optimize_optimization_newton_system_with_jacobian(BuiltinArgs args) {
    const auto* function = &args[0];
    const auto* jacobian = &args[1];
    const auto* initial = &args[2];
    const auto* abs_tol = &args[3];
    const auto* rel_tol = &args[4];
    const auto max_iterations = concrete_integer(args[5], "newton_system");
    const auto precision = concrete_integer(args[6], "newton_system");
    const char* operation = "newton_system";
    return run_optimizer(operation, lmcas::optimization::Method::Newton,
        function, jacobian, nullptr, nullptr, initial,
        abs_tol, rel_tol, max_iterations, precision);
}

Value optimize_optimization_broyden(BuiltinArgs args) {
    const auto* function = &args[0];
    const auto* initial = &args[1];
    const auto* abs_tol = &args[2];
    const auto* rel_tol = &args[3];
    const auto max_iterations = concrete_integer(args[4], "broyden");
    const auto precision = concrete_integer(args[5], "broyden");
    const char* operation = "broyden";
    return run_optimizer(operation, lmcas::optimization::Method::Broyden,
        function, nullptr, nullptr, nullptr, initial,
        abs_tol, rel_tol, max_iterations, precision);
}

Value optimize_optimization_limited_memory_broyden_fletcher_goldfarb_shanno(BuiltinArgs args) {
    const auto* objective = &args[0];
    const auto* gradient = &args[1];
    const auto* initial = &args[2];
    const auto* abs_tol = &args[3];
    const auto* rel_tol = &args[4];
    const auto max_iterations = concrete_integer(args[5], "lbfgs");
    const auto precision = concrete_integer(args[6], "lbfgs");
    const char* operation = "lbfgs";
    return run_optimizer(operation, lmcas::optimization::Method::LBFGS,
        nullptr, nullptr, objective, gradient, initial,
        abs_tol, rel_tol, max_iterations, precision);
}

Value optimize_optimization_levenberg_marquardt(BuiltinArgs args) {
    const auto* residual = &args[0];
    const auto* initial = &args[1];
    const auto* abs_tol = &args[2];
    const auto* rel_tol = &args[3];
    const auto max_iterations = concrete_integer(args[4], "levenberg_marquardt");
    const auto precision = concrete_integer(args[5], "levenberg_marquardt");
    const char* operation = "levenberg_marquardt";
    return run_optimizer(operation, lmcas::optimization::Method::LevenbergMarquardt,
        residual, nullptr, nullptr, nullptr, initial,
        abs_tol, rel_tol, max_iterations, precision);
}

Value optimize_optimization_levenberg_marquardt_with_jacobian(BuiltinArgs args) {
    const auto* residual = &args[0];
    const auto* jacobian = &args[1];
    const auto* initial = &args[2];
    const auto* abs_tol = &args[3];
    const auto* rel_tol = &args[4];
    const auto max_iterations = concrete_integer(args[5], "levenberg_marquardt");
    const auto precision = concrete_integer(args[6], "levenberg_marquardt");
    const char* operation = "levenberg_marquardt";
    return run_optimizer(operation, lmcas::optimization::Method::LevenbergMarquardt,
        residual, jacobian, nullptr, nullptr, initial,
        abs_tol, rel_tol, max_iterations, precision);
}

Value optimize_optimization_levenberg_marquardt_bounded(BuiltinArgs args) {
    const auto* residual = &args[0];
    const auto* initial = &args[1];
    const auto* lower = &args[2];
    const auto* upper = &args[3];
    const auto* abs_tol = &args[4];
    const auto* rel_tol = &args[5];
    const auto max_iterations = concrete_integer(args[6], "levenberg_marquardt");
    const auto precision = concrete_integer(args[7], "levenberg_marquardt");
    const char* operation = "levenberg_marquardt";
    return run_optimizer(operation, lmcas::optimization::Method::LevenbergMarquardt,
        residual, nullptr, nullptr, nullptr, initial,
        abs_tol, rel_tol, max_iterations, precision, lower, upper);
}

Value optimize_optimization_levenberg_marquardt_bounded_with_jacobian(BuiltinArgs args) {
    const auto* residual = &args[0];
    const auto* jacobian = &args[1];
    const auto* initial = &args[2];
    const auto* lower = &args[3];
    const auto* upper = &args[4];
    const auto* abs_tol = &args[5];
    const auto* rel_tol = &args[6];
    const auto max_iterations = concrete_integer(args[7], "levenberg_marquardt");
    const auto precision = concrete_integer(args[8], "levenberg_marquardt");
    const char* operation = "levenberg_marquardt";
    return run_optimizer(operation, lmcas::optimization::Method::LevenbergMarquardt,
        residual, jacobian, nullptr, nullptr, initial,
        abs_tol, rel_tol, max_iterations, precision, lower, upper);
}

Value optimize_optimization_gradient_descent(BuiltinArgs args) {
    const auto* objective = &args[0];
    const auto* gradient = &args[1];
    const auto* initial = &args[2];
    const auto* abs_tol = &args[3];
    const auto* rel_tol = &args[4];
    const auto max_iterations = concrete_integer(args[5], "gradient_descent");
    const auto precision = concrete_integer(args[6], "gradient_descent");
    const char* operation = "gradient_descent";
    return run_optimizer(operation, lmcas::optimization::Method::GradientDescent,
        nullptr, nullptr, objective, gradient, initial,
        abs_tol, rel_tol, max_iterations, precision);
}
} // namespace lmx::runtime::builtins
