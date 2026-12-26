#include "runtime/builtin.hpp"
#include "bridge/calculus_internal.hpp"
#include "bridge/cas/solutions.hpp"
#include <lmcas/calculus.hpp>
#include <lmcas/complex_analysis.hpp>
#include <lmcas/numbers.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;

namespace {
Value roots_result(const lmcas::analysis::ComplexRoots& roots) {
    return geometry_result_value(expressions_value(roots.values), roots.conditions);
}
}

namespace lmx::runtime::builtins {
Value cas_elementary_integral(BuiltinArgs args) {
    constexpr auto operation = "elementary_integral";
    auto scope = operand_scope(operation, args[0]);
    auto& context = math_context();
    auto answer = require_value(kernel_take(lmcas::calculus::elementary_integral(math_argument(&args[0]),
        checked_symbol(math_argument(&args[1]), operation), context), operation), operation);
    const auto report = [](const char* kind, const std::vector<lmcas::Expression>& data,
                           const std::vector<lmcas::semantics::Condition>& conditions) {
        return with_conditions(tuple_value({take_object_value(make_owned_object<StringObj>(kind)),
            expressions_value(data)}), conditions);
    };
    if (auto* primitive = std::get_if<lmcas::semantics::Result>(&answer))
        return report("elementary", {primitive->expression()}, primitive->conditions());
    if (auto* e = std::get_if<lmcas::calculus::ExponentialObstruction>(&answer)) {
        std::vector<lmcas::Expression> data{e->exponent, e->numerator, e->denominator,
            e->divisor, e->candidate, e->residual};
        if (e->coordinate) data.push_back(*e->coordinate);
        return report("exponential", data, e->conditions);
    }
    const auto& a = std::get<lmcas::calculus::AlgebraicObstruction>(answer);
    const auto number = [&](std::size_t n) {
        return kernel_take(lmcas::numbers::from_unsigned(n, context), operation);
    };
    return report("algebraic", {a.radicand, number(a.index), number(a.character),
        a.basis, a.candidate, a.residual, number(a.first_kind)}, a.conditions);
}

Value cas_principal_value(BuiltinArgs args) {
    constexpr auto operation = "principal_value";
    return project_result(require_value(kernel_take(lmcas::calculus::principal_value(
        math_argument(&args[0]), math_context()), operation), operation));
}

Value cas_integral_convergence(BuiltinArgs args) {
    constexpr auto operation = "integral_convergence";
    auto parameter = checked_symbol(math_argument(&args[1]), operation);
    auto premises = cas::inherited_conditions({&args[0], &args[1]});
    auto region = require_value(kernel_take(lmcas::calculus::integral_convergence(
        math_argument(&args[0]), parameter, premises, math_context()), operation), operation);
    return cas::region_solutions(std::move(parameter), std::move(region), std::move(premises), operation);
}

Value cas_complex_analysis_computer_algebra_complex_analysis_polar_form(BuiltinArgs args) {
    const auto* radius = &args[0];
    const auto* angle = &args[1];
    const char* operation = "polar_form";
    return project_result(kernel_take(
        lmcas::analysis::polar_form(math_argument(radius), math_argument(angle), math_context()), operation));
}

Value cas_complex_analysis_computer_algebra_complex_analysis_nth_roots(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto degree = concrete_integer(args[1], "nth_roots");
    const char* operation = "nth_roots";
    return roots_result(kernel_take(lmcas::analysis::nth_roots(
        math_argument(value), calculus_internal::index(degree, operation, true), math_context()), operation));
}

Value cas_complex_analysis_computer_algebra_complex_analysis_quadratic_roots(BuiltinArgs args) {
    const auto* a = &args[0];
    const auto* b = &args[1];
    const auto* c = &args[2];
    const char* operation = "quadratic_roots";
    return roots_result(kernel_take(lmcas::analysis::quadratic_roots(
        math_argument(a), math_argument(b), math_argument(c), math_context()), operation));
}

Value cas_complex_analysis_computer_algebra_complex_analysis_circle_locus(BuiltinArgs args) {
    const auto* center = &args[0];
    const auto* radius = &args[1];
    const auto* variable = &args[2];
    const char* operation = "circle_locus";
    return project_result(kernel_take(lmcas::analysis::circle_locus(
        math_argument(center), math_argument(radius), checked_symbol(math_argument(variable), operation), math_context()), operation));
}

Value cas_complex_analysis_computer_algebra_complex_analysis_perpendicular_bisector_locus(BuiltinArgs args) {
    const auto* a = &args[0];
    const auto* b = &args[1];
    const auto* variable = &args[2];
    const char* operation = "perpendicular_bisector_locus";
    return project_result(kernel_take(lmcas::analysis::perpendicular_bisector_locus(
        math_argument(a), math_argument(b), checked_symbol(math_argument(variable), operation), math_context()), operation));
}
} // namespace lmx::runtime::builtins
