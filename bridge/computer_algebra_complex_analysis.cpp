#include "bridge/calculus_internal.hpp"
#include <lmcas/complex_analysis.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;

namespace {
AdtObj* roots_result(const lmcas::analysis::ComplexRoots& roots) {
    return result_ok(geometry_result_value(expressions_value(roots.values), roots.conditions));
}
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_complex_analysis_argument(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(project_result(kernel_take(
            lmcas::analysis::argument(math_argument(value), math_context()), operation), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_complex_analysis_polar_form(const LmValue* radius, const LmValue* angle) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(expression_result_value(kernel_take(
            lmcas::analysis::polar_form(math_argument(radius), math_argument(angle), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_complex_analysis_nth_roots(const LmValue* value, LmInt degree) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return roots_result(kernel_take(lmcas::analysis::nth_roots(
            math_argument(value), calculus_internal::index(degree, operation, true), math_context()), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_complex_analysis_quadratic_roots(const LmValue* a, const LmValue* b, const LmValue* c) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return roots_result(kernel_take(lmcas::analysis::quadratic_roots(
            math_argument(a), math_argument(b), math_argument(c), math_context()), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_complex_analysis_circle_locus(const LmValue* center, const LmValue* radius, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(expression_result_value(kernel_take(lmcas::analysis::circle_locus(
            math_argument(center), math_argument(radius), checked_symbol(math_argument(variable), operation), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_complex_analysis_perpendicular_bisector_locus(const LmValue* a, const LmValue* b, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(expression_result_value(kernel_take(lmcas::analysis::perpendicular_bisector_locus(
            math_argument(a), math_argument(b), checked_symbol(math_argument(variable), operation), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_complex_analysis_real_part(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(project_result(kernel_take(
            lmcas::analysis::real_part(math_argument(value), math_context()), operation), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_complex_analysis_imag_part(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(project_result(kernel_take(
            lmcas::analysis::imag_part(math_argument(value), math_context()), operation), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_complex_analysis_conjugate(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(project_result(kernel_take(
            lmcas::analysis::conjugate(math_argument(value), math_context()), operation), operation)));
    });
}
