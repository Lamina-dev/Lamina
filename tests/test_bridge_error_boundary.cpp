#include "bridge/conversions.hpp"
#include "allocation_probe.hpp"
#include "bridge/callback.hpp"
#include "bridge/adt_types.hpp"
#include "bridge/result.hpp"
#include "bridge/value.hpp"
#include "runtime/builtin.hpp"
#include "runtime/error.hpp"
#include "runtime/native_format.hpp"
#include "runtime/object/adt.hpp"
#include "runtime/object/assumptions.hpp"
#include "runtime/object/math_error.hpp"
#include "runtime/object/tuple.hpp"
#include "runtime/object/StringObj.hpp"
#include "runtime/object/code_module.hpp"
#include "runtime/object/random.hpp"
#include "runtime/object/sparse.hpp"
#include "runtime/object/table.hpp"
#include "runtime/opcode.hpp"
#include "runtime/vm.hpp"
#include <lmcas/text.hpp>
#include <lmcas/rules.hpp>
#include <lmcas/functions.hpp>
#include <lmcas/relations.hpp>
#include <lmcas/quantity.hpp>

#include <new>
#include <optional>
#include <iostream>
#include <limits>
#include <string_view>
#include <algorithm>
#include <array>
#include <cmath>
#include <atomic>
#include <cstdlib>
#include <thread>
#include <numeric>
#include <initializer_list>
#include <stdexcept>

namespace lmx::bridge {
extern "C" LmInt lmx_printf(const char*, ...);

namespace {
using runtime::math_context;

const runtime::Builtin& builtin(std::string_view key) {
    const auto* entry = runtime::find_builtin(key);
    if (!entry) throw std::runtime_error("missing builtin " + std::string(key));
    return *entry;
}

// The VM stack holds the first argument in the last register.
Value call(std::string_view key, std::initializer_list<Value> stack) {
    return runtime::call_builtin(builtin(key), stack.end(), stack.size());
}

bool rejects(std::string_view key, std::initializer_list<Value> stack,
             MathErrorCode code, std::string_view message = {}, std::string_view operation = {}) {
    const auto& entry = builtin(key);
    try {
        runtime::call_builtin(entry, stack.end(), stack.size());
    } catch (const runtime::VmFault& fault) {
        const auto& error = fault.math_error();
        if (!error || error->code != code || error->operation.empty()) return false;
        if (!message.empty() && error->message != message) return false;
        if (!operation.empty()) return error->operation == operation;
        return message.empty() || error->operation == entry.name;
    }
    return false;
}

Value builtin_result(std::string_view key, std::initializer_list<Value> stack) {
    return builtin(key).invoke({stack.end()});
}

const TupleObj* result_tuple(const Value& value, std::size_t size) {
    if (value.kind != ValueKind::Tuple || !value.obj ||
        value.obj->get_kind() != runtime::ObjectKind::Tuple) return nullptr;
    const auto* tuple = static_cast<const TupleObj*>(value.obj);
    return tuple->size() == size ? tuple : nullptr;
}

template<class F>
std::optional<Value> allocation_result(F invoke, std::string_view operation) {
    try {
        return invoke();
    } catch (const std::bad_alloc&) {
        if (!test::allocation_probe_failed()) throw;
    } catch (const runtime::VmFault& fault) {
        const auto& error = fault.math_error();
        if (!test::allocation_probe_failed() || !error || error->code != MathErrorCode::AllocationFailure ||
            error->operation != operation) throw;
    }
    return {};
}

Value parsed(std::string_view text) {
    return Value(kernel_take(lmcas::parse(text, math_context()), "test.parse"));
}

Value approximate(std::string_view text, LmInt precision) {
    return runtime::numeric_approximate(parsed(text), Value(precision));
}

double real(const Value& value) {
    return runtime::numeric_real(value, "bridge regression");
}

double element(const Value& value, std::size_t index) {
    return real(Value(kernel_take(value.math_val.child(index), "test.element")));
}

const LmValue* borrow(const Value& value) {
    return reinterpret_cast<const LmValue*>(&value);
}

bool has_number(const Value& value, double expected) {
    return value.kind == ValueKind::Math &&
        std::abs(real(runtime::numeric_approximate(value, Value(LmInt{15}))) - expected) <= 1e-12;
}

bool has_bound_number(const Value& value, const int point, const double expected) {
    if (value.kind != ValueKind::Math) return false;
    auto rule = kernel_take(lmcas::rule(parsed("x").math_val,
        Value(LmInt{point}).math_val, math_context()), "test.rule");
    auto expression = kernel_take(lmcas::substitute(value.math_val, rule, math_context()), "test.substitute");
    const auto approximate = runtime::numeric_approximate(Value(expression), Value(LmInt{15}));
    return std::abs(real(approximate) - expected) <= 1e-12;
}

bool abi_failure_probe() {
    auto* allocation = abi_value_call("allocation_failure_probe", []() -> Value {
        throw std::bad_alloc{};
    });
    try {
        take_value(allocation);
        return false;
    } catch (const runtime::VmFault& fault) {
        const auto& error = fault.math_error();
        if (!error || error->code != MathErrorCode::AllocationFailure ||
            error->operation != "native result" || error->message != "value allocation failed") return false;
    }
    auto* checked = abi_value_call("checked_failure_probe", []() -> Value {
        throw runtime::VmFault(runtime::MathError{
            MathErrorCode::DomainError, "checked.operation", "checked failure"});
    });
    try {
        take_value(checked);
    } catch (const runtime::VmFault& fault) {
        const auto& error = fault.math_error();
        return error && error->code == MathErrorCode::DomainError &&
               error->operation == "checked.operation" && error->message == "checked failure";
    }
    return false;
}

bool structural_comparison_probe(bool allocation_failures) {
    const auto invoke = [](const Value& lhs, const Value& rhs) {
        return builtin_result("@cas.computer_algebra_structurally_equal", {rhs, lhs});
    };
    const auto has_bool = [](const Value& value, bool expected) {
        return value.kind == ValueKind::Bool && value.bool_val == expected;
    };
    struct Comparison {
        Value lhs;
        Value rhs;
        bool expected;
    };
    const Comparison comparisons[] = {
        {Value(LmInt{1}), Value(2, 2), true},
        {Value(2, 4), Value(1, 2), true},
        {Value(1, 2), Value(0.5), false},
        {approximate("0.5", 5), approximate("0.5", 5), true},
        {approximate("0.5", 5), approximate("0.5", 15), false},
        {Value(-0.0), Value(0.0), false},
        {Value(0.5), Value(0.5000000000000001), false},
        {Value(LmInt{1}), parsed("1"), true},
        {approximate("0.5", 5), parsed("approximate(0.5,5)"), true}
    };
    for (const auto& comparison : comparisons) {
        auto result = invoke(comparison.lhs, comparison.rhs);
        if (!has_bool(result, comparison.expected)) return false;
    }
    if (!allocation_failures) return true;
    for (const bool expected : {true, false}) {
        const Value lhs = approximate("0.5", 5);
        const Value rhs = approximate("0.5", expected ? 5 : 15);
        runtime::MathScope invocation({}, {});
        {
            test::AllocationProbeScope probe(1);
            const auto result = invoke(lhs, rhs);
            test::allocation_probe_stop();
            if (!has_bool(result, expected) || probe.count() != 0 ||
                probe.failed() || probe.outstanding() != 0) return false;
        }
        if (!has_bool(invoke(lhs, rhs), expected)) return false;
    }
    return true;
}

bool text_rendering_probe(bool allocation_failures) {
    const std::string long_name(128, 'x');
    const Value inputs[] = {
        Value(LmInt{12345}),
        parsed(long_name)
    };
    const std::string_view expected[] = {"12345", long_name};
    const auto matches = [](const Value& value, std::string_view text) {
        return value.kind == ValueKind::Obj && value.obj &&
            value.obj->get_kind() == runtime::ObjectKind::String &&
            static_cast<const StringObj*>(value.obj)->value() == text;
    };
    for (std::size_t i = 0; i < std::size(inputs); ++i) {
        const auto render = [&] { return builtin_result("@cas.computer_algebra_to_text", {inputs[i]}); };
        if (!allocation_failures) {
            auto result = render();
            if (!matches(result, expected[i])) return false;
            continue;
        }
        std::size_t count = 0;
        for (std::size_t ordinal = 0; ordinal <= count; ++ordinal) {
            runtime::MathScope invocation({}, {});
            {
                test::AllocationProbeScope probe(
                    ordinal == 0 ? std::numeric_limits<std::size_t>::max() : ordinal);
                auto result = allocation_result(render, "to_text");
                const bool correct = ordinal == 0 ? result && matches(*result, expected[i])
                    : probe.failed() && !result;
                if (ordinal == 0) count = probe.count();
                result.reset();
                if (!correct || count == 0 || probe.outstanding() != 0) return false;
            }
            auto retry = render();
            if (!matches(retry, expected[i])) return false;
        }
    }
    return true;
}


const Value* decomposition_field(const TupleObj* value, std::size_t index, lmcas::ExpressionKind kind) {
    const auto* field = value ? &value->get(index) : nullptr;
    return field && field->kind == ValueKind::Math &&
        field->math_val.kind() == kind ? field : nullptr;
}

bool eigen_equations(const Value& result, const Value& input,
                     const std::span<const double> real,
                     const std::span<const double> imag) {
    const auto* value = result_tuple(result, 2);
    const auto* values = decomposition_field(value, 0, lmcas::ExpressionKind::Vector);
    const auto* vectors = decomposition_field(value, 1, lmcas::ExpressionKind::Matrix);
    const auto n = input.math_val.shape()->rows;
    if (!values || !vectors || values->math_val.child_count() != n ||
        vectors->math_val.shape()->rows != n || vectors->math_val.shape()->cols != n)
        return false;
    for (std::size_t column = 0; column < n; ++column) {
        const Value lambda(kernel_take(values->math_val.child(column), "test.eigenvalue"));
        if (lambda.math_val.kind() != lmcas::ExpressionKind::Complex) return false;
        const auto re = element(lambda, 0);
        const auto im = element(lambda, 1);
        if (!std::isfinite(re) || !std::isfinite(im) ||
            std::abs(re - real[column]) > 1e-10 ||
            std::abs(im - imag[column]) > 1e-10) return false;
        double norm = 0.0;
        for (std::size_t row = 0; row < n; ++row) {
            const Value v(kernel_take(vectors->math_val.child(row * n + column), "test.eigenvector"));
            if (v.math_val.kind() != lmcas::ExpressionKind::Complex) return false;
            const auto vr = element(v, 0);
            const auto vi = element(v, 1);
            if (!std::isfinite(vr) || !std::isfinite(vi)) return false;
            norm = std::hypot(norm, std::hypot(vr, vi));
            double ar = 0.0;
            double ai = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                const Value entry(kernel_take(vectors->math_val.child(k * n + column), "test.eigenvector"));
                const auto coefficient = element(input, row * n + k);
                ar += coefficient * element(entry, 0);
                ai += coefficient * element(entry, 1);
            }
            if (!std::isfinite(ar) || !std::isfinite(ai) ||
                std::abs(ar - (re * vr - im * vi)) > 1e-10 ||
                std::abs(ai - (re * vi + im * vr)) > 1e-10) return false;
        }
        if (!std::isfinite(norm) || norm < 0.5) return false;
    }
    return true;
}

bool eigen_order_probe() {
    Value cycle = parsed("matrix(3,3,3,0,0,0,1,0,0,0,2)");
    Value complex = parsed("matrix(3,3,4,0,0,0,0,-1,0,1,0)");
    Value repeated = parsed("matrix(3,3,2,0,0,0,1,0,0,0,2)");
    const double cycle_real[] = {3.0, 1.0, 2.0};
    const double complex_real[] = {4.0, 0.0, 0.0};
    const double repeated_real[] = {2.0, 1.0, 2.0};
    const double zero_imag[] = {0.0, 0.0, 0.0};
    const double complex_imag[] = {0.0, 1.0, -1.0};
    const auto eigen = [](const Value& input) {
        return builtin_result("@linalg.linalg_numeric_eigendecomposition",
            {Value(LmInt{15}), Value(LmInt{1000}), Value(true), Value(false), input});
    };
    auto cycle_result = eigen(cycle);
    auto complex_result = eigen(complex);
    auto repeated_result = eigen(repeated);
    if (!eigen_equations(cycle_result, cycle, cycle_real, zero_imag) ||
        !eigen_equations(complex_result, complex, complex_real, complex_imag) ||
        !eigen_equations(repeated_result, repeated, repeated_real, zero_imag))
        return false;

    constexpr auto key = "@linalg.linalg_numeric_eigendecomposition";
    const auto guarded = runtime::inherit_math_info(cycle, call("@cas.simplify", {parsed("a/a")}));
    const Value precision(LmInt{15}), iterations(LmInt{1000}), zero(LmInt{0});
    const std::initializer_list<Value> stack{precision, iterations, Value(false), Value(false), guarded};
    const auto raw = builtin_result(key, stack);
    const auto inherited = call(key, stack);
    const auto* values = result_tuple(raw, 2);
    const auto* projected = result_tuple(inherited, 2);
    return values && projected && values->get(1).kind == ValueKind::Null &&
        values->get(0) == result_tuple(cycle_result, 2)->get(0) && projected->equals(*values) &&
        guarded.math_info && !guarded.math_info->conditions.empty() &&
        !runtime::same_conditions(raw, guarded) && runtime::same_conditions(inherited, guarded) &&
        rejects(key, {precision, zero, Value(true), Value(false), cycle},
                MathErrorCode::InvalidArgument, "invalid dimension or index", "eig") &&
        rejects("@linalg.linalg_numeric_singular_value_decomposition", {precision, zero, cycle},
                MathErrorCode::InvalidArgument, "invalid dimension or index", "svd");
}

bool svd_equations(const Value& result, const Value& input) {
    const auto* value = result_tuple(result, 3);
    const auto* u = decomposition_field(value, 0, lmcas::ExpressionKind::Matrix);
    const auto* s = decomposition_field(value, 1, lmcas::ExpressionKind::Vector);
    const auto* vt = decomposition_field(value, 2, lmcas::ExpressionKind::Matrix);
    const auto m = input.math_val.shape()->rows;
    const auto n = input.math_val.shape()->cols;
    if (!u || !s || !vt ||
        u->math_val.shape()->rows != m || u->math_val.shape()->cols != m ||
        vt->math_val.shape()->rows != n || vt->math_val.shape()->cols != n ||
        s->math_val.child_count() != std::min(m, n))
        return false;
    for (std::size_t k = 0; k < s->math_val.child_count(); ++k)
        if (element(*s, k) < 0 || (k && element(*s, k) > element(*s, k - 1))) return false;
    for (std::size_t row = 0; row < m; ++row)
        for (std::size_t column = 0; column < n; ++column) {
            double sum = 0.0;
            for (std::size_t k = 0; k < s->math_val.child_count(); ++k)
                sum += element(*u, row * m + k) * element(*s, k) * element(*vt, k * n + column);
            if (!std::isfinite(sum) ||
                std::abs(sum - element(input, row * n + column)) >
                    1e-10) return false;
        }
    return true;
}

bool decomposition_allocation_probe(bool allocation_failures) {
    Value input = parsed("matrix(3,3,3,0,0,0,1,0,0,0,2)");
    const double real[] = {3.0, 1.0, 2.0};
    const double imag[] = {0.0, 0.0, 0.0};
    const Value precision(LmInt{15}), iterations(LmInt{1000});
    for (const bool eigen : {true, false}) {
        const auto decompose = [&] {
            return eigen
                ? builtin_result("@linalg.linalg_numeric_eigendecomposition",
                    {precision, iterations, Value(true), Value(false), input})
                : builtin_result("@linalg.linalg_numeric_singular_value_decomposition",
                    {precision, iterations, input});
        };
        const auto matches = [&](const Value& result) {
            return eigen ? eigen_equations(result, input, real, imag) : svd_equations(result, input);
        };
        if (!allocation_failures) {
            if (!matches(decompose())) return false;
            continue;
        }
        std::size_t count = 0;
        {
            runtime::MathScope invocation({}, {});
            test::AllocationProbeScope probe;
            auto result = decompose();
            test::allocation_probe_stop();
            const bool correct = matches(result);
            count = probe.count();
            result = Value{};
            if (!correct || count == 0 || probe.outstanding() != 0) {
                std::cerr << (eigen ? "eigen" : "svd") << " allocation baseline: correct="
                          << correct << ", allocations=" << count
                          << ", outstanding=" << probe.outstanding() << '\n';
                return false;
            }
        }
        for (std::size_t ordinal = 1; ordinal <= count; ++ordinal) {
            {
                runtime::MathScope scope({}, {});
                test::AllocationProbeScope probe(ordinal);
                auto result = allocation_result(decompose, eigen ? "eig" : "svd");
                test::allocation_probe_stop();
                const bool correct = !result || matches(*result);
                result.reset();
                if (!probe.failed() || !correct || probe.outstanding() != 0) {
                    std::cerr << (eigen ? "eigen" : "svd") << " allocation " << ordinal
                              << '/' << count << ": injected=" << probe.failed()
                              << ", correct=" << correct
                              << ", outstanding=" << probe.outstanding() << '\n';
                    return false;
                }
            }
        }
    }
    return true;
}


thread_local std::array<Value, 5> snapshot_callbacks;
thread_local Value* captured_argument = nullptr;
thread_local Value callback_matrix;
thread_local bool resize_callback_ok = false;
thread_local bool callback_failure = false;

LmValue* capture_vector_argument(const LmValue* value) noexcept try {
    if (callback_failure)
        throw runtime::VmFault(runtime::MathError{
            MathErrorCode::Cancelled, "callback.original", std::string(128, 'c')});
    const auto& argument = borrow_value(value);
    if (captured_argument) *captured_argument = argument;
    return owned_value(argument);
} catch (...) {
    return value_current_exception("capture_vector_argument");
}

LmValue* capture_scalar_argument(const LmValue* value) noexcept {
    return abi_value_call("capture_scalar_argument", [&] {
        if (captured_argument) *captured_argument = borrow_value(value);
        return Value(kernel_take(math_argument(value).child(0), "capture_scalar_argument"));
    });
}

LmValue* capture_matrix_argument(const LmValue* value) noexcept try {
    if (captured_argument) *captured_argument = borrow_value(value);
    return owned_value(callback_matrix);
} catch (...) {
    return value_current_exception("capture_matrix_argument");
}

bool callback_snapshots_probe() {
    auto& context = math_context();
    callback_matrix = parsed("matrix(2,2,1,0,0,1)");
    for (std::size_t kind = 0; kind != 5; ++kind) {
        Value saved;
        {
            NumericalCallbacks callbacks("callback.snapshot");
            auto vector = callbacks.vector(snapshot_callbacks[kind], kind == 2);
            auto objective = callbacks.objective(snapshot_callbacks[kind]);
            auto ode = callbacks.ode(snapshot_callbacks[kind], kind == 4);
            const auto run = [&](const std::vector<lmcas::Expression>& input) {
                if (kind == 1) {
                    auto result = objective(input, context);
                    callbacks.rethrow(result);
                    return result && lmcas::same_structure(result.value(), input[0]);
                }
                auto result = kind >= 3 ? ode(parsed("0").math_val, input, context)
                                        : vector(input, context);
                callbacks.rethrow(result);
                if (!result) return false;
                const auto expected = kind == 2 || kind == 4
                    ? expression_elements(&callback_matrix, "test") : input;
                if (result.value().size() != expected.size()) return false;
                for (std::size_t i = 0; i != expected.size(); ++i)
                    if (!lmcas::same_structure(result.value()[i], expected[i])) return false;
                return true;
            };
            captured_argument = &saved;
            bool first = run({parsed("1").math_val, parsed("2").math_val});
            captured_argument = nullptr;
            if (!first || !saved.declared_type || saved != parsed("vector(1,2)")) return false;
            for (int value = 3; value != 6; ++value) {
                if (!run({Value(LmInt{value}).math_val, parsed("4").math_val}) ||
                    saved != parsed("vector(1,2)")) return false;
            }
            if (kind == 0) {
                for (std::size_t size : {3U, 2U, 3U}) {
                    std::vector<lmcas::Expression> input(size, parsed("7").math_val);
                    if (!run(input)) return false;
                }
            }
        }
        if (saved != parsed("vector(1,2)")) return false;
    }
    NumericalCallbacks failed("callback.snapshot");
    auto callback = failed.vector(snapshot_callbacks[0]);
    callback_failure = true;
    auto outcome = callback({parsed("1").math_val, parsed("2").math_val}, context);
    callback_failure = false;
    if (outcome) return false;
    try { failed.rethrow(outcome); }
    catch (const runtime::VmFault& error) {
        callback_matrix = Value{};
        return error.math_error() && error.math_error()->code == MathErrorCode::Cancelled &&
            error.math_error()->operation == "callback.original" &&
            error.math_error()->message == std::string(128, 'c');
    }
    return false;
}

LmInt resized_callback_entry() noexcept {
    try {
        resize_callback_ok = callback_snapshots_probe();
        return resize_callback_ok ? 1 : 0;
    } catch (const std::exception& error) {
        captured_argument = nullptr;
        std::cerr << error.what() << '\n';
        return 0;
    }
}

bool resized_callback_probe() {
    const auto state = std::unique_ptr<LmState, decltype(&lmx_deleteState)>(
        lmx_newState(), &lmx_deleteState);
    auto* module = reinterpret_cast<runtime::CodeModuleObj*>(lmx_doString(
        state.get(), "func identity(value vector<num>) -> vector<num> { value }\n",
        "callback_resize.lm"));
    if (!module || module->funcs.empty()) {
        std::cerr << "resize callback fixture has "
                  << (module ? module->funcs.size() : 0) << " functions\n";
        return false;
    }
    const auto index = module->native_funcs.size();
    if (index > std::numeric_limits<std::uint16_t>::max() - 3) return false;
    static constexpr uint8_t integer_descriptor[] = {1, 1};
    static constexpr uint8_t scalar_descriptor[] = {1, 0};
    static constexpr uint8_t vector_descriptor[] = {
        7, 6, 0, 0, 0, 'v', 'e', 'c', 't', 'o', 'r',
        1, 0, 0, 0, 2, 0, 0, 0, 1, 0};
    static constexpr uint8_t matrix_descriptor[] = {
        7, 6, 0, 0, 0, 'm', 'a', 't', 'r', 'i', 'x',
        1, 0, 0, 0, 2, 0, 0, 0, 1, 0};
    const auto integer_contract = runtime::native_numeric_contract(
        integer_descriptor, sizeof(integer_descriptor));
    const auto scalar_contract = runtime::native_numeric_contract(
        scalar_descriptor, sizeof(scalar_descriptor));
    const auto vector_contract = runtime::native_numeric_contract(
        vector_descriptor, sizeof(vector_descriptor));
    const auto matrix_contract = runtime::native_numeric_contract(
        matrix_descriptor, sizeof(matrix_descriptor));
    Value untyped = parsed("vector(1,2)");
    try {
        runtime::require_numeric_contract(untyped, vector_contract);
        return false;
    } catch (const runtime::VmFault& error) {
        if (!error.math_error() || error.math_error()->code != MathErrorCode::DomainError ||
            error.math_error()->message != "missing declared generic identity") return false;
    }
    auto integer_vector_descriptor = std::to_array(vector_descriptor);
    integer_vector_descriptor.back() = 1;
    const auto integer_vector_contract = runtime::native_numeric_contract(
        integer_vector_descriptor.data(), integer_vector_descriptor.size());
    runtime::declare_value_type(untyped, integer_vector_contract);
    try {
        runtime::require_numeric_contract(untyped, vector_contract);
        return false;
    } catch (const runtime::VmFault& error) {
        if (!error.math_error() || error.math_error()->code != MathErrorCode::DomainError ||
            error.math_error()->message != "declared generic identity mismatch") return false;
    }
    module->native_funcs.emplace_back(
        reinterpret_cast<const void*>(&resized_callback_entry), 0, nullptr,
        runtime::NativeAbiKind::Int64, "resized_callback_entry",
        std::vector<runtime::NativeContract>{integer_contract});
    const runtime::NativeAbiKind vector_argument[] = {runtime::NativeAbiKind::Value};
    module->native_funcs.emplace_back(
        reinterpret_cast<const void*>(&capture_vector_argument), 1,
        vector_argument, runtime::NativeAbiKind::Value, "capture_vector_argument",
        std::vector<runtime::NativeContract>{vector_contract, vector_contract});
    module->native_funcs.emplace_back(
        reinterpret_cast<const void*>(&capture_scalar_argument), 1,
        vector_argument, runtime::NativeAbiKind::Value, "capture_scalar_argument",
        std::vector<runtime::NativeContract>{vector_contract, scalar_contract});
    module->native_funcs.emplace_back(
        reinterpret_cast<const void*>(&capture_matrix_argument), 1,
        vector_argument, runtime::NativeAbiKind::Value, "capture_matrix_argument",
        std::vector<runtime::NativeContract>{vector_contract, matrix_contract});
    // Registered addresses use first-class calls; CCall requires a loaded library.
    std::array<std::array<std::uint8_t, 16>, 5> callback_code{};
    std::vector<runtime::FuncObj> functions;
    functions.reserve(callback_code.size());
    const std::size_t native_offsets[] = {1, 2, 3, 1, 3};
    for (std::size_t i = 0; i < callback_code.size(); ++i) {
        const auto native_index = index + native_offsets[i];
        callback_code[i] = {
            static_cast<std::uint8_t>(runtime::Opcode::LGet), 255,
            static_cast<std::uint8_t>(i >= 3 ? 1 : 0), 0,
            static_cast<std::uint8_t>(runtime::Opcode::GetNativeFunc), 1,
            static_cast<std::uint8_t>(native_index),
            static_cast<std::uint8_t>(native_index >> 8U),
            static_cast<std::uint8_t>(runtime::Opcode::Call), 1, 1, 0,
            static_cast<std::uint8_t>(runtime::Opcode::Ret), 0, 0, 0};
        functions.emplace_back(module, callback_code[i].data(),
                               callback_code[i].size(), i >= 3 ? 2 : 1);
        snapshot_callbacks[i] = Value(&functions.back());
    }
    const std::uint8_t code[] = {
        static_cast<std::uint8_t>(runtime::Opcode::GetNativeFunc), 1,
        static_cast<std::uint8_t>(index),
        static_cast<std::uint8_t>(index >> 8U),
        static_cast<std::uint8_t>(runtime::Opcode::Call), 1, 0, 0,
        static_cast<std::uint8_t>(runtime::Opcode::Halt), 0, 0, 0};
    module->code = code;
    module->code_len = sizeof(code);
    runtime::LaminaVM vm(0, nullptr);
    resize_callback_ok = false;
    const auto status = vm.run(module);
    snapshot_callbacks.fill(Value{});
    return status == 0 && resize_callback_ok;
}

bool bind_native(runtime::CodeModuleObj& module, std::string_view name,
                 const void* address) {
    bool found = false;
    for (auto& native : module.native_funcs) {
        if (native.name == name) {
            native.addr = address;
            found = true;
        }
    }
    for (auto& imported : module.imports)
        found = bind_native(*imported, name, address) || found;
    return found;
}

bool accumulated_budget_probe() {
    const auto state = std::unique_ptr<LmState, decltype(&lmx_deleteState)>(
        lmx_newState(), &lmx_deleteState);
    auto* domain = reinterpret_cast<runtime::CodeModuleObj*>(lmx_doString(
        state.get(), R"(import std.cas

func request() -> real {
    cas.eval_real(cas.parse("0^0"), 30)
}
request()
raise("missing domain error")
)", "domain_request.lm"));
    auto* malformed = reinterpret_cast<runtime::CodeModuleObj*>(lmx_doString(
        state.get(), R"(import std.cas

func request() -> num {
    cas.parse("(")
}
request()
raise("missing parse error")
)", "parse_request.lm"));
    auto* substitution = reinterpret_cast<runtime::CodeModuleObj*>(lmx_doString(
        state.get(), R"(import std
func request() -> num {
    let values array<num> = [1]
    std.cas.subs(2 as num, ["x", "y"], values)
}
request()
)", "substitution_request.lm"));
    auto* module = reinterpret_cast<runtime::CodeModuleObj*>(lmx_doString(
        state.get(), R"(
import std
import std.integrate
func square(x num) -> num { x * x }
let values = [41, 42]
if values[1] != 42 { raise("array indexing after error") }
if std.cas.simplify(values[1] as num) != 42 { raise("builtin after error") }
std.printf("%d|%s\n", values[1], "alive")
let (value, error, evaluations, status) = integrate.adaptive(square, 0, 1, 1e-10, 1e-10, 20, 30)
if status != "ok" { raise("invalid integration status") }
if evaluations <= 0 or error < 0 { raise("invalid integration metadata") }
if value < 0.3333333333 or value > 0.3333333334 {
    raise("callback after error")
}
)", "accumulated_budget.lm"));
    if (!domain || !malformed || !substitution || !module) return false;
    // The test executable owns the VM TLS; do not call the shared library's copy.
    if (!bind_native(*module, "lmx_printf", reinterpret_cast<const void*>(&lmx_printf))) return false;
    runtime::MathScope scope({}, {});
    constexpr auto parse = "@cas.cas_parse";
    if (!rejects(parse, {Value(new StringObj("not_registered(1)"))}, MathErrorCode::UnboundSymbol) ||
        !rejects(parse, {Value(new StringObj("log(1,2,3)"))}, MathErrorCode::ParseError)) return false;
    const Value symbol(new StringObj(std::string(4096, 'x')));
    for (int i = 0; i != 2442; ++i) {
        const auto value = call(parse, {symbol});
        if (value.kind != ValueKind::Math ||
            value.math_val.kind() != lmcas::ExpressionKind::Symbol) return false;
    }
    const auto before = scope.context().steps_used();
    if (before <= 10'000'000) return false;
    runtime::LaminaVM vm(0, nullptr);
    const auto fails = [&](runtime::CodeModuleObj* request, MathErrorCode code,
                           std::string_view operation, std::string_view file) {
        if (vm.run(request) == 0 || runtime::LaminaVM::current()) return false;
        const auto& error = vm.last_error();
        return error && error->code == code && error->operation == operation && !error->message.empty() &&
               (code != MathErrorCode::ParseError || error->offset == 1) &&
               error->location && error->location->file.ends_with(file) &&
               error->location->line == 4 && error->location->column > 0;
    };
    return fails(domain, MathErrorCode::DomainError, "parse", "domain_request.lm") &&
           fails(malformed, MathErrorCode::ParseError, "parse", "parse_request.lm") &&
           fails(substitution, MathErrorCode::InvalidArgument, "subs", "substitution_request.lm") &&
           vm.run(module) == 0 && !vm.last_error() && scope.context().steps_used() > before;
}

thread_local std::array<Value, 9> control_callbacks;
thread_local std::size_t objective_calls = 0;
thread_local std::size_t residual_calls = 0;
thread_local Value last_lm_trial;
thread_local Value previous_lm_trial;
thread_local std::size_t jacobian_calls = 0;
thread_local std::size_t center_calls = 0;
thread_local bool controls_ok = false;

template <std::size_t Kind>
LmValue* control_callback(const LmValue* value) noexcept {
    return abi_value_call("control_callback", [&] {
        if (Kind < 2) return Value(LmInt{Kind == 0 ? 1 : 0});
        const Value x = Kind == 2 ? borrow_value(value)
            : Value(kernel_take(math_argument(value).child(0), "control_callback"));
        const auto add = [](const Value& a, const Value& b) {
            return runtime::numeric_binary(runtime::Opcode::IAdd, a, b);
        };
        const auto subtract = [](const Value& a, const Value& b) {
            return runtime::numeric_binary(runtime::Opcode::ISub, a, b);
        };
        const auto multiply = [](const Value& a, const Value& b) {
            return runtime::numeric_binary(runtime::Opcode::IMul, a, b);
        };
        Value output;
        if (Kind == 2) {
            const auto order = kernel_take(lmcas::numeric_compare(
                x.math_val, Value(1, 2).math_val, math_context()), "control_callback");
            if (order == 0 && ++center_calls == 11)
                throw runtime::VmFault(runtime::MathError{
                    MathErrorCode::Cancelled, "quadrature.center", "eleventh center sample"});
            return order < 0 ? subtract(Value(1, 2), x) : subtract(x, Value(1, 2));
        } else if (Kind == 3) {
            ++objective_calls;
            return multiply(Value(LmInt{1} << 51), multiply(x, x));
        } else if (Kind == 4) {
            output = multiply(Value(LmInt{1} << 52), x);
        } else if (Kind == 5) {
            ++residual_calls;
            output = add(add(Value(LmInt{1}), x),
                multiply(Value(LmInt{1'000'000'000'000'000'000}), multiply(x, x)));
            previous_lm_trial = last_lm_trial;
            last_lm_trial = output;
        } else if (Kind == 6) {
            output = add(Value(LmInt{1}),
                multiply(Value(LmInt{2'000'000'000'000'000'000}), x));
        } else if (Kind == 7) {
            output = multiply(Value(LmInt{10}),
                subtract(subtract(x, Value(LmInt{1})), multiply(x, x)));
        } else if (Kind == 8) {
            ++jacobian_calls;
            output = multiply(Value(LmInt{10}),
                subtract(Value(LmInt{1}), multiply(Value(LmInt{2}), x)));
        }
        if (Kind == 6 || Kind == 8)
            return Value(kernel_take(lmcas::matrix(1, 1, {output.math_val}, math_context()),
                "control_callback"));
        else
            return Value(kernel_take(lmcas::vector({output.math_val}, math_context()),
                "control_callback"));
    });
}

bool quadrature_controls_probe() {
    const Value zero(LmInt{0}), one(LmInt{1}), tolerance = parsed("1e-10");
    const auto integral_is = [](const Value& result, double expected) {
        const auto* value = result_tuple(result, 4);
        return value && std::abs(real(value->get(0)) - expected) < 1e-12 &&
            real(value->get(1)) >= 0 && real(value->get(2)) > 0 &&
            checked_object<StringObj>(&value->get(3))->value() == "ok";
    };
    constexpr auto adaptive_key = "@integrate.integration_adaptive";
    constexpr auto romberg_key = "@integrate.integration_romberg";
    constexpr auto tanh_key = "@integrate.integration_tanh_sinh";
    const Value precision(LmInt{30});
    auto adaptive = builtin_result(adaptive_key,
        {precision, Value(LmInt{65}), zero, tolerance, one, zero, control_callbacks[0]});
    auto romberg = builtin_result(romberg_key,
        {precision, Value(LmInt{31}), tolerance, one, zero, control_callbacks[0]});
    auto tanh_sinh = builtin_result(tanh_key,
        {precision, Value(LmInt{1'000'001}), tolerance, one, zero, control_callbacks[1]});
    if (!integral_is(adaptive, 1) || !integral_is(romberg, 1) ||
        !integral_is(tanh_sinh, 0)) return false;
    constexpr auto bad = MathErrorCode::InvalidArgument;
    for (const LmInt count : {0, -1}) {
        const Value n(count);
        if (!rejects(adaptive_key, {precision, n, zero, tolerance, one, zero, control_callbacks[0]},
                     bad, "integrate: invalid count", "adaptive") ||
            !rejects(romberg_key, {precision, n, tolerance, one, zero, control_callbacks[0]},
                     bad, "integrate: invalid count", "romberg") ||
            !rejects(tanh_key, {precision, n, tolerance, one, zero, control_callbacks[1]},
                     bad, "integrate: invalid count", "tanh_sinh")) return false;
    }
    for (const LmInt order : {0, -1, 21}) {
        if (!rejects("@integrate.integration_gauss_legendre",
            {precision, Value(order), one, zero, control_callbacks[0]}, bad, {}, "gauss_legendre")) return false;
    }
    center_calls = 0;
    return rejects(tanh_key, {precision, Value(LmInt{20000}), parsed("1e-30"), one, zero, control_callbacks[2]},
        MathErrorCode::Cancelled, "eleventh center sample", "quadrature.center") && center_calls == 11;
}

bool optimizer_controls_probe() {
    const Value zero(LmInt{0}), initial = parsed("vector(1)");
    const auto check = [](const TupleObj* value, bool converged, const char* status) {
        const auto* point = decomposition_field(value, 0, lmcas::ExpressionKind::Vector);
        return point && point->math_val.child_count() == 1 &&
            value->get(1).kind == ValueKind::Bool && value->get(1).bool_val == converged &&
            real(value->get(2)) == 1 && value->get(3).kind == ValueKind::Math &&
            checked_object<StringObj>(&value->get(4))->value() == status;
    };
    const Value precision(LmInt{80}), iterations(LmInt{1});
    for (const auto optimizer : {"@optimize.optimization_gradient_descent",
            "@optimize.optimization_limited_memory_broyden_fletcher_goldfarb_shanno"}) {
        objective_calls = 0;
        auto result = builtin_result(optimizer,
            {precision, iterations, zero, zero, initial, control_callbacks[4], control_callbacks[3]});
        const auto* output = result_tuple(result, 5);
        if (!check(output, true, "none") || objective_calls <= 53) {
            std::cerr << "minimizer calls=" << objective_calls << ' ' << result.to_string() << '\n';
            return false;
        }
        if (element(output->get(0), 0) != 0 || real(output->get(3)) != 0) return false;
    }
    residual_calls = 0;
    auto lm = builtin_result("@optimize.optimization_levenberg_marquardt_with_jacobian",
        {precision, iterations, zero, zero, parsed("vector(0)"), control_callbacks[6], control_callbacks[5]});
    const auto accepted = std::move(last_lm_trial);
    const auto rejected = std::move(previous_lm_trial);
    const auto* output = result_tuple(lm, 5);
    if (!check(output, false, "max_iter") || residual_calls <= 20 ||
        kernel_take(lmcas::numeric_compare(rejected.math_val,
            Value(LmInt{1}).math_val, math_context()), "test.rejected") < 0) {
        std::cerr << "LM calls=" << residual_calls << ' ' << lm.to_string() << '\n';
        return false;
    }
    const auto& residual = output->get(3).math_val;
    return element(output->get(0), 0) < 0 &&
        kernel_take(lmcas::numeric_compare(residual,
            accepted.math_val, math_context()), "test.accepted") == 0 &&
        kernel_take(lmcas::numeric_compare(residual,
            zero.math_val, math_context()), "test.residual") > 0 &&
        kernel_take(lmcas::numeric_compare(residual,
            Value(LmInt{1}).math_val, math_context()), "test.residual") < 0;
}

bool ode_controls_probe() {
    const Value zero(LmInt{0}), one(LmInt{1});
    jacobian_calls = 0;
    auto result = builtin_result("@ode.ordinary_differential_equations_implicit_euler_with_jacobian",
        {Value(LmInt{80}), one, zero, parsed("1e-15"), parsed("0.1"), one, zero,
         parsed("vector(1)"), control_callbacks[8], control_callbacks[7]});
    const auto* value = result_tuple(result, 6);
    return jacobian_calls > 50 && jacobian_calls < 80 &&
        decomposition_field(value, 0, lmcas::ExpressionKind::Vector) &&
        value->get(1).kind == ValueKind::Bool && !value->get(1).bool_val &&
        real(value->get(2)) == 1 && real(value->get(4)) == 0.1 &&
        checked_object<StringObj>(&value->get(5))->value() == "step_limit";
}

bool root_controls_probe() {
    constexpr auto key = "@nonlinear.nonlinear_equations_bisection";
    const Value precision(LmInt{30}), zero(LmInt{0}), one(LmInt{1}), tolerance = parsed("1e-10");
    center_calls = 0;
    auto result = builtin_result(key, {precision, one, zero, tolerance, one, Value(1, 2), control_callbacks[2]});
    const auto* fields = result_tuple(result, 6);
    if (!fields || fields->get(0).kind != ValueKind::Bool || !fields->get(0).bool_val ||
        real(fields->get(1)) != 0 || real(fields->get(2)) != 0.5 || real(fields->get(3)) != 0 ||
        real(fields->get(4)) != 0 || checked_object<StringObj>(&fields->get(5))->value() != "residual_tolerance")
        return false;
    return rejects(key, {precision, zero, zero, tolerance, one, zero, control_callbacks[1]},
        MathErrorCode::InvalidArgument, "nonlinear: iteration count must be positive", "bisection");
}

LmInt controls_entry() noexcept {
    try {
        const std::pair<const char*, bool (*)()> probes[] = {
            {"root controls", root_controls_probe},
            {"quadrature controls", quadrature_controls_probe},
            {"optimizer controls", optimizer_controls_probe},
            {"ODE controls", ode_controls_probe}
        };
        for (const auto& [name, run] : probes) {
            if (!run()) {
                std::cerr << name << " probe failed\n";
                return 0;
            }
        }
        controls_ok = true;
        return 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 0;
    }
}

bool numerical_controls_probe() {
    const auto state = std::unique_ptr<LmState, decltype(&lmx_deleteState)>(
        lmx_newState(), &lmx_deleteState);
    auto* module = reinterpret_cast<runtime::CodeModuleObj*>(lmx_doString(
        state.get(), "func identity(value num) -> num { value }\n", "numerical_controls.lm"));
    if (!module) return false;
    const auto index = module->native_funcs.size();
    if (index > std::numeric_limits<std::uint16_t>::max() - control_callbacks.size()) return false;
    static constexpr uint8_t integer_descriptor[] = {1, 1};
    static constexpr uint8_t scalar_descriptor[] = {1, 0};
    static constexpr uint8_t vector_descriptor[] = {
        7, 6, 0, 0, 0, 'v', 'e', 'c', 't', 'o', 'r',
        1, 0, 0, 0, 2, 0, 0, 0, 1, 0};
    static constexpr uint8_t matrix_descriptor[] = {
        7, 6, 0, 0, 0, 'm', 'a', 't', 'r', 'i', 'x',
        1, 0, 0, 0, 2, 0, 0, 0, 1, 0};
    const auto integer_contract = runtime::native_numeric_contract(
        integer_descriptor, sizeof(integer_descriptor));
    const auto scalar_contract = runtime::native_numeric_contract(
        scalar_descriptor, sizeof(scalar_descriptor));
    const auto vector_contract = runtime::native_numeric_contract(
        vector_descriptor, sizeof(vector_descriptor));
    const auto matrix_contract = runtime::native_numeric_contract(
        matrix_descriptor, sizeof(matrix_descriptor));
    module->native_funcs.emplace_back(
        reinterpret_cast<const void*>(&controls_entry), 0, nullptr,
        runtime::NativeAbiKind::Int64, "controls_entry",
        std::vector<runtime::NativeContract>{integer_contract});
    const auto callbacks = std::to_array<decltype(&control_callback<0>)>({
        &control_callback<0>, &control_callback<1>, &control_callback<2>,
        &control_callback<3>, &control_callback<4>, &control_callback<5>,
        &control_callback<6>, &control_callback<7>, &control_callback<8>});
    const runtime::NativeAbiKind argument[] = {runtime::NativeAbiKind::Value};
    std::array<std::array<std::uint8_t, 16>, 9> callback_code{};
    std::vector<runtime::FuncObj> functions;
    functions.reserve(callback_code.size());
    for (std::size_t i = 0; i != callbacks.size(); ++i) {
        module->native_funcs.emplace_back(reinterpret_cast<const void*>(callbacks[i]),
            1, argument, runtime::NativeAbiKind::Value, "control_callback",
            std::vector<runtime::NativeContract>{
                i < 3 ? scalar_contract : vector_contract,
                i < 4 ? scalar_contract : i == 6 || i == 8 ? matrix_contract : vector_contract});
        const auto native_index = index + i + 1;
        callback_code[i] = {
            static_cast<std::uint8_t>(runtime::Opcode::LGet), 255,
            static_cast<std::uint8_t>(i >= 7 ? 1 : 0), 0,
            static_cast<std::uint8_t>(runtime::Opcode::GetNativeFunc), 1,
            static_cast<std::uint8_t>(native_index),
            static_cast<std::uint8_t>(native_index >> 8U),
            static_cast<std::uint8_t>(runtime::Opcode::Call), 1, 1, 0,
            static_cast<std::uint8_t>(runtime::Opcode::Ret), 0, 0, 0};
        functions.emplace_back(module, callback_code[i].data(),
            callback_code[i].size(), i >= 7 ? 2 : 1);
        control_callbacks[i] = Value(&functions.back());
    }
    const std::uint8_t code[] = {
        static_cast<std::uint8_t>(runtime::Opcode::GetNativeFunc), 1,
        static_cast<std::uint8_t>(index), static_cast<std::uint8_t>(index >> 8U),
        static_cast<std::uint8_t>(runtime::Opcode::Call), 1, 0, 0,
        static_cast<std::uint8_t>(runtime::Opcode::Halt), 0, 0, 0};
    module->code = code;
    module->code_len = sizeof(code);
    controls_ok = false;
    runtime::LaminaVM vm(0, nullptr);
    const auto status = vm.run(module);
    control_callbacks.fill(Value{});
    return status == 0 && controls_ok;
}

bool copied_inputs_probe() {
    Value input = parsed("vector(1,2,3,4)");
    auto rng = take_object_value(make_owned_object<runtime::RandomObj>(kernel_take(
        lmcas::random::Generator::create(12345, math_context()), "test.random")), ValueKind::Random);
    auto result = builtin_result("@random.random_shuffle", {input, rng});
    if (result.kind != ValueKind::Math || result.math_val.kind() != lmcas::ExpressionKind::Vector ||
        result.math_val.child_count() != 4 || input != parsed("vector(1,2,3,4)")) return false;
    std::array<double, 4> sorted{};
    for (std::size_t i = 0; i != sorted.size(); ++i) sorted[i] = element(result, i);
    std::ranges::sort(sorted);
    return sorted == std::array<double, 4>{1, 2, 3, 4};
}

bool solution_display_probe() {
    const auto x = parsed("x");
    const auto solve = [&](const char* left, const char* right) {
        const Value arguments[] = {
            x, runtime::numeric_binary(runtime::Opcode::ICmpEq, parsed(left), parsed(right))};
        return runtime::display_value(runtime::call_builtin(
            *runtime::find_builtin("@cas.solve_symbol"), arguments + 2, 2));
    };
    const auto pair = solve("x^2", "1");
    const auto periodic = solve("sin(x)", "0");
    const Value real(new StringObj("Real"));
    const auto coordinates = expressions_value({x.math_val, parsed("y").math_val});
    const auto held = call("@cas.solve_system_symbols",
        {real, coordinates, expressions_value({parsed("sin(x)").math_val})});
    const auto line = call("@cas.solve_system_symbols",
        {real, coordinates, expressions_value({parsed("x-y").math_val})});
    if (!rejects("@cas.cas_set_to_array_2", {held}, MathErrorCode::Inconclusive) ||
        !rejects("@cas.cas_set_to_array_2", {line}, MathErrorCode::Inconclusive)) return false;
    return (pair == "{-1, 1}" || pair == "{1, -1}") &&
           solve("x^2+1", "0") == "{}" && solve("abs(x)", "x") == "[0, +∞)" &&
           periodic.starts_with('{') && periodic.ends_with('}') &&
           periodic.find("pi") != std::string::npos && periodic.find(" ∈ Z") != std::string::npos;
}

bool ideal_error_probe(const Value& symbols, const Value& invalid) {
    constexpr auto bad = MathErrorCode::InvalidArgument;
    constexpr auto symbol = "expected a single symbol";
    const Value missing(static_cast<runtime::Object*>(nullptr));
    const Value negative(LmInt{-1});
    for (const auto* key : {"@cas.equation_solving.groebner_symbols", "@cas.equation_solving.reduced_symbols"}) {
        if (!rejects(key, {invalid, invalid}, bad, symbol) ||
            !rejects(key, {symbols, invalid}, MathErrorCode::DomainError)) return false;
    }
    constexpr auto membership = "@cas.equation_solving.membership_symbols";
    constexpr auto eliminate = "@cas.equation_solving.eliminate_symbols";
    if (!rejects(membership, {invalid, missing, missing}, bad, symbol) ||
        !rejects(membership, {symbols, missing, missing}, bad) ||
        !rejects(eliminate, {negative, invalid, invalid}, bad, symbol) ||
        !rejects(eliminate, {negative, symbols, invalid}, bad, "invalid elimination count")) return false;

    const auto* build = runtime::find_builtin("@cas.equation_solving.groebner_symbols");
    const auto x = parsed("x");
    const auto y = parsed("y");
    const auto xy = expressions_value({x.math_val, y.math_val});
    const Value point_args[] = {symbols, symbols};
    const Value line_args[] = {xy, symbols};
    const auto point = runtime::call_builtin(*build, point_args + 2, 2);
    const auto line = runtime::call_builtin(*build, line_args + 2, 2);
    const auto lex = take_object_value(make_owned_object<StringObj>("Lex"));
    const auto unknown = take_object_value(make_owned_object<StringObj>("Lexical"));
    constexpr auto fglm = "@cas.equation_solving.fglm_symbols";
    if (!rejects(fglm, {lex, xy, line}, MathErrorCode::DomainError) ||
        !rejects(fglm, {lex, expressions_value({y.math_val}), point}, bad) ||
        !rejects(fglm, {unknown, symbols, point}, bad, "unknown monomial order") ||
        !rejects("@cas.equation_solving.groebner_order_symbols", {unknown, symbols, symbols},
                 bad, "unknown monomial order") ||
        !rejects("@cas.equation_solving.eliminate", {Value(LmInt{2}), point},
                 bad, "invalid elimination count")) return false;

    const auto input = parsed("a/a");
    const auto one = runtime::call_builtin(*runtime::find_builtin("@cas.simplify"), &input + 1, 1);
    const Value guarded_args[] = {symbols, runtime::inherit_math_info(symbols, one)};
    const auto guarded = runtime::call_builtin(*build, guarded_args + 2, 2);
    return rejects("@cas.equation_solving.membership", {guarded, x}, MathErrorCode::Inconclusive) &&
           rejects(membership, {symbols, guarded_args[1], x}, MathErrorCode::Inconclusive);
}

bool conditional_result_probe() {
    const auto input = parsed("a/a");
    const auto one = runtime::call_builtin(*runtime::find_builtin("@cas.simplify"), &input + 1, 1);
    if (one.kind != ValueKind::Math || !one.math_info || one.math_info->conditions.empty() ||
        one.math_info->unevaluated || !lmcas::same_structure(one.math_val, Value(LmInt{1}).math_val))
        return false;
    const auto three = runtime::numeric_binary(runtime::Opcode::IAdd, one, Value(LmInt{2}));
    if (!three.math_info || three.math_info->conditions.size() != one.math_info->conditions.size() ||
        !lmcas::same_structure(three.math_val, Value(LmInt{3}).math_val)) return false;
    return std::ranges::equal(one.math_info->conditions, three.math_info->conditions,
        [](const auto& a, const auto& b) { return lmcas::semantics::same_structure(a, b); });
}

bool real_math_probe() {
    runtime::MathScope scope({}, {});
    Value eight(LmInt{8}), three(LmInt{3}), four(LmInt{4});
    Value symbol = parsed("x");
    Value invalid(new runtime::MathErrorObj({MathErrorCode::ParseError,
        "parse_expr", "bad expression"}), ValueKind::MathError);

    constexpr auto log2 = "@math.math_log2";
    constexpr auto exp2 = "@math.math_exp2";
    constexpr auto hypot = "@math.math_hypot";
    auto log_value = builtin_result(log2, {eight});
    auto exp_value = builtin_result(exp2, {three});
    auto hypot_value = builtin_result(hypot, {four, three});
    auto log_unbound = builtin_result(log2, {symbol});
    auto exp_unbound = builtin_result(exp2, {symbol});

    return has_number(log_value, 3.0) &&
           has_number(exp_value, 8.0) &&
           has_number(hypot_value, 5.0) &&
           has_bound_number(log_unbound, 8, 3.0) &&
           has_bound_number(exp_unbound, 3, 8.0) &&
           rejects(hypot, {symbol, three}, MathErrorCode::Inconclusive) &&
           rejects(log2, {invalid}, MathErrorCode::ParseError, "bad expression", "parse_expr") &&
           rejects(exp2, {invalid}, MathErrorCode::ParseError, "bad expression", "parse_expr") &&
           rejects(hypot, {four, invalid}, MathErrorCode::ParseError, "bad expression", "parse_expr");
}

bool quadrature_tuple(const Value& result) {
    const auto* tuple = result_tuple(result, 2);
    if (!tuple) return false;
    const auto& value = tuple->get(0);
    const auto& error = tuple->get(1);
    return value.kind == ValueKind::Math && error.kind == ValueKind::Math &&
           std::isfinite(real(value)) && std::isfinite(real(error)) &&
           std::abs(real(value) - 1.0 / 3.0) < 1e-12 &&
           real(error) >= 0.0 && real(error) < 1e-12;
}

constexpr auto simpson_name = "@cas.computer_algebra_integrate_simpson_by_name";
constexpr auto gaussian_name = "@cas.computer_algebra_integrate_gaussian_by_name";
constexpr auto adaptive_name = "@cas.computer_algebra_integrate_adaptive_by_name";
constexpr auto laplace_names = "@cas.integral_transforms.computer_algebra_integral_transforms_laplace_by_names";
constexpr auto fourier_names = "@cas.integral_transforms.computer_algebra_integral_transforms_fourier_by_names";

bool quadrature_tuple_probe() {
    const Value x_name(new StringObj("x"));
    Value expression = parsed("x^2"), variable = parsed("x");
    Value lower(LmInt{0}), upper(LmInt{1}), precision(LmInt{15});
    Value tolerance = parsed("1e-10");
    for (const bool symbol : {false, true}) {
        const auto& coordinate = symbol ? variable : x_name;
        auto simpson = builtin_result(symbol ? "@cas.computer_algebra_integrate_simpson_by_symbol" : simpson_name,
            {precision, Value(LmInt{8}), upper, lower, coordinate, expression});
        auto gaussian = builtin_result(symbol ? "@cas.computer_algebra_integrate_gaussian_by_symbol" : gaussian_name,
            {precision, Value(LmInt{3}), upper, lower, coordinate, expression});
        auto adaptive = builtin_result(symbol ? "@cas.computer_algebra_integrate_adaptive_by_symbol" : adaptive_name,
            {precision, Value(LmInt{12}), tolerance, upper, lower, coordinate, expression});
        if (!quadrature_tuple(simpson) || !quadrature_tuple(gaussian) ||
            !quadrature_tuple(adaptive)) return false;
    }
    Value fourth_power = parsed("x^4");
    auto simpson = builtin_result(simpson_name, {precision, Value(LmInt{4}), upper, lower, x_name, fourth_power});
    const auto* simpson_tuple = result_tuple(simpson, 2);
    auto gaussian = builtin_result(gaussian_name, {precision, Value(LmInt{1}), upper, lower, x_name, expression});
    const auto* gaussian_tuple = result_tuple(gaussian, 2);
    if (!simpson_tuple || !gaussian_tuple ||
        simpson_tuple->get(0).kind != ValueKind::Math ||
        simpson_tuple->get(1).kind != ValueKind::Math ||
        gaussian_tuple->get(0).kind != ValueKind::Math ||
        gaussian_tuple->get(1).kind != ValueKind::Math ||
        std::abs(real(simpson_tuple->get(0)) - 0.2) > 1e-12 ||
        std::abs(real(simpson_tuple->get(1)) - 1.0 / 30720.0) > 1e-12 ||
        std::abs(real(gaussian_tuple->get(0)) - 0.25) > 1e-12 ||
        std::abs(real(gaussian_tuple->get(1)) - 1.0 / 12.0) > 1e-12)
        return false;
    return true;
}

bool expression_value(const Value& value, const lmcas::Expression& expected) {
    if (value.kind != ValueKind::Math) return false;
    auto proof = lmcas::semantics::equivalent(value.math_val, expected, math_context());
    return proof && proof.value().verdict() == lmcas::semantics::Verdict::Proven;
}

bool condition_samples_match(const ArrayObj& conditions, const Value& expected) {
    using lmcas::semantics::Property;
    const std::pair<std::string_view, Property> properties[] = {
        {"Defined", Property::Defined}, {"Real", Property::Real},
        {"Integer", Property::Integer}, {"Nonzero", Property::Nonzero},
        {"Positive", Property::Positive}, {"Nonnegative", Property::Nonnegative},
        {"ExtendedReal", Property::ExtendedReal}, {"Finite", Property::Finite},
        {"PrincipalLogInterior", Property::PrincipalLogInterior}};
    for (const int a : {-1, 0, 1}) {
        for (const int s : {-1, 0, 1}) {
            const std::vector<lmcas::Rule> substitutions{
                kernel_take(lmcas::rule(parsed("a").math_val, Value(LmInt{a}).math_val, math_context()), "test"),
                kernel_take(lmcas::rule(parsed("s").math_val, Value(LmInt{s}).math_val, math_context()), "test")};
            bool actual = true;
            for (const auto& condition : conditions.values()) {
                auto* record = checked_object<AdtObj>(borrow(condition));
                if (record->type_name() != adt_type::Condition || !record->field(2)) return false;
                const auto* name = checked_object<StringObj>(borrow(*record->field(1)));
                const auto property = std::find_if(std::begin(properties), std::end(properties),
                    [&](const auto& item) { return item.first == name->c_str(); });
                if (property == std::end(properties) || record->field(2)->kind != ValueKind::Bool) return false;
                auto subject = kernel_take(lmcas::substitute(record->field(0)->math_val,
                    substitutions, math_context()), "test");
                auto proof = kernel_take(lmcas::semantics::query(subject, property->second, math_context()), "test");
                if (proof.verdict() == lmcas::semantics::Verdict::Undetermined) return false;
                actual = actual && ((proof.verdict() == lmcas::semantics::Verdict::Proven) == record->field(2)->bool_val);
            }
            auto target = kernel_take(lmcas::substitute(expected.math_val, substitutions, math_context()), "test");
            if (actual != runtime::condition_value(Value(target))) return false;
        }
    }
    return true;
}

bool transform_tuple(const Value& result, const Value& expression,
                     const Value* condition, const Value* roc) {
    const auto* tuple = result_tuple(result, 3);
    if (!tuple || !expression_value(tuple->get(0), expression.math_val)) return false;
    for (const auto index : {1, 2}) {
        const auto* array = checked_object<ArrayObj>(borrow(tuple->get(index)));
        const auto* expected = index == 1 ? condition : roc;
        if (!expected) {
            if (array->len() != 0) return false;
        } else if (!array->len() || !condition_samples_match(*array, *expected)) return false;
    }
    return true;
}

Value positive(std::string_view variable) {
    return runtime::numeric_binary(runtime::Opcode::ICmpGt, parsed(variable), Value(LmInt{0}));
}

bool transform_tuple_probe() {
    const Value t_name(new StringObj("t")), s_name(new StringObj("s")), omega_name(new StringObj("omega"));
    Value one(LmInt{1}), t = parsed("t"), s = parsed("s");
    const auto reciprocal = parsed("1/s");
    const auto roc = positive("s");
    auto names = builtin_result(laplace_names, {s_name, t_name, one});
    auto symbols = builtin_result("@cas.integral_transforms.computer_algebra_integral_transforms_laplace_by_symbols",
        {s, t, one});
    if (!transform_tuple(names, reciprocal, nullptr, &roc) ||
        !transform_tuple(symbols, reciprocal, nullptr, &roc)) return false;

    auto assumptions = kernel_take(lmcas::Assumptions::create({
        {parsed("a").math_val, lmcas::semantics::Property::Real},
        {t.math_val, lmcas::semantics::Property::Real}}, math_context()), "test");
    runtime::MathScope scope({}, {}, assumptions);
    Value input = parsed("3*exp(-2*a*abs(t))");
    auto fourier = builtin_result(fourier_names, {omega_name, t_name, input});
    const auto expected = parsed("12*a/(4*a^2+omega^2)");
    const auto condition = positive("a");
    const auto* tuple = result_tuple(fourier, 3);
    const auto omega = parsed("omega");
    const std::vector<lmcas::semantics::Condition> region{
        {omega.math_val, lmcas::semantics::Property::Real}};
    const auto expected_region = conditions_value(region);
    if (!tuple || tuple->get(2) != expected_region) return false;
    const auto* conditions = checked_object<ArrayObj>(borrow(tuple->get(1)));
    if (conditions->len() != 1 || !condition_samples_match(*conditions, condition)) return false;
    // Compare on the transform's domain: positive decay and real frequency.
    auto comparison = kernel_take(lmcas::Assumptions::create({
        {parsed("a").math_val, lmcas::semantics::Property::Positive},
        {omega.math_val, lmcas::semantics::Property::Real}}, math_context()), "test");
    runtime::MathScope comparison_scope({}, {}, comparison);
    return expression_value(tuple->get(0), expected.math_val);
}

bool tuple_allocation_probe() {
    const Value x_name(new StringObj("x")), t_name(new StringObj("t"));
    const Value s_name(new StringObj("s")), omega_name(new StringObj("omega"));
    const Value precision(LmInt{15}), intervals(LmInt{8}), points(LmInt{3}), depth(LmInt{12});
    Value expression = parsed("x^2"), lower(LmInt{0}), upper(LmInt{1});
    Value tolerance = parsed("1e-10"), one(LmInt{1});
    auto assumptions = kernel_take(lmcas::Assumptions::create({
        {parsed("a").math_val, lmcas::semantics::Property::Real},
        {parsed("t").math_val, lmcas::semantics::Property::Real}}, math_context()), "test");
    runtime::MathScope scope({}, {}, assumptions);
    Value fourier = parsed("3*exp(-2*a*abs(t))");
    constexpr std::string_view operations[] = {
        "integrate_simpson", "integrate_gaussian", "integrate_adaptive", "laplace", "fourier"};
    for (std::size_t operation = 0; operation != std::size(operations); ++operation) {
        const auto invoke = [&] {
            switch (operation) {
            case 0: return builtin_result(simpson_name, {precision, intervals, upper, lower, x_name, expression});
            case 1: return builtin_result(gaussian_name, {precision, points, upper, lower, x_name, expression});
            case 2: return builtin_result(adaptive_name, {precision, depth, tolerance, upper, lower, x_name, expression});
            case 3: return builtin_result(laplace_names, {s_name, t_name, one});
            default: return builtin_result(fourier_names, {omega_name, t_name, fourier});
            }
        };
        std::size_t count = 0;
        for (std::size_t ordinal = 0; ordinal <= count; ++ordinal) {
            runtime::MathScope invocation({}, {}, assumptions);
            test::AllocationProbeScope probe(ordinal == 0 ? std::numeric_limits<std::size_t>::max() : ordinal);
            auto result = allocation_result(invoke, operations[operation]);
            test::allocation_probe_stop();
            const bool correct = ordinal == 0
                ? result && result_tuple(*result, operation < 3 ? 2 : 3)
                : probe.failed() && !result;
            if (ordinal == 0) count = probe.count();
            result.reset();
            if (!correct || count == 0 || probe.outstanding() != 0) return false;
        }
    }
    return true;
}

bool real_evaluation_probe() {
    constexpr auto evaluate = "@cas.computer_algebra_evaluate_real_with_assumptions";
    auto snapshot = kernel_take(lmcas::Assumptions::empty(math_context()), "test.assumptions");
    const auto context = take_object_value(make_owned_object<runtime::AssumptionsObj>(snapshot),
        ValueKind::Assumptions);
    const auto* assumptions = checked_object<runtime::AssumptionsObj>(borrow(context));
    const Value request = parsed("derivative(\"real\",q,2,abs(q))");
    const auto* outer = &math_context();
    auto result = builtin_result(evaluate, {request, context});
    if ((result.math_info && (result.math_info->unevaluated || !result.math_info->conditions.empty())) ||
        !expression_value(result, Value(LmInt{1}).math_val) ||
        assumptions->snapshot() != snapshot || &math_context() != outer) return false;

    const Value missing(static_cast<runtime::Object*>(nullptr));
    if (!rejects(evaluate, {request, missing}, MathErrorCode::InvalidArgument) ||
        !rejects(evaluate, {missing, context}, MathErrorCode::InvalidArgument) ||
        !rejects(evaluate, {request, Value(LmInt{1})}, MathErrorCode::DomainError) ||
        !rejects(evaluate, {Value(false), context}, MathErrorCode::DomainError) ||
        !rejects(evaluate, {parsed("derivative(\"complex\",q,2,q^2)"), context},
                 MathErrorCode::InvalidArgument, {}, "eval_real")) return false;
    {
        lmcas::Budget budget;
        budget.max_steps = 0;
        runtime::MathScope limited(budget, {});
        if (!rejects(evaluate, {request, context}, MathErrorCode::ResourceLimit, {}, "eval_real")) return false;
    }
    {
        runtime::MathScope cancelled({}, {});
        cancelled.context().cancel();
        if (!rejects(evaluate, {request, context}, MathErrorCode::Cancelled, {}, "eval_real")) return false;
    }
    return assumptions->snapshot() == snapshot && &math_context() == outer;
}

bool numeric_status_probe() {
    const std::pair<lmcas::ErrorCode, const char*> codes[] = {
        {lmcas::ErrorCode::Domain, "DomainError"},
        {lmcas::ErrorCode::NumericalRange, "NumericalRange"},
        {lmcas::ErrorCode::AllocationFailure, "AllocationFailure"},
        {lmcas::ErrorCode::ResourceLimit, "ResourceLimit"},
        {lmcas::ErrorCode::Cancelled, "Cancelled"},
        {lmcas::ErrorCode::ConflictingRules, "ConflictingRules"},
        {lmcas::ErrorCode::InvalidPatternVariables, "InvalidPatternVariables"}};
    for (const auto& [code, name] : codes) {
        const lmcas::Failure failure{code, "original failure", 37, 0x12};
        const runtime::VmFault fault(runtime::math_error(failure, "original.operation"));
        const auto& error = fault.math_error();
        if (!error || std::string_view(runtime::math_error_name(error->code)) != name ||
            error->operation != "original.operation" || error->message != failure.message ||
            error->offset != failure.offset || error->numeric_status != failure.numeric_status) return false;
    }
    return true;
}

bool numeric_root_probe() {
    const auto root = [](const Value& number) {
        return runtime::tuple_value({Value(true), Value(LmInt{1}), number,
            Value(LmInt{0}), Value(LmInt{0}), Value(new StringObj("ok"))});
    };
    static constexpr uint8_t descriptor[] = {
        3, 6, 6, static_cast<uint8_t>(ValueKind::Bool), UINT8_MAX,
        1, 1, 1, 0, 1, 0, 1, 0,
        6, static_cast<uint8_t>(ValueKind::Obj), static_cast<uint8_t>(runtime::ObjectKind::String)};
    const auto contract = runtime::native_numeric_contract(descriptor, sizeof(descriptor));
    const auto publish = [&](Value tuple) {
        runtime::declare_value_type(tuple, contract);
        return tuple;
    };
    for (const Value& number : {Value(LmInt{1}), Value(1, 2), Value(-0.0), parsed("x"), parsed("complex(1,1)")}) {
        auto tuple = publish(root(number));
        const auto* fields = checked_object<runtime::TupleObj>(borrow(tuple));
        if (fields->size() != 6 || !fields->get(0).bool_val || real(fields->get(1)) != 1 ||
            real(fields->get(3)) != 0 || real(fields->get(4)) != 0 ||
            checked_object<StringObj>(borrow(fields->get(5)))->value() != "ok") return false;
        const Value extracted = fields->get(2);
        tuple = Value{};
        if (extracted != number) return false;
    }
    const Value failure(new runtime::MathErrorObj({MathErrorCode::DomainError,
        "root.expression", "invalid root", runtime::SourceLocation{"root.lm", 7, 12}}), ValueKind::MathError);
    try {
        (void)publish(root(failure));
        return false;
    } catch (const runtime::VmFault& fault) {
        const auto& error = fault.math_error();
        if (!error || error->operation != "root.expression" ||
            error->code != MathErrorCode::DomainError || error->message != "invalid root" ||
            !error->location || error->location->file != "root.lm" ||
            error->location->line != 7 || error->location->column != 12) return false;
    }
    const Value missing = runtime::tuple_value({});
    for (const auto& invalid : {Value{}, missing, Value(LmInt{1})}) {
        try {
            (void)publish(invalid);
            return false;
        } catch (const runtime::VmFault& fault) {
            if (!fault.math_error() || fault.math_error()->code != MathErrorCode::DomainError ||
                fault.math_error()->operation != "contract" || fault.math_error()->message != "tuple shape mismatch")
                return false;
        }
    }
    return true;
}

bool lifecycle_failure_probe() {
    Value expression = parsed("x"), lower(LmInt{0}), upper(LmInt{1});
    const Value precision(LmInt{15}), intervals(LmInt{10});
    std::array<bool, 2> correct{};
    std::array<std::thread, 2> workers;
    for (std::size_t index = 0; index != workers.size(); ++index) {
        workers[index] = std::thread([&, index] {
            try {
                const Value x_name(new StringObj("x"));
                const std::initializer_list<Value> stack{precision, intervals, upper, lower, x_name, expression};
                {
                    runtime::MathScope cancelled({}, {});
                    std::thread cancel([&] { cancelled.context().cancel(); });
                    cancel.join();
                    if (!rejects(simpson_name, stack, MathErrorCode::Cancelled, {}, "integrate_simpson")) return;
                }
                {
                    lmcas::Budget budget;
                    budget.max_steps = 0;
                    runtime::MathScope limited(budget, {});
                    if (!rejects(simpson_name, stack, MathErrorCode::ResourceLimit, {}, "integrate_simpson")) return;
                }
                {
                    runtime::MathScope scope({}, {});
                    const auto* outer = &scope.context();
                    { runtime::MathScope nested; if (&nested.context() != outer) return; }
                    auto result = builtin_result(simpson_name, stack);
                    const auto* tuple = result_tuple(result, 2);
                    correct[index] = tuple && std::abs(real(tuple->get(0)) - 0.5) < 1e-12;
                }
            } catch (...) {}
        });
    }
    for (auto& worker : workers) worker.join();
    return correct[0] && correct[1];
}

bool metadata_probe(bool allocation_failures) {
    Value vector = parsed("vector(1,2,3)");
    Value matrix = parsed("matrix(2,3,0,0,4,0,0,0)");
    auto sparse_data = kernel_take(lmcas::sparse::from_dense(
        matrix.math_val, parsed("0").math_val, math_context()), "test.sparse");
    if (!sparse_data) return false;
    Value sparse(new runtime::SparseMatrixObj(std::move(*sparse_data)), ValueKind::Sparse);
    std::string key(64, 'k');
    key[32] = '\0';
    const Value key_text(new StringObj(key)), missing(new StringObj(key.substr(0, 32)));
    Value table(new runtime::TableObj({{key, Value(LmInt{7})}}), ValueKind::Table);
    Value complex = parsed("complex(3,4)");
    if (real(call("@math.complex_numbers_real_part", {complex})) != 3 ||
        real(call("@math.complex_numbers_imaginary_part", {complex})) != 4 ||
        real(call("@linalg.linear_algebra_vector_size", {vector})) != 3 ||
        real(call("@linalg.linear_algebra_row_count", {matrix})) != 2 ||
        real(call("@linalg.linear_algebra_column_count", {matrix})) != 3 ||
        real(call("@sparse.sparse_linear_algebra_row_count", {sparse})) != 2 ||
        real(call("@sparse.sparse_linear_algebra_column_count", {sparse})) != 3 ||
        real(call("@sparse.sparse_linear_algebra_nonzero_count", {sparse})) != 1 ||
        real(call("@cas.computer_algebra_table_size", {table})) != 1) return false;
    const auto identity = builtin_result("@sparse.sparse_linear_algebra_from_dense",
        {Value(LmInt{0}), parsed("matrix(3,3,1,0,0,0,1,0,0,0,1)")});
    const auto options = builtin_result("@sparse.sparse_linear_algebra_default_options", {Value(LmInt{3})});
    if (!result_tuple(options, 7)) return false;
    const auto solution = builtin_result("@sparse.sparse_linear_algebra_conjugate_gradient",
        {Value(LmInt{30}), options, vector, identity});
    const auto* result = result_tuple(solution, 6);
    const auto* x = decomposition_field(result, 0, lmcas::ExpressionKind::Vector);
    if (!x || x->math_val.child_count() != 3 || result->get(1).kind != ValueKind::Bool ||
        !result->get(1).bool_val || real(result->get(2)) != 1 || real(result->get(4)) != 0) return false;
    for (std::size_t i = 0; i != 3; ++i)
        if (element(*x, i) != element(vector, i)) return false;
    const auto* report = result_tuple(result->get(5), 5);
    if (!report || report->get(4).kind != ValueKind::Null ||
        checked_object<StringObj>(&report->get(0))->value() != "residual") return false;
    for (bool present : {true, false}) {
        const auto field = call("@cas.computer_algebra_table_has", {present ? key_text : missing, table});
        if (field.kind != ValueKind::Bool || field.bool_val != present) return false;
    }
    Value integral[] = {Value(-0.0), Value(0.0), Value(LmInt{1}), Value(new StringObj("ok"))};
    const std::string unit = "m/m*m/m*m/m*m/m*m/m*m/m*m/m*m/m";
    Value quantity(kernel_take(lmcas::units::display_quantity(
        Value(-0.0).math_val, unit, math_context()), "test.quantity"));
    auto tuple = runtime::tuple_value(integral);
    const auto* estimate = checked_object<runtime::TupleObj>(borrow(tuple));
    if (estimate->size() != 4 || !std::signbit(real(estimate->get(0))) ||
        !std::signbit(real(call("@units.units_strip", {quantity})))) return false;
    const auto status = estimate->get(3);
    if (status.obj != integral[3].obj) return false;
    if (allocation_failures) {
        {
            test::AllocationProbeScope probe(1);
            const Value retained = estimate->get(3);
            test::allocation_probe_stop();
            if (retained.obj != status.obj ||
                probe.count() != 0 || probe.failed() || probe.outstanding() != 0) return false;
        }
        for (const bool quantity_text : {false, true}) {
            std::size_t count = 0;
            for (std::size_t ordinal = 0; ordinal <= count; ++ordinal) {
                runtime::MathScope invocation({}, {});
                test::AllocationProbeScope probe(
                    ordinal == 0 ? std::numeric_limits<std::size_t>::max() : ordinal);
                Value output;
                try {
                    output = quantity_text ? call("@units.units_unit", {quantity})
                                           : runtime::tuple_value(integral);
                } catch (const std::bad_alloc&) {
                    if (!probe.failed()) throw;
                } catch (const runtime::VmFault& fault) {
                    if (!probe.failed() || !quantity_text || !fault.math_error() ||
                        fault.math_error()->code != MathErrorCode::AllocationFailure) throw;
                }
                test::allocation_probe_stop();
                bool correct = false;
                if (ordinal == 0) {
                    const Value* text = &output;
                    if (!quantity_text) {
                        const auto* fields = checked_object<runtime::TupleObj>(borrow(output));
                        text = fields->size() == 4 ? &fields->get(3) : nullptr;
                    }
                    correct = text && std::string_view(checked_object<StringObj>(borrow(*text))->c_str()) ==
                        (quantity_text ? std::string_view(unit) : std::string_view("ok"));
                    count = probe.count();
                } else {
                    correct = probe.failed() && output.kind == ValueKind::Null;
                }
                output = Value{};
                if (!correct || count == 0 || probe.outstanding() != 0) return false;
            }
        }
    }
    integral[3] = Value{};
    tuple = Value{};
    if (std::string_view(checked_object<StringObj>(borrow(status))->c_str()) != "ok") return false;
    auto label = call("@units.units_unit", {quantity});
    quantity = Value{};
    return checked_object<StringObj>(borrow(label))->value() == unit;
}

} // namespace

extern "C" int lmx_test_c_abi_exception_boundaries(bool allocation_failures) noexcept {
    int stage = 0;
    try {
        if (allocation_failures) {
            const std::pair<int, bool (*)()> probes[] = {
                {19, [] { return metadata_probe(true); }},
                {16, [] { return structural_comparison_probe(true); }},
                {17, [] { return text_rendering_probe(true); }},
                {6, [] { return decomposition_allocation_probe(true); }},
                {13, tuple_allocation_probe}
            };
            for (const auto& [code, run] : probes) {
                stage = code;
                runtime::MathScope scope({}, {});
                if (!run()) return code;
            }
            return 0;
        }
        const std::pair<int, bool (*)()> probes[] = {
            {14, numeric_status_probe},
            {15, lifecycle_failure_probe},
            {18, numeric_root_probe},
            {19, [] { return metadata_probe(false); }},
            {16, [] { return structural_comparison_probe(false); }},
            {17, [] { return text_rendering_probe(false); }},
            {5, eigen_order_probe},
            {6, [] { return decomposition_allocation_probe(false); }},
            {8, resized_callback_probe},
            {9, copied_inputs_probe},
            {11, quadrature_tuple_probe},
            {12, transform_tuple_probe},
            {20, accumulated_budget_probe},
            {21, numerical_controls_probe},
            {22, real_evaluation_probe}
        };
        for (const auto& [code, run] : probes) {
            stage = code;
            runtime::MathScope scope({}, {});
            if (!run()) return code;
        }
        stage = 1;
        runtime::MathScope scope({}, {});
        const Value missing(static_cast<runtime::Object*>(nullptr));
        const Value zero(LmInt{0}), one(LmInt{1}), precision(LmInt{15});
        const auto variable = parsed("x");
        const Value x_name(new StringObj("x"));
        constexpr auto bad = MathErrorCode::InvalidArgument;
        constexpr auto system = "@cas.equation_solving.cas_system_by_symbols";
        constexpr auto inequality = "@cas.equation_solving.cas_inequality_result_by_name";
        if (!rejects(system, {missing, missing}, bad) ||
            !rejects(system, {expressions_value({one.math_val}), missing}, bad) ||
            !rejects(system, {expressions_value({parsed("1").math_val}), missing}, bad)) return 1;
        for (const auto& token : {Value(new StringObj("=")), Value(new StringObj("")),
                                  Value(new StringObj("<\0", 2))}) {
            if (!rejects(inequality, {x_name, token, variable}, bad)) return 1;
        }
        if (!rejects("@math.math_exp", {missing}, bad) ||
            !rejects("@fft.fast_fourier_transform_forward", {precision, missing}, bad) ||
            !rejects("@interpolate.interpolation_linear", {precision, missing, missing, missing}, bad) ||
            !rejects("@random.random_gamma", {one, one, missing}, bad) ||
            !rejects("@tensor.tensor_add", {missing, missing}, bad) ||
            !rejects("@stats.stats_covariance_matrix_sample", {missing}, bad) ||
            !rejects("@ode.ordinary_differential_equations_euler",
                {precision, Value(LmInt{10}), parsed("1e-9"), parsed("1e-9"), parsed("0.1"),
                 one, zero, missing, missing}, bad)) return 1;

        const auto symbols = expressions_value({variable.math_val});
        auto values = make_owned_object<ArrayObj>();
        values->append(Value(false));
        const auto invalid = take_object_value(std::move(values));
        constexpr auto polynomial = "@cas.equation_solving.cas_polynomial_system_by_symbols";
        constexpr auto piecewise = "@cas.equation_solving.cas_parametric_piecewise_by_symbols";
        constexpr auto symbol = "expected a single symbol";
        return real_math_probe() &&
               conditional_result_probe() &&
               solution_display_probe() &&
               abi_failure_probe() &&
               ideal_error_probe(symbols, invalid) &&
               rejects(polynomial, {invalid, invalid}, bad, symbol) &&
               rejects(polynomial, {symbols, invalid}, MathErrorCode::DomainError) &&
               rejects(piecewise, {invalid, invalid, invalid}, bad, symbol) &&
               rejects(piecewise, {invalid, symbols, invalid}, bad, symbol) &&
               rejects(piecewise, {symbols, symbols, invalid}, MathErrorCode::DomainError)
            ? 0
            : 1;
    } catch (const std::exception& error) {
        std::cerr << "C ABI probe " << stage << ": " << error.what() << '\n';
        return 2;
    } catch (...) {
        std::cerr << "C ABI probe " << stage << ": unknown exception\n";
        return 2;
    }
}

} // namespace lmx::bridge
