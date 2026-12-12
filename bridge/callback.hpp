#pragma once

#include "runtime/object/value.hpp"
#include "runtime/error.hpp"
#include <lmcas/numeric_function.hpp>
#include <lmcas/numeric_optimization.hpp>
#include <lmcas/numeric_ode.hpp>
#include <exception>
#include <optional>
#include <span>

namespace lmx::bridge {

runtime::Value invoke_callback(const runtime::Value& function,
                              std::span<const runtime::Value> arguments,
                              const char* operation);

// Lives outside the SDK request and restores the original failure after unwinding.
class NumericalCallbacks {
    const char* operation_;
    std::optional<runtime::MathError> error_;
    std::exception_ptr exception_;

    template<class T, class Call>
    lmcas::Outcome<T> invoke(Call&& call) {
        if (!error_ && !exception_) {
            try {
                return call();
            } catch (const runtime::VmFault& fault) {
                const auto original = std::current_exception();
                try {
                    if (fault.math_error()) error_ = *fault.math_error();
                    else exception_ = std::current_exception();
                } catch (...) {
                    exception_ = original;
                }
            } catch (...) {
                exception_ = std::current_exception();
            }
        }
        return lmcas::Failure{lmcas::ErrorCode::Cancelled, "Lamina callback failed"};
    }

public:
    explicit NumericalCallbacks(const char* operation) noexcept : operation_(operation) {}
    NumericalCallbacks(const NumericalCallbacks&) = delete;
    NumericalCallbacks& operator=(const NumericalCallbacks&) = delete;
    void rethrow() const;
    lmcas::numeric::Callback scalar(runtime::Value function);
    lmcas::optimization::ScalarCallback objective(runtime::Value function);
    lmcas::optimization::VectorCallback vector(runtime::Value function, bool matrix = false);
    lmcas::ode::Callback ode(runtime::Value function, bool matrix = false);
};

} // namespace lmx::bridge
