#pragma once

#include "runtime/object/value.hpp"
#include "runtime/error.hpp"
#include <lmcas/numeric_function.hpp>
#include <lmcas/numeric_optimization.hpp>
#include <lmcas/numeric_ode.hpp>
#include <exception>
#include <span>

namespace lmx::bridge {

// Lives outside the SDK request and restores the original failure after unwinding.
class NumericalCallbacks {
    const char* operation_;
    std::exception_ptr exception_;
    std::size_t residual_count_ = 0;
    std::vector<lmcas::semantics::Condition> conditions_;

    lmcas::Expression evaluate(const runtime::Value& function,
                               std::span<const runtime::Value> arguments);

    template<class T, class Call>
    lmcas::Outcome<T> invoke(Call&& call) {
        if (!exception_) {
            try {
                return call();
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

    runtime::Value result(runtime::Value value) const {
        return runtime::with_conditions(std::move(value), conditions_);
    }

    template<class T>
    void rethrow(const lmcas::Outcome<T>& result) const {
        if (!exception_) return;
        try {
            std::rethrow_exception(exception_);
        } catch (runtime::VmFault& fault) {
            if (!result) fault.add_numeric_status(result.error().numeric_status);
            throw;
        }
    }

    lmcas::Outcome<lmcas::Expression> apply(const runtime::Value& function,
                                            const lmcas::Expression& input);
    lmcas::numeric::Callback scalar(runtime::Value function);
    lmcas::optimization::ScalarCallback objective(runtime::Value function);
    lmcas::optimization::VectorCallback vector(runtime::Value function, bool matrix = false,
                                               bool least_squares = false);
    lmcas::ode::Callback ode(runtime::Value function, bool matrix = false);
    lmcas::ode::Callback ode_event(runtime::Value function);
};

} // namespace lmx::bridge
