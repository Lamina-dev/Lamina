#pragma once

#include <lmcas/context.hpp>
#include <optional>

namespace lmx::runtime {

class MathScope {
    lmcas::Context* previous_;
    std::optional<lmcas::Context> owned_;
    lmcas::Context* context_;

public:
    MathScope();
    MathScope(lmcas::Budget budget, lmcas::NumericalPolicy numerical,
              std::shared_ptr<const lmcas::Assumptions> assumptions = {});
    ~MathScope();
    MathScope(const MathScope&) = delete;
    MathScope& operator=(const MathScope&) = delete;

    [[nodiscard]] lmcas::Context& context() noexcept { return *context_; }
};

lmcas::Context& math_context();

}
