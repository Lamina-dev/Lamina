#include "math_context.hpp"
#include "error.hpp"

namespace lmx::runtime {
namespace {
thread_local lmcas::Context* active_context = nullptr;
}

MathScope::MathScope() : previous_(active_context), context_(previous_) {
    if (!context_) context_ = &owned_.emplace();
    active_context = context_;
}

MathScope::MathScope(std::shared_ptr<const lmcas::Assumptions> assumptions) : MathScope() {
    snapshot_.emplace(*context_, std::move(assumptions));
}

MathScope::MathScope(lmcas::Budget budget, lmcas::NumericalPolicy numerical,
                     std::shared_ptr<const lmcas::Assumptions> assumptions)
    : previous_(active_context),
      owned_(std::in_place, budget, numerical, std::move(assumptions)),
      context_(&*owned_) {
    active_context = context_;
}

MathScope::~MathScope() {
    active_context = previous_;
}

lmcas::Context& math_context() {
    if (!active_context)
        throw VmFault(MathError{MathErrorCode::InternalError, "math_context", "missing math scope"});
    return *active_context;
}

}
