#include "assumptions.hpp"
#include "../error.hpp"
#include "../math_context.hpp"
#include <utility>

namespace lmx::runtime {

AssumptionsObj::AssumptionsObj(std::shared_ptr<const lmcas::Assumptions> snapshot) noexcept
    : Object(ObjectKind::Assumptions), snapshot_(std::move(snapshot)) {}

void AssumptionsObj::replace(std::shared_ptr<const lmcas::Assumptions> snapshot) noexcept {
    snapshot_ = std::move(snapshot);
}

void AssumptionsObj::push() {
    MathScope scope;
    auto snapshot = snapshot_ ? lmcas::Outcome<std::shared_ptr<const lmcas::Assumptions>>(snapshot_) :
        lmcas::Assumptions::empty(scope.context());
    if (!snapshot) throw VmFault(math_error(snapshot.error(), "assumptions.push"));
    auto pushed = snapshot.value()->push_scope(scope.context());
    if (!pushed) throw VmFault(math_error(pushed.error(), "assumptions.push"));
    snapshot_ = std::move(pushed).value();
}

void AssumptionsObj::pop() {
    if (!snapshot_ || snapshot_->depth() == 1)
        throw VmFault(MathError{MathErrorCode::InvalidArgument, "assumptions.pop",
                                "cannot pop the base assumptions scope"});
    MathScope scope;
    auto popped = snapshot_->pop_scope(scope.context());
    if (!popped) throw VmFault(math_error(popped.error(), "assumptions.pop"));
    snapshot_ = std::move(popped).value();
}

AssumptionsObj* AssumptionsObj::copy() const {
    return new AssumptionsObj(snapshot_);
}

namespace {
bool same_snapshot(const std::shared_ptr<const lmcas::Assumptions>& left,
                   const std::shared_ptr<const lmcas::Assumptions>& right) noexcept {
    if (left == right) return true;
    if (!left) return right->depth() == 1 && right->facts().empty();
    if (!right) return left->depth() == 1 && left->facts().empty();
    return lmcas::same_structure(*left, *right);
}

}

bool AssumptionsObj::equals(const AssumptionsObj& other) const {
    return same_snapshot(snapshot_, other.snapshot_);
}

std::size_t AssumptionsObj::hash() const {
    return snapshot_ ? static_cast<std::size_t>(lmcas::structural_hash(*snapshot_)) : 0;
}

std::string AssumptionsObj::to_string() const {
    return "assumptions(depth=" + std::to_string(depth()) + ")";
}

} // namespace lmx::runtime
