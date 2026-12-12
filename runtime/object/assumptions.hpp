#pragma once

#include "object.hpp"
#include <lmcas/semantics.hpp>

#include <cstddef>
#include <string>

namespace lmx::runtime {

class AssumptionsObj final : public Object {
    std::shared_ptr<const lmcas::Assumptions> snapshot_;

public:
    explicit AssumptionsObj(std::shared_ptr<const lmcas::Assumptions> snapshot = {}) noexcept;

    [[nodiscard]] const std::shared_ptr<const lmcas::Assumptions>& snapshot() const noexcept {
        return snapshot_;
    }
    void replace(std::shared_ptr<const lmcas::Assumptions> snapshot) noexcept;
    void push();
    void pop();
    [[nodiscard]] std::size_t depth() const noexcept { return snapshot_ ? snapshot_->depth() : 1; }
    [[nodiscard]] AssumptionsObj* copy() const;
    [[nodiscard]] bool equals(const AssumptionsObj& other) const;
    [[nodiscard]] std::size_t hash() const;
    [[nodiscard]] std::string to_string() const;
};

} // namespace lmx::runtime
