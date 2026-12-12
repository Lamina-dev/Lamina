#pragma once

#include "object.hpp"
#include <lmcas/rules.hpp>

namespace lmx::runtime {

class RuleObj final : public Object {
    lmcas::Rule rule_;

public:
    explicit RuleObj(lmcas::Rule value) noexcept
        : Object(ObjectKind::Rule), rule_(std::move(value)) {}

    [[nodiscard]] const lmcas::Rule& rule() const noexcept { return rule_; }
    [[nodiscard]] std::string to_string() const;
};

} // namespace lmx::runtime
