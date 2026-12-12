#pragma once

#include "object.hpp"

#include <lmcas/random.hpp>

namespace lmx::runtime {

class RandomObj final : public Object {
    lmcas::random::Generator generator_;

public:
    explicit RandomObj(lmcas::random::Generator generator) noexcept
        : Object(ObjectKind::Random), generator_(std::move(generator)) {}

    [[nodiscard]] lmcas::random::Generator& generator() noexcept { return generator_; }
    [[nodiscard]] const lmcas::random::Generator& generator() const noexcept { return generator_; }
    [[nodiscard]] std::string to_string() const { return "<rng>"; }
};

}
