#pragma once

#include "object.hpp"
#include "../error.hpp"

#include <functional>
#include <utility>

namespace lmx::runtime {

class MathErrorObj final : public Object {
    MathError error_;

public:
    explicit MathErrorObj(MathError error) noexcept
        : Object(ObjectKind::MathError), error_(std::move(error)) {}

    [[nodiscard]] const MathError& error() const noexcept { return error_; }
    [[nodiscard]] bool equals(const MathErrorObj& other) const noexcept {
        return error_.code == other.error_.code && error_.cause == other.error_.cause &&
               error_.operation == other.error_.operation &&
               error_.message == other.error_.message;
    }
    [[nodiscard]] std::size_t hash() const noexcept {
        auto result = std::hash<unsigned>{}(static_cast<unsigned>(error_.code));
        const auto combine = [&](const std::size_t value) {
            result ^= value + 0x9e3779b9U + (result << 6U) + (result >> 2U);
        };
        combine(std::hash<std::string>{}(error_.operation));
        if (error_.cause) combine(std::hash<unsigned>{}(static_cast<unsigned>(*error_.cause)));
        combine(std::hash<std::string>{}(error_.message));
        return result;
    }
    [[nodiscard]] std::string to_string() const {
        return error_.to_string();
    }
};

} // namespace lmx::runtime
