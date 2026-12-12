
#pragma once
#include "object.hpp"
#include "value.hpp"

#include <cassert>
#include <cstddef>
#include <string>

namespace lmx::runtime {
class TupleObj : public Object {
    Value* data{nullptr};
    std::size_t len_{0};

    friend void declare_value_type(Value& value, const NativeContract& contract);
public:
    LMX_INLINE explicit TupleObj(Value* data, const std::size_t len) noexcept
        : Object(ObjectKind::Tuple), data(data), len_(len) {}
    LMX_INLINE explicit TupleObj(const std::size_t len)
        : Object(ObjectKind::Tuple), data(new Value[len]), len_(len) {}
    LMX_INLINE explicit TupleObj() noexcept : Object(ObjectKind::Tuple) {}
    TupleObj(const TupleObj&) = delete;
    TupleObj& operator=(const TupleObj&) = delete;

    LMX_INLINE ~TupleObj() noexcept {
        delete[] data;
    }

    [[nodiscard]] LMX_INLINE const Value& get(const std::size_t i = 0) const noexcept {
        return data[i];
    }
    LMX_INLINE void set(const std::size_t i, const Value& v) noexcept {
        assert(get_rc() == 1);
        data[i] = v;
    }

    LMX_INLINE const Value& operator[](const std::size_t i) const noexcept {
        return data[i];
    }

    [[nodiscard]] LMX_INLINE std::size_t size() const noexcept { return len_; }
    [[nodiscard]] bool equals(const TupleObj& other) const;
    [[nodiscard]] std::size_t hash() const;
    [[nodiscard]] std::string to_string() const;
};
}
