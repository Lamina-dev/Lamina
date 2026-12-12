
#pragma once
#include "value.hpp"
#include <cassert>
#include <vector>

#include "value.hpp"
#include "../error.hpp"

namespace lmx::runtime {

class ArrayObj : public Object {
    std::vector<Value> arr{};

    [[nodiscard]] LMX_INLINE size_t get_index(const LmInt i) const noexcept {
        if (i < 0) return static_cast<LmInt>(arr.size()) + i;
        return i;
    }
    LMX_INLINE void check_index(const size_t i) const {
        if (i >= arr.size()) {
            VM_ERROR(RuntimeErrorType::IndexOutOfRange,
                "array len is " + std::to_string(arr.size()) + " but you index " + std::to_string(i)
                );
        }
    }
    explicit ArrayObj(const ArrayObj& other);

    [[nodiscard]] LMX_INLINE Value& writable_at(const LmInt i) {
        assert(get_rc() == 1);
        const size_t i2 = get_index(i);
        check_index(i2);
        return arr[i2];
    }

    friend void store_array_path(Value& root, const Value* indices_end,
                                 size_t count, Value&& replacement);
    friend void declare_value_type(Value& value, const NativeContract& contract);
public:
    explicit ArrayObj() noexcept : Object(ObjectKind::Array) {}
    explicit ArrayObj(const size_t len) : Object(ObjectKind::Array), arr(len) {}
    ArrayObj(ArrayObj&&) = delete;
    ArrayObj& operator=(const ArrayObj&) = delete;
    ArrayObj& operator=(ArrayObj&&) = delete;
    ~ArrayObj() noexcept = default;

    [[nodiscard]] ArrayObj* clone() const;

    LMX_INLINE void append(const Value& v) {
        assert(get_rc() == 1);
        arr.push_back(v);
    }
    LMX_INLINE void append(Value&& v) {
        assert(get_rc() == 1);
        arr.push_back(std::move(v));
    }

    [[nodiscard]] LMX_INLINE const Value& at(const LmInt i) const {
        const size_t i2 = get_index(i);
        check_index(i2);
        return arr[i2];
    }

    LMX_INLINE void store(const LmInt i, const Value& v) {
        assert(get_rc() == 1);
        const size_t i2 = get_index(i);
        check_index(i2);
        arr[i2] = v;
    }
    LMX_INLINE void store(const LmInt i, Value&& v) {
        assert(get_rc() == 1);
        const size_t i2 = get_index(i);
        check_index(i2);
        arr[i2] = std::move(v);
    }

    [[nodiscard]] LMX_INLINE LmInt len() const noexcept {
        return static_cast<LmInt>(arr.size());
    }

    [[nodiscard]] LMX_INLINE const std::vector<Value>& values() const noexcept {
        return arr;
    }
};

}
