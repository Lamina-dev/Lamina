#pragma once
#include "lmx.h"
#include "object.hpp"
#include <lmcas/semantics.hpp>

#include <cstddef>
#include <memory>
#include <new>
#include <utility>

namespace lmx::runtime {
struct FuncObj;
struct ParsedContract;
struct NativeContract;
enum class ValueKind : uint8_t {
    Null, C_Ptr, Obj, Bool, Math, MathError, C_VaList, C_ValueRef,
    Tuple, Set, Table, Random, Sparse, Assumptions, C_TextObj,
    Equivalence, NativeFunction, LoopCounter, Rule, Function
};

LMX_INLINE constexpr bool is_object_value_kind(const ValueKind kind) noexcept {
    return kind == ValueKind::Obj || kind == ValueKind::MathError ||
           kind == ValueKind::Tuple || kind == ValueKind::Set ||
           kind == ValueKind::Table || kind == ValueKind::Random ||
           kind == ValueKind::Sparse || kind == ValueKind::Assumptions ||
           kind == ValueKind::Rule;
}

struct Value {
    ValueKind kind{ValueKind::Null};
    std::shared_ptr<const ParsedContract> declared_type;
    union {
        std::nullptr_t null_val;
        void* c_ptr{nullptr};
        Object* obj;
        bool bool_val;
        lmcas::Expression math_val;
        lmcas::semantics::Verdict equivalence_val;
        LmInt remaining_iterations;
    };

    explicit Value() noexcept : c_ptr(nullptr) {}
    explicit Value(void* ptr) noexcept : kind(ValueKind::C_Ptr), c_ptr(ptr) {}
    explicit Value(FuncObj* function) noexcept : kind(ValueKind::Function), c_ptr(function) {}
    explicit Value(Object* value) noexcept : kind(ValueKind::Obj), obj(value) {}
    explicit Value(Object* value, ValueKind tag) noexcept
        : kind(is_object_value_kind(tag) ? tag : ValueKind::Obj), obj(value) {}
    explicit Value(bool value) noexcept : kind(ValueKind::Bool), bool_val(value) {}
    explicit Value(lmcas::Expression value) noexcept
        : kind(ValueKind::Math), math_val(std::move(value)) {}
    explicit Value(lmcas::semantics::Verdict value) noexcept
        : kind(ValueKind::Equivalence), equivalence_val(value) {}
    explicit Value(LmInt value);
    explicit Value(double value);
    explicit Value(int numerator, int denominator);
    static Value loop_counter(LmInt count) noexcept {
        Value value;
        value.kind = ValueKind::LoopCounter;
        value.remaining_iterations = count;
        return value;
    }
    Value(const Value& other) noexcept;
    Value(Value&& other) noexcept;
    ~Value() noexcept;

    LMX_INLINE Object* operator->() const noexcept { return obj; }
    Value& operator=(const Value& other) noexcept;
    Value& operator=(Value&& other) noexcept;
    LMX_INLINE Value& operator=(void* value) noexcept { return *this = Value(value); }
    LMX_INLINE Value& operator=(FuncObj* function) noexcept { return *this = Value(function); }
    LMX_INLINE Value& operator=(Object* value) noexcept { return *this = Value(value); }
    LMX_INLINE Value& operator=(LmInt value) { return *this = Value(value); }
    LMX_INLINE Value& operator=(double value) { return *this = Value(value); }
    LMX_INLINE Value& operator=(bool value) noexcept { return *this = Value(value); }
    LMX_INLINE Value& operator=(std::nullptr_t) noexcept { return *this = Value(); }
    Value operator+(const Value& other) const;
    Value operator-(const Value& other) const;
    Value operator*(const Value& other) const;
    Value operator/(const Value& other) const;
    Value operator%(const Value& other) const;
    Value operator-() const;
    Value& operator+=(const Value& other);
    Value& operator-=(const Value& other);
    Value& operator*=(const Value& other);
    Value& operator/=(const Value& other);
    Value& operator%=(const Value& other);
    bool operator==(const Value& other) const;
    [[nodiscard]] std::size_t hash() const;
    LMX_INLINE bool operator!=(const Value& other) const { return !(*this == other); }
    bool operator<(const Value& other) const;
    bool operator<=(const Value& other) const;
    bool operator>(const Value& other) const;
    bool operator>=(const Value& other) const;
    bool operator!() const;
    explicit operator bool() const;
    [[nodiscard]] std::string to_string() const;

private:
    template<class Other> Value& replace_from(Other&& other) noexcept;
};

void store_array_path(Value& root, const Value* indices_end, size_t count,
                      Value&& replacement);

}
