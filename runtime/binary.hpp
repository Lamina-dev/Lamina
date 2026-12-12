
#pragma once
#include <cstdint>
#include <vector>
namespace lmx::runtime {

enum class ConstantId : uint8_t {
    Str, Arr, AdtConstructor, ExactNumber, NumericContract, NumericConversion, MathConstant,
    NativeArgumentKinds
};
struct ConstantPoolInfo;
#pragma pack(push, 1)
struct StringInfo {
    uint32_t length;

    [[nodiscard]] const char* data() const noexcept {
        return reinterpret_cast<const char*>(this) + sizeof(*this);
    }
};
struct AdtConstructorInfo {
    uint16_t type_name_length;
    uint16_t constructor_length;
    uint8_t field_count;

    [[nodiscard]] const char* data() const noexcept {
        return reinterpret_cast<const char*>(this) + sizeof(*this);
    }
};
enum class TypeTag : uint16_t {
    Func,
};
struct TypeInfo {

};
struct ArrayInfo;
struct ConstantPoolInfo {
    ConstantId id;
    union {
        const StringInfo* str;
        const ArrayInfo* arr;
        // Length-delimited Kernel encoding of a finite exact rational.
        const StringInfo* exact_number;
        // Closed finite scalar graph, preserving exact and approximate payloads.
        const StringInfo* math_constant;
        // Unit tag 5: label, exact scale record, dimension powers, scalar child.
        const StringInfo* numeric_contract;
        // Recursive shape with exact scale ratios only; no unit metadata.
        const StringInfo* numeric_conversion;
        // One NativeAbiKind byte per argument at an explicit call boundary.
        const StringInfo* native_argument_kinds;
        const AdtConstructorInfo* adt_constructor;
    };

    explicit ConstantPoolInfo(decltype(str) str) noexcept;
    explicit ConstantPoolInfo(decltype(arr) arr) noexcept;
    explicit ConstantPoolInfo(decltype(adt_constructor) adt_constructor) noexcept;
    ConstantPoolInfo(ConstantId id, const StringInfo* text) noexcept;

};

struct ArrayInfo {
    uint32_t len;

    [[nodiscard]] ConstantPoolInfo* data() noexcept {
        return reinterpret_cast<ConstantPoolInfo*>(
            reinterpret_cast<char*>(this) + sizeof(*this));
    }
    [[nodiscard]] const ConstantPoolInfo* data() const noexcept {
        return reinterpret_cast<const ConstantPoolInfo*>(
            reinterpret_cast<const char*>(this) + sizeof(*this));
    }
};

#pragma pack(pop)
}
