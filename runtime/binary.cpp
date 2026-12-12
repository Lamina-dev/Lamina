
#include "binary.hpp"

namespace lmx::runtime {
ConstantPoolInfo::ConstantPoolInfo(const decltype(str) str) noexcept
    : id(ConstantId::Str), str(str) {}
ConstantPoolInfo::ConstantPoolInfo(const decltype(arr) arr) noexcept
    : id(ConstantId::Arr), arr(arr) {}
ConstantPoolInfo::ConstantPoolInfo(const decltype(adt_constructor) adt_constructor) noexcept
    : id(ConstantId::AdtConstructor), adt_constructor(adt_constructor) {}
ConstantPoolInfo::ConstantPoolInfo(ConstantId id, const StringInfo* text) noexcept
    : id(id), exact_number(text) {
    if (id == ConstantId::NumericContract) numeric_contract = text;
    if (id == ConstantId::NumericConversion) numeric_conversion = text;
    if (id == ConstantId::MathConstant) math_constant = text;
    if (id == ConstantId::NativeArgumentKinds) native_argument_kinds = text;
}

}
