
#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <unordered_map>

#include <lmcas/functions.hpp>
#include "object.hpp"
#include "value.hpp"
#include "../binary.hpp"
#include "../error.hpp"
#include "../numeric.hpp"
#include "dyncall/dyncall_types.h"
#include "dynload/dynload.h"


namespace lmx::runtime {
class CodeModuleObj;
struct FuncObj {
    CodeModuleObj* mod;
    const uint8_t* addr;
    uint32_t bytecode_len;
    uint16_t local_count;
    uint8_t arity;
    uint16_t callable_contract_index;
    const NativeContract* callable_contract{};
    explicit FuncObj(CodeModuleObj* mod, const uint8_t* addr, uint32_t bytecode_len = 0,
                     uint8_t arity = 0, uint16_t callable_contract_index = UINT16_MAX) noexcept;
};

class SymbolicFunctionObj : public Object {
    lmcas::SymbolicFunction function_;
public:
    explicit SymbolicFunctionObj(lmcas::SymbolicFunction function);
    [[nodiscard]] const lmcas::SymbolicFunction& function() const noexcept { return function_; }
    [[nodiscard]] std::string to_string() const;
};
enum class NativeAbiKind : uint8_t {
    Void, Int64, Bool, Double, Text, Value, Pointer, VarArgs, TextObject
};
enum class NativeBinding : uint8_t { C, Printf, Print, Builtin };
struct NativeFuncObj {
    const void* addr;

    uint8_t args_ty_len;
    NativeAbiKind ret_ty;
    const NativeAbiKind* args_ty;
    const char* name;
    std::vector<NativeContract> contracts;
    NativeBinding binding;

    explicit NativeFuncObj(
        const void* addr,
        uint8_t args_ty_len,
        const NativeAbiKind* args_ty,
        NativeAbiKind ret_ty,
        const char* name,
        std::vector<NativeContract> contracts,
        NativeBinding binding = NativeBinding::C
    ) noexcept;
};
#if defined(_WIN32) || defined(_WIN64)
constexpr auto lib_prefix = "";
constexpr auto lib_suffix = ".dll";
#elif defined(__linux__) || defined(__unix__)
constexpr auto lib_prefix = "lib";
constexpr auto lib_suffix = ".so";
#elif defined(__APPLE__)
constexpr auto lib_prefix = "lib";
constexpr auto lib_suffix = ".dylib";
#else
#error "Unsupported platform from dynamic loading. What's your System?"
#endif

class CodeModuleObj : public Object {
public:
    std::unique_ptr<DLLib, decltype(&dlFreeLibrary)> native_lib_handle{nullptr, dlFreeLibrary};
    std::vector<ConstantPoolInfo> cp;
    std::vector<FuncObj> funcs;
    std::unordered_map<const StringInfo*, Value> exact_constants;
    std::unordered_map<const StringInfo*, Value> math_constants;
    std::unordered_map<const StringInfo*, NumericConversion> numeric_conversions;
    std::unordered_map<const StringInfo*, NativeContract> numeric_contracts;
    std::unordered_map<const StringInfo*, std::vector<NativeAbiKind>> native_argument_kinds;
    std::vector<NativeFuncObj> native_funcs{};
    std::vector<std::unique_ptr<CodeModuleObj>> imports;
    std::vector<TypeInfo> types;
    const uint8_t* code{};
    size_t code_len{};
    uint16_t local_count{};
    std::vector<uint8_t> raw_data{};
    std::string_view source_name;
    std::span<const uint8_t> source_map;
    explicit CodeModuleObj(std::vector<uint8_t>&& data);
    ~CodeModuleObj() noexcept;


    [[nodiscard]] std::optional<SourceLocation> source_location(const uint8_t* instruction) const;
    [[nodiscard]] std::string   to_string   () const noexcept;
    [[nodiscard]] std::string   type_info   () const noexcept;
    [[nodiscard]] bool          equals(const Object* other) const noexcept;

    [[nodiscard]] bool operator==(const Object& other) const noexcept;
    [[nodiscard]] bool operator!=(const Object& other) const noexcept;

    [[nodiscard]] std::string disassemble() const noexcept;
    void disassemble_to_file(FILE* out) const noexcept;
};

}
