
#include "code_module.hpp"

#include <complex>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <string_view>

#include "lmx.h"
#include "dynload/dynload.h"
#include "../opcode.hpp"
#include <sstream>

#include "../error.hpp"
#include "../../utils/utils.hpp"
#include "../numeric.hpp"
#include "../builtin.hpp"
#include "../math_context.hpp"
#include <lmcas/text.hpp>
#include <lmcas/numbers.hpp>

using namespace lmx::runtime;

namespace {
size_t instruction_size(const uint8_t opcode) noexcept {
    return opcode == static_cast<uint8_t>(Opcode::CallVariadic) ? 8 : 4;
}

uint16_t count_locals(const uint8_t* code, const size_t len) noexcept {
    uint16_t count = 0;
    for (size_t i = 0; i + 4 <= len; i += instruction_size(code[i])) {
        if (code[i] == static_cast<uint8_t>(Opcode::LGet) ||
            code[i] == static_cast<uint8_t>(Opcode::LSet)) {
            const auto needed = static_cast<uint16_t>(code[i + 2]) + 1;
            if (count < needed) count = needed;
        }
        if (code[i] == static_cast<uint8_t>(Opcode::PathStore)) {
            const auto needed = static_cast<uint16_t>(code[i + 1]) + 1;
            if (count < needed) count = needed;
        }
    }
    return count;
}
}

FuncObj::FuncObj(CodeModuleObj *mod, const uint8_t *addr, const uint32_t bytecode_len,
                 const uint8_t arity, const uint16_t callable_contract_index) noexcept
   : mod(mod), addr(addr), bytecode_len(bytecode_len),
     local_count(bytecode_len ? count_locals(addr, bytecode_len) : 256), arity(arity),
     callable_contract_index(callable_contract_index) {}

SymbolicFunctionObj::SymbolicFunctionObj(lmcas::SymbolicFunction function)
    : Object(ObjectKind::SymbolicFunction), function_(std::move(function)) {}

std::string SymbolicFunctionObj::to_string() const {
    return "symbolic_function(" + std::string(function_.name()) + "," +
        std::to_string(function_.arity()) + ")";
}

NativeFuncObj::NativeFuncObj(
    const void *addr,
    const uint8_t args_ty_len,
    const NativeAbiKind *args_ty,
    const NativeAbiKind ret_ty,
    const char* name,
    std::vector<NativeContract> contracts,
    const NativeBinding binding
    ) noexcept
    : addr(addr), args_ty_len(args_ty_len), ret_ty(ret_ty), args_ty(args_ty), name(name),
      contracts(std::move(contracts)), binding(binding) {}

namespace {
template <typename T>
T read_scalar(const uint8_t* p) noexcept {
    T value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

void require_bytes(const uint8_t* p, const uint8_t* end, const size_t count) {
    if (p > end || count > static_cast<size_t>(end - p))
        VM_ERROR(RuntimeErrorType::ModuleLoad, "truncated bytecode");
}

void validate_instruction_metadata(const uint8_t* code, const size_t length,
                                   const std::vector<ConstantPoolInfo>& constants) {
    const auto* end = code + length;
    for (size_t offset = 0; offset < length;) {
        const auto* instruction = code + offset;
        require_bytes(instruction, end, 4);
        const auto size = instruction_size(instruction[0]);
        require_bytes(instruction, end, size);
        if (instruction[0] == static_cast<uint8_t>(Opcode::CallVariadic)) {
            const auto index = read_scalar<uint16_t>(instruction + 4);
            if (instruction[3] != 0 || instruction[6] != 0 || instruction[7] != 0 ||
                index >= constants.size() || constants[index].id != ConstantId::NativeArgumentKinds ||
                constants[index].native_argument_kinds->length != instruction[2])
                VM_ERROR(RuntimeErrorType::ModuleLoad, "invalid variadic call metadata");
        } else if (instruction[0] == static_cast<uint8_t>(Opcode::CheckContract) ||
                   instruction[0] == static_cast<uint8_t>(Opcode::DeclareType) ||
                   instruction[0] == static_cast<uint8_t>(Opcode::ConvertNumericContract)) {
            const auto index = read_scalar<uint16_t>(instruction + 2);
            const auto expected = instruction[0] == static_cast<uint8_t>(Opcode::ConvertNumericContract)
                ? ConstantId::NumericConversion : ConstantId::NumericContract;
            if (index >= constants.size() || constants[index].id != expected)
                VM_ERROR(RuntimeErrorType::ModuleLoad, "invalid contract instruction metadata");
        }
        offset += size;
    }
}

constexpr size_t source_record_size = sizeof(uint64_t) + 2 * sizeof(uint32_t);

const uint8_t* section_end(const uint8_t*& p, const uint8_t* end) {
    require_bytes(p, end, sizeof(uint64_t));
    const auto size = read_scalar<uint64_t>(p);
    p += sizeof(uint64_t);
    if (size > static_cast<uint64_t>(end - p))
        VM_ERROR(RuntimeErrorType::ModuleLoad, "truncated bytecode section");
    return p + size;
}

class ModuleLoader {
public:
    static bool check_magic(const uint8_t*& p) noexcept {
        using Magic = decltype(LMX_MAGIC_NUM);
        if (read_scalar<Magic>(p) != LMX_MAGIC_NUM) return false;
        p += sizeof(Magic);
        return true;
    }
    static bool check_version(const uint8_t*& p) noexcept {
        using Version = decltype(LMX_VERSION);
        if (read_scalar<Version>(p) != LMX_VERSION) return false;
        p += sizeof(Version);
        return true;
    }

    static bool load_native_decl(std::vector<NativeFuncObj>& result,
                                 decltype(CodeModuleObj::native_lib_handle)& handle,
                                 const std::vector<ConstantPoolInfo>& cp,
                                 const decltype(CodeModuleObj::numeric_contracts)& contract_cache,
                                 const uint8_t*& p, const uint8_t* end) {
        if (end - p < static_cast<ptrdiff_t>(sizeof(uint64_t)))
            VM_ERROR(RuntimeErrorType::ModuleLoad, "truncated native section");
        const auto size = read_scalar<uint64_t>(p);
        p += sizeof(uint64_t);
        if (size > static_cast<uint64_t>(end - p))
            VM_ERROR(RuntimeErrorType::ModuleLoad, "truncated native section");
        const auto over = p + size;
        const auto read_name = [&]() {
            const auto* start = p;
            const auto* zero = std::find(p, over, uint8_t{0});
            if (zero == over)
                VM_ERROR(RuntimeErrorType::ModuleLoad, "truncated native name");
            p = zero + 1;
            return reinterpret_cast<const char*>(start);
        };

        const auto lib_name = read_name();
        if (*lib_name == '\0') {
            p = over;
            return false;
        }
        std::string real_name(lib_name);
        if (!real_name.starts_with(lib_prefix)) {
            real_name.insert(0, lib_prefix);
        }
        real_name += lib_suffix;

        const auto load_name = std::string_view(lib_name) == "liblamina"
            ? (lmx::get_runtime_dir() / real_name).string() : real_name;

        while (p != over) {
            const auto name = read_name();
            if (p == over)
                VM_ERROR(RuntimeErrorType::ModuleLoad, "truncated native declaration");
            const uint8_t count = *p++;
            if (static_cast<size_t>(over - p) < static_cast<size_t>(count) + 1 + (count + 1) * 2)
                VM_ERROR(RuntimeErrorType::ModuleLoad, "truncated native declaration");
            const auto* args_ty = reinterpret_cast<const NativeAbiKind*>(p);
            p += count;
            const auto ret_ty = static_cast<NativeAbiKind>(*p++);
            for (uint8_t i = 0; i < count; ++i) {
                if (args_ty[i] > NativeAbiKind::TextObject || args_ty[i] == NativeAbiKind::Void ||
                    (args_ty[i] == NativeAbiKind::VarArgs && i + 1 != count))
                    VM_ERROR(RuntimeErrorType::ModuleLoad, "invalid native argument ABI");
            }
            if (ret_ty > NativeAbiKind::TextObject || ret_ty == NativeAbiKind::VarArgs)
                VM_ERROR(RuntimeErrorType::ModuleLoad, "invalid native return ABI");
            std::vector<NativeContract> contracts;
            contracts.reserve(static_cast<size_t>(count) + 1);
            for (size_t i = 0; i <= count; ++i) {
                const auto index = read_scalar<uint16_t>(p);
                p += sizeof(uint16_t);
                if (index >= cp.size() || cp[index].id != ConstantId::NumericContract)
                    VM_ERROR(RuntimeErrorType::ModuleLoad, "invalid native contract index");
                const auto* descriptor = cp[index].numeric_contract;
                contracts.push_back(contract_cache.at(descriptor));
            }
            if (std::string_view(lib_name) == "liblamina" && *name == '@') {
                const auto* builtin = find_builtin(name);
                if (!builtin || ret_ty != NativeAbiKind::Value ||
                    !std::all_of(args_ty, args_ty + count, [](auto kind) { return kind == NativeAbiKind::Value; }) ||
                    !builtin_signature_matches(contracts, builtin->signature))
                    VM_ERROR(RuntimeErrorType::ModuleLoad, "invalid builtin signature `" + std::string(name) + "`");
                result.emplace_back(builtin, count, args_ty, ret_ty, name, std::move(contracts), NativeBinding::Builtin);
                continue;
            }
            if (!handle) {
                handle.reset(dlLoadLibrary(load_name.c_str()));
                if (!handle) VM_ERROR(RuntimeErrorType::ModuleLoad, "`" + load_name + "` not found.");
            }
            const void* addr = dlFindSymbol(handle.get(), name);
            if (addr == nullptr) {
                VM_ERROR(RuntimeErrorType::ModuleLoad,
                         "native symbol `" + std::string(name) + "` not found");
            }

            auto binding = NativeBinding::C;
            if (std::string_view(lib_name) == "liblamina") {
                const std::string_view symbol(name);
                if (symbol == "lmx_print") {
                    if (count != 3 || args_ty[0] != NativeAbiKind::Text ||
                        args_ty[1] != NativeAbiKind::Text || args_ty[2] != NativeAbiKind::VarArgs ||
                        ret_ty != NativeAbiKind::Void)
                        VM_ERROR(RuntimeErrorType::ModuleLoad, "invalid print signature");
                    binding = NativeBinding::Print;
                } else if (symbol == "lmx_printf" && count == 2 &&
                           args_ty[0] == NativeAbiKind::Text && args_ty[1] == NativeAbiKind::VarArgs &&
                           ret_ty == NativeAbiKind::Int64) {
                    binding = NativeBinding::Printf;
                }
            }
            result.emplace_back(addr, count, args_ty, ret_ty, name, std::move(contracts), binding);
        }

        return true;
    }

    static bool load_cp(std::vector<ConstantPoolInfo>& result, const uint8_t*& p, const uint8_t* end) {
        const auto over = section_end(p, end);
        while (p != over) {
            switch (static_cast<ConstantId>(*p++)) {
            case ConstantId::NumericContract: {
                const auto* text = reinterpret_cast<const StringInfo*>(p);
                if (sizeof(StringInfo) > static_cast<size_t>(over - p) ||
                    text->length > static_cast<size_t>(over - p) - sizeof(StringInfo))
                    VM_ERROR(RuntimeErrorType::ModuleLoad, "truncated numeric contract");
                result.emplace_back(ConstantId::NumericContract, text);
                p += sizeof(StringInfo) + text->length;
                break;
            }
            case ConstantId::NativeArgumentKinds: {
                require_bytes(p, over, sizeof(StringInfo));
                const auto* kinds = reinterpret_cast<const StringInfo*>(p);
                require_bytes(p + sizeof(StringInfo), over, kinds->length);
                if (kinds->length > std::numeric_limits<uint8_t>::max())
                    VM_ERROR(RuntimeErrorType::ModuleLoad, "too many native argument kinds");
                result.emplace_back(ConstantId::NativeArgumentKinds, kinds);
                p += sizeof(StringInfo) + kinds->length;
                break;
            }
            case ConstantId::NumericConversion: {
                const auto* text = reinterpret_cast<const StringInfo*>(p);
                if (sizeof(StringInfo) > static_cast<size_t>(over - p) ||
                    text->length > static_cast<size_t>(over - p) - sizeof(StringInfo))
                    VM_ERROR(RuntimeErrorType::ModuleLoad, "truncated numeric conversion");
                result.emplace_back(ConstantId::NumericConversion, text);
                p += sizeof(StringInfo) + text->length;
                break;
            }
            case ConstantId::ExactNumber:
            case ConstantId::MathConstant: {
                const auto id = static_cast<ConstantId>(p[-1]);
                const auto* text = reinterpret_cast<const StringInfo*>(p);
                if (sizeof(StringInfo) > static_cast<size_t>(over - p) ||
                    text->length > static_cast<size_t>(over - p) - sizeof(StringInfo))
                    VM_ERROR(RuntimeErrorType::ModuleLoad, "truncated mathematical constant");
                result.emplace_back(id, text);
                p += sizeof(StringInfo) + text->length;
                break;
            }
            case ConstantId::Str: {
                using IdType = StringInfo;
                require_bytes(p, over, sizeof(IdType));
                require_bytes(p + sizeof(IdType), over, read_scalar<uint32_t>(p));
                result.emplace_back(reinterpret_cast<const IdType*>(p));
                p += sizeof(IdType);
                p += result.back().str->length;
                break;
            }
            case ConstantId::Arr: {
                require_bytes(p, over, sizeof(uint32_t));
                auto* info = reinterpret_cast<ArrayInfo*>(const_cast<uint8_t*>(p));
                const auto length = info->len;
                p += sizeof(uint32_t);
                if (length > static_cast<size_t>(over - p) / sizeof(ConstantPoolInfo))
                    VM_ERROR(RuntimeErrorType::ModuleLoad, "truncated array constant");
                p += length * sizeof(ConstantPoolInfo);
                auto* data = const_cast<uint8_t*>(p);
                for (uint32_t i = 0; i < length; ++i) {
                    auto* element = &info->data()[i];
                    switch (element->id) {
                    case ConstantId::ExactNumber:
                    case ConstantId::MathConstant:
                    case ConstantId::Str: {
                        require_bytes(data, over, sizeof(StringInfo));
                        const auto* string_info = reinterpret_cast<const StringInfo*>(data);
                        require_bytes(data + sizeof(StringInfo), over, string_info->length);
                        if (element->id != ConstantId::Str)
                            ::new (static_cast<void*>(element)) ConstantPoolInfo(element->id, string_info);
                        else
                            ::new (static_cast<void*>(element)) ConstantPoolInfo(string_info);
                        data += sizeof(StringInfo) + string_info->length;
                        break;
                    }
                    default:
                        VM_ERROR(RuntimeErrorType::ModuleLoad, "invalid array constant");
                    }
                }
                result.emplace_back(const_cast<const ArrayInfo*>(info));
                p = data;
                break;
            }
            default:
                VM_ERROR(RuntimeErrorType::ModuleLoad, "invalid constant tag");
            }
        }
        return true;
    }
    static bool load_funcs(CodeModuleObj* mod, std::vector<FuncObj>& result, const uint8_t*& p,
                           const uint8_t* end) {
        const auto over = section_end(p, end);
        while (p != over) {
            require_bytes(p, over, sizeof(uint32_t) + sizeof(uint8_t) + sizeof(uint16_t));
            const auto len = read_scalar<uint32_t>(p);
            p += sizeof(uint32_t);
            const auto arity = *p++;
            const auto contract = read_scalar<uint16_t>(p);
            p += sizeof(uint16_t);
            require_bytes(p, over, len);
            result.emplace_back(mod, p, len, arity, contract);
            p += len;
        }
        return true;
    }

    static bool load_entry_code(const uint8_t*& code, size_t& code_len, const uint8_t*& p,
                                const uint8_t* end) {
        const auto over = section_end(p, end);
        code_len = static_cast<size_t>(over - p);
        code = p;
        p = over;
        return true;
    }

    static void load_source_map(CodeModuleObj& mod, const uint8_t*& p, const uint8_t* end) {
        const auto code_end = static_cast<uint64_t>(p - mod.raw_data.data());
        const auto over = section_end(p, end);
        require_bytes(p, over, sizeof(uint32_t));
        const auto size = read_scalar<uint32_t>(p);
        p += sizeof(uint32_t);
        require_bytes(p, over, size);
        mod.source_name = std::string_view(reinterpret_cast<const char*>(p), size);
        p += size;
        mod.source_map = std::span(p, over);
        uint64_t previous = 0;
        while (p != over) {
            require_bytes(p, over, source_record_size);
            const auto offset = read_scalar<uint64_t>(p);
            if (offset < previous || offset >= code_end)
                VM_ERROR(RuntimeErrorType::ModuleLoad, "invalid source map offset");
            previous = offset;
            p += source_record_size;
        }
    }

    static bool load_imports(decltype(CodeModuleObj::imports)& mod, const uint8_t*& p,
                             const uint8_t* end) {
        const auto over = section_end(p, end);
        while (p != over) {
            const auto* zero = std::find(p, over, uint8_t{0});
            if (zero == over)
                VM_ERROR(RuntimeErrorType::ModuleLoad, "truncated import path");
            std::string tmp(reinterpret_cast<const char*>(p), static_cast<size_t>(zero - p));
            const auto path = (lmx::current_module_path / lmx::module_cache_fold / std::move(tmp)).string();
            p = zero + 1;
            std::ifstream ifs(path, std::ios::binary);
            if (!ifs.is_open())
                VM_ERROR(RuntimeErrorType::ModuleLoad, "module cache `" + path + "` not found");
            ifs.seekg(0, std::ios::end);

            std::vector<uint8_t> data(ifs.tellg());
            ifs.seekg(0, std::ios::beg);
            ifs.read(reinterpret_cast<std::istream::char_type *>(data.data()), static_cast<std::streamsize>(data.size()));
            if (!ifs)
                VM_ERROR(RuntimeErrorType::ModuleLoad, "cannot read module cache `" + path + "`");
            ifs.close();
            mod.push_back(std::make_unique<CodeModuleObj>(std::move(data)));
        }
        return true;
    }
};
}



CodeModuleObj::~CodeModuleObj() noexcept = default;


CodeModuleObj::CodeModuleObj(std::vector<uint8_t>&& data) : Object(ObjectKind::Code), raw_data(std::move(data)) {
    MathScope scope;
    if (raw_data.size() < sizeof(uint32_t) * 2) {
        VM_ERROR(RuntimeErrorType::ModuleLoad, "invalid bytecode header");
    }
    const uint8_t* binary = raw_data.data();
    if (!ModuleLoader::check_magic(binary)) {
        VM_ERROR(RuntimeErrorType::ModuleLoad, "invalid bytecode magic");
    }
    if (!ModuleLoader::check_version(binary)) {
        VM_ERROR(RuntimeErrorType::ModuleLoad, "unsupported bytecode version; recompile from source");
    }
    const auto* end = raw_data.data() + raw_data.size();
    ModuleLoader::load_funcs(this, funcs, binary, end);
    ModuleLoader::load_cp(cp, binary, end);
    const auto load_number = [&](const ConstantPoolInfo& constant) {
        const bool exact = constant.id == ConstantId::ExactNumber;
        const auto* text = exact ? constant.exact_number : constant.math_constant;
        auto expression = lmcas::decode(std::string_view(text->data(), text->length), scope.context());
        if (!expression) {
            const auto& error = expression.error();
            if (error.code == lmcas::ErrorCode::ResourceLimit ||
                error.code == lmcas::ErrorCode::AllocationFailure ||
                error.code == lmcas::ErrorCode::Cancelled)
                throw VmFault(math_error(error, exact ? "load exact constant" : "load mathematical constant"));
            VM_ERROR(RuntimeErrorType::ModuleLoad, "invalid mathematical constant");
        }
        if (exact) {
            const auto properties = expression.value().number_properties();
            if (expression.value().kind() != lmcas::ExpressionKind::Number ||
                !properties || !properties->finite || expression.value().precision() != 0)
                VM_ERROR(RuntimeErrorType::ModuleLoad, "invalid exact number constant");
        } else {
            auto concrete = lmcas::numbers::is_concrete_scalar(expression.value(), scope.context());
            if (!concrete) throw VmFault(math_error(concrete.error(), "load mathematical constant"));
            if (!concrete.value())
                VM_ERROR(RuntimeErrorType::ModuleLoad, "mathematical constant is not a closed scalar");
            auto finite = lmcas::semantics::query(expression.value(),
                lmcas::semantics::Property::Finite, scope.context());
            if (!finite) throw VmFault(math_error(finite.error(), "load mathematical constant"));
            if (finite.value().verdict() != lmcas::semantics::Verdict::Proven)
                VM_ERROR(RuntimeErrorType::ModuleLoad, "mathematical constant is not finite");
        }
        auto& constants = exact ? exact_constants : math_constants;
        constants.emplace(text, numeric_value(std::move(expression).value()));
    };
    for (const auto& constant : cp) {
        if (constant.id == ConstantId::ExactNumber || constant.id == ConstantId::MathConstant)
            load_number(constant);
        else if (constant.id == ConstantId::NumericConversion) {
            const auto* descriptor = constant.numeric_conversion;
            numeric_conversions.emplace(descriptor, parse_numeric_conversion(
                reinterpret_cast<const uint8_t*>(descriptor->data()), descriptor->length));
        }
        else if (constant.id == ConstantId::NumericContract) {
            const auto* descriptor = constant.numeric_contract;
            numeric_contracts.emplace(descriptor, native_numeric_contract(
                reinterpret_cast<const uint8_t*>(descriptor->data()), descriptor->length));
        }
        else if (constant.id == ConstantId::NativeArgumentKinds) {
            const auto* descriptor = constant.native_argument_kinds;
            std::vector<NativeAbiKind> kinds;
            kinds.reserve(descriptor->length);
            for (uint32_t i = 0; i < descriptor->length; ++i) {
                const auto kind = static_cast<NativeAbiKind>(static_cast<uint8_t>(descriptor->data()[i]));
                if (kind == NativeAbiKind::Void || kind == NativeAbiKind::VarArgs ||
                    kind > NativeAbiKind::TextObject)
                    VM_ERROR(RuntimeErrorType::ModuleLoad, "invalid native argument kind");
                kinds.push_back(kind);
            }
            native_argument_kinds.emplace(descriptor, std::move(kinds));
        }
        else if (constant.id == ConstantId::Arr)
            for (uint32_t i = 0; i < constant.arr->len; ++i)
                if (constant.arr->data()[i].id == ConstantId::ExactNumber ||
                    constant.arr->data()[i].id == ConstantId::MathConstant)
                    load_number(constant.arr->data()[i]);
    }
    for (auto& function : funcs) {
        validate_instruction_metadata(function.addr, function.bytecode_len, cp);
        const auto index = function.callable_contract_index;
        if (index >= cp.size() || cp[index].id != ConstantId::NumericContract)
            VM_ERROR(RuntimeErrorType::ModuleLoad, "invalid function signature index");
        const auto* descriptor = cp[index].numeric_contract;
        const auto& contract = numeric_contracts.at(descriptor);
        if (!function_contract_matches_arity(contract, function.arity))
            VM_ERROR(RuntimeErrorType::ModuleLoad, "invalid function signature contract");
        function.callable_contract = &contract;
    }
    ModuleLoader::load_native_decl(native_funcs, native_lib_handle,
                                  cp, numeric_contracts, binary, raw_data.data() + raw_data.size());
    ModuleLoader::load_imports(imports, binary, end);
    ModuleLoader::load_entry_code(code, code_len, binary, end);
    validate_instruction_metadata(code, code_len, cp);
    if (binary != end) ModuleLoader::load_source_map(*this, binary, end);
    if (binary != end)
        VM_ERROR(RuntimeErrorType::ModuleLoad, "trailing bytecode data");
    local_count = count_locals(code, code_len);
}

std::optional<SourceLocation> CodeModuleObj::source_location(const uint8_t* instruction) const {
    if (source_map.empty()) return {};
    const auto offset = reinterpret_cast<uintptr_t>(instruction) - reinterpret_cast<uintptr_t>(raw_data.data());
    if (offset >= raw_data.size()) return {};
    size_t begin = 0, end = source_map.size() / source_record_size;
    while (begin < end) {
        const auto mid = begin + (end - begin) / 2;
        if (read_scalar<uint64_t>(source_map.data() + mid * source_record_size) <= offset)
            begin = mid + 1;
        else
            end = mid;
    }
    if (begin == 0) return {};
    const auto* record = source_map.data() + (begin - 1) * source_record_size;
    const auto* mapped = raw_data.data() + read_scalar<uint64_t>(record);
    if (instruction >= code) {
        if (mapped < code) return {};
    } else {
        const auto after = std::upper_bound(funcs.begin(), funcs.end(), instruction,
            [](const uint8_t* ip, const FuncObj& function) { return ip < function.addr; });
        if (after == funcs.begin() || mapped < std::prev(after)->addr) return {};
    }
    record += sizeof(uint64_t);
    return SourceLocation{std::string(source_name), read_scalar<uint32_t>(record),
                          read_scalar<uint32_t>(record + sizeof(uint32_t))};
}

std::string CodeModuleObj::to_string() const noexcept {
    return type_info();
}

std::string CodeModuleObj::type_info() const noexcept {
    return "code";
}

bool CodeModuleObj::equals(const Object*) const noexcept {
    return false;
}

bool CodeModuleObj::operator==(const Object&) const noexcept {
    return false;
}

bool CodeModuleObj::operator!=(const Object&) const noexcept {
    return false;
}


namespace {

struct InstInfo {
    const char* name;

    enum ArgFmt : uint8_t { None, Reg, RegReg, RegRegReg, RegImm16, Imm16, Imm16Reg, RegIdx, RegArgc, RegImm8, RegRegImm8, RegImm8Reg, Variadic };
    ArgFmt fmt;
};

constexpr InstInfo INST_TABLE[] = {
    /* Nop        */ {.name = "nop",       .fmt = InstInfo::None},
    /* New        */ {.name = "new",       .fmt = InstInfo::RegImm16},
    /* GetTrue    */ {.name = "get_true",  .fmt = InstInfo::Reg},
    /* GetFalse   */ {.name = "get_false", .fmt = InstInfo::Reg},
    /* GetNull    */ {.name = "get_null",  .fmt = InstInfo::Reg},
    /* NewTuple   */ {.name = "new_tuple", .fmt = InstInfo::RegImm8},
    /* NewArray   */ {.name = "new_array", .fmt = InstInfo::RegImm16},
    /* ArrLoad    */ {.name = "arr_load",  .fmt = InstInfo::RegRegReg},
    /* Halt       */ {.name = "halt",      .fmt = InstInfo::None},
    /* IAdd       */ {.name = "iadd",      .fmt = InstInfo::RegRegReg},
    /* ISub       */ {.name = "isub",      .fmt = InstInfo::RegRegReg},
    /* IMul       */ {.name = "imul",      .fmt = InstInfo::RegRegReg},
    /* IDiv       */ {.name = "idiv",      .fmt = InstInfo::RegRegReg},
    /* IMod       */ {.name = "imod",      .fmt = InstInfo::RegRegReg},
    /* IPow       */ {.name = "ipow",      .fmt = InstInfo::RegRegReg},
    /* INeg       */ {.name = "ineg",      .fmt = InstInfo::RegReg},
    /* FuncCreate */ {.name = "func_create", .fmt = InstInfo::RegImm16},
    /* ArrStore   */ {.name = "arr_store",.fmt = InstInfo::RegRegReg},
    {.name = "path_store", .fmt = InstInfo::RegImm8Reg},
    /* CCall      */ {.name = "ccall",     .fmt = InstInfo::Imm16Reg},
    /* CallFast   */ {.name = "call_fast", .fmt = InstInfo::Imm16Reg},
    /* Ret        */ {.name = "ret",       .fmt = InstInfo::Reg},
    /* Goto       */ {.name = "goto",      .fmt = InstInfo::Imm16},
    /* ICmpEq     */ {.name = "icmp_eq",   .fmt = InstInfo::RegRegReg},
    /* ICmpNe     */ {.name = "icmp_ne",   .fmt = InstInfo::RegRegReg},
    /* ICmpLt     */ {.name = "icmp_lt",   .fmt = InstInfo::RegRegReg},
    /* ICmpLe     */ {.name = "icmp_le",   .fmt = InstInfo::RegRegReg},
    /* ICmpGt     */ {.name = "icmp_gt",   .fmt = InstInfo::RegRegReg},
    /* ICmpGe     */ {.name = "icmp_ge",   .fmt = InstInfo::RegRegReg},
    /* IfTrue     */ {.name = "if_true",   .fmt = InstInfo::RegImm16},
    /* IfFalse    */ {.name = "if_false",  .fmt = InstInfo::RegImm16},
    /* LGet       */ {.name = "lget",      .fmt = InstInfo::RegIdx},
    /* LSet       */ {.name = "lset",      .fmt = InstInfo::RegIdx},
    /* GGet       */ {.name = "gget",      .fmt = InstInfo::RegImm16},
    /* GSet       */ {.name = "gset",      .fmt = InstInfo::RegImm16},
    /* FAdd       */ {.name = "fadd",      .fmt = InstInfo::RegRegReg},
    /* FSub       */ {.name = "fsub",      .fmt = InstInfo::RegRegReg},
    /* FMul       */ {.name = "fmul",      .fmt = InstInfo::RegRegReg},
    /* FDiv       */ {.name = "fdiv",      .fmt = InstInfo::RegRegReg},
    /* FMod       */ {.name = "fmodi",     .fmt = InstInfo::RegRegReg},
    /* FNeg       */ {.name = "fneg",      .fmt = InstInfo::RegReg},
    /* MovRR      */ {.name = "movrr",     .fmt = InstInfo::RegReg},
    /* Call       */ {.name = "call",      .fmt = InstInfo::RegArgc},
    /* And        */ {.name = "and",       .fmt = InstInfo::RegRegReg},
    /* Or         */ {.name = "or",        .fmt = InstInfo::RegRegReg},
    /* FCmpEq     */ {.name = "fcmp_eq",   .fmt = InstInfo::RegRegReg},
    /* FCmpNe     */ {.name = "fcmp_ne",   .fmt = InstInfo::RegRegReg},
    /* FCmpLt     */ {.name = "fcmp_lt",   .fmt = InstInfo::RegRegReg},
    /* FCmpLe     */ {.name = "fcmp_le",   .fmt = InstInfo::RegRegReg},
    /* FCmpGt     */ {.name = "fcmp_gt",   .fmt = InstInfo::RegRegReg},
    /* FCmpGe     */ {.name = "fcmp_ge",   .fmt = InstInfo::RegRegReg},
    /* GetModule  */ {.name = "get_module",  .fmt = InstInfo::RegImm16},
    /* GetModuleAttr*/{.name = "get_module_attr", .fmt = InstInfo::RegImm16},
    /* GetFunc     */ {.name = "get_func", .fmt = InstInfo::RegImm16},
    /* TupleGet    */ {.name = "tuple_get", .fmt = InstInfo::RegRegImm8},
    /* TupleSet    */ {.name = "tuple_set", .fmt = InstInfo::RegImm8Reg},
    /* LiteralNew  */ {.name = "literal_new", .fmt = InstInfo::RegRegImm8},
    /* Contains    */ {.name = "contains", .fmt = InstInfo::RegRegReg},
    /* NotContains */ {.name = "not_contains", .fmt = InstInfo::RegRegReg},
    /* Raise       */ {.name = "raise", .fmt = InstInfo::Reg},
    /* SetUnion     */ {.name = "set_union", .fmt = InstInfo::RegRegReg},
    /* SetIntersection */ {.name = "set_intersection", .fmt = InstInfo::RegRegReg},
    /* SetDifference */ {.name = "set_difference", .fmt = InstInfo::RegRegReg},
    /* SetSymmetricDifference */ {.name = "set_symmetric_difference", .fmt = InstInfo::RegRegReg},
    /* SetSubset    */ {.name = "set_subset", .fmt = InstInfo::RegRegReg},
    {.name = "eqv_const", .fmt = InstInfo::RegImm8},
    {.name = "equivalent", .fmt = InstInfo::RegRegReg},
    {.name = "check_numeric", .fmt = InstInfo::RegRegImm8},
    {.name = "check_int64", .fmt = InstInfo::RegRegImm8},
    {.name = "check_condition", .fmt = InstInfo::RegRegImm8},
    {.name = "approximate", .fmt = InstInfo::RegRegReg},
    {.name = "count_init", .fmt = InstInfo::RegRegImm8},
    {.name = "count_next", .fmt = InstInfo::RegImm16},
    {.name = "not", .fmt = InstInfo::RegRegImm8},
    {.name = "symbol", .fmt = InstInfo::RegRegImm8},
    {.name = "imaginary_unit", .fmt = InstInfo::RegRegImm8},
    {.name = "get_native_func", .fmt = InstInfo::RegImm16},
    {.name = "check_contract", .fmt = InstInfo::RegImm16},
    {.name = "get_module_native_attr", .fmt = InstInfo::RegImm16},
    {.name = "convert_numeric_contract", .fmt = InstInfo::RegImm16},
    {.name = "rule_new", .fmt = InstInfo::RegRegReg},
    {.name = "call_variadic", .fmt = InstInfo::Variadic},
    {.name = "array_length", .fmt = InstInfo::RegReg},
};

constexpr size_t INST_COUNT = std::size(INST_TABLE);

void decode_inst(std::ostringstream& out, const uint8_t* p, const size_t offset) {
    const auto op = static_cast<Opcode::Opcode>(p[0]);
    const uint8_t a = p[1], b = p[2], c = p[3];

    if (static_cast<size_t>(op) >= INST_COUNT) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "  0x%04zX:  .byte  %02x %02x %02x %02x\n", offset, p[0], p[1], p[2], p[3]);
        out << buf;
        return;
    }

    const auto&[name, fmt] = INST_TABLE[static_cast<size_t>(op)];

    // Imm16 at p[1..2]: for Imm16, Imm16Reg formats
    const auto u16_lo = static_cast<uint16_t>(a | (b << 8));
    const auto i16_lo = static_cast<int16_t>(u16_lo);

    // Imm16 at p[2..3]: for RegImm16, RegIdx formats
    const auto u16_hi = static_cast<uint16_t>(b | (c << 8));
    const auto i16_hi = static_cast<int16_t>(u16_hi);

    char buf[96];
    switch (fmt) {
    case InstInfo::None:
        std::snprintf(buf, sizeof(buf), "  0x%04zX:  %s\n", offset, name);
        break;
    case InstInfo::Reg:
        std::snprintf(buf, sizeof(buf), "  0x%04zX:  %s  r%u\n", offset, name, a);
        break;
    case InstInfo::RegReg:
        std::snprintf(buf, sizeof(buf), "  0x%04zX:  %s  r%u, r%u\n", offset, name, a, b);
        break;
    case InstInfo::RegRegReg:
        std::snprintf(buf, sizeof(buf), "  0x%04zX:  %s  r%u, r%u, r%u\n", offset, name, a, b, c);
        break;
    case InstInfo::RegImm16:
        std::snprintf(buf, sizeof(buf), "  0x%04zX:  %s  r%u, %d\n", offset, name, a, i16_hi);
        break;
    case InstInfo::RegImm8:
        std::snprintf(buf, sizeof(buf), "  0x%04zX:  %s  r%u, %u\n", offset, name, a, b);
        break;
    case InstInfo::RegIdx:
        std::snprintf(buf, sizeof(buf), "  0x%04zX:  %s  r%u, #%u\n", offset, name, a, b);
        break;
    case InstInfo::Imm16:
        std::snprintf(buf, sizeof(buf), "  0x%04zX:  %s  %d\t; -> 0x%04zX\n", offset, name, i16_lo, offset + i16_lo);
        break;
    case InstInfo::Imm16Reg:
        std::snprintf(buf, sizeof(buf), "  0x%04zX:  %s  %u, %u\n", offset, name, u16_lo, c);
        break;
    case InstInfo::RegArgc:
        std::snprintf(buf, sizeof(buf), "  0x%04zX:  %s  r%u, %u\n", offset, name, a, b);
        break;
    case InstInfo::RegRegImm8:
        std::snprintf(buf, sizeof(buf), "  0x%04zX:  %s  r%u, r%u, %u\n", offset, name, a, b, c);
        break;
    case InstInfo::RegImm8Reg:
        std::snprintf(buf, sizeof(buf), "  0x%04zX:  %s  r%u, %u, r%u\n", offset, name, a, b, c);
        break;
    case InstInfo::Variadic:
        std::snprintf(buf, sizeof(buf), "  0x%04zX:  %s  r%u, %u, #%u\n",
                      offset, name, a, b, read_scalar<uint16_t>(p + 4));
        break;
    }
    out << buf;
}

} // anonymous namespace

static const char* native_abi_name(NativeAbiKind kind) noexcept {
    switch (kind) {
    case NativeAbiKind::Void: return "Void";
    case NativeAbiKind::Int64: return "Int64";
    case NativeAbiKind::Bool: return "Bool";
    case NativeAbiKind::Double: return "Double";
    case NativeAbiKind::Text: return "Text";
    case NativeAbiKind::Value: return "Value";
    case NativeAbiKind::Pointer: return "Pointer";
    case NativeAbiKind::VarArgs: return "VarArgs";
    case NativeAbiKind::TextObject: return "TextObject";
    }
    return "?";
}

std::string CodeModuleObj::disassemble() const noexcept {
    std::ostringstream out;
    out << "Module: " << funcs.size() << " function(s), "
        << cp.size() << " constant(s), "
        << native_funcs.size() << " native(s)\n";

    if (!native_funcs.empty()) {
        out << "\n--- Native Functions ---\n";
        for (size_t i = 0; i < native_funcs.size(); ++i) {
            const auto& nf = native_funcs[i];
            out << "  #" << i << ": ";
            out << nf.name;
            if (nf.addr == nullptr) out << " [unresolved] ";
            out << "(" << static_cast<int>(nf.args_ty_len) << " args) -> " << native_abi_name(nf.ret_ty) << "\n";
            for (uint8_t j = 0; j < nf.args_ty_len; ++j) {
                out << "    arg" << static_cast<int>(j) << ": " << native_abi_name(nf.args_ty[j]) << "\n";
            }
        }
    }

    for (size_t i = 0; i < funcs.size(); ++i) {
        const auto& f = funcs[i];
        out << "\n--- Func #" << i << " (" << f.bytecode_len << " bytes) ---\n";
        for (size_t off = 0; off + 4 <= f.bytecode_len; off += instruction_size(f.addr[off])) {
            decode_inst(out, f.addr + off, off);
        }
    }

    out << "\n--- Entry Point ---\n";
    if (code && code_len > 0) {
        for (size_t off = 0; off + 4 <= code_len; off += instruction_size(code[off])) {
            decode_inst(out, code + off, off);
        }
    } else {
        out << "  (none)\n";
    }

    if (!cp.empty()) {
        out << "\n--- Constant Pool ---\n";
        for (size_t i = 0; i < cp.size(); ++i) {
            switch (const auto& c = cp[i]; c.id) {
            case ConstantId::Str: {
                const std::string str(c.str->data(), c.str->length);
                out << "  #" << i << ": str \"" << str << "\"\n";
                break;
            }
            case ConstantId::ExactNumber:
                out << "  #" << i << ": exact "
                    << std::string(c.exact_number->data(), c.exact_number->length) << "\n";
                break;
            case ConstantId::MathConstant:
                out << "  #" << i << ": math-constant [" << c.math_constant->length << " bytes]\n";
                break;
            case ConstantId::NumericContract:
                out << "  #" << i << ": numeric-contract [";
                for (uint32_t j = 0; j < c.numeric_contract->length; ++j) {
                    if (j) out << ", ";
                    out << static_cast<unsigned>(
                        static_cast<uint8_t>(c.numeric_contract->data()[j]));
                }
                out << "]\n";
                break;
            case ConstantId::NumericConversion:
                out << "  #" << i << ": numeric-conversion [" << c.numeric_conversion->length
                    << " bytes]\n";
                break;
            case ConstantId::Arr: {
                out << "  #" << i << ": arr len=" << c.arr->len << " [";
                for (uint32_t j = 0; j < c.arr->len; ++j) {
                    if (j > 0) out << ", ";
                    const auto& element = c.arr->data()[j];
                    switch (element.id) {
                    case ConstantId::ExactNumber:
                        out << std::string(element.exact_number->data(), element.exact_number->length);
                        break;
                    case ConstantId::MathConstant:
                        out << "math-constant[" << element.math_constant->length << " bytes]";
                        break;
                    case ConstantId::Str:
                        out << '\"' << std::string(element.str->data(), element.str->length) << '\"';
                        break;
                    default:
                        break;
                    }
                }
                out << "]\n";
                break;
            }
            case ConstantId::NativeArgumentKinds:
                out << "  #" << i << ": native-argument-kinds [";
                for (uint32_t j = 0; j < c.native_argument_kinds->length; ++j) {
                    if (j != 0) out << ", ";
                    out << native_abi_name(static_cast<NativeAbiKind>(
                        static_cast<uint8_t>(c.native_argument_kinds->data()[j])));
                }
                out << "]\n";
                break;
            }
        }
    }

    return out.str();
}

void CodeModuleObj::disassemble_to_file(FILE* out) const noexcept {
    const auto s = disassemble();
    std::fwrite(s.c_str(), 1, s.size(), out);
}

