
#include "assembler.hpp"
#include "lmx.h"
#include "error.hpp"

#include <algorithm>
#include <assert.h>
#include <cstring>
#include <cstdio>
#include <new>
#include <stdexcept>
#include <ranges>
#include <lmcas/text.hpp>

namespace lmx {
namespace {
std::optional<std::string> exact_literal(const std::string& text) {
    try {
        runtime::MathScope scope;
        const auto value = exact_literal_value(text);
        return compiler_math(lmcas::encode(value, scope.context()));
    } catch (const std::length_error& error) {
        throw_error(ErrorType::Generate, error.what(), 0, 0);
    } catch (const std::invalid_argument& error) {
        throw_error(ErrorType::Generate, error.what(), 0, 0);
    } catch (const runtime::VmFault& error) {
        throw_error(ErrorType::Generate, error.what(), 0, 0);
    } catch (const std::bad_alloc&) {
        errd = true;
        std::fputs("GenerateError: ResourceLimit while parsing numeric literal\n", stderr);
    }
    return std::nullopt;
}
runtime::Opcode::Opcode write_instructions(std::vector<uint8_t>& bytes,
                                         const InstEmitter::InstSeq& instructions) {
    auto last = runtime::Opcode::Nop;
    bool operand_word = false;
    for (const auto& instruction : instructions) {
        if (operand_word) {
            operand_word = false;
        } else {
            last = static_cast<runtime::Opcode::Opcode>(instruction.bytes[0]);
            operand_word = last == runtime::Opcode::CallVariadic;
        }
        bytes.insert(bytes.end(), instruction.bytes, instruction.bytes + 4);
    }
    return last;
}
void append_contract_size(std::vector<uint8_t>& bytes, const size_t size) {
    if (size > UINT32_MAX) {
        throw_error(ErrorType::Generate, "type contract too large", 0, 0);
        return;
    }
    for (unsigned shift = 0; shift < 32; shift += 8)
        bytes.push_back(static_cast<uint8_t>(static_cast<uint32_t>(size) >> shift));
}

struct ContractSchemas {
    const std::unordered_map<std::string, std::shared_ptr<TypeDeclNode>>& declarations;
    std::vector<const TypeDeclNode*> definitions;

    void include(const NamedType& type) {
        const auto found = declarations.find(type.name);
        if (found == declarations.end()) {
            if (type.name != "set" && type.name != "interval" && type.name != "table" &&
                type.name != "vector" && type.name != "matrix" && type.name != "tensor" &&
                type.name != "quantity")
                throw_error(ErrorType::Generate, "missing type declaration `" + type.name + "`", 0, 0);
            return;
        }
        const auto* declaration = found->second.get();
        if (std::ranges::find(definitions, declaration) == definitions.end())
            definitions.push_back(declaration);
    }
};

void append_contract(std::vector<uint8_t>& bytes, const Type* type, ContractSchemas& schemas,
                     const bool native = false, const bool scalar = true,
                     const std::vector<std::string>* parameters = nullptr) {
    if (!type) {
        bytes.push_back(0);
        return;
    }
    const auto append_child = [&](const Type* child) {
        const auto offset = bytes.size();
        append_contract_size(bytes, 0);
        append_contract(bytes, child, schemas, false, true, parameters);
        const auto size = bytes.size() - offset - 4;
        if (size > UINT32_MAX) {
            throw_error(ErrorType::Generate, "type contract too large", 0, 0);
            return;
        }
        for (unsigned shift = 0; shift < 32; shift += 8)
            bytes[offset + shift / 8] = static_cast<uint8_t>(static_cast<uint32_t>(size) >> shift);
    };
    switch (type->kind) {
    case TypeKind::Numeric: {
        const auto* numeric = static_cast<const NumericType*>(type);
        if (numeric->has_unit) {
            bytes.push_back(5);
            const auto& unit = numeric->unit;
            if (unit.display_unit.size() > UINT32_MAX) {
                throw_error(ErrorType::Generate, "unit label too large", 0, 0);
                return;
            }
            for (unsigned shift = 0; shift < 32; shift += 8)
                bytes.push_back(static_cast<uint8_t>(static_cast<uint32_t>(unit.display_unit.size()) >> shift));
            bytes.insert(bytes.end(), unit.display_unit.begin(), unit.display_unit.end());
            const auto record = unit.encode();
            bytes.insert(bytes.end(), record.begin(), record.end());
        }
        bytes.push_back(1);
        const auto constraint = static_cast<const NumericType*>(type)->constraint;
        auto encoded = static_cast<uint8_t>(constraint);
        if (native && scalar && (constraint == runtime::NumericConstraint::Rational ||
                              constraint == runtime::NumericConstraint::Complex))
            encoded |= 0x80;
        bytes.push_back(encoded);
        break;
    }
    case TypeKind::Array:
        bytes.push_back(2);
        append_contract(bytes, static_cast<const ArrayType*>(type)->type.get(),
            schemas, native, false, parameters);
        break;
    case TypeKind::Tuple: {
        const auto& elements = static_cast<const TupleType*>(type)->tys;
        if (elements.size() > UINT8_MAX) {
            throw_error(ErrorType::Generate, "too many tuple contract elements", 0, 0);
            return;
        }
        bytes.push_back(3);
        bytes.push_back(static_cast<uint8_t>(elements.size()));
        for (const auto& element : elements)
            append_contract(bytes, element.get(), schemas, native, false, parameters);
        break;
    }
    case TypeKind::Nullable:
        bytes.push_back(4);
        append_contract(bytes, static_cast<const NullableType*>(type)->value_type.get(),
            schemas, native, scalar, parameters);
        break;
    case TypeKind::Basic: {
        const auto kind = static_cast<const BasicType*>(type)->type;
        bytes.push_back(6);
        bytes.push_back(static_cast<uint8_t>(kind));
        bytes.push_back(kind == runtime::ValueKind::Rule ? runtime::ObjectKind::Rule : UINT8_MAX);
        break;
    }
    case TypeKind::String:
        bytes.insert(bytes.end(), {6, static_cast<uint8_t>(runtime::ValueKind::Obj),
            static_cast<uint8_t>(runtime::ObjectKind::String)});
        break;
    case TypeKind::Equivalence:
        bytes.insert(bytes.end(), {6, static_cast<uint8_t>(runtime::ValueKind::Equivalence), UINT8_MAX});
        break;
    case TypeKind::Named: {
        const auto* named = static_cast<const NamedType*>(type);
        if (parameters && named->args.empty()) {
            const auto found = std::ranges::find(*parameters, named->name);
            if (found != parameters->end()) {
                bytes.push_back(12);
                append_contract_size(bytes, static_cast<size_t>(found - parameters->begin()));
                break;
            }
        }
        schemas.include(*named);
        bytes.push_back(7);
        append_contract_size(bytes, named->name.size());
        bytes.insert(bytes.end(), named->name.begin(), named->name.end());
        append_contract_size(bytes, named->args.size());
        for (const auto& argument : named->args) append_child(argument.get());
        break;
    }
    case TypeKind::Function: {
        const auto* function = static_cast<const FunctionType*>(type);
        bytes.push_back(8);
        if (function->dynamic_arity) {
            bytes.push_back(function->ret_ty->kind == TypeKind::Unknown ? 2 : 1);
            break;
        }
        bytes.push_back(0);
        append_contract_size(bytes, function->params_ty.size());
        for (const auto& parameter : function->params_ty) append_child(parameter.get());
        append_child(function->ret_ty.get());
        break;
    }
    case TypeKind::NativeFunction: {
        const auto* function = static_cast<const NativeFunctionType*>(type);
        const bool variadic = function->have_va_list();
        const auto count = function->params_ty.size() - (variadic ? 1 : 0);
        bytes.push_back(8);
        bytes.push_back(variadic ? 3 : 0);
        append_contract_size(bytes, count);
        for (size_t i = 0; i < count; ++i) append_child(function->params_ty[i].get());
        append_child(function->ret_ty.get());
        break;
    }
    case TypeKind::Never:
        bytes.push_back(9);
        break;
    case TypeKind::None:
        bytes.push_back(10);
        break;
    case TypeKind::Unknown:
        bytes.push_back(0);
        break;
    case TypeKind::ErasedValue:
        bytes.push_back(13);
        break;
    default:
        throw_error(ErrorType::Generate, "type has no value contract", 0, 0);
        break;
    }
}
}
std::vector<uint8_t> RegAllocator::get_all_using() noexcept {
    std::vector<uint8_t> rs;
    rs.reserve(COMMON_REG_COUNT);
    for (uint8_t i = 0; i < COMMON_REG_COUNT; i++) {
        if (regs.test(i)) {
            rs.push_back(i + 1);
        }
    }
    return rs;
}

void InstEmitter::emit(InstSeq& s, const runtime::Opcode::Opcode op, const uint8_t a, const uint8_t b, const uint8_t c) noexcept {
    s.push_back({{static_cast<uint8_t>(op), a, b, c}});
}

void InstEmitter::emit(InstSeq& s, const runtime::Opcode::Opcode op, const uint8_t a, const uint8_t b) noexcept {
    s.push_back({{static_cast<uint8_t>(op), a, b, 0}});
}

void InstEmitter::emit(InstSeq& s, const runtime::Opcode::Opcode op, const uint16_t a, const uint8_t b) noexcept {
    s.push_back({{
        static_cast<uint8_t>(op),
        static_cast<uint8_t>(a & 0xFF),
        static_cast<uint8_t>((a >> 8) & 0xFF),
        b
    }});
}

void InstEmitter::emit(InstSeq& s, const runtime::Opcode::Opcode op, const uint8_t a, const uint16_t b) noexcept {
    s.push_back({{
        static_cast<uint8_t>(op),
        a,
        static_cast<uint8_t>(b & 0xFF),
        static_cast<uint8_t>((b >> 8) & 0xFF)
    }});
}

void InstEmitter::emit(InstSeq& s, const runtime::Opcode::Opcode op, const uint8_t a) noexcept {
    s.push_back({{static_cast<uint8_t>(op), a, 0, 0}});
}

void InstEmitter::emit(InstSeq &s, runtime::Opcode::Opcode op) noexcept {
    s.push_back({{static_cast<uint8_t>(op), 0, 0, 0}});
}

bool InstEmitter::inst_is_ret_reg(const runtime::Opcode::Opcode op) noexcept {
    switch (op) {
    case runtime::Opcode::Nop:
    case runtime::Opcode::Halt:
    case runtime::Opcode::CCall:
    case runtime::Opcode::CallFast:
    case runtime::Opcode::Ret:
    case runtime::Opcode::Goto:
    case runtime::Opcode::IfTrue:
    case runtime::Opcode::IfFalse:
    case runtime::Opcode::Call:
    case runtime::Opcode::CallVariadic:
    case runtime::Opcode::TupleSet:
    case runtime::Opcode::PathStore:
    case runtime::Opcode::ArrStore:
    case runtime::Opcode::CountNext:
        return false;
    case runtime::Opcode::Raise:
        return false;
    case runtime::Opcode::FuncCreate:
    case runtime::Opcode::New:
    case runtime::Opcode::GetTrue:
    case runtime::Opcode::GetFalse:
    case runtime::Opcode::GetNull:
    case runtime::Opcode::IAdd:
    case runtime::Opcode::ISub:
    case runtime::Opcode::IMul:
    case runtime::Opcode::IDiv:
    case runtime::Opcode::IMod:
    case runtime::Opcode::IPow:
    case runtime::Opcode::INeg:
    case runtime::Opcode::ArrayLength:
    case runtime::Opcode::NewTuple:
    case runtime::Opcode::ICmpEq:
    case runtime::Opcode::ICmpNe:
    case runtime::Opcode::ICmpLt:
    case runtime::Opcode::ICmpLe:
    case runtime::Opcode::ICmpGt:
    case runtime::Opcode::ICmpGe:
    case runtime::Opcode::LGet:
    case runtime::Opcode::LSet:
    case runtime::Opcode::GGet:
    case runtime::Opcode::GSet:
    case runtime::Opcode::FAdd:
    case runtime::Opcode::FSub:
    case runtime::Opcode::FMul:
    case runtime::Opcode::FDiv:
    case runtime::Opcode::FMod:
    case runtime::Opcode::FNeg:
    case runtime::Opcode::MovRR:
    case runtime::Opcode::And:
    case runtime::Opcode::Or:
    case runtime::Opcode::FCmpEq:
    case runtime::Opcode::FCmpNe:
    case runtime::Opcode::FCmpLt:
    case runtime::Opcode::FCmpLe:
    case runtime::Opcode::FCmpGt:
    case runtime::Opcode::FCmpGe:
    case runtime::Opcode::GetModule:
    case runtime::Opcode::GetModuleAttr:
    case runtime::Opcode::GetModuleNativeAttr:
    case runtime::Opcode::GetFunc:
    case runtime::Opcode::NewArray:
    case runtime::Opcode::ArrLoad:
    case runtime::Opcode::TupleGet:
    case runtime::Opcode::AdtNew:
    case runtime::Opcode::AdtIs:
    case runtime::Opcode::AdtGet:
    case runtime::Opcode::LiteralNew:
    case runtime::Opcode::Contains:
    case runtime::Opcode::NotContains:
    case runtime::Opcode::SetUnion:
    case runtime::Opcode::SetIntersection:
    case runtime::Opcode::SetDifference:
    case runtime::Opcode::SetSymmetricDifference:
    case runtime::Opcode::SetSubset:
    case runtime::Opcode::EqvConst:
    case runtime::Opcode::Equivalent:
    case runtime::Opcode::CheckNumeric:
    case runtime::Opcode::CheckInt64:
    case runtime::Opcode::CheckCondition:
    case runtime::Opcode::Approximate:
    case runtime::Opcode::CountInit:
    case runtime::Opcode::Not:
    case runtime::Opcode::Symbol:
    case runtime::Opcode::ImaginaryUnit:
    case runtime::Opcode::GetNativeFunc:
    case runtime::Opcode::CheckContract:
    case runtime::Opcode::DeclareType:
    case runtime::Opcode::ConvertNumericContract:
    case runtime::Opcode::RuleNew:
        return true;

    }
    return false;
}

bool InstEmitter::inst_is_call(const runtime::Opcode::Opcode op) noexcept {
    switch (op) {
    case runtime::Opcode::CCall:
    case runtime::Opcode::CallFast:
    case runtime::Opcode::Call:
    case runtime::Opcode::CallVariadic:
        return true;
    default:
        return false;
    }
}

std::optional<uint8_t> RegAllocator::alloc() noexcept {
    for (size_t i = 0; i < COMMON_REG_COUNT; i++) {
        if (!regs[i]) {
            regs.set(i);
            return static_cast<uint8_t>(i + 1);
        }
    }
    throw_error(ErrorType::Generate, "too many live registers", 0, 0);
    return uint8_t{0};
}

void RegAllocator::free(const uint8_t reg) {
    if (reg == 0) return;
    regs.reset(reg - 1);
    if (insts) InstEmitter::emit(*insts, runtime::Opcode::GetNull, reg);
}


Assembler::Val::Val(const uint8_t reg, const bool is_tmp) noexcept
    : kind(Kind::Reg), is_tmp(is_tmp), reg(reg) {}

Assembler::Val::Val(const uint8_t var) noexcept
    : kind(Kind::Var), is_tmp(false), var(var) {}


void Assembler::write_u32(std::vector<uint8_t>& buf, const uint32_t value) noexcept {
    buf.push_back(static_cast<uint8_t>(value & 0xFF));
    buf.push_back(static_cast<uint8_t>((value >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>((value >> 16) & 0xFF));
    buf.push_back(static_cast<uint8_t>((value >> 24) & 0xFF));
}

void Assembler::write_n(std::vector<uint8_t>& buf, const uint8_t* src, const size_t n) noexcept {
    buf.insert(buf.end(), src, src + n);
}

void Assembler::write_u64(std::vector<uint8_t>& buf, const uint64_t value) noexcept {
    buf.push_back(static_cast<uint8_t>(value & 0xFF));
    buf.push_back(static_cast<uint8_t>((value >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>((value >> 16) & 0xFF));
    buf.push_back(static_cast<uint8_t>((value >> 24) & 0xFF));
    buf.push_back(static_cast<uint8_t>((value >> 32) & 0xFF));
    buf.push_back(static_cast<uint8_t>((value >> 40) & 0xFF));
    buf.push_back(static_cast<uint8_t>((value >> 48) & 0xFF));
    buf.push_back(static_cast<uint8_t>((value >> 56) & 0xFF));
}

std::optional<Assembler::Val*> Assembler::find_var(const std::string& name) noexcept {
    const auto it = vals.find(name);
    if (it != vals.end()) return &it->second;
    return std::nullopt;
}



uint16_t Assembler::write_cp_str(const uint32_t len, const std::string& str) {
    using namespace lmx::runtime;
    cp.push_back(static_cast<uint8_t>(ConstantId::Str));
    write_u32(cp, len);
    write_n(cp, reinterpret_cast<const uint8_t *>(str.c_str()), str.size());
    return cp_cnt++;
}
uint16_t Assembler::write_cp_number(const std::string& text, runtime::ConstantId kind) {
    if (text.size() > UINT32_MAX) {
        throw_error(ErrorType::Generate, "mathematical constant too large", 0, 0);
        return 0;
    }
    cp.push_back(static_cast<uint8_t>(kind));
    write_u32(cp, static_cast<uint32_t>(text.size()));
    write_n(cp, reinterpret_cast<const uint8_t*>(text.data()), text.size());
    return cp_cnt++;
}
uint16_t Assembler::write_cp_native_arguments(const std::vector<runtime::NativeAbiKind>& kinds) {
    cp.push_back(static_cast<uint8_t>(runtime::ConstantId::NativeArgumentKinds));
    write_u32(cp, static_cast<uint32_t>(kinds.size()));
    if (!kinds.empty())
        write_n(cp, reinterpret_cast<const uint8_t*>(kinds.data()), kinds.size());
    return cp_cnt++;
}
uint16_t Assembler::write_cp_contract(const Type* type, const bool native_scalar) {
    auto& cache = native_scalar ? native_contracts : contracts;
    if (const auto found = cache.find(type); found != cache.end()) return found->second;
    ContractSchemas schemas{contract_declarations, {}};
    std::vector<uint8_t> descriptor;
    append_contract(descriptor, type, schemas, native_scalar);
    if (!schemas.definitions.empty()) {
        std::vector<uint8_t> definitions;
        const auto append_text = [&](const std::string& text) {
            append_contract_size(definitions, text.size());
            definitions.insert(definitions.end(), text.begin(), text.end());
        };
        for (size_t i = 0; i < schemas.definitions.size(); ++i) {
            const auto* declaration = schemas.definitions[i];
            append_text(declaration->qualified_name);
            append_contract_size(definitions, declaration->type_params.size());
            append_contract_size(definitions, declaration->constructors.size());
            for (const auto& constructor : declaration->constructors) {
                append_text(constructor.name);
                append_contract_size(definitions, constructor.fields.size());
                for (const auto& field : constructor.fields) {
                    std::vector<uint8_t> bytes;
                    append_contract(bytes, field.get(), schemas, false, true, &declaration->type_params);
                    append_contract_size(definitions, bytes.size());
                    definitions.insert(definitions.end(), bytes.begin(), bytes.end());
                }
            }
        }
        std::vector<uint8_t> envelope;
        envelope.reserve(9 + definitions.size() + descriptor.size());
        envelope.push_back(11);
        append_contract_size(envelope, schemas.definitions.size());
        envelope.insert(envelope.end(), definitions.begin(), definitions.end());
        append_contract_size(envelope, descriptor.size());
        envelope.insert(envelope.end(), descriptor.begin(), descriptor.end());
        descriptor = std::move(envelope);
    }
    if (errd) return 0;
    if (descriptor.size() > UINT32_MAX) {
        throw_error(ErrorType::Generate, "numeric contract too large", 0, 0);
        return 0;
    }
    cp.push_back(static_cast<uint8_t>(runtime::ConstantId::NumericContract));
    write_u32(cp, static_cast<uint32_t>(descriptor.size()));
    cp.insert(cp.end(), descriptor.begin(), descriptor.end());
    cache.emplace(type, cp_cnt);
    return cp_cnt++;
}

uint16_t Assembler::write_cp_conversion(const Type* source, const Type* target) {
    runtime::MathScope scope;
    std::vector<uint8_t> descriptor;
    const auto append_size = [&](size_t size) {
        if (size > UINT32_MAX)
            throw runtime::VmFault({runtime::MathErrorCode::ResourceLimit,
                "compiler", "numeric conversion too large"});
        write_u32(descriptor, static_cast<uint32_t>(size));
    };
    const auto append = [&](const auto& self, const Type* from, const Type* to) -> void {
        if (!numeric_conversion_required(from, to)) {
            descriptor.push_back(0);
        } else if (to->kind == TypeKind::Nullable) {
            descriptor.push_back(2);
            self(self, from->kind == TypeKind::Nullable
                ? static_cast<const NullableType*>(from)->value_type.get() : from,
                static_cast<const NullableType*>(to)->value_type.get());
        } else if (to->kind == TypeKind::Array) {
            descriptor.push_back(3);
            self(self, static_cast<const ArrayType*>(from)->type.get(),
                 static_cast<const ArrayType*>(to)->type.get());
        } else if (to->kind == TypeKind::Tuple) {
            descriptor.push_back(4);
            const auto& inputs = static_cast<const TupleType*>(from)->tys;
            const auto& outputs = static_cast<const TupleType*>(to)->tys;
            append_size(outputs.size());
            for (size_t i = 0; i < outputs.size(); ++i)
                self(self, inputs[i].get(), outputs[i].get());
        } else {
            descriptor.push_back(1);
            const auto ratio = compiler_math(lmcas::divide(
                static_cast<const NumericType*>(from)->unit.value.scale_to_base(),
                static_cast<const NumericType*>(to)->unit.value.scale_to_base(), scope.context()));
            const auto encoded = compiler_math(lmcas::encode(ratio, scope.context()));
            append_size(encoded.size());
            descriptor.insert(descriptor.end(), encoded.begin(), encoded.end());
        }
    };
    append(append, source, target);
    if (descriptor.size() > UINT32_MAX)
        throw runtime::VmFault({runtime::MathErrorCode::ResourceLimit,
            "compiler", "numeric conversion too large"});
    cp.push_back(static_cast<uint8_t>(runtime::ConstantId::NumericConversion));
    write_u32(cp, static_cast<uint32_t>(descriptor.size()));
    cp.insert(cp.end(), descriptor.begin(), descriptor.end());
    return cp_cnt++;
}

uint16_t Assembler::write_cp_adt_constructor(const std::string& type_name,
                                              const std::string& constructor,
                                              const uint8_t field_count) {
    using namespace lmx::runtime;
    const auto result = cp_cnt++;
    cp.push_back(static_cast<uint8_t>(ConstantId::AdtConstructor));
    const auto type_len = static_cast<uint16_t>(type_name.size());
    const auto constructor_len = static_cast<uint16_t>(constructor.size());
    write_n(cp, reinterpret_cast<const uint8_t*>(&type_len), sizeof(type_len));
    write_n(cp, reinterpret_cast<const uint8_t*>(&constructor_len), sizeof(constructor_len));
    cp.push_back(field_count);
    write_n(cp, reinterpret_cast<const uint8_t*>(type_name.data()), type_name.size());
    write_n(cp, reinterpret_cast<const uint8_t*>(constructor.data()), constructor.size());
    return result;
}

uint16_t Assembler::write_cp_arr(const uint8_t elem_tag,
                                 const std::vector<std::vector<uint8_t>>& elems) {
    using namespace lmx::runtime;
    cp.push_back(static_cast<uint8_t>(ConstantId::Arr));
    write_u32(cp, static_cast<uint32_t>(elems.size()));
    for (size_t i = 0; i < elems.size(); ++i) {
        cp.push_back(elem_tag);
        cp.insert(cp.end(), sizeof(uint64_t), 0);
    }
    for (const auto& element : elems) {
        cp.insert(cp.end(), element.begin(), element.end());
    }
    return cp_cnt++;
}


uint8_t Assembler::alloc_local() noexcept {
    if (next_local_var > UINT8_MAX) {
        throw_error(ErrorType::Generate, "too many local variables", 0, 0);
        return 0;
    }
    return static_cast<uint8_t>(next_local_var++);
}

Assembler::StagedValues Assembler::stage_values(
    InstEmitter::InstSeq& insts,
    const std::vector<std::shared_ptr<mir::MirExpr>>& values) {
    StagedValues staged{next_local_var, values.size(), {}};
    if (values.size() > UINT8_MAX) {
        throw_error(ErrorType::Generate, "too many staged values", 0, 0);
        staged.count = 0;
        return staged;
    }
    for (const auto& value : values) {
        const auto r = asm_mir_expr(insts, value.get());
        const auto local = alloc_local();
        InstEmitter::emit(insts, runtime::Opcode::LSet, r, local);
        reg.free(r);
        if (r == 0) InstEmitter::emit(insts, runtime::Opcode::GetNull, uint8_t{0});
    }
    for (const auto r : reg.get_all_using()) {
        if (r < LMX_VM_REG_COUNT - staged.count) continue;
        staged.saved_regs.push_back(r);
        InstEmitter::emit(insts, runtime::Opcode::LSet, r, alloc_local());
    }
    InstEmitter::emit(insts, runtime::Opcode::GetNull, uint8_t{0});
    for (size_t i = 0; i < staged.count; ++i) {
        const auto local = static_cast<uint8_t>(staged.first_local + i);
        InstEmitter::emit(insts, runtime::Opcode::LGet,
                          static_cast<uint8_t>(LMX_VM_REG_COUNT - 1 - i), local);
        InstEmitter::emit(insts, runtime::Opcode::LSet, uint8_t{0}, local);
    }
    return staged;
}

void Assembler::finish_values(InstEmitter::InstSeq& insts,
                              const StagedValues& staged, const uint8_t result) noexcept {
    for (size_t i = 0; i < staged.count; ++i) {
        const auto r = static_cast<uint8_t>(LMX_VM_REG_COUNT - 1 - i);
        if (r != result) InstEmitter::emit(insts, runtime::Opcode::GetNull, r);
    }
    if (staged.saved_regs.empty()) {
        next_local_var = staged.first_local;
        return;
    }
    const auto clear = result == 0 ? uint8_t{1} : uint8_t{0};
    uint8_t null_reg = clear;
    if (result == 0) {
        const auto available = reg.alloc();
        if (!available) {
            throw_error(ErrorType::Generate, "too many live registers", 0, 0);
            return;
        }
        null_reg = *available;
    }
    InstEmitter::emit(insts, runtime::Opcode::GetNull, null_reg);
    for (size_t i = 0; i < staged.saved_regs.size(); ++i) {
        const auto local = static_cast<uint8_t>(staged.first_local + staged.count + i);
        InstEmitter::emit(insts, runtime::Opcode::LGet, staged.saved_regs[i], local);
        InstEmitter::emit(insts, runtime::Opcode::LSet, null_reg, local);
    }
    if (result == 0) reg.free(null_reg);
    next_local_var = staged.first_local;
}

void Assembler::check_contracts(
    InstEmitter::InstSeq& insts, const std::vector<std::shared_ptr<Type>>& contracts,
    const size_t count) {
    for (size_t i = 0; i < contracts.size() && i < count; ++i) {
        const auto* type = contracts[i].get();
        if (!type || type->kind == TypeKind::Unknown || type->kind == TypeKind::ErasedValue) continue;
        const auto value = static_cast<uint8_t>(LMX_VM_REG_COUNT - 1 - i);
        if (type->kind == TypeKind::Numeric && !static_cast<const NumericType*>(type)->has_unit) {
            const auto constraint = static_cast<const NumericType*>(type)->constraint;
            auto encoded = static_cast<uint8_t>(constraint);
            InstEmitter::emit(insts, runtime::Opcode::CheckNumeric, value, value, encoded);
        } else {
            InstEmitter::emit(insts, runtime::Opcode::CheckContract, value,
                write_cp_contract(type));
        }
    }
}

uint8_t Assembler::asm_mir_expr(InstEmitter::InstSeq& insts, mir::MirExpr* node) {
    reg.insts = &insts;
    switch (node->kind) {
    case mir::MirExprKind::Ref: {
        const auto e = reinterpret_cast<mir::MirRefExpr*>(node);
        if (const auto v_opt = find_var(e->name)) {
            const auto& v = *v_opt;
            if (v->kind == Val::Kind::Reg) {
                return v->reg;
            }
            const auto r = *reg.alloc();
            InstEmitter::emit(insts, runtime::Opcode::LGet, r, v->var);
            return r;
        }
        if (const auto v_opt = funcs.find(e->name); v_opt != funcs.end()) {
            const auto func_idx = static_cast<uint16_t>(v_opt->second);
            const auto r = *reg.alloc();
            InstEmitter::emit(insts, runtime::Opcode::GetFunc, r, func_idx);
            return r;
        }
        if (const auto found = native_funcs.find(e->name); found != native_funcs.end()) {
            const auto r = *reg.alloc();
            InstEmitter::emit(insts, runtime::Opcode::GetNativeFunc, r,
                static_cast<uint16_t>(found->second));
            return r;
        }
        break;
    }

    case mir::MirExprKind::Literal: {
        const auto e = reinterpret_cast<mir::MirLiteralExpr*>(node);
        switch (e->literal_kind) {
        case mir::MirLiteralKind::Integer:
        case mir::MirLiteralKind::Float: {
            const auto literal = exact_literal(e->data);
            if (!literal) return 0;
            const auto idx = write_cp_number(*literal, runtime::ConstantId::ExactNumber);
            if (errd) return 0;
            const auto r = *reg.alloc();
            InstEmitter::emit(insts, runtime::Opcode::New, r, idx);
            return r;
        }
        case mir::MirLiteralKind::ExactRecord:
        case mir::MirLiteralKind::MathRecord: {
            const auto index = write_cp_number(e->data, e->literal_kind == mir::MirLiteralKind::ExactRecord
                ? runtime::ConstantId::ExactNumber : runtime::ConstantId::MathConstant);
            if (errd) return 0;
            const auto result = *reg.alloc();
            InstEmitter::emit(insts, runtime::Opcode::New, result, index);
            return result;
        }
        case mir::MirLiteralKind::Equivalence: {
            const auto r = *reg.alloc();
            InstEmitter::emit(insts, runtime::Opcode::EqvConst, r,
                static_cast<uint8_t>(e->data[0] - '0'), uint8_t{0});
            return r;
        }
        case mir::MirLiteralKind::Boolean: {
            const auto r = *reg.alloc();
            if (e->data == "true") {
                InstEmitter::emit(insts, runtime::Opcode::GetTrue, r);
            } else {
                InstEmitter::emit(insts, runtime::Opcode::GetFalse, r);
            }
            return r;
        }
        case mir::MirLiteralKind::Null: {
            const auto r = *reg.alloc();
            InstEmitter::emit(insts, runtime::Opcode::GetNull, r);
            return r;
        }
        case mir::MirLiteralKind::String: {
            const auto r = *reg.alloc();
            const auto idx = write_cp_str(static_cast<uint32_t>(e->data.size()), e->data);
            InstEmitter::emit(insts, runtime::Opcode::New, r, idx);
            return r;
        }
        }
        break;
    }
    case mir::MirExprKind::Tuple: {
        const auto& tup = *reinterpret_cast<mir::MirTupleExpr*>(node);

        const auto r = *reg.alloc();
        InstEmitter::emit(insts, runtime::Opcode::NewTuple, r, static_cast<uint8_t>(tup.elements.size()));
        for (uint8_t i = 0; static_cast<size_t>(i) < tup.elements.size(); i++) {
            const auto rv = asm_mir_expr(insts, tup.elements[i].get());
            InstEmitter::emit(insts, runtime::Opcode::TupleSet, r, i, rv);
            reg.free(rv);
        }
        return r;

        break;
    }
    case mir::MirExprKind::Array: {
        const auto& arr = *reinterpret_cast<mir::MirArrayExpr*>(node);

        if (arr.is_constant && !arr.elements.empty()) {
            uint8_t elem_tag = 0;
            bool ok = true;
            std::vector<std::vector<uint8_t>> elems;
            elems.reserve(arr.elements.size());
            for (auto& e : arr.elements) {
                if (e->kind != mir::MirExprKind::Literal) { ok = false; break; }
                const auto& lit = *reinterpret_cast<mir::MirLiteralExpr*>(e.get());
                const bool first = elems.empty();
                uint8_t tag = 0;
                std::vector<uint8_t> d;
                switch (lit.literal_kind) {
                case mir::MirLiteralKind::Integer:
                case mir::MirLiteralKind::Float: {
                    tag = static_cast<uint8_t>(runtime::ConstantId::ExactNumber);
                    const auto literal = exact_literal(lit.data);
                    if (!literal) return 0;
                    if (literal->size() > UINT32_MAX) {
                        throw_error(ErrorType::Generate, "mathematical constant too large", 0, 0);
                        return 0;
                    }
                    write_u32(d, static_cast<uint32_t>(literal->size()));
                    write_n(d, reinterpret_cast<const uint8_t*>(literal->data()), literal->size());
                    break;
                }
                case mir::MirLiteralKind::ExactRecord:
                case mir::MirLiteralKind::MathRecord: {
                    tag = static_cast<uint8_t>(lit.literal_kind == mir::MirLiteralKind::ExactRecord
                        ? runtime::ConstantId::ExactNumber : runtime::ConstantId::MathConstant);
                    if (lit.data.size() > UINT32_MAX) {
                        throw_error(ErrorType::Generate, "mathematical constant too large", 0, 0);
                        return 0;
                    }
                    write_u32(d, static_cast<uint32_t>(lit.data.size()));
                    write_n(d, reinterpret_cast<const uint8_t*>(lit.data.data()), lit.data.size());
                    break;
                }
                case mir::MirLiteralKind::String: {
                    tag = static_cast<uint8_t>(runtime::ConstantId::Str);
                    write_u32(d, static_cast<uint32_t>(lit.data.size()));
                    write_n(d, reinterpret_cast<const uint8_t*>(lit.data.c_str()), lit.data.size());
                    break;
                }
                default:
                    ok = false;
                    break;
                }
                if (!ok) break;
                if (first) elem_tag = tag;
                else if (elem_tag != tag) { ok = false; break; }
                elems.push_back(std::move(d));
            }
            if (ok) {
                const auto idx = write_cp_arr(elem_tag, elems);
                const auto r = *reg.alloc();
                InstEmitter::emit(insts, runtime::Opcode::New, r, idx);
                return r;
            }
        }

        const auto r = *reg.alloc();
        InstEmitter::emit(insts, runtime::Opcode::NewArray, r, static_cast<uint16_t>(arr.elements.size()));
        for (size_t i = 0; i < arr.elements.size(); i++) {
            const auto rv = asm_mir_expr(insts, arr.elements[i].get());
            if (errd) return 0;
            const auto literal = exact_literal(std::to_string(i));
            if (!literal) return 0;
            const auto idx = write_cp_number(*literal, runtime::ConstantId::ExactNumber);
            if (errd) return 0;
            const auto ri = *reg.alloc();
            InstEmitter::emit(insts, runtime::Opcode::New, ri, idx);
            InstEmitter::emit(insts, runtime::Opcode::ArrStore, r, ri, rv);
            reg.free(ri);
            reg.free(rv);
        }
        return r;
    }

    case mir::MirExprKind::Operate: {
        const auto e = reinterpret_cast<mir::MirOperateExpr*>(node);

        if (e->operate_kind == mir::MirOperateKind::RetVoid) {
            InstEmitter::emit(insts, runtime::Opcode::GetNull, uint8_t{0});
            InstEmitter::emit(insts, runtime::Opcode::Ret);
            return 0;
        }

        switch (e->opcode) {
        case runtime::Opcode::IAdd:
        case runtime::Opcode::ISub:
        case runtime::Opcode::IMul:
        case runtime::Opcode::IDiv:
        case runtime::Opcode::IMod:
        case runtime::Opcode::IPow:
        case runtime::Opcode::ICmpEq:
        case runtime::Opcode::ICmpNe:
        case runtime::Opcode::ICmpLt:
        case runtime::Opcode::ICmpLe:
        case runtime::Opcode::ICmpGt:
        case runtime::Opcode::ICmpGe:
        case runtime::Opcode::Equivalent:
        case runtime::Opcode::RuleNew:
        case runtime::Opcode::Approximate:
        case runtime::Opcode::SetUnion:
        case runtime::Opcode::SetIntersection:
        case runtime::Opcode::SetDifference:
        case runtime::Opcode::SetSymmetricDifference:
        case runtime::Opcode::SetSubset:
        case runtime::Opcode::And:
        case runtime::Opcode::Or: {
            const auto& op = *static_cast<mir::MirBinaryExpr*>(node);
            const auto rl = asm_mir_expr(insts, op.lhs.get());
            const auto rr = asm_mir_expr(insts, op.rhs.get());
            const auto rd = *reg.alloc();
            InstEmitter::emit(insts, e->opcode, rd, rl, rr);
            reg.free(rl);
            reg.free(rr);
            return rd;
        }
        case runtime::Opcode::INeg:
        case runtime::Opcode::ArrayLength:
        case runtime::Opcode::Not:
        case runtime::Opcode::CheckNumeric:
        case runtime::Opcode::CheckInt64:
        case runtime::Opcode::CheckCondition:
        case runtime::Opcode::CountInit:
        case runtime::Opcode::Symbol:
        case runtime::Opcode::ImaginaryUnit: {
            const auto& op = *static_cast<mir::MirUnaryExpr*>(node);
            const auto source = op.expr ? asm_mir_expr(insts, op.expr.get()) : uint8_t{0};
            const auto result = *reg.alloc();
            InstEmitter::emit(insts, e->opcode, result, source, op.parameter);
            reg.free(source);
            return result;
        }
        case runtime::Opcode::DeclareType:
        case runtime::Opcode::CheckContract: {
            const auto& op = *static_cast<mir::MirCheckContractExpr*>(node);
            const auto source = asm_mir_expr(insts, op.expr.get());
            InstEmitter::emit(insts, e->opcode, source,
                write_cp_contract(op.type.get()));
            return source;
        }
        case runtime::Opcode::ConvertNumericContract: {
            const auto& op = *static_cast<mir::MirConvertNumericExpr*>(node);
            const auto source = asm_mir_expr(insts, op.expr.get());
            InstEmitter::emit(insts, runtime::Opcode::ConvertNumericContract, source,
                write_cp_conversion(op.source.get(), op.target.get()));
            return source;
        }
        case runtime::Opcode::CountNext: {
            const auto& op = *static_cast<mir::MirCountNextExpr*>(node);
            const auto local = find_var(op.counter);
            const auto pos = insts.size() * 4;
            InstEmitter::emit(insts, runtime::Opcode::CountNext, (*local)->var, uint16_t{0});
            pending_fixups.push_back({pos, runtime::Opcode::CountNext, op.label});
            return 0;
        }

        case runtime::Opcode::Ret: {
            const auto& ret = *reinterpret_cast<mir::MirRetExpr*>(node);
            const auto r = asm_mir_expr(insts, ret.value.get());
            InstEmitter::emit(insts, runtime::Opcode::MovRR, uint8_t{0}, r);
            reg.free(r);
            InstEmitter::emit(insts, runtime::Opcode::Ret);
            return 0;
        }
        case runtime::Opcode::Raise: {
            const auto& raise = *reinterpret_cast<mir::MirRaiseExpr*>(node);
            const auto source = asm_mir_expr(insts, raise.value.get());
            InstEmitter::emit(insts, runtime::Opcode::Raise, source);
            reg.free(source);
            return 0;
        }

        case runtime::Opcode::Goto: {
            const auto& g = *reinterpret_cast<mir::MirGotoExpr*>(node);
            const auto pos = insts.size() * 4;
            InstEmitter::emit(insts, runtime::Opcode::Goto, uint16_t{0}, uint8_t{0});
            pending_fixups.push_back({pos, runtime::Opcode::Goto, g.label});
            return 0;
        }

        case runtime::Opcode::IfTrue: {
            const auto& i = *reinterpret_cast<mir::MirIfTrueExpr*>(node);
            const auto r = asm_mir_expr(insts, i.cond.get());
            const auto pos = insts.size() * 4;
            InstEmitter::emit(insts, runtime::Opcode::IfTrue, r, uint16_t{0});
            reg.free(r);
            pending_fixups.push_back({pos, runtime::Opcode::IfTrue, i.label});
            return 0;
        }
        case runtime::Opcode::IfFalse: {
            const auto& i = *reinterpret_cast<mir::MirIfFalseExpr*>(node);
            const auto r = asm_mir_expr(insts, i.cond.get());
            const auto pos = insts.size() * 4;
            InstEmitter::emit(insts, runtime::Opcode::IfFalse, r, uint16_t{0});
            reg.free(r);
            pending_fixups.emplace_back(pos, runtime::Opcode::IfFalse, i.label);
            return 0;
        }

        case runtime::Opcode::CallFast: {
            const auto& c = *reinterpret_cast<mir::MirCallFastExpr*>(node);


            const auto staged = stage_values(insts, {c.args.begin(), c.args.end()});
            const auto argc = static_cast<uint8_t>(c.args.size());

            const auto func_it = funcs.find(c.name);
            if (func_it == funcs.end()) return 0;
            const auto func_idx = static_cast<uint16_t>(func_it->second);

            InstEmitter::emit(insts, runtime::Opcode::CallFast, func_idx, argc);
            finish_values(insts, staged);

            return 0;
        }
        case runtime::Opcode::CCall: {
            const auto& c = *reinterpret_cast<mir::MirCCallExpr*>(node);
            const auto staged = stage_values(insts, {c.args.begin(), c.args.end()});
            const auto argc = static_cast<uint8_t>(c.args.size());

            const auto func_it = native_funcs.find(c.name);
            const auto func_idx = static_cast<uint16_t>(func_it->second);

            InstEmitter::emit(insts, runtime::Opcode::CCall, func_idx, argc);
            finish_values(insts, staged);
            return 0;
        }
        case runtime::Opcode::CallVariadic:
        case runtime::Opcode::Call: {
            const auto& c = *reinterpret_cast<mir::MirCallExpr*>(node);

            const auto func_it = asm_mir_expr(insts, c.func.get());
            const auto staged = stage_values(insts, {c.args.begin(), c.args.end()});
            const auto argc = static_cast<uint8_t>(c.args.size());

            auto call_reg = func_it;
            if (func_it >= LMX_VM_REG_COUNT - staged.count) {
                const auto saved = std::find(staged.saved_regs.begin(), staged.saved_regs.end(), func_it);
                const auto local = static_cast<uint8_t>(staged.first_local + staged.count +
                                                        (saved - staged.saved_regs.begin()));
                InstEmitter::emit(insts, runtime::Opcode::LGet, uint8_t{0}, local);
                call_reg = 0;
            }
            InstEmitter::emit(insts, e->opcode, call_reg, argc);
            if (e->opcode == runtime::Opcode::CallVariadic) {
                const auto index = write_cp_native_arguments(c.argument_kinds);
                insts.push_back({{static_cast<uint8_t>(index),
                                  static_cast<uint8_t>(index >> 8), 0, 0}});
            }
            finish_values(insts, staged);


            reg.free(func_it);
            return 0;
        }

        case runtime::Opcode::Halt: {
            InstEmitter::emit(insts, runtime::Opcode::Halt);
            return 0;
        }

        case runtime::Opcode::New: {
            const auto& n = *reinterpret_cast<mir::MirNewExpr*>(node);
            const auto r = asm_mir_expr(insts, n.expr.get());
            return r;
        }
        case runtime::Opcode::GetModule: {
            const auto& n = *reinterpret_cast<mir::MirGetModuleExpr*>(node);
            const auto r = *reg.alloc();
            const auto it = imports.find(n.name);
            InstEmitter::emit(insts, runtime::Opcode::GetModule, r, static_cast<uint16_t>(it->second.first));
            return r;
        }
        case runtime::Opcode::GetModuleAttr:
        case runtime::Opcode::GetModuleNativeAttr: {
            const auto& n = *reinterpret_cast<mir::MirGetModuleAttrExpr*>(node);
            const auto it = imports.find(n.mod_name);
            if (it == imports.end()) {
                throw_error(ErrorType::Generate, "unknown module `" + n.mod_name + "`", 0, 0);
                return 0;
            }
            const auto attr_idx = n.opcode == runtime::Opcode::GetModuleNativeAttr
                ? it->second.second->find_native_idx(n.name)
                : it->second.second->find_func_idx(n.name);
            if (!attr_idx || *attr_idx > UINT16_MAX) {
                throw_error(ErrorType::Generate, "invalid module function `" + n.name + "`", 0, 0);
                return 0;
            }
            const auto mod_reg = asm_mir_expr(insts, n.mod.get());
            const auto r = *reg.alloc();
            InstEmitter::emit(insts, runtime::Opcode::MovRR, uint8_t{0}, mod_reg);
            reg.free(mod_reg);
            InstEmitter::emit(insts, n.opcode, r, static_cast<uint16_t>(*attr_idx));
            InstEmitter::emit(insts, runtime::Opcode::GetNull, uint8_t{0});
            return r;
        }
        case runtime::Opcode::AdtNew: {
            const auto& adt = *reinterpret_cast<mir::MirAdtNewExpr*>(node);
            const auto staged = stage_values(insts, {adt.fields.begin(), adt.fields.end()});
            check_contracts(insts, adt.argument_contracts, adt.fields.size());
            const auto rd = *reg.alloc();
            const auto idx = write_cp_adt_constructor(adt.type_name, adt.constructor,
                                                      static_cast<uint8_t>(adt.fields.size()));
            InstEmitter::emit(insts, runtime::Opcode::AdtNew, rd, idx);
            finish_values(insts, staged, rd);
            return rd;
        }
        case runtime::Opcode::AdtIs: {
            const auto& adt = *reinterpret_cast<mir::MirAdtIsExpr*>(node);
            const auto value = asm_mir_expr(insts, adt.value.get());
            const auto constructor = *reg.alloc();
            const auto tag = adt.type_name + "\x1f" + adt.constructor;
            const auto constructor_idx = write_cp_str(static_cast<uint32_t>(tag.size()), tag);
            InstEmitter::emit(insts, runtime::Opcode::New, constructor, constructor_idx);
            const auto rd = *reg.alloc();
            InstEmitter::emit(insts, runtime::Opcode::AdtIs, rd, value, constructor);
            reg.free(constructor);
            reg.free(value);
            return rd;
        }
        case runtime::Opcode::AdtGet: {
            const auto& adt = *reinterpret_cast<mir::MirAdtGetExpr*>(node);
            const auto value = asm_mir_expr(insts, adt.value.get());
            const auto rd = *reg.alloc();
            InstEmitter::emit(insts, runtime::Opcode::AdtGet, rd, value, adt.index);
            reg.free(value);
            return rd;
        }
        case runtime::Opcode::LiteralNew: {
            const auto& literal = *reinterpret_cast<mir::MirLiteralNewExpr*>(node);
            const auto staged = stage_values(insts, {literal.elements.begin(), literal.elements.end()});
            const auto rd = *reg.alloc();
            const uint8_t flags =
                (literal.literal_kind == LiteralPayloadNode::Kind::Interval ? 1U : 0U) |
                (literal.lower_closed ? 2U : 0U) |
                (literal.upper_closed ? 4U : 0U) |
                (literal.generic_set ? 8U : 0U) |
                (literal.literal_kind == LiteralPayloadNode::Kind::Table ? 16U : 0U);
            InstEmitter::emit(insts, runtime::Opcode::LiteralNew, rd,
                              static_cast<uint8_t>(literal.elements.size()), flags);
            finish_values(insts, staged, rd);
            return rd;
        }
        case runtime::Opcode::Contains:
        case runtime::Opcode::NotContains: {
            const auto& membership = *reinterpret_cast<mir::MirContainsExpr*>(node);
            const auto element = asm_mir_expr(insts, membership.element.get());
            const auto container = asm_mir_expr(insts, membership.container.get());
            const auto rd = *reg.alloc();
            InstEmitter::emit(insts, membership.opcode, rd, element, container);
            reg.free(element);
            reg.free(container);
            return rd;
        }
        case runtime::Opcode::ArrLoad: {
            const auto& op = *reinterpret_cast<mir::MirArrLoadExpr*>(node);
            const auto ra = asm_mir_expr(insts, op.target.get());
            const auto ri = asm_mir_expr(insts, op.index.get());
            const auto rd = *reg.alloc();
            InstEmitter::emit(insts, runtime::Opcode::ArrLoad, rd, ra, ri);
            reg.free(ra);
            reg.free(ri);
            return rd;
        }
        case runtime::Opcode::TupleGet: {
            const auto& op = *reinterpret_cast<mir::MirTupleGetExpr*>(node);
            const auto rt = asm_mir_expr(insts, op.target.get());
            const auto rd = *reg.alloc();
            InstEmitter::emit(insts, runtime::Opcode::TupleGet, rd, rt, op.index);
            reg.free(rt);
            return rd;
        }
        default:
            return 0;
        }
        break;
    }
    }
    return 0;
}


void Assembler::asm_mir_node(InstEmitter::InstSeq& result, mir::MirNode* node) {
    reg.insts = &result;
    switch (node->kind) {
    case mir::MirNodeKind::Label: {
        const auto n = reinterpret_cast<mir::MirLabel*>(node);
        label_positions[n->name] = result.size() * 4;
        break;
    }

    case mir::MirNodeKind::TempAssign: {
        const auto n = reinterpret_cast<mir::MirTempAssign*>(node);
        auto r = asm_mir_expr(result, n->expr.get());
        if (const auto found = find_var(n->name);
            found.has_value()) {
            if ((*found)->reg != r) {
                InstEmitter::emit(result, runtime::Opcode::MovRR, (*found)->reg, r);
                reg.free(r);
                if (r == 0) InstEmitter::emit(result, runtime::Opcode::GetNull, uint8_t{0});
            }
        } else {
            if (r == 0) {
                r = *reg.alloc();
                InstEmitter::emit(result, runtime::Opcode::MovRR, r, uint8_t{0});
                InstEmitter::emit(result, runtime::Opcode::GetNull, uint8_t{0});
            }
            vals[n->name] = Val(r, true);
        }
        break;
    }

    case mir::MirNodeKind::Assign: {
        const auto n = reinterpret_cast<mir::MirAssign*>(node);
        const auto r = asm_mir_expr(result, n->expr.get());

        const auto v_opt = find_var(n->name);
        if (!v_opt) {
            const auto var_idx = alloc_local();
            vals[n->name] = Val(var_idx);
            InstEmitter::emit(result, runtime::Opcode::LSet, r, var_idx);
        } else {
            const auto& v = *v_opt;
            InstEmitter::emit(result, runtime::Opcode::LSet, r, v->var);
        }
        reg.free(r);
        if (r == 0) InstEmitter::emit(result, runtime::Opcode::GetNull, uint8_t{0});
        break;
    }

    case mir::MirNodeKind::PathStore: {
        const auto& n = *static_cast<mir::MirPathStore*>(node);
        const auto root = find_var(n.root);
        if (!root || (*root)->kind != Val::Kind::Var) {
            throw_error(ErrorType::Generate, "array path root is not a local variable", 0, 0);
            break;
        }
        const auto root_local = (*root)->var;
        if (n.indices.size() > UINT8_MAX) {
            throw_error(ErrorType::Generate, "too many array path indices", 0, 0);
            break;
        }
        const auto first_local = next_local_var;
        const auto value_reg = asm_mir_expr(result, n.value.get());
        const auto value_local = alloc_local();
        InstEmitter::emit(result, runtime::Opcode::LSet, value_reg, value_local);
        reg.free(value_reg);
        const auto staged = stage_values(result, n.indices);
        InstEmitter::emit(result, runtime::Opcode::LGet, uint8_t{0}, value_local);
        InstEmitter::emit(result, runtime::Opcode::PathStore, root_local,
                          static_cast<uint8_t>(n.indices.size()), uint8_t{0});
        InstEmitter::emit(result, runtime::Opcode::GetNull, uint8_t{0});
        InstEmitter::emit(result, runtime::Opcode::LSet, uint8_t{0}, value_local);
        finish_values(result, staged);
        next_local_var = first_local;
        break;
    }

    case mir::MirNodeKind::Expr: {
        const auto n = reinterpret_cast<mir::MirExprNode*>(node);
        const auto r = asm_mir_expr(result, n->expr.get());
        if (r != 0) {
            reg.free(r);
        }
        break;
    }

    case mir::MirNodeKind::Func: {
        const auto n = reinterpret_cast<mir::MirFuncDefine*>(node);
        auto func_code = asm_func(n);
        break;
    }
    case mir::MirNodeKind::NativeFunc:
        break;
    }
}


std::vector<uint8_t> Assembler::asm_func(mir::MirFuncDefine* def) {
    vals.clear();
    reg = RegAllocator{};
    label_positions.clear();
    pending_fixups.clear();
    next_local_var = 0;

    InstEmitter::InstSeq insts;
    insts.reserve(128);

    if (def->params.size() > UINT8_MAX) {
        throw_error(ErrorType::Generate, "too many function parameters", 0, 0);
        return {};
    }
    for (const auto& param : def->params) {
        vals[param] = Val(alloc_local());
    }
    const auto* signature = static_cast<const FunctionType*>(def->signature.get());
    for (size_t i = 0; i < signature->params_ty.size(); ++i) {
        InstEmitter::emit(insts, runtime::Opcode::LGet, uint8_t{0}, static_cast<uint8_t>(i));
        InstEmitter::emit(insts, runtime::Opcode::CheckContract, uint8_t{0},
            write_cp_contract(signature->params_ty[i].get()));
    }

    for (auto& n : def->body) {
        asm_mir_node(insts, n.get());
        if (errd) return {};
    }

    std::vector<uint8_t> code;
    code.reserve((insts.size() + 1) * 4);
    const auto terminal = write_instructions(code, insts);
    if (terminal != runtime::Opcode::Ret && terminal != runtime::Opcode::Raise)
        code.insert(code.end(), {static_cast<uint8_t>(runtime::Opcode::Ret), 0, 0, 0});

    resolve_fixups(code);

    return code;
}


void Assembler::resolve_fixups(std::vector<uint8_t>& code) noexcept {
    for (auto&[inst_pos, op, label] : pending_fixups) {
        const auto it = label_positions.find(label);
        if (it == label_positions.end()) continue;

        const auto target = static_cast<int64_t>(it->second);
        const auto origin = static_cast<int64_t>(inst_pos);
        const auto offset = static_cast<int16_t>(target - origin);

        switch (op) {
        case runtime::Opcode::Goto:
            // offset at bytes 1-2
            code[inst_pos + 1] = static_cast<uint8_t>(offset & 0xFF);
            code[inst_pos + 2] = static_cast<uint8_t>((offset >> 8) & 0xFF);
            break;
        case runtime::Opcode::IfTrue:
        case runtime::Opcode::IfFalse:
        case runtime::Opcode::CountNext:
            // offset at bytes 2-3 (byte 1 is the register)
            code[inst_pos + 2] = static_cast<uint8_t>(offset & 0xFF);
            code[inst_pos + 3] = static_cast<uint8_t>((offset >> 8) & 0xFF);
            break;
        default:
            break;
        }
    }
}

std::shared_ptr<ModuleType> Assembler::get_module_type(const size_t idx) noexcept {
    for (auto &[i, t]: imports | std::views::values) {
        if (i == idx) return t;
    }
    return nullptr;
}


std::vector<uint8_t> Assembler::asm_module(mir::MirModule* mod) {
    std::vector<uint8_t> result;
    result.reserve(512);

    write_u32(result, LMX_MAGIC_NUM);
    write_u32(result, LMX_VERSION);

    struct CompiledFunc {
        std::string name;
        uint8_t arity;
        uint16_t callable_contract;
        std::vector<uint8_t> code;
    };
    std::vector<CompiledFunc> compiled_funcs;

    struct EncodeNativeFunc {
        std::string name;
        std::vector<runtime::NativeAbiKind> arg_ty;
        runtime::NativeAbiKind ret_ty;
        std::vector<uint16_t> contracts;
    };
    static auto encoder_native = [](EncodeNativeFunc& n) -> std::vector<uint8_t> {
        std::vector<uint8_t> n_re;

        n_re.insert(n_re.end(), n.name.begin(), n.name.end());
        n_re.push_back(0);
        n_re.push_back(static_cast<uint8_t>(n.arg_ty.size()));
        for (const auto kind : n.arg_ty) n_re.push_back(static_cast<uint8_t>(kind));
        n_re.push_back(static_cast<uint8_t>(n.ret_ty));
        for (const auto index : n.contracts) {
            n_re.push_back(static_cast<uint8_t>(index));
            n_re.push_back(static_cast<uint8_t>(index >> 8));
        }
        return n_re;
    };
    std::vector<EncodeNativeFunc> encode_native_funcs;

    funcs.clear();
    native_funcs.clear();
    cp.clear();
    imports.clear();
    contracts.clear();
    native_contracts.clear();
    contract_declarations.clear();
    for (const auto& declaration : mod->contract_declarations)
        contract_declarations.emplace(declaration->qualified_name, declaration);
    cp_cnt = 0;
    size_t native_func_idx = 0;
    size_t func_idx = 0;
    std::vector<std::shared_ptr<mir::MirNode>> top_level_nodes;


    for (auto& [name, ty] : mod->imports) {
        const auto idx = imports.size();
        imports[name] = {idx, ty};
    }

    for (auto& node : mod->nodes) {
        if (node->kind == mir::MirNodeKind::Func) {
            const auto* f = reinterpret_cast<mir::MirFuncDefine*>(node.get());
            funcs[f->name] = func_idx++;
            compiled_funcs.push_back({.name = f->name,
                .arity = static_cast<uint8_t>(f->params.size()),
                .callable_contract = write_cp_contract(f->signature.get()),
                .code = std::vector<uint8_t>{}});
        } else if (node->kind == mir::MirNodeKind::NativeFunc) {
            const auto* f = reinterpret_cast<mir::MirNativeFuncDefine*>(node.get());
            native_funcs[f->name] = native_func_idx++;
            EncodeNativeFunc encoded{.name = f->symbol, .arg_ty = f->params,
                .ret_ty = f->ret_ty, .contracts = {}};
            for (size_t i = 0; i < f->params.size(); ++i)
                encoded.contracts.push_back(write_cp_contract(
                    i < f->param_contracts.size() ? f->param_contracts[i].get() : nullptr, true));
            encoded.contracts.push_back(write_cp_contract(f->return_contract.get(), true));
            encode_native_funcs.push_back(std::move(encoded));
        }
        else {
            top_level_nodes.push_back(node);
        }
        if (errd) return {};
    }

    vals.clear();
    reg = RegAllocator{};
    label_positions.clear();
    pending_fixups.clear();
    next_local_var = 0;

    InstEmitter::InstSeq entry_insts;
    for (auto& n : top_level_nodes) {
        asm_mir_node(entry_insts, n.get());
        if (errd) return {};
    }
    std::vector<uint8_t> entry_code;
    entry_code.reserve((entry_insts.size() + 1) * 4);
    if (write_instructions(entry_code, entry_insts) != runtime::Opcode::Ret)
        entry_code.insert(entry_code.end(), {static_cast<uint8_t>(runtime::Opcode::Halt), 0, 0, 0});
    resolve_fixups(entry_code);

    for (auto&[name, arity, callable_contract, code] : compiled_funcs) {
        for (auto& node : mod->nodes) {
            if (node->kind == mir::MirNodeKind::Func) {
                if (auto* f = reinterpret_cast<mir::MirFuncDefine*>(node.get());
                    f->name == name) {

                    auto func_code = asm_func(f);
                    if (errd) return {};
                    code = std::move(func_code);
                    break;
                }
            }
        }
    }

    std::vector<uint8_t> func_section;
    for (auto&[name, arity, callable_contract, code] : compiled_funcs) {
        const auto func_len = static_cast<uint32_t>(code.size());
        func_section.push_back(static_cast<uint8_t>(func_len & 0xFF));
        func_section.push_back(static_cast<uint8_t>((func_len >> 8) & 0xFF));
        func_section.push_back(static_cast<uint8_t>((func_len >> 16) & 0xFF));
        func_section.push_back(static_cast<uint8_t>((func_len >> 24) & 0xFF));
        func_section.push_back(arity);
        func_section.push_back(static_cast<uint8_t>(callable_contract));
        func_section.push_back(static_cast<uint8_t>(callable_contract >> 8));
        func_section.insert(func_section.end(), code.begin(), code.end());
    }

    write_u64(result, func_section.size());
    result.insert(result.end(), func_section.begin(), func_section.end());


    write_u64(result, cp.size());
    result.insert(result.end(), cp.begin(), cp.end());


    std::vector<uint8_t> native_decls;
    for (auto& n : encode_native_funcs) {
        auto data = encoder_native(n);
        native_decls.insert(native_decls.end(), data.begin(), data.end());
    }

    write_u64(result, native_decls.size() + mod->lib_name.size() + 1);
    if (!mod->lib_name.empty()) {
        result.insert(result.end(), mod->lib_name.begin(), mod->lib_name.end());
    }
    result.push_back(0);
    result.insert(result.end(), native_decls.begin(), native_decls.end());


    std::vector<uint8_t> import_data;
    for (auto &ty: mod->imports | std::views::values) {
        const std::string& out_path = ty->load_path;
        import_data.insert(import_data.end(), out_path.begin(), out_path.end());
        import_data.push_back(0);
    }
    write_u64(result, import_data.size());
    result.insert(result.end(), import_data.begin(), import_data.end());


    write_u64(result, entry_code.size());
    result.insert(result.end(), entry_code.begin(), entry_code.end());
    result.shrink_to_fit();
    return result;
}

}
