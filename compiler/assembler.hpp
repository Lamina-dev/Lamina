
#pragma once
#include <bitset>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "mir/mir.hpp"
#include "../runtime/opcode.hpp"
#include "../runtime/vm.hpp"

namespace lmx {

class InstEmitter {
public:
    struct InstWord {
        uint8_t bytes[4];
    };
    using InstSeq = std::vector<InstWord>;
    static void emit(InstSeq& s, runtime::Opcode::Opcode op, uint8_t  a, uint8_t  b, uint8_t c) noexcept;
    static void emit(InstSeq& s, runtime::Opcode::Opcode op, uint8_t  a, uint8_t  b) noexcept;
    static void emit(InstSeq& s, runtime::Opcode::Opcode op, uint16_t a, uint8_t  b) noexcept;
    static void emit(InstSeq& s, runtime::Opcode::Opcode op, uint8_t  a, uint16_t b) noexcept;
    static void emit(InstSeq& s, runtime::Opcode::Opcode op, uint8_t  a) noexcept;
    static void emit(InstSeq& s, runtime::Opcode::Opcode op) noexcept;

    static bool inst_is_ret_reg(runtime::Opcode::Opcode op) noexcept;
    static bool inst_is_call(runtime::Opcode::Opcode op) noexcept;
};


class RegAllocator {
    static constexpr size_t COMMON_REG_COUNT = static_cast<size_t>(LMX_VM_REG_COUNT) - 1;
    std::bitset<COMMON_REG_COUNT> regs;
public:
    InstEmitter::InstSeq* insts = nullptr;
    std::optional<uint8_t> alloc() noexcept;
    void free(uint8_t reg);
    std::vector<uint8_t> get_all_using() noexcept;
};

struct PendingFixup {
    size_t inst_pos;
    runtime::Opcode::Opcode op;
    std::string label;
};

class Assembler {
public:
    size_t counter{0};
    struct Val {
        enum class Kind { Var, Reg};
        Kind kind;
        bool is_tmp;
        union {
            uint8_t reg;
            uint8_t var;
        };
        Val() noexcept : kind(Kind::Reg), is_tmp(false), reg(0) {}
        explicit Val(uint8_t reg, bool is_tmp) noexcept;
        explicit Val(uint8_t var) noexcept;
    };
    struct GlobalVar {
        uint16_t idx;
    };

    std::unordered_map<std::string, Val> vals;
    std::unordered_map<std::string, size_t> funcs; // func name -> index
    std::unordered_map<std::string, size_t> native_funcs; // ^
    std::unordered_map<std::string, std::pair<size_t, std::shared_ptr<ModuleType>>> imports;      // name -> index, ty
    std::unordered_map<std::string, std::shared_ptr<TypeDeclNode>> contract_declarations;
    std::unordered_map<const Type*, uint16_t> contracts;
    std::unordered_map<const Type*, uint16_t> native_contracts;
    RegAllocator reg;

    std::vector<uint8_t> cp;
    uint16_t cp_cnt{0};
    uint16_t write_cp_str(uint32_t len, const std::string& str);
    uint16_t write_cp_number(const std::string& text, runtime::ConstantId kind);
    uint16_t write_cp_native_arguments(const std::vector<runtime::NativeAbiKind>& kinds);
    uint16_t write_cp_contract(const Type* type, bool native_scalar = false);
    uint16_t write_cp_conversion(const Type* source, const Type* target);
    uint16_t write_cp_adt_constructor(const std::string& type_name,
                                      const std::string& constructor,
                                      uint8_t field_count);
    uint16_t write_cp_arr(uint8_t elem_tag, const std::vector<std::vector<uint8_t>>& elems);

    std::optional<Val*> find_var(const std::string& name) noexcept;

    static void write_u32(std::vector<uint8_t>& buf, uint32_t value) noexcept;
    static void write_u64(std::vector<uint8_t>& buf, uint64_t value) noexcept;
    static void write_n(std::vector<uint8_t>& buf, const uint8_t* src, size_t n) noexcept;

    std::vector<uint8_t> asm_module(mir::MirModule* mod);

    std::unordered_map<std::string, size_t> label_positions;
    std::vector<PendingFixup> pending_fixups;
    size_t next_local_var = 0;
    struct StagedValues {
        size_t first_local;
        size_t count;
        std::vector<uint8_t> saved_regs;
    };
    uint8_t alloc_local() noexcept;
    StagedValues stage_values(InstEmitter::InstSeq& insts,
                              const std::vector<std::shared_ptr<mir::MirExpr>>& values);
    void finish_values(InstEmitter::InstSeq& insts, const StagedValues& staged,
                       uint8_t result = 0) noexcept;
    void check_contracts(InstEmitter::InstSeq& insts,
                         const std::vector<std::shared_ptr<Type>>& contracts,
                         size_t count);

    std::vector<uint8_t> asm_func(mir::MirFuncDefine* def);
    uint8_t asm_mir_expr(InstEmitter::InstSeq& result, mir::MirExpr* node);
    void asm_mir_node(InstEmitter::InstSeq& result, mir::MirNode* node);
    void resolve_fixups(std::vector<uint8_t>& code) noexcept;

    std::shared_ptr<ModuleType> get_module_type(size_t idx) noexcept;

};

}
