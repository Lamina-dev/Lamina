
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "../ast/ast.hpp"
#include "../../runtime/opcode.hpp"
#include "../../runtime/object/code_module.hpp"

namespace lmx::runtime::Opcode {
enum Opcode : uint8_t;
}

namespace lmx::mir {

enum class MirNodeKind {
    TempAssign, Assign, PathStore, Label, Expr, Func, NativeFunc
};
struct MirNode {
    MirNodeKind kind;

    explicit MirNode(MirNodeKind kind) noexcept;
};
enum class MirExprKind {
    Ref, Literal, Operate, Array, Tuple
};
struct MirExpr {
    MirExprKind kind;
    explicit MirExpr(MirExprKind kind) noexcept;
};
enum class MirLiteralKind {
    Integer, Float, ExactRecord, MathRecord, String, Boolean, Null, Equivalence,
};

struct MirLiteralExpr : MirExpr {
    MirLiteralKind literal_kind;
    std::string data;

    explicit MirLiteralExpr(MirLiteralKind kind, std::string data) noexcept;
};

/*
 * 数组构造。is_constant 为 true 表示元素均为可入池字面量
 * (Int/Frac/Str)，汇编时可整体编码进常量池；否则用
 * NewArray + ArrStore 指令逐元素构造。
 */
struct MirArrayExpr : MirExpr {
    bool is_constant;
    std::vector<std::shared_ptr<MirExpr>> elements;

    explicit MirArrayExpr(bool is_constant, std::vector<std::shared_ptr<MirExpr>> elements) noexcept;
};

struct MirTupleExpr : MirExpr {
    bool is_constant;
    std::vector<std::shared_ptr<MirExpr>> elements;

    explicit MirTupleExpr(const bool is_constant, std::vector<std::shared_ptr<MirExpr>> elements) noexcept
        : MirExpr(MirExprKind::Tuple), is_constant(is_constant), elements(std::move(elements)) {}
};

struct MirRefExpr : MirExpr {
    explicit MirRefExpr(std::string name, bool is_temp) noexcept;
    bool is_temp;
    std::string name;
};
struct MirLabel : MirNode {
    std::string name;
    explicit MirLabel(std::string name) noexcept;
};
struct MirFuncDefine : MirNode {
    std::string name;
    std::vector<std::string> params;
    std::vector<std::shared_ptr<MirNode>> body;
    std::shared_ptr<Type> signature;

    explicit MirFuncDefine(std::string name, std::vector<std::string> params,
        std::vector<std::shared_ptr<MirNode>> body, std::shared_ptr<Type> signature) noexcept;
};

struct MirNativeFuncDefine : MirNode {
    std::string name;
    std::string symbol;
    std::vector<runtime::NativeAbiKind> params;
    runtime::NativeAbiKind ret_ty;
    std::vector<std::shared_ptr<Type>> param_contracts;
    std::shared_ptr<Type> return_contract;

    explicit MirNativeFuncDefine(std::string name, std::string symbol,
        std::vector<runtime::NativeAbiKind> params, runtime::NativeAbiKind ret_ty,
        std::vector<std::shared_ptr<Type>> param_contracts = {},
        std::shared_ptr<Type> return_contract = {}) noexcept;
};

struct MirTempAssign : MirNode {
    std::string name;
    std::shared_ptr<MirExpr> expr;
    explicit MirTempAssign(std::string name, std::shared_ptr<MirExpr> expr) noexcept;
};

struct MirExprNode : MirNode {
    std::shared_ptr<MirExpr> expr;
    explicit MirExprNode(std::shared_ptr<MirExpr> expr) noexcept;
};
enum class MirOperateKind {
    Normal, RetVoid,
};

struct MirOperateExpr : MirExpr {
    runtime::Opcode::Opcode opcode;
    MirOperateKind operate_kind;

    explicit MirOperateExpr(runtime::Opcode::Opcode opcode, MirOperateKind kind = MirOperateKind::Normal) noexcept;
};

struct MirNopExpr : MirOperateExpr {
    explicit MirNopExpr() noexcept;
};

struct MirNewExpr : MirOperateExpr {
    std::shared_ptr<MirExpr> expr;
    explicit MirNewExpr(std::shared_ptr<MirExpr> expr) noexcept;
};

struct MirHaltExpr : MirOperateExpr {
    explicit MirHaltExpr() noexcept;
};

struct MirBinaryExpr : MirOperateExpr {
    std::shared_ptr<MirExpr> lhs, rhs;
    MirBinaryExpr(runtime::Opcode::Opcode opcode, std::shared_ptr<MirExpr> lhs,
                  std::shared_ptr<MirExpr> rhs) noexcept;
};
struct MirUnaryExpr : MirOperateExpr {
    std::shared_ptr<MirExpr> expr;
    uint8_t parameter;
    MirUnaryExpr(runtime::Opcode::Opcode opcode, std::shared_ptr<MirExpr> expr,
                 uint8_t parameter = 0) noexcept;
};
struct MirCheckContractExpr : MirOperateExpr {
    std::shared_ptr<MirExpr> expr;
    std::shared_ptr<Type> type;
    MirCheckContractExpr(std::shared_ptr<MirExpr> expr, std::shared_ptr<Type> type) noexcept;
};
struct MirDeclareTypeExpr : MirCheckContractExpr {
    MirDeclareTypeExpr(std::shared_ptr<MirExpr> expr, std::shared_ptr<Type> type) noexcept;
};
struct MirConvertNumericExpr : MirOperateExpr {
    std::shared_ptr<MirExpr> expr;
    std::shared_ptr<Type> source, target;
    MirConvertNumericExpr(std::shared_ptr<MirExpr> expr, std::shared_ptr<Type> source,
                          std::shared_ptr<Type> target) noexcept;
};
struct MirCountNextExpr : MirOperateExpr {
    std::string counter;
    std::string label;
    MirCountNextExpr(std::string counter, std::string label) noexcept;
};
struct MirCallExpr : MirOperateExpr {
    std::shared_ptr<MirRefExpr> func;
    std::vector<std::shared_ptr<MirRefExpr>> args;
    std::vector<runtime::NativeAbiKind> argument_kinds;
    explicit MirCallExpr(std::shared_ptr<MirRefExpr> func,
        std::vector<std::shared_ptr<MirRefExpr>> args, bool variadic = false,
        std::vector<runtime::NativeAbiKind> argument_kinds = {}) noexcept;
};
struct MirCallFastExpr : MirOperateExpr {
    std::string name;
    std::vector<std::shared_ptr<MirRefExpr>> args;
    explicit MirCallFastExpr(std::string name, std::vector<std::shared_ptr<MirRefExpr>> args) noexcept;
};

struct MirCCallExpr : MirOperateExpr {
    std::string name;
    std::vector<std::shared_ptr<MirRefExpr>> args;
    explicit MirCCallExpr(std::string name, std::vector<std::shared_ptr<MirRefExpr>> args) noexcept;
};
struct MirRetExpr : MirOperateExpr {
    std::shared_ptr<MirExpr> value;
    explicit MirRetExpr(std::shared_ptr<MirExpr> value) noexcept;
};
struct MirRetVoidExpr : MirOperateExpr {
    explicit MirRetVoidExpr() noexcept;
};
struct MirRaiseExpr : MirOperateExpr {
    std::shared_ptr<MirExpr> value;
    explicit MirRaiseExpr(std::shared_ptr<MirExpr> value) noexcept;
};
struct MirGotoExpr : MirOperateExpr {
    std::string label;
    explicit MirGotoExpr(std::string label) noexcept;
};
struct MirIfTrueExpr : MirOperateExpr {
    std::shared_ptr<MirExpr> cond;
    std::string label;
    explicit MirIfTrueExpr(std::shared_ptr<MirExpr> cond, std::string label) noexcept;
};
struct MirIfFalseExpr : MirOperateExpr {
    std::shared_ptr<MirExpr> cond;
    std::string label;
    explicit MirIfFalseExpr(std::shared_ptr<MirExpr> cond, std::string label) noexcept;
};

struct MirAssign : MirNode {
    std::string name;
    std::shared_ptr<MirExpr> expr;
    explicit MirAssign(std::string name, std::shared_ptr<MirExpr> expr) noexcept;
};
struct MirArrLoadExpr : MirOperateExpr {
    std::shared_ptr<MirExpr> target;
    std::shared_ptr<MirExpr> index;
    explicit MirArrLoadExpr(std::shared_ptr<MirExpr> target, std::shared_ptr<MirExpr> index) noexcept;
};
struct MirTupleGetExpr : MirOperateExpr {
    std::shared_ptr<MirExpr> target;
    uint8_t index;
    explicit MirTupleGetExpr(std::shared_ptr<MirExpr> target, uint8_t index) noexcept;
};
struct MirPathStore : MirNode {
    std::string root;
    std::vector<std::shared_ptr<MirExpr>> indices;
    std::shared_ptr<MirExpr> value;
    explicit MirPathStore(std::string root, std::vector<std::shared_ptr<MirExpr>> indices,
                          std::shared_ptr<MirExpr> value) noexcept;
};
struct MirGetModuleExpr : MirOperateExpr {
    std::string name;
    explicit MirGetModuleExpr(std::string name) noexcept;
};
struct MirGetModuleAttrExpr : MirOperateExpr {
    std::shared_ptr<MirRefExpr> mod;
    std::string mod_name;
    std::string name;
    explicit MirGetModuleAttrExpr(std::shared_ptr<MirRefExpr> mod, std::string mod_name,
                                  std::string name, bool native = false) noexcept
        : MirOperateExpr(native ? runtime::Opcode::GetModuleNativeAttr : runtime::Opcode::GetModuleAttr),
          mod(std::move(mod)), mod_name(std::move(mod_name)), name(std::move(name)) {}
};

struct MirAdtNewExpr : MirOperateExpr {
    std::string type_name;
    std::string constructor;
    std::vector<std::shared_ptr<MirRefExpr>> fields;
    std::vector<std::shared_ptr<Type>> argument_contracts;
    MirAdtNewExpr(std::string type_name, std::string constructor,
                  std::vector<std::shared_ptr<MirRefExpr>> fields,
                  std::vector<std::shared_ptr<Type>> argument_contracts = {}) noexcept;
};

struct MirAdtIsExpr : MirOperateExpr {
    std::shared_ptr<MirExpr> value;
    std::string type_name;
    std::string constructor;
    MirAdtIsExpr(std::shared_ptr<MirExpr> value,
                 std::string type_name,
                 std::string constructor) noexcept;
};

struct MirAdtGetExpr : MirOperateExpr {
    std::shared_ptr<MirExpr> value;
    uint8_t index;
    MirAdtGetExpr(std::shared_ptr<MirExpr> value, uint8_t index) noexcept;
};

struct MirLiteralNewExpr : MirOperateExpr {
    LiteralPayloadNode::Kind literal_kind;
    std::vector<std::shared_ptr<MirRefExpr>> elements;
    bool lower_closed;
    bool upper_closed;
    bool generic_set;
    MirLiteralNewExpr(LiteralPayloadNode::Kind literal_kind,
                      std::vector<std::shared_ptr<MirRefExpr>> elements,
                      bool lower_closed = false,
                      bool upper_closed = false,
                      bool generic_set = false) noexcept;
};

struct MirContainsExpr : MirOperateExpr {
    std::shared_ptr<MirExpr> element;
    std::shared_ptr<MirExpr> container;
    MirContainsExpr(std::shared_ptr<MirExpr> element,
                    std::shared_ptr<MirExpr> container,
                    bool negate) noexcept;
};

struct MirModule {
    std::string lib_name{};
    std::vector<std::shared_ptr<MirNode>> nodes;
    std::vector<std::shared_ptr<TypeDeclNode>> contract_declarations;
    std::unordered_map<std::string, std::shared_ptr<ModuleType>> imports;
};
}
