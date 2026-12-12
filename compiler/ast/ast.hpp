
#pragma once

#include "../../runtime/object/value.hpp"
#include "../../runtime/numeric.hpp"
#include "unit.hpp"

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lmx {
struct Type;
struct NativeFuncDeclNode;
enum class MathShape { None, Scalar, Relation };
struct TypeDeclNode;

namespace hir {
struct Scope {
    struct Var {
        std::string name;
        std::shared_ptr<Type> type;
        bool is_mut;
        std::string symbol;
        bool is_export{true};
        runtime::NumericConstraint proven_constraint{runtime::NumericConstraint::Any};
        MathShape shape{MathShape::None};
        std::optional<lmcas::Expression> constant_value{};
        std::optional<size_t> callable_arity{};
    };
    enum class ScopeType {
        Function, Block, Loop
    };
    ScopeType scope{ScopeType::Function};
    std::string name;
    std::vector<Var> vars;
    std::shared_ptr<Type> return_type;

    explicit Scope(std::string name) noexcept;
    explicit Scope(ScopeType scope) noexcept;
    explicit Scope() = default;



};
}


enum class ASTKind {
    ExprStmt,
    Literal,
    Identifier,
    Unary,
    Binary,
    Return,
    Block,
    Exprs,
    SuffixParen,
    SuffixBracket,
    ParamsDeclNode,
    FuncImpl, TailReturn, IfExpr, VarDecl, BreakStmt,
    AssignStmt, AsExpr, DotExpr,
    NativeFuncDecl,
    NativeFuncCall,
    LoopStmt,
    ContinueStmt,
    ImportStmt,
    SymDecl,
    PipeExpr,
    LiteralPayload,
    TypeDecl,
    MatchExpr,
    ArrayLiteral,
    TupleLiteral,
    TupleGetExpr,
    UnitAnnotated,
    UnitDecl,
    Checked, Converted, EquivalenceLiteral,
};

enum class TypeKind {
    Basic, Array, Named, Unknown, Never, String, Function, None, NativeFunction,
    Module, AdtConstructor, Nullable, Tuple, Numeric, Equivalence, ErasedValue
};
struct Type {
    TypeKind kind;

protected:
    explicit Type(const TypeKind kind) noexcept : kind(kind) {
    }

public:
    virtual ~Type();

    [[nodiscard]] virtual bool equals(Type *other) const noexcept = 0;

    static bool is_null_type(const Type* kind) noexcept {
        return !kind || kind->kind == TypeKind::Unknown;
    }

    static std::string to_string(const Type* kind) noexcept;
};

struct ModuleType : Type {
    friend class TypePool;

    std::string target_path;
    std::string load_path;
    std::string binding_name;
    std::vector<hir::Scope::Var> exports;
    std::vector<std::string> function_slots;
    std::vector<std::string> native_slots;
    std::vector<std::shared_ptr<TypeDeclNode>> adt_exports;
    std::vector<std::shared_ptr<TypeDeclNode>> contract_declarations;
    std::vector<std::pair<std::string, UnitDefinition>> unit_exports;
    explicit ModuleType(std::string target_path,
                        std::string load_path,
                        std::string binding_name,
                        std::vector<hir::Scope::Var> exports,
                        std::vector<std::string> function_slots = {},
                        std::vector<std::shared_ptr<TypeDeclNode>> adt_exports = {},
                        std::vector<std::pair<std::string, UnitDefinition>> unit_exports = {}) noexcept
    : Type(TypeKind::Module), target_path(std::move(target_path)), load_path(std::move(load_path)),
      binding_name(std::move(binding_name)), exports(std::move(exports)),
      function_slots(std::move(function_slots)),
      adt_exports(std::move(adt_exports)), unit_exports(std::move(unit_exports)) {}

public:
    bool equals(Type *other) const noexcept override;

    std::optional<hir::Scope::Var*> find_var(const std::string& n) noexcept {
        for (auto& var : exports) {
            if (var.name == n) return &var;
        }
        return std::nullopt;
    }
    [[nodiscard]] std::optional<size_t> find_func_idx(const std::string& symbol) const noexcept {
        for (size_t i = 0; i < function_slots.size(); ++i) {
            if (function_slots[i] == symbol) return i;
        }
        return std::nullopt;
    }
    [[nodiscard]] std::optional<size_t> find_native_idx(const std::string& symbol) const noexcept {
        for (size_t i = 0; i < native_slots.size(); ++i) {
            if (native_slots[i] == symbol) return i;
        }
        return std::nullopt;
    }
};

struct TupleType : Type {
    friend class TypePool;
    bool equals(Type *other) const noexcept override {
        if (is_null_type(other)) return false;
        if (this == other) return true;
        if (other->kind != this->kind) return false;
        const auto* o = reinterpret_cast<TupleType*>(other);
        if (tys.size() != o->tys.size()) return false;

        for (size_t i = 0; i < tys.size(); i++) {
            if (!tys[i]->equals(o->tys[i].get())) return false;
        }
        return true;
    }

    std::vector<std::shared_ptr<Type>> tys;

private:
    explicit TupleType(decltype(tys) tys) noexcept : Type(TypeKind::Tuple), tys(std::move(tys)) {}
};
struct UnknownType : Type {
    friend class TypePool;
private:
    explicit UnknownType() : Type(TypeKind::Unknown) {}

public:
    bool equals(Type *other) const noexcept override;
};
struct ErasedValueType : Type {
    friend class TypePool;
private:
    explicit ErasedValueType() : Type(TypeKind::ErasedValue) {}

public:
    bool equals(Type *other) const noexcept override;
};
struct NeverType : Type {
    friend class TypePool;
private:
    explicit NeverType() : Type(TypeKind::Never) {}

public:
    bool equals(Type *other) const noexcept override;
};
struct NoneType : Type {
    friend class TypePool;
private:
    explicit NoneType() : Type(TypeKind::None) {}

public:
    bool equals(Type *other) const noexcept override;
};

struct BasicType : Type {
    friend class TypePool;

    runtime::ValueKind type;
private:
    explicit BasicType(const runtime::ValueKind type) noexcept : Type(TypeKind::Basic), type(type) {
    }

public:
    ~BasicType() override;

    bool equals(Type *other) const noexcept override;
};

struct NumericType : Type {
    friend class TypePool;
    runtime::NumericConstraint constraint;
    UnitSpec syntax;
    UnitDefinition unit;
    bool has_unit{false};
    bool resolved{true};

private:
    explicit NumericType(runtime::NumericConstraint constraint) noexcept
        : Type(TypeKind::Numeric), constraint(constraint) {}
    NumericType(UnitSpec syntax, runtime::NumericConstraint constraint) noexcept
        : Type(TypeKind::Numeric), constraint(constraint), syntax(std::move(syntax)),
          has_unit(true), resolved(false) {}
    NumericType(UnitDefinition unit, runtime::NumericConstraint constraint) noexcept
        : Type(TypeKind::Numeric), constraint(constraint), unit(std::move(unit)), has_unit(true) {}

public:
    bool equals(Type* other) const noexcept override;
};

struct EquivalenceType : Type {
    EquivalenceType() noexcept : Type(TypeKind::Equivalence) {}
    bool equals(Type* other) const noexcept override {
        return other && other->kind == TypeKind::Equivalence;
    }
};

struct StringType : Type {
    friend class TypePool;
private:
    explicit StringType() noexcept : Type(TypeKind::String) {}

public:
    bool equals(Type *other) const noexcept override;
};
struct FunctionType : Type {
    friend class TypePool;

    std::vector<std::shared_ptr<Type>> params_ty;
    std::vector<std::string> parameter_names;
    std::shared_ptr<Type> ret_ty;
    bool dynamic_arity{false};
private:
    explicit FunctionType(std::vector<std::shared_ptr<Type>> params_ty, std::shared_ptr<Type> ret_ty,
                          bool dynamic_arity, std::vector<std::string> parameter_names) noexcept;
public:
    bool equals(Type *other) const noexcept override;
};
enum class KernelNativeTask { None, Constant, SymbolicFunction };

struct NativeFunctionType : Type {
    friend class TypePool;

    std::vector<std::shared_ptr<Type>> params_ty;
    std::vector<std::string> parameter_names;
    std::shared_ptr<Type> ret_ty;
    std::string name;
    KernelNativeTask kernel_task;
private:
    explicit NativeFunctionType(std::vector<std::shared_ptr<Type>> params_ty,
        std::shared_ptr<Type> ret_ty, std::string name, std::vector<std::string> parameter_names,
        KernelNativeTask kernel_task) noexcept;
public:
    bool equals(Type *other) const noexcept override;

    [[nodiscard]] bool have_va_list() const noexcept;
};
struct NamedType : Type {
    std::string name;
    std::vector<std::shared_ptr<Type>> args;

    explicit NamedType(std::string name, std::vector<std::shared_ptr<Type>> args = {}) noexcept
        : Type(TypeKind::Named), name(std::move(name)), args(std::move(args)) {
    }

    bool equals(Type *other) const noexcept override;
};

struct NullableType : Type {
    std::shared_ptr<Type> value_type;

    explicit NullableType(std::shared_ptr<Type> value_type) noexcept
        : Type(TypeKind::Nullable), value_type(std::move(value_type)) {}

    bool equals(Type *other) const noexcept override;
};
struct AdtConstructorType : Type {
    std::string type_name;
    std::string constructor;
    std::vector<std::string> type_params;
    std::vector<std::shared_ptr<Type>> fields;

    AdtConstructorType(std::string type_name,
                       std::string constructor,
                       std::vector<std::string> type_params,
                       std::vector<std::shared_ptr<Type>> fields) noexcept;
    bool equals(Type *other) const noexcept override;
};

struct ArrayType : Type {
    friend class TypePool;

    std::shared_ptr<Type> type;
private:
    explicit ArrayType(const std::shared_ptr<Type> &type)
        : Type(TypeKind::Array), type(type) {}

public:
    ~ArrayType() override;

    bool equals(Type *other) const noexcept override;
};

[[nodiscard]] bool numeric_conversion_required(const Type* source, const Type* target) noexcept;

struct ASTNode {
    virtual ~ASTNode() = default;

    ASTKind kind;
    size_t line, col;
    std::allocator<ASTKind> a;

    explicit ASTNode(ASTKind kind, size_t line, size_t col) noexcept;
};
struct ExprNode : ASTNode {
    std::shared_ptr<Type> type;
    std::shared_ptr<Type> declared_type;
    using MathShape = lmx::MathShape;
    runtime::NumericConstraint proven_constraint{runtime::NumericConstraint::Any};
    MathShape shape{MathShape::None};
    std::optional<lmcas::Expression> constant_value;
    std::optional<size_t> callable_arity;
    explicit ExprNode(ASTKind kind, size_t line, size_t col) noexcept;

    [[nodiscard]] LMX_INLINE bool have_ret_value() const noexcept {
        return !Type::is_null_type(type.get()) && type->kind != TypeKind::None;
    }

    /*
     * 该表达式能否直接编码进常量池。
     * 字面量返回 true，布尔字面量因常量池没有对应 Tag 返回 false。
     */
    [[nodiscard]] virtual bool is_constant() const noexcept { return constant_value.has_value(); }
};

[[nodiscard]] bool static_module_reference(const ExprNode* expression) noexcept;

struct CheckedExprNode : ExprNode {
    enum class Check { NumericConstraint, ConcreteInt64, Condition };
    std::shared_ptr<ExprNode> expr;
    Check check;
    runtime::NumericConstraint constraint;

    CheckedExprNode(size_t line, size_t col, std::shared_ptr<ExprNode> expr, Check check,
                    runtime::NumericConstraint constraint = runtime::NumericConstraint::Any) noexcept
        : ExprNode(ASTKind::Checked, line, col), expr(std::move(expr)), check(check),
          constraint(constraint) {
        type = this->expr->type;
        shape = this->expr->shape;
        proven_constraint = constraint;
    }
};

struct ConvertedExprNode : ExprNode {
    std::shared_ptr<ExprNode> expr;
    bool defer_to_call;

    ConvertedExprNode(std::shared_ptr<ExprNode> expr, std::shared_ptr<Type> target,
                      bool defer_to_call = false) noexcept
        : ExprNode(ASTKind::Converted, expr->line, expr->col), expr(std::move(expr)),
          defer_to_call(defer_to_call) {
        type = std::move(target);
        shape = this->expr->shape;
        proven_constraint = this->expr->proven_constraint;
    }
};

struct EquivalenceLiteralNode : ExprNode {
    uint8_t state;
    EquivalenceLiteralNode(size_t line, size_t col, uint8_t state) noexcept
        : ExprNode(ASTKind::EquivalenceLiteral, line, col), state(state) {}
};

struct StmtNode : ASTNode {
    explicit StmtNode(ASTKind kind, size_t line, size_t col) noexcept;
};
struct FuncImplNode;

struct ExprStmtNode : StmtNode {
    std::shared_ptr<ExprNode> expr;

    explicit ExprStmtNode(size_t line, size_t col, std::shared_ptr<ExprNode> expr) noexcept;
};

struct ExprsNode : ExprNode {
    std::vector<std::shared_ptr<ExprNode> > exprs;

    explicit ExprsNode(size_t line, size_t col, std::vector<std::shared_ptr<ExprNode> > exprs) noexcept;
};

struct LiteralNode : ExprNode {
    enum class Kind {
        Integer, Float, String, Boolean, Null,
    };

    std::string val;
    Kind kind;
    size_t end_line{0}, end_col{0};

    explicit LiteralNode(size_t line, size_t col, std::string val, Kind kind) noexcept;

    [[nodiscard]] bool is_constant() const noexcept override {
        return kind != Kind::Boolean;
    }
};

struct IdentifierNode : ExprNode {
    std::string id;
    bool is_zero_adt_constructor{false};
    std::string adt_type_name;
    std::string compiled_symbol;

    explicit IdentifierNode(size_t line, size_t col, std::string id) noexcept;
};

struct SuffixParenNode : ExprNode {
    std::shared_ptr<ExprNode> expr;
    std::shared_ptr<ExprsNode> suffix;
    bool can_fast{false};
    enum class Intrinsic { None, Approximate };
    Intrinsic intrinsic{Intrinsic::None};
    bool pipe_first{false};
    bool is_adt_constructor{false};
    std::string adt_type_name;
    std::string adt_constructor;
    std::vector<std::shared_ptr<Type>> argument_contracts;
    std::vector<std::string> argument_names;
    size_t intrinsic_value_index{0};
    std::vector<size_t> argument_order;

    explicit SuffixParenNode(size_t line, size_t col, std::shared_ptr<ExprNode> expr,
                             std::shared_ptr<ExprsNode> suffix) noexcept;
};
struct NativeFuncCallExpr : ExprNode {
    std::shared_ptr<ExprNode> expr;
    std::shared_ptr<ExprsNode> suffix;
    bool can_fast{false};
    bool pipe_first{false};
    bool is_adt_constructor{false};
    std::string adt_type_name;
    std::string adt_constructor;
    std::vector<size_t> argument_order;
    bool kernel_constant_task{false};

    explicit NativeFuncCallExpr(const SuffixParenNode* sp) noexcept;
};

struct SuffixBracketNode : ExprNode {
    std::shared_ptr<ExprNode> expr;
    std::shared_ptr<ExprNode> suffix;

    explicit SuffixBracketNode(size_t line, size_t col, std::shared_ptr<ExprNode> expr,
                               std::shared_ptr<ExprNode> suffix) noexcept;
};

struct UnaryNode : ExprNode {
    enum class Op {
        Neg,
        Not,
    };
    Op op;
    std::shared_ptr<ExprNode> expr;

    explicit UnaryNode(size_t line, size_t col, Op op, std::shared_ptr<ExprNode> expr) noexcept;
};

struct BinaryNode : ExprNode {
    enum class Op {
        Add, Sub, Mul, Div, Mod, Pow,
        Gt, Ge, Lt, Le, Eq, Ne, And, Or, In, NotIn, Bind,
        SetUnion, SetIntersection, SetSymmetricDifference, Subset, Equivalent
    };
    Op op;
    std::shared_ptr<ExprNode> lhs;
    std::shared_ptr<ExprNode> rhs;

    explicit BinaryNode(size_t line, size_t col, std::shared_ptr<ExprNode> lhs, Op op,
                        std::shared_ptr<ExprNode> rhs) noexcept;

    static std::string op_to_string(Op op) noexcept;
};

struct ReturnNode : StmtNode {
    std::shared_ptr<ExprNode> expr;

    explicit ReturnNode(size_t line, size_t col, std::shared_ptr<ExprNode> expr) noexcept;

    explicit ReturnNode(size_t line, size_t col, const std::shared_ptr<ExprStmtNode> &s) noexcept;
};

struct TailReturnNode : StmtNode {
    std::shared_ptr<ExprNode> expr;

    explicit TailReturnNode(size_t line, size_t col, std::shared_ptr<ExprNode> expr) noexcept;

    explicit TailReturnNode(size_t line, size_t col, const std::shared_ptr<ExprStmtNode> &s) noexcept;
};

struct BlockExprNode : ExprNode {
    std::vector<std::shared_ptr<StmtNode> > stmts;

    BlockExprNode(size_t line, size_t col, std::vector<std::shared_ptr<StmtNode> > stmts) noexcept;
};

struct BreakStmtNode : StmtNode {
    explicit BreakStmtNode(size_t line, size_t col) noexcept;
};

struct ParamsDeclNode : StmtNode {
    std::vector<std::pair<std::string, std::shared_ptr<Type>>> stmts;
    explicit ParamsDeclNode(size_t line, size_t col, decltype(stmts) stmts) noexcept;
};

// A null block marks a function declaration.
struct FuncImplNode : StmtNode {
    std::string func_id;
    std::shared_ptr<ParamsDeclNode> params;
    std::shared_ptr<Type> return_type;
    std::string compiled_symbol;

    std::shared_ptr<ExprNode> block;

    explicit FuncImplNode(size_t line, size_t col,
        decltype(func_id) func_id,
        std::shared_ptr<ParamsDeclNode> params,
        std::shared_ptr<Type> return_type,
        std::shared_ptr<BlockExprNode> block
        ) noexcept;

    std::shared_ptr<FunctionType> make_type() noexcept;
};

struct NativeFuncDeclNode : StmtNode {
    std::string func_id;
    std::shared_ptr<ParamsDeclNode> params;
    std::shared_ptr<Type> return_type;
    std::string compiled_symbol;

    std::string symbol;

    explicit NativeFuncDeclNode(size_t line, size_t col,
        decltype(func_id) func_id,
        std::shared_ptr<ParamsDeclNode> params,
        std::shared_ptr<Type> return_type,
        std::string symbol
        ) noexcept;

    std::shared_ptr<NativeFunctionType> make_type(KernelNativeTask kernel_task = KernelNativeTask::None) noexcept;
};

struct VarDeclNode : StmtNode {
    std::string id; // ExprStmt<binary: ::> or identifier
    std::string compiled_symbol;
    std::shared_ptr<Type> type;
    bool is_mutable;
    bool is_constant{false};
    std::shared_ptr<ExprNode> init_value{nullptr};

    explicit VarDeclNode(size_t line, size_t col, decltype(id) id, std::shared_ptr<Type> type, bool is_mutable) noexcept;
};

struct AssignStmtNode : StmtNode {
    std::shared_ptr<ExprNode> lhs;
    std::shared_ptr<ExprNode> rhs;

    explicit AssignStmtNode(size_t line, size_t col,
                            std::shared_ptr<ExprNode> lhs,
                            std::shared_ptr<ExprNode> rhs) noexcept;
};

struct IfExprNode : ExprNode {
    std::shared_ptr<ExprNode> cond;
    std::shared_ptr<ExprNode> then;
    std::shared_ptr<ExprNode> els;

    explicit IfExprNode(size_t line, size_t col, std::shared_ptr<ExprNode> cond, std::shared_ptr<ExprNode> then, std::shared_ptr<ExprNode> els) noexcept;
};

struct AsExprNode : ExprNode {
    enum class Kind { Type, Unit, Num, Scalar };

    std::shared_ptr<ExprNode> expr;
    std::shared_ptr<Type> cast_type;
    Kind cast_kind{Kind::Type};
    UnitSpec unit_syntax;
    UnitDefinition resolved_unit;

    explicit AsExprNode(size_t line, size_t col,
                        std::shared_ptr<ExprNode> expr,
                        std::shared_ptr<Type> cast_type) noexcept;
    explicit AsExprNode(size_t line, size_t col,
                        std::shared_ptr<ExprNode> expr,
                        Kind cast_kind,
                        UnitSpec unit_syntax = {}) noexcept;
};

struct UnitAnnotatedExprNode : ExprNode {
    std::shared_ptr<ExprNode> value;
    UnitSpec unit_syntax;
    UnitDefinition resolved_unit;

    UnitAnnotatedExprNode(size_t line, size_t col,
                          std::shared_ptr<ExprNode> value,
                          UnitSpec unit_syntax) noexcept;
};

struct UnitDeclNode : StmtNode {
    std::string name;
    std::shared_ptr<ExprNode> definition;
    UnitDefinition resolved_unit;

    UnitDeclNode(size_t line, size_t col, std::string name,
                 std::shared_ptr<ExprNode> definition = nullptr) noexcept;
};

struct LiteralPayloadNode : ExprNode {
    enum class Kind {
        Set,
        Interval,
        Table,
    };

    Kind payload_kind;
    std::vector<std::shared_ptr<ExprNode>> elements;
    bool lower_closed;
    bool upper_closed;

    explicit LiteralPayloadNode(size_t line, size_t col,
                                Kind payload_kind,
                                std::vector<std::shared_ptr<ExprNode>> elements,
                                bool lower_closed = false,
                                bool upper_closed = false) noexcept;
};

struct AdtConstructorDecl {
    std::string name;
    std::vector<std::shared_ptr<Type>> fields;
};

struct TypeDeclNode : StmtNode {
    std::string name;
    std::string qualified_name;
    std::vector<std::string> type_params;
    std::vector<AdtConstructorDecl> constructors;

    TypeDeclNode(size_t line, size_t col,
                 std::string name,
                 std::vector<std::string> type_params,
                 std::vector<AdtConstructorDecl> constructors) noexcept;
};

struct Pattern {
    enum class Kind { Wildcard, Binding, Literal, Constructor };

    Kind kind;
    size_t line;
    size_t col;
    std::string name;
    std::string compiled_symbol;
    std::shared_ptr<LiteralNode> literal;
    std::vector<Pattern> fields;
    std::string adt_type_name;
    std::shared_ptr<Type> type;

    Pattern(Kind kind, size_t line, size_t col, std::string name = {}) noexcept;
};

struct MatchArm {
    Pattern pattern;
    std::shared_ptr<ExprNode> guard;
    std::shared_ptr<ExprNode> value;
};

struct MatchExprNode : ExprNode {
    std::shared_ptr<ExprNode> target;
    std::vector<MatchArm> arms;

    MatchExprNode(size_t line, size_t col,
                  std::shared_ptr<ExprNode> target,
                  std::vector<MatchArm> arms) noexcept;
};
struct DotExprNode : ExprNode {
    std::shared_ptr<ExprNode> expr;
    std::shared_ptr<IdentifierNode> rhs;
    bool is_zero_adt_constructor{false};
    std::string adt_type_name;
    std::string compiled_symbol;
    explicit DotExprNode(size_t line, size_t col, std::shared_ptr<ExprNode> expr, std::shared_ptr<IdentifierNode> rhs) noexcept;

};

struct LoopStmtNode : StmtNode {
    std::shared_ptr<ExprNode> expr;
    std::vector<std::shared_ptr<StmtNode>> body;

    explicit LoopStmtNode(size_t line, size_t col, decltype(expr) expr, std::vector<std::shared_ptr<StmtNode>> body) noexcept;
};

struct ContinueStmtNode : StmtNode {
    explicit ContinueStmtNode(size_t line, size_t col) noexcept;
};

struct ImportStmtNode : StmtNode {
    std::string name;

    explicit ImportStmtNode(size_t line, size_t col, decltype(name) name) noexcept;
};

struct SymDeclNode : StmtNode {
    std::vector<std::string> ids;

    explicit SymDeclNode(size_t line, size_t col, std::vector<std::string> ids) noexcept;
};

struct PipeExprNode : ExprNode {
    std::shared_ptr<ExprNode> lhs;
    std::shared_ptr<ExprNode> rhs;

    explicit PipeExprNode(const size_t line, const size_t col, std::shared_ptr<ExprNode> lhs, std::shared_ptr<ExprNode> rhs) noexcept
        : ExprNode(ASTKind::PipeExpr, line, col), lhs(std::move(lhs)), rhs(std::move(rhs)) {};
};

struct ArrayLiteralNode : ExprNode {
    std::vector<std::shared_ptr<ExprNode>> exprs;

    explicit ArrayLiteralNode(size_t line, size_t col, decltype(exprs) exprs) noexcept;

    [[nodiscard]] bool is_constant() const noexcept override {
        for (const auto& e : exprs) if (!e->is_constant()) return false;
        return !exprs.empty();
    }
};

struct TupleLiteralNode : ExprNode {
    std::vector<std::shared_ptr<ExprNode>> exprs;

    explicit TupleLiteralNode(const size_t line, const size_t col, decltype(exprs) exprs) noexcept
        : ExprNode(ASTKind::TupleLiteral, line,  col), exprs(std::move(exprs)) {}

    [[nodiscard]] bool is_constant() const noexcept override {
        for (const auto& e : exprs) if (!e->is_constant()) return false;
        return !exprs.empty();
    }
};

struct TupleGetExprNode : ExprNode {
    std::shared_ptr<ExprNode> tup;
    uint8_t i;

    explicit TupleGetExprNode(const size_t line, const size_t col, decltype(tup) tup, const uint8_t i) noexcept
        : ExprNode(ASTKind::TupleGetExpr, line, col), tup(std::move(tup)), i(i) {}
};
enum class SyntheticBuiltinKind {
    Raise,
};

struct SyntheticBuiltinSpec {
    SyntheticBuiltinKind kind;
    std::string source_name;
    std::string compiled_symbol;
    std::string parameter_name;
    std::shared_ptr<Type> parameter_type;
    std::shared_ptr<Type> return_type;
    bool is_export;
};


struct Module {
    std::string name;
    std::string nominal_namespace;
    std::string lib_name;
    std::vector<std::shared_ptr<StmtNode>> decls;
    std::vector<std::shared_ptr<NativeFuncDeclNode>> native_funcs;
    std::vector<std::shared_ptr<TypeDeclNode>> adt_exports;
    std::vector<std::shared_ptr<TypeDeclNode>> contract_declarations;
    std::vector<std::pair<std::string, UnitDefinition>> unit_exports;
    std::vector<std::string> function_slots;
    std::vector<SyntheticBuiltinSpec> builtin_functions;

    // key 是展开后的源码绝对路径，value是输出的module编码文件路径
    std::unordered_map<std::string, std::shared_ptr<ModuleType>> imports;


    Module(std::string name, decltype(decls) decls) noexcept;


    /*
     * name必须是绝对路径
     */
    [[nodiscard]] bool module_is_imported(const std::string& other_name) const noexcept {
        return imports.contains(other_name);
    }
};

/*
 * 类型池：保证每个类型只有一个实例（interned）。
 * parse / hir / tyck 阶段统一从这里获取类型实例。
 */
class TypePool {
    std::vector<std::shared_ptr<Type>> types;
public:
    [[nodiscard]] std::shared_ptr<Type> basic(runtime::ValueKind v) noexcept;
    [[nodiscard]] std::shared_ptr<Type> numeric(runtime::NumericConstraint constraint = runtime::NumericConstraint::Any) noexcept;
    [[nodiscard]] std::shared_ptr<Type> numeric(UnitSpec syntax, runtime::NumericConstraint constraint = runtime::NumericConstraint::Any) noexcept;
    [[nodiscard]] std::shared_ptr<Type> numeric(UnitDefinition unit, runtime::NumericConstraint constraint = runtime::NumericConstraint::Any) noexcept;
    [[nodiscard]] std::shared_ptr<Type> equivalence() noexcept;
    [[nodiscard]] std::shared_ptr<Type> string() noexcept;
    [[nodiscard]] std::shared_ptr<Type> array(const std::shared_ptr<Type>& type) noexcept;
    [[nodiscard]] std::shared_ptr<Type> function(std::vector<std::shared_ptr<Type>> params,
                                                 std::shared_ptr<Type> ret, bool dynamic_arity = false,
                                                 std::vector<std::string> parameter_names = {}) noexcept;
    [[nodiscard]] std::shared_ptr<Type> native_function(std::vector<std::shared_ptr<Type>> params,
                                                        std::shared_ptr<Type> ret,
                                                        std::string name,
                                                        std::vector<std::string> parameter_names = {},
                                                        KernelNativeTask kernel_task = KernelNativeTask::None) noexcept;
    [[nodiscard]] std::shared_ptr<Type> named(std::string name,
                                              std::vector<std::shared_ptr<Type>> args = {}) noexcept;
    [[nodiscard]] std::shared_ptr<Type> nullable(std::shared_ptr<Type> value_type) noexcept;
    [[nodiscard]] std::shared_ptr<Type> adt_constructor(std::string type_name,
                                                        std::string constructor,
                                                        std::vector<std::string> type_params,
                                                        std::vector<std::shared_ptr<Type>> fields) noexcept;
    [[nodiscard]] std::shared_ptr<Type> module(std::string target_path,
                                               std::string load_path,
                                               std::string binding_name,
                                               std::vector<hir::Scope::Var> exports,
                                               std::vector<std::string> function_slots = {},
                                               std::vector<std::shared_ptr<TypeDeclNode>> adt_exports = {},
                                               std::vector<std::pair<std::string, UnitDefinition>> unit_exports = {}) noexcept;

    [[nodiscard]] std::shared_ptr<Type> unknown() noexcept;
    [[nodiscard]] std::shared_ptr<Type> erased_value() noexcept;
    [[nodiscard]] std::shared_ptr<Type> never() noexcept;
    [[nodiscard]] std::shared_ptr<Type> none() noexcept;

    std::shared_ptr<Type> tuple(std::vector<std::shared_ptr<Type>> t) noexcept;
};

extern TypePool type_pool;

}
