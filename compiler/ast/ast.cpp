
#include "ast.hpp"
#include <ranges>
#include <sstream>
#include <utility>

#include "ast_printer.hpp"

using namespace lmx;

TypePool lmx::type_pool;

bool lmx::static_module_reference(const ExprNode* expression) noexcept {
    if (!expression || !expression->type || expression->type->kind != TypeKind::Module) return false;
    if (expression->kind == ASTKind::Identifier) return true;
    return expression->kind == ASTKind::DotExpr &&
        static_module_reference(static_cast<const DotExprNode*>(expression)->expr.get());
}

bool lmx::numeric_conversion_required(const Type* source, const Type* target) noexcept {
    if (source->kind == TypeKind::Numeric && target->kind == TypeKind::Numeric)
        return !lmcas::same_structure(
            static_cast<const NumericType*>(source)->unit.value.scale_to_base(),
            static_cast<const NumericType*>(target)->unit.value.scale_to_base());
    if (target->kind == TypeKind::Nullable) {
        const auto* child = static_cast<const NullableType*>(target)->value_type.get();
        return numeric_conversion_required(source->kind == TypeKind::Nullable
            ? static_cast<const NullableType*>(source)->value_type.get() : source, child);
    }
    if (source->kind == TypeKind::Array && target->kind == TypeKind::Array)
        return numeric_conversion_required(static_cast<const ArrayType*>(source)->type.get(),
                                           static_cast<const ArrayType*>(target)->type.get());
    if (source->kind == TypeKind::Tuple && target->kind == TypeKind::Tuple) {
        const auto& from = static_cast<const TupleType*>(source)->tys;
        const auto& to = static_cast<const TupleType*>(target)->tys;
        for (size_t i = 0; i < from.size() && i < to.size(); ++i)
            if (numeric_conversion_required(from[i].get(), to[i].get())) return true;
    }
    return false;
}

std::shared_ptr<Type> TypePool::basic(const runtime::ValueKind v) noexcept {
    for (const auto& t : types)
        if (t->kind == TypeKind::Basic && static_cast<BasicType*>(t.get())->type == v) return t;
    auto ty = std::shared_ptr<Type>(new BasicType(v));
    types.push_back(ty);
    return ty;
}

std::shared_ptr<Type> TypePool::numeric(runtime::NumericConstraint constraint) noexcept {
    for (const auto& type : types) {
        if (type->kind != TypeKind::Numeric) continue;
        const auto* numeric = static_cast<const NumericType*>(type.get());
        if (!numeric->has_unit && numeric->constraint == constraint) return type;
    }
    auto type = std::shared_ptr<Type>(new NumericType(constraint));
    types.push_back(type);
    return type;
}

std::shared_ptr<Type> TypePool::numeric(UnitSpec syntax, runtime::NumericConstraint constraint) noexcept {
    for (const auto& type : types) {
        if (type->kind != TypeKind::Numeric) continue;
        const auto* numeric = static_cast<const NumericType*>(type.get());
        if (numeric->has_unit && !numeric->resolved && numeric->constraint == constraint &&
            numeric->syntax.to_string() == syntax.to_string()) return type;
    }
    auto type = std::shared_ptr<Type>(new NumericType(std::move(syntax), constraint));
    types.push_back(type);
    return type;
}

std::shared_ptr<Type> TypePool::numeric(UnitDefinition unit, runtime::NumericConstraint constraint) noexcept {
    for (const auto& type : types) {
        if (type->kind != TypeKind::Numeric) continue;
        const auto* numeric = static_cast<const NumericType*>(type.get());
        if (numeric->has_unit && numeric->resolved && numeric->constraint == constraint &&
            numeric->unit == unit) return type;
    }
    auto type = std::shared_ptr<Type>(new NumericType(std::move(unit), constraint));
    types.push_back(type);
    return type;
}

std::shared_ptr<Type> TypePool::equivalence() noexcept {
    for (const auto& type : types)
        if (type->kind == TypeKind::Equivalence) return type;
    auto type = std::make_shared<EquivalenceType>();
    types.push_back(type);
    return type;
}

std::shared_ptr<Type> TypePool::string() noexcept {
    for (const auto& t : types) if (t->kind == TypeKind::String) return t;
    auto ty = std::shared_ptr<Type>(new StringType());
    types.push_back(ty);
    return ty;
}

std::shared_ptr<Type> TypePool::array(const std::shared_ptr<Type>& type) noexcept {
    for (const auto& t : types)
        if (t->kind == TypeKind::Array) {
            const auto* a = static_cast<ArrayType*>(t.get());
            if (a->type->equals(type.get())) return t;
        }
    auto ty = std::shared_ptr<Type>(new ArrayType(type));
    types.push_back(ty);
    return ty;
}

std::shared_ptr<Type> TypePool::function(std::vector<std::shared_ptr<Type>> params,
                                         std::shared_ptr<Type> ret, bool dynamic_arity,
                                         std::vector<std::string> parameter_names) noexcept {
    for (const auto& t : types)
        if (t->kind == TypeKind::Function) {
            const auto* f = static_cast<FunctionType*>(t.get());
            if (f->dynamic_arity != dynamic_arity || !f->ret_ty->equals(ret.get()) ||
                f->params_ty.size() != params.size() || f->parameter_names != parameter_names) continue;
            bool ok = true;
            for (size_t i = 0; i < params.size(); i++)
                if (!f->params_ty[i]->equals(params[i].get())) { ok = false; break; }
            if (ok) return t;
        }
    auto ty = std::shared_ptr<Type>(new FunctionType(std::move(params), std::move(ret),
        dynamic_arity, std::move(parameter_names)));
    types.push_back(ty);
    return ty;
}

std::shared_ptr<Type> TypePool::native_function(std::vector<std::shared_ptr<Type>> params,
                                                std::shared_ptr<Type> ret,
                                                std::string name,
                                                std::vector<std::string> parameter_names,
                                                KernelNativeTask kernel_task) noexcept {
    for (const auto& t : types)
        if (t->kind == TypeKind::NativeFunction) {
            const auto* f = static_cast<NativeFunctionType*>(t.get());
            if (f->name != name || !f->ret_ty->equals(ret.get()) ||
                f->params_ty.size() != params.size() || f->parameter_names != parameter_names ||
                f->kernel_task != kernel_task) continue;
            bool ok = true;
            for (size_t i = 0; i < params.size(); i++)
                if (!f->params_ty[i]->equals(params[i].get())) { ok = false; break; }
            if (ok) return t;
        }
    auto ty = std::shared_ptr<Type>(new NativeFunctionType(std::move(params), std::move(ret),
        std::move(name), std::move(parameter_names), kernel_task));
    types.push_back(ty);
    return ty;
}

std::shared_ptr<Type> TypePool::named(std::string name, std::vector<std::shared_ptr<Type>> args) noexcept {
    for (const auto& t : types)
        if (t->kind == TypeKind::Named) {
            const auto* named = static_cast<NamedType*>(t.get());
            if (named->name != name || named->args.size() != args.size()) continue;
            bool same = true;
            for (size_t i = 0; i < args.size(); ++i) {
                if (!named->args[i]->equals(args[i].get())) { same = false; break; }
            }
            if (same) return t;
        }
    auto ty = std::make_shared<NamedType>(std::move(name), std::move(args));
    types.push_back(ty);
    return ty;
}

std::shared_ptr<Type> TypePool::nullable(std::shared_ptr<Type> value_type) noexcept {
    for (const auto& type : types) {
        if (type->kind != TypeKind::Nullable) continue;
        const auto* nullable = static_cast<NullableType*>(type.get());
        if (nullable->value_type->equals(value_type.get())) return type;
    }
    auto type = std::make_shared<NullableType>(std::move(value_type));
    types.push_back(type);
    return type;
}
std::shared_ptr<Type> TypePool::adt_constructor(std::string type_name,
                                                std::string constructor,
                                                std::vector<std::string> type_params,
                                                std::vector<std::shared_ptr<Type>> fields) noexcept {
    auto ty = std::make_shared<AdtConstructorType>(std::move(type_name), std::move(constructor),
                                                   std::move(type_params), std::move(fields));
    types.push_back(ty);
    return ty;
}

std::shared_ptr<Type> TypePool::module(std::string target_path,
                                       std::string load_path,
                                       std::string binding_name,
                                       std::vector<hir::Scope::Var> exports,
                                       std::vector<std::string> function_slots,
                                       std::vector<std::shared_ptr<TypeDeclNode>> adt_exports,
                                       std::vector<std::pair<std::string, UnitDefinition>> unit_exports) noexcept {
    for (const auto& t : types) {
        if (t->kind != TypeKind::Module) continue;
        auto* module = static_cast<ModuleType*>(t.get());
        if (module->target_path != target_path) continue;
        module->load_path = std::move(load_path);
        module->binding_name = std::move(binding_name);
        module->exports = std::move(exports);
        module->function_slots = std::move(function_slots);
        module->adt_exports = std::move(adt_exports);
        module->unit_exports = std::move(unit_exports);
        return t;
    }
    auto ty = std::make_shared<ModuleType>(
        std::move(target_path), std::move(load_path), std::move(binding_name),
        std::move(exports), std::move(function_slots), std::move(adt_exports),
        std::move(unit_exports));
    types.push_back(ty);
    return ty;
}

std::shared_ptr<Type> TypePool::unknown() noexcept {
    for (const auto& t : types) if (t->kind == TypeKind::Unknown) return t;
    auto ty = std::shared_ptr<Type>(new UnknownType());
    types.push_back(ty);
    return ty;
}
std::shared_ptr<Type> TypePool::erased_value() noexcept {
    for (const auto& t : types) if (t->kind == TypeKind::ErasedValue) return t;
    auto ty = std::shared_ptr<Type>(new ErasedValueType());
    types.push_back(ty);
    return ty;
}
std::shared_ptr<Type> TypePool::never() noexcept {
    for (const auto& t : types) if (t->kind == TypeKind::Never) return t;
    auto ty = std::shared_ptr<Type>(new NeverType());
    types.push_back(ty);
    return ty;
}

std::shared_ptr<Type> TypePool::none() noexcept {
    for (const auto& t : types) if (t->kind == TypeKind::None) return t;
    auto ty = std::shared_ptr<Type>(new NoneType());
    types.push_back(ty);
    return ty;
}

std::shared_ptr<Type> TypePool::tuple(std::vector<std::shared_ptr<Type>> t) noexcept {
    auto tup_tmp_ty = std::shared_ptr<Type>(new TupleType(std::move(t)));
    for (const auto& ty : types) {
        if (ty->kind == TypeKind::Tuple && ty->equals(tup_tmp_ty.get())) {
            return ty;
        }
    }
    types.push_back(tup_tmp_ty);
    return tup_tmp_ty;
}

Type::~Type() = default;

BasicType::~BasicType() = default;

ArrayType::~ArrayType() = default;

bool ModuleType::equals(Type *other) const noexcept {
    if (is_null_type(other)) return false;
    if (other->kind != this->kind) return false;
    if (reinterpret_cast<ModuleType *>(other)->target_path != this->target_path) return false;
    return true;
}

bool BasicType::equals(Type *other) const noexcept {
    if (!other) return false;
    if (other->kind != this->kind) return false;
    const auto *o = reinterpret_cast<BasicType *>(other);
    if (o->type != this->type) return false;
    return true;
}

bool NumericType::equals(Type* other) const noexcept {
    if (!other || other->kind != TypeKind::Numeric) return false;
    const auto* numeric = static_cast<const NumericType*>(other);
    if (constraint != numeric->constraint || has_unit != numeric->has_unit) return false;
    if (!has_unit) return true;
    if (resolved != numeric->resolved) return false;
    if (!resolved) return syntax.to_string() == numeric->syntax.to_string();
    return unit == numeric->unit;
}

bool ArrayType::equals(Type *other) const noexcept {
    if (!other) return false;
    if (other->kind != this->kind) return false;
    const auto *o = reinterpret_cast<ArrayType *>(other);
    if (!this->type->equals(o->type.get())) return false;
    return true;
}

bool UnknownType::equals(Type*) const noexcept {
    return false;
}
bool ErasedValueType::equals(Type *other) const noexcept {
    return other && other->kind == TypeKind::ErasedValue;
}
bool NeverType::equals(Type *other) const noexcept {
    return other && other->kind == TypeKind::Never;
}

bool StringType::equals(Type *other) const noexcept {
    if (!other) return false;
    if (other->kind != this->kind) return false;
    return true;
}

FunctionType::FunctionType(std::vector<std::shared_ptr<Type>> params_ty,
                           std::shared_ptr<Type> ret_ty, bool dynamic_arity,
                           std::vector<std::string> parameter_names) noexcept
    : Type(TypeKind::Function), params_ty(std::move(params_ty)),
      parameter_names(std::move(parameter_names)), ret_ty(std::move(ret_ty)),
      dynamic_arity(dynamic_arity) {
}

bool FunctionType::equals(Type *other) const noexcept {
    if (!other) return false;
    if (other->kind != this->kind) return false;
    const auto *o = reinterpret_cast<FunctionType *>(other);
    if (dynamic_arity != o->dynamic_arity) return false;
    const auto params_len = params_ty.size();
    if (params_len != o->params_ty.size()) return false;
    for (size_t i = 0; i < params_len; i++) {
        if (!params_ty[i]->equals(o->params_ty[i].get())) return false;
    }
    if (!ret_ty->equals(o->ret_ty.get())) return false;
    return true;
}

bool NoneType::equals(Type *other) const noexcept {
    if (!other) return true;
    if (other->kind != this->kind) return false;
    return true;
}

std::string Type::to_string(const Type* kind) noexcept {
    if (!kind) return "?";
    std::ostringstream ss;
    AstPrinter::print_type(ss, *kind);
    return ss.str();
}

NativeFunctionType::NativeFunctionType(std::vector<std::shared_ptr<Type>> params_ty,
    std::shared_ptr<Type> ret_ty, std::string name, std::vector<std::string> parameter_names,
    KernelNativeTask kernel_task) noexcept
    : Type(TypeKind::NativeFunction), params_ty(std::move(params_ty)),
      parameter_names(std::move(parameter_names)), ret_ty(std::move(ret_ty)), name(std::move(name)),
      kernel_task(kernel_task) {
}

bool NativeFunctionType::equals(Type *other) const noexcept {
    if (is_null_type(other)) return false;
    if (other->kind != this->kind) return false;

    const auto *o = reinterpret_cast<NativeFunctionType *>(other);
    if (params_ty.size() != o->params_ty.size()) return false;
    for (size_t i = 0; i < params_ty.size(); i++) {
        if (!params_ty[i]->equals(o->params_ty[i].get())) return false;
    }
    if (!ret_ty->equals(o->ret_ty.get())) return false;
    return true;
}

bool NativeFunctionType::have_va_list() const noexcept {
    for (const auto& p : params_ty) {
        if (p->kind == TypeKind::Basic) {
            if (const auto t = reinterpret_cast<BasicType *>(p.get());
                t->type == runtime::ValueKind::C_VaList) return true;

        }
    }
    return false;
}

bool NullableType::equals(Type *other) const noexcept {
    if (!other || other->kind != TypeKind::Nullable) return false;
    return value_type->equals(static_cast<NullableType*>(other)->value_type.get());
}
bool NamedType::equals(Type *other) const noexcept {
    if (!other || other->kind != TypeKind::Named) return false;
    const auto* named = static_cast<NamedType*>(other);
    if (name != named->name || args.size() != named->args.size()) return false;
    for (size_t i = 0; i < args.size(); ++i) {
        if (!args[i]->equals(named->args[i].get())) return false;
    }
    return true;
}

AdtConstructorType::AdtConstructorType(std::string type_name,
                                       std::string constructor,
                                       std::vector<std::string> type_params,
                                       std::vector<std::shared_ptr<Type>> fields) noexcept
    : Type(TypeKind::AdtConstructor), type_name(std::move(type_name)),
      constructor(std::move(constructor)), type_params(std::move(type_params)),
      fields(std::move(fields)) {}

bool AdtConstructorType::equals(Type *other) const noexcept {
    if (!other || other->kind != TypeKind::AdtConstructor) return false;
    const auto* constructor_type = static_cast<AdtConstructorType*>(other);
    return type_name == constructor_type->type_name && constructor == constructor_type->constructor;
}

std::string BinaryNode::op_to_string(const Op op) noexcept {
    switch (op) {
    case Op::Add:
        return "+";
    case Op::Sub:
        return "-";
    case Op::Mul:
        return "*";
    case Op::Div:
        return "/";
    case Op::Mod:
        return "%";
    case Op::Pow:
        return "^";
    case Op::Gt:
        return ">";
    case Op::Ge:
        return ">=";
    case Op::Lt:
        return "<";
    case Op::Le:
        return "<=";
    case Op::Eq:
        return "==";
    case Op::Ne:
        return "!=";
    case Op::And:
        return "and";
    case Op::Or:
        return "or";
    case Op::In:
        return "in";
    case Op::NotIn:
        return "not in";
    case Op::SetUnion:
        return "|";
    case Op::SetIntersection:
        return "&";
    case Op::SetSymmetricDifference:
        return "xor";
    case Op::Subset:
        return "subset";
    case Op::Bind:
        return "=>";
    case Op::Equivalent:
        return "===";
    }
    return {};
}

ASTNode::ASTNode(const ASTKind kind, const size_t line, const size_t col) noexcept
    : kind(kind), line(line), col(col) {
}

ExprNode::ExprNode(const ASTKind kind, const size_t line, const size_t col) noexcept
    : ASTNode(kind, line, col) {
}

StmtNode::StmtNode(const ASTKind kind, const size_t line, const size_t col) noexcept
    : ASTNode(kind, line, col) {
}

Module::Module(std::string name, decltype(decls) decls) noexcept
        : name(std::move(name)), decls(std::move(decls)) {
    const auto decls_len = this->decls.size();
    for (std::size_t i = 0; i < decls_len; i++) {
        const auto decl = this->decls[i];
        if (decl->kind == ASTKind::FuncImpl) {
            this->decls.erase(this->decls.begin() + i);
            this->decls.insert(this->decls.begin(), decl);
        }
    }
}

ExprStmtNode::ExprStmtNode(const size_t line, const size_t col, std::shared_ptr<ExprNode> expr) noexcept
    : StmtNode(ASTKind::ExprStmt, line, col), expr(std::move(expr)) {
}

ExprsNode::ExprsNode(const size_t line, const size_t col, std::vector<std::shared_ptr<ExprNode> > exprs) noexcept
    : ExprNode(ASTKind::Exprs, line, col), exprs(std::move(exprs)) {
}

LiteralNode::LiteralNode(const size_t line, const size_t col, std::string val, const Kind kind) noexcept
    : ExprNode(ASTKind::Literal, line, col), val(std::move(val)), kind(kind),
      end_line(line), end_col(col + this->val.size()) {
}

IdentifierNode::IdentifierNode(const size_t line, const size_t col, std::string id) noexcept
    : ExprNode(ASTKind::Identifier, line, col), id(std::move(id)) {
}

SuffixParenNode::SuffixParenNode(const size_t line, const size_t col, std::shared_ptr<ExprNode> expr,
                                 std::shared_ptr<ExprsNode> suffix) noexcept
    : ExprNode(ASTKind::SuffixParen, line, col), expr(std::move(expr)), suffix(std::move(suffix)) {
}

SuffixBracketNode::SuffixBracketNode(const size_t line, const size_t col, std::shared_ptr<ExprNode> expr,
                                     std::shared_ptr<ExprNode> suffix) noexcept
    : ExprNode(ASTKind::SuffixBracket, line, col), expr(std::move(expr)), suffix(std::move(suffix)) {
}

UnaryNode::UnaryNode(const size_t line, const size_t col, const Op op, std::shared_ptr<ExprNode> expr) noexcept
    : ExprNode(ASTKind::Unary, line, col), op(op), expr(std::move(expr)) {
}
BinaryNode::BinaryNode(const size_t line, const size_t col, std::shared_ptr<ExprNode> lhs, const Op op,
                       std::shared_ptr<ExprNode> rhs) noexcept
    : ExprNode(ASTKind::Binary, line, col), op(op), lhs(std::move(lhs)), rhs(std::move(rhs)) {
}

ReturnNode::ReturnNode(const size_t line, const size_t col, std::shared_ptr<ExprNode> expr) noexcept
    : StmtNode(ASTKind::Return, line, col), expr(std::move(expr)) {
}

ReturnNode::ReturnNode(const size_t line, const size_t col, const std::shared_ptr<ExprStmtNode> &s) noexcept
    : StmtNode(ASTKind::Return, line, col), expr(s->expr) {
}

TailReturnNode::TailReturnNode(const size_t line, const size_t col, std::shared_ptr<ExprNode> expr) noexcept
    : StmtNode(ASTKind::TailReturn, line, col), expr(std::move(expr)) {}

TailReturnNode::TailReturnNode(const size_t line, const size_t col, const std::shared_ptr<ExprStmtNode> &s) noexcept
    : StmtNode(ASTKind::TailReturn, line, col), expr(s->expr) {}

BlockExprNode::BlockExprNode(const size_t line, const size_t col,
                             std::vector<std::shared_ptr<StmtNode> > stmts) noexcept
    : ExprNode(ASTKind::Block, line, col), stmts(std::move(stmts)) {
}

BreakStmtNode::BreakStmtNode(const size_t line, const size_t col) noexcept
    : StmtNode(ASTKind::BreakStmt, line, col) {}

ParamsDeclNode::ParamsDeclNode(const size_t line, const size_t col,
                               decltype(stmts) stmts) noexcept
    : StmtNode(ASTKind::ParamsDeclNode, line, col), stmts(std::move(stmts)) {
}

FuncImplNode::FuncImplNode(const size_t line, const size_t col,
    decltype(func_id) func_id,
    std::shared_ptr<ParamsDeclNode> params,
    std::shared_ptr<Type> return_type,
    std::shared_ptr<BlockExprNode> block) noexcept
    :
    StmtNode(ASTKind::FuncImpl, line, col),
    func_id(std::move(func_id)),
    params(std::move(params)),
    return_type(std::move(return_type)),
    block(std::move(block)) {}

IfExprNode::IfExprNode(const size_t line, const size_t col,
    std::shared_ptr<ExprNode> cond,
    std::shared_ptr<ExprNode> then,
    std::shared_ptr<ExprNode> els) noexcept
    :
    ExprNode(ASTKind::IfExpr, line, col),
    cond(std::move(cond)),
    then(std::move(then)),
    els(std::move(els)) {}

AsExprNode::AsExprNode(const size_t line, const size_t col,
                       std::shared_ptr<ExprNode> expr,
                       std::shared_ptr<Type> cast_type) noexcept
    : ExprNode(ASTKind::AsExpr, line, col), expr(std::move(expr)), cast_type(std::move(cast_type)) {}

AsExprNode::AsExprNode(const size_t line, const size_t col,
                       std::shared_ptr<ExprNode> expr,
                       const Kind cast_kind,
                       UnitSpec unit_syntax) noexcept
    : ExprNode(ASTKind::AsExpr, line, col), expr(std::move(expr)),
      cast_kind(cast_kind), unit_syntax(std::move(unit_syntax)) {}

UnitAnnotatedExprNode::UnitAnnotatedExprNode(const size_t line, const size_t col,
                                             std::shared_ptr<ExprNode> value,
                                             UnitSpec unit_syntax) noexcept
    : ExprNode(ASTKind::UnitAnnotated, line, col), value(std::move(value)),
      unit_syntax(std::move(unit_syntax)) {}

UnitDeclNode::UnitDeclNode(const size_t line, const size_t col, std::string name,
                           std::shared_ptr<ExprNode> definition) noexcept
    : StmtNode(ASTKind::UnitDecl, line, col), name(std::move(name)),
      definition(std::move(definition)) {}

LiteralPayloadNode::LiteralPayloadNode(
    const size_t line,
    const size_t col,
    const Kind payload_kind,
    std::vector<std::shared_ptr<ExprNode>> elements,
    const bool lower_closed,
    const bool upper_closed) noexcept
    : ExprNode(ASTKind::LiteralPayload, line, col),
      payload_kind(payload_kind),
      elements(std::move(elements)),
      lower_closed(lower_closed),
      upper_closed(upper_closed) {}

TypeDeclNode::TypeDeclNode(const size_t line, const size_t col,
                           std::string name,
                           std::vector<std::string> type_params,
                           std::vector<AdtConstructorDecl> constructors) noexcept
    : StmtNode(ASTKind::TypeDecl, line, col), name(std::move(name)), qualified_name(this->name),
      type_params(std::move(type_params)), constructors(std::move(constructors)) {}

Pattern::Pattern(const Kind kind, const size_t line, const size_t col, std::string name) noexcept
    : kind(kind), line(line), col(col), name(std::move(name)) {}

MatchExprNode::MatchExprNode(const size_t line, const size_t col,
                             std::shared_ptr<ExprNode> target,
                             std::vector<MatchArm> arms) noexcept
    : ExprNode(ASTKind::MatchExpr, line, col), target(std::move(target)), arms(std::move(arms)) {}

VarDeclNode::VarDeclNode(const size_t line, const size_t col, decltype(id) id, std::shared_ptr<Type> type, const bool is_mutable) noexcept
    : StmtNode(ASTKind::VarDecl, line, col), id(std::move(id)), type(std::move(type)), is_mutable(is_mutable) {}

AssignStmtNode::AssignStmtNode(const size_t line, const size_t col,
                               std::shared_ptr<ExprNode> lhs,
                               std::shared_ptr<ExprNode> rhs) noexcept
    : StmtNode(ASTKind::AssignStmt, line, col), lhs(std::move(lhs)), rhs(std::move(rhs)) {}

std::shared_ptr<FunctionType> FuncImplNode::make_type() noexcept {
    decltype(FunctionType::params_ty) params_ty;
    std::vector<std::string> names;
    params_ty.reserve(params->stmts.size());
    names.reserve(params->stmts.size());
    for (const auto& [name, type] : params->stmts) {
        params_ty.push_back(type);
        names.push_back(name);
    }
    return std::reinterpret_pointer_cast<FunctionType>(
        type_pool.function(std::move(params_ty), return_type, false, std::move(names)));
}

DotExprNode::DotExprNode(const size_t line, const size_t col, std::shared_ptr<ExprNode> expr, std::shared_ptr<IdentifierNode> rhs) noexcept
    : ExprNode(ASTKind::DotExpr, line, col), expr(std::move(expr)), rhs(std::move(rhs)) {}

NativeFuncDeclNode::NativeFuncDeclNode(
    const size_t line,
    const size_t col,
    decltype(func_id) func_id,
    std::shared_ptr<ParamsDeclNode> params,
    std::shared_ptr<Type> return_type,
    std::string symbol) noexcept
    : StmtNode(ASTKind::NativeFuncDecl, line, col), func_id(std::move(func_id)), params(std::move(params)), return_type(std::move(return_type)), symbol(std::move(symbol)) {}

std::shared_ptr<NativeFunctionType> NativeFuncDeclNode::make_type(KernelNativeTask kernel_task) noexcept {
    decltype(NativeFunctionType::params_ty) params_ty;
    std::vector<std::string> names;
    params_ty.reserve(params->stmts.size());
    names.reserve(params->stmts.size());
    for (const auto& [name, type] : params->stmts) {
        params_ty.push_back(type);
        names.push_back(name);
    }
    return std::reinterpret_pointer_cast<NativeFunctionType>(
        type_pool.native_function(std::move(params_ty), return_type, symbol, std::move(names),
            kernel_task));
}

NativeFuncCallExpr::NativeFuncCallExpr(const SuffixParenNode *sp) noexcept
    : ExprNode(*sp), expr(sp->expr), suffix(sp->suffix),
      can_fast(sp->can_fast), pipe_first(sp->pipe_first),
      is_adt_constructor(sp->is_adt_constructor),
      adt_type_name(sp->adt_type_name), adt_constructor(sp->adt_constructor),
      argument_order(sp->argument_order) {
    kind = ASTKind::NativeFuncCall;
}

LoopStmtNode::LoopStmtNode(const size_t line, const size_t col, decltype(expr) expr, std::vector<std::shared_ptr<StmtNode> > body) noexcept
    : StmtNode(ASTKind::LoopStmt, line, col), expr(std::move(expr)), body(std::move(body)) {}

ContinueStmtNode::ContinueStmtNode(const size_t line, const size_t col) noexcept
    : StmtNode(ASTKind::ContinueStmt, line, col) {}

ImportStmtNode::ImportStmtNode(size_t line, size_t col, decltype(name) name) noexcept
    : StmtNode(ASTKind::ImportStmt, line, col), name(std::move(name)) {}

SymDeclNode::SymDeclNode(size_t line, size_t col, std::vector<std::string> ids) noexcept
    : StmtNode(ASTKind::SymDecl, line, col), ids(std::move(ids)) {}

ArrayLiteralNode::ArrayLiteralNode(const size_t line, const size_t col, decltype(exprs) exprs) noexcept
    : ExprNode(ASTKind::ArrayLiteral, line, col), exprs(std::move(exprs)) {}
