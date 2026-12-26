#include "mir_builder.hpp"
#include <lmcas/text.hpp>
#include <cassert>
#include <cstdlib>
#include <memory>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lmx::mir {

namespace {


bool is_named_type(const std::shared_ptr<Type>& type,
                   const std::string_view name) noexcept {
    return type && type->kind == TypeKind::Named &&
           std::static_pointer_cast<NamedType>(type)->name == name;
}

bool kernel_set_element(const std::shared_ptr<Type>& type) noexcept {
    if (type->kind == TypeKind::Numeric) return true;
    if (is_named_type(type, "vector") || is_named_type(type, "matrix") ||
        is_named_type(type, "tensor") || is_named_type(type, "quantity") ||
        is_named_type(type, "interval")) return true;
    if (!is_named_type(type, "set")) return false;
    const auto& arguments = std::static_pointer_cast<NamedType>(type)->args;
    return arguments.size() == 1 && kernel_set_element(arguments.front());
}

bool has_generic_identity(const Type* type) noexcept {
    if (!type) return false;
    switch (type->kind) {
    case TypeKind::Named:
        return !static_cast<const NamedType*>(type)->args.empty();
    case TypeKind::Array:
        return has_generic_identity(static_cast<const ArrayType*>(type)->type.get());
    case TypeKind::Tuple:
        for (const auto& element : static_cast<const TupleType*>(type)->tys)
            if (has_generic_identity(element.get())) return true;
        return false;
    case TypeKind::Nullable:
        return has_generic_identity(static_cast<const NullableType*>(type)->value_type.get());
    default:
        return false;
    }
}

std::shared_ptr<MirExpr> declare_type(std::shared_ptr<MirExpr> value,
                                    const std::shared_ptr<Type>& type) {
    if (!value || !has_generic_identity(type.get())) return value;
    if (value->kind == MirExprKind::Operate &&
        static_cast<const MirOperateExpr*>(value.get())->opcode == runtime::Opcode::DeclareType) {
        const auto& declared = static_cast<const MirDeclareTypeExpr*>(value.get())->type;
        if (declared == type || declared->equals(type.get())) return value;
    }
    return std::make_shared<MirDeclareTypeExpr>(std::move(value), type);
}


runtime::NativeAbiKind native_abi_kind(const std::shared_ptr<Type>& type) noexcept {
    using runtime::NativeAbiKind;
    if (!type || type->kind == TypeKind::None) return NativeAbiKind::Void;
    if (type->kind == TypeKind::Numeric) {
        const auto numeric = std::static_pointer_cast<NumericType>(type);
        if (numeric->constraint == runtime::NumericConstraint::Integer) return NativeAbiKind::Int64;
        if (numeric->constraint == runtime::NumericConstraint::Real) return NativeAbiKind::Double;
        return NativeAbiKind::Value;
    }
    if (type->kind == TypeKind::String) return NativeAbiKind::Text;
    if (type->kind == TypeKind::Function) return NativeAbiKind::Value;
    if (type->kind == TypeKind::Basic) {
        switch (std::static_pointer_cast<BasicType>(type)->type) {
        case runtime::ValueKind::Bool: return NativeAbiKind::Bool;
        case runtime::ValueKind::C_Ptr: return NativeAbiKind::Pointer;
        case runtime::ValueKind::C_VaList: return NativeAbiKind::VarArgs;
        case runtime::ValueKind::C_TextObj: return NativeAbiKind::TextObject;
        default: return NativeAbiKind::Value;
        }
    }
    return NativeAbiKind::Value;
}

std::vector<runtime::NativeAbiKind> native_argument_kinds(
    const ExprsNode* arguments, const std::vector<size_t>& order) {
    const size_t count = arguments ? arguments->exprs.size() : 0;
    std::vector<runtime::NativeAbiKind> kinds(count);
    for (size_t i = 0; i < count; ++i) {
        const auto& argument = arguments->exprs[i];
        auto kind = native_abi_kind(argument->type);
        if (argument->type->kind == TypeKind::Numeric &&
            std::static_pointer_cast<NumericType>(argument->type)->constraint == runtime::NumericConstraint::Any &&
            argument->proven_constraint == runtime::NumericConstraint::Integer)
            kind = runtime::NativeAbiKind::Int64;
        kinds[order.empty() ? i : order[i]] = kind;
    }
    return kinds;
}

class Builder {
    std::vector<std::string> break_labels;
    std::vector<std::string> continue_labels;
    MirModule &module_;
    std::vector<std::shared_ptr<MirNode>> *emit_target_ = &module_.nodes;
    size_t temp_counter_ = 0;
    size_t label_counter_ = 0;
    const ExprNode* current_expr_ = nullptr;

    void mark_source(MirExpr* value) const noexcept {
        if (!current_expr_ || !value || value->kind != MirExprKind::Operate) return;
        auto* op = static_cast<MirOperateExpr*>(value);
        if (op->line) return;
        op->line = static_cast<uint32_t>(current_expr_->line);
        op->col = static_cast<uint32_t>(current_expr_->col);
    }

    std::string new_temp() noexcept {
        return ".t" + std::to_string(temp_counter_++);
    }

    std::string new_label() noexcept {
        return ".L" + std::to_string(label_counter_++);
    }

    void emit(std::shared_ptr<MirNode> node) const noexcept {
        emit_target_->push_back(std::move(node));
    }

    void emit_label(const std::string &name) const noexcept {
        emit(std::make_shared<MirLabel>(name));
    }

    void emit_expr(std::shared_ptr<MirExpr> expr) const noexcept {
        emit(std::make_shared<MirExprNode>(std::move(expr)));
    }

    std::shared_ptr<MirRefExpr> ensure_temp(std::shared_ptr<MirExpr> expr) noexcept {
        if (expr->kind == MirExprKind::Ref) {
            if (const auto &ref = reinterpret_cast<MirRefExpr &>(*expr);
                ref.is_temp) return std::static_pointer_cast<MirRefExpr>(std::move(expr));
        }
        return temp_assign(std::move(expr));
    }

    std::shared_ptr<MirRefExpr> temp_assign(std::shared_ptr<MirExpr> expr) {
        mark_source(expr.get());
        auto name = new_temp();
        emit(std::make_shared<MirTempAssign>(name, std::move(expr)));
        return std::make_shared<MirRefExpr>(name, true);
    }

    [[nodiscard]] std::shared_ptr<MirRefExpr> emit_to_temp(const std::string &name, std::shared_ptr<MirExpr> expr) const {
        emit(std::make_shared<MirTempAssign>(name, std::move(expr)));
        return std::make_shared<MirRefExpr>(name, true);
    }


    static runtime::Opcode::Opcode binary_opcode(const BinaryNode::Op op) {
        using namespace runtime;
        switch (op) {
        case BinaryNode::Op::Bind: return Opcode::RuleNew;
        case BinaryNode::Op::Add: return Opcode::IAdd;
        case BinaryNode::Op::Sub: return Opcode::ISub;
        case BinaryNode::Op::Mul: return Opcode::IMul;
        case BinaryNode::Op::Div: return Opcode::IDiv;
        case BinaryNode::Op::Mod: return Opcode::IMod;
        case BinaryNode::Op::Pow: return Opcode::IPow;
        case BinaryNode::Op::Eq: return Opcode::ICmpEq;
        case BinaryNode::Op::Ne: return Opcode::ICmpNe;
        case BinaryNode::Op::Lt: return Opcode::ICmpLt;
        case BinaryNode::Op::Le: return Opcode::ICmpLe;
        case BinaryNode::Op::Gt: return Opcode::ICmpGt;
        case BinaryNode::Op::Ge: return Opcode::ICmpGe;
        case BinaryNode::Op::Equivalent: return Opcode::Equivalent;
        case BinaryNode::Op::And: return Opcode::And;
        case BinaryNode::Op::Or: return Opcode::Or;
        default: std::unreachable();
        }
    }

    std::shared_ptr<MirExpr> eval(ExprNode *expr);
    std::shared_ptr<MirExpr> eval_value(ExprNode *expr);

    std::shared_ptr<MirExpr> eval_suffix_bracket(SuffixBracketNode* bracket) {
        auto target = ensure_temp(eval(bracket->expr.get()));
        auto index = ensure_temp(eval(bracket->suffix.get()));
        return temp_assign(std::make_shared<MirArrLoadExpr>(
            std::move(target), std::move(index)));
    }

    std::shared_ptr<MirExpr> scale_coefficient(std::shared_ptr<MirExpr> value,
                                             const lmcas::Expression& ratio) {
        if (lmcas::same_structure(ratio, UnitDefinition{}.value.scale_to_base())) return value;
        runtime::MathScope scope;
        auto input = ensure_temp(std::move(value));
        auto factor = ensure_temp(std::make_shared<MirLiteralExpr>(MirLiteralKind::ExactRecord,
            compiler_math(lmcas::encode(ratio, scope.context()))));
        return temp_assign(std::make_shared<MirBinaryExpr>(
            runtime::Opcode::IMul, std::move(input), std::move(factor)));
    }

    std::shared_ptr<MirExpr> convert_coefficient(std::shared_ptr<MirExpr> value,
        const std::shared_ptr<Type>& source, const std::shared_ptr<Type>& target) {
        if (!numeric_conversion_required(source.get(), target.get())) return value;
        if (source->kind == TypeKind::Numeric && target->kind == TypeKind::Numeric) {
            runtime::MathScope scope;
            const auto ratio = compiler_math(lmcas::divide(
                std::static_pointer_cast<NumericType>(source)->unit.value.scale_to_base(),
                std::static_pointer_cast<NumericType>(target)->unit.value.scale_to_base(), scope.context()));
            return scale_coefficient(std::move(value), ratio);
        }
        return temp_assign(std::make_shared<MirConvertNumericExpr>(
            ensure_temp(std::move(value)), source, target));
    }

    std::shared_ptr<MirExpr> eval_argument(ExprNode* argument) {
        return eval(argument->kind == ASTKind::Converted &&
            static_cast<ConvertedExprNode*>(argument)->defer_to_call
            ? static_cast<ConvertedExprNode*>(argument)->expr.get() : argument);
    }

    void convert_arguments(const ExprsNode* suffix, const std::vector<size_t>& order,
                           std::vector<std::shared_ptr<MirRefExpr>>& arguments) {
        for (size_t i = 0; i < arguments.size(); ++i) {
            const auto* argument = suffix->exprs[i].get();
            if (argument->kind != ASTKind::Converted) continue;
            const auto* converted = static_cast<const ConvertedExprNode*>(argument);
            if (!converted->defer_to_call) continue;
            const auto slot = order.empty() ? i : order[i];
            arguments[slot] = ensure_temp(convert_coefficient(arguments[slot],
                converted->expr->type, converted->type));
        }
    }

    std::shared_ptr<MirRefExpr> string_arg(std::string value) {
        return ensure_temp(std::make_shared<MirLiteralExpr>(
            MirLiteralKind::String, std::move(value)));
    }

    std::vector<std::shared_ptr<MirExpr>> eval_elements(
        const std::vector<std::shared_ptr<ExprNode>>& exprs) {
        std::vector<std::shared_ptr<MirExpr>> elements;
        elements.reserve(exprs.size());
        for (const auto& expr : exprs) {
            // Keep each element's instructions with its value until the container consumes it.
            std::vector<std::shared_ptr<MirNode>> nodes;
            auto* parent = std::exchange(emit_target_, &nodes);
            auto value = eval(expr.get());
            if (value->kind == MirExprKind::Operate)
                value = ensure_temp(std::move(value));
            emit_target_ = parent;
            if (!nodes.empty())
                value = std::make_shared<MirBlockExpr>(std::move(nodes), std::move(value));
            elements.push_back(std::move(value));
        }
        return elements;
    }

    std::shared_ptr<MirExpr> eval_call(ExprNode* callee, const ExprsNode* suffix,
                                      const std::vector<size_t>& order, bool pipe_first) {
        const size_t count = suffix ? suffix->exprs.size() : 0;
        std::vector<std::shared_ptr<MirRefExpr>> args(count);
        const auto argument = [&](size_t i) {
            args[order.empty() ? i : order[i]] = ensure_temp(eval_argument(suffix->exprs[i].get()));
        };
        if (pipe_first) argument(0);
        auto target = ensure_temp(eval(callee));
        for (size_t i = pipe_first ? 1 : 0; i < count; ++i) argument(i);
        convert_arguments(suffix, order, args);

        bool variadic = false;
        if (callee->type->kind == TypeKind::NativeFunction) {
            variadic = static_cast<const NativeFunctionType*>(callee->type.get())->have_va_list();
        } else if (callee->type->kind == TypeKind::Function) {
            const auto* function = static_cast<const FunctionType*>(callee->type.get());
            variadic = function->dynamic_arity && function->ret_ty->kind == TypeKind::Unknown;
        }
        if (variadic)
            return std::make_shared<MirCallExpr>(std::move(target), std::move(args), true,
                native_argument_kinds(suffix, order));
        return std::make_shared<MirCallExpr>(std::move(target), std::move(args));
    }

    std::shared_ptr<MirExpr> process_block(const BlockExprNode *block) {
        std::shared_ptr<MirExpr> block_val;
        for (auto &stmt : block->stmts) {
            if (stmt->kind == ASTKind::TailReturn) {
                const auto *tr = reinterpret_cast<TailReturnNode *>(stmt.get());
                block_val = eval(tr->expr.get());
            } else {
                process(stmt.get());
            }
        }
        return block_val;
    }

public:
    explicit Builder(MirModule &mod) noexcept : module_(mod)  {}

    void process(StmtNode *stmt) {
        switch (stmt->kind) {
        case ASTKind::ExprStmt: {
            const auto *node = reinterpret_cast<ExprStmtNode *>(stmt);
            auto e = eval(node->expr.get());
            if (e) emit_expr(std::move(e));
            break;
        }
        case ASTKind::Return: {
            const auto *node = reinterpret_cast<ReturnNode *>(stmt);
            auto val = eval(node->expr.get());
            emit_expr(std::make_shared<MirRetExpr>(ensure_temp(std::move(val))));
            break;
        }
        case ASTKind::TailReturn: {
            const auto *node = reinterpret_cast<TailReturnNode *>(stmt);
            auto val = eval(node->expr.get());
            emit_expr(std::make_shared<MirRetExpr>(ensure_temp(std::move(val))));
            break;
        }
        case ASTKind::BreakStmt: {
            emit(std::make_shared<MirExprNode>(std::make_shared<MirGotoExpr>(break_labels.back())));
            break;
        }
        case ASTKind::ContinueStmt: {
            emit(std::make_shared<MirExprNode>(std::make_shared<MirGotoExpr>(continue_labels.back())));
            break;
        }
        case ASTKind::VarDecl: {
            if (auto *node = reinterpret_cast<VarDeclNode *>(stmt); node->init_value && !node->is_constant) {
                auto val = eval(node->init_value.get());
                emit(std::make_shared<MirAssign>(
                    node->compiled_symbol.empty() ? node->id : node->compiled_symbol, std::move(val)));
            }
            break;
        }
        case ASTKind::TupleDecl: {
            const auto* node = static_cast<const TupleDeclNode*>(stmt);
            auto value = eval(node->init_value.get());
            size_t count = node->bindings.size();
            while (count && node->bindings[count - 1]->id == "_") --count;
            if (!count) {
                emit_expr(std::move(value));
                break;
            }
            auto target = ensure_temp(std::move(value));
            for (size_t i = 0; i < count; ++i) {
                const auto& binding = node->bindings[i];
                if (binding->id == "_") continue;
                auto field = std::make_shared<MirTupleGetExpr>(target, static_cast<uint8_t>(i));
                field->keep_target = i + 1 < count;
                emit(std::make_shared<MirAssign>(
                    binding->compiled_symbol.empty() ? binding->id : binding->compiled_symbol,
                    declare_type(std::move(field), binding->type)));
            }
            break;
        }
        case ASTKind::AssignStmt: {
            const auto *node = reinterpret_cast<AssignStmtNode *>(stmt);
            auto val = eval(node->rhs.get());
            if (node->lhs->kind == ASTKind::SuffixBracket) {
                val = ensure_temp(std::move(val));
                std::vector<SuffixBracketNode*> path;
                auto* root = node->lhs.get();
                while (root->kind == ASTKind::SuffixBracket) {
                    auto* index = static_cast<SuffixBracketNode*>(root);
                    path.push_back(index);
                    root = index->expr.get();
                }
                std::vector<std::shared_ptr<MirExpr>> indices;
                for (auto* index : path | std::views::reverse)
                    indices.push_back(ensure_temp(eval(index->suffix.get())));
                const auto* id = static_cast<IdentifierNode*>(root);
                emit(std::make_shared<MirPathStore>(
                    id->compiled_symbol.empty() ? id->id : id->compiled_symbol,
                    std::move(indices), std::move(val)));
            } else if (node->lhs->kind == ASTKind::Identifier) {
                auto *id = reinterpret_cast<IdentifierNode *>(node->lhs.get());
                emit(std::make_shared<MirAssign>(
                    id->compiled_symbol.empty() ? id->id : id->compiled_symbol, std::move(val)));
            } else {
                eval(node->lhs.get());
            }
            break;
        }
        case ASTKind::SymDecl:
            break;
        case ASTKind::FuncImpl: {
            auto *func = reinterpret_cast<FuncImplNode *>(stmt);
            if (!func->block) break;
            const auto save_tc = temp_counter_;
            const auto save_lc = label_counter_;
            const auto save_target = emit_target_;

            std::vector<std::shared_ptr<MirNode>> body;
            emit_target_ = &body;

            auto body_val = process_block(reinterpret_cast<BlockExprNode*>(func->block.get()));
            if (body_val) {
                emit_expr(std::make_shared<MirRetExpr>(ensure_temp(std::move(body_val))));
            } else {
                emit_expr(std::make_shared<MirRetVoidExpr>());
            }

            emit_target_ = save_target;
            temp_counter_ = save_tc;
            label_counter_ = save_lc;

            std::vector<std::string> params;
            if (func->params) {
                for (auto &key: func->params->stmts | std::views::keys) {
                    params.push_back(key);
                }
            }
            emit(std::make_shared<MirFuncDefine>(
                func->compiled_symbol.empty() ? func->func_id
                                              : func->compiled_symbol,
                std::move(params), std::move(body), func->make_type()));
            break;
        }
        case ASTKind::LoopStmt: {
            const auto* node = static_cast<LoopStmtNode*>(stmt);
            const bool counted = node->expr && !node->conditional;
            const auto counter = counted ? new_temp() : std::string{};
            const auto start = new_label();
            const auto end = new_label();
            if (counted) {
                emit(std::make_shared<MirAssign>(counter,
                    std::make_shared<MirUnaryExpr>(runtime::Opcode::CountInit,
                        ensure_temp(eval(node->expr.get())))));
            }
            emit_label(start);
            if (node->conditional)
                emit_expr(std::make_shared<MirIfFalseExpr>(ensure_temp(eval(node->expr.get())), end));
            else if (counted)
                emit_expr(std::make_shared<MirCountNextExpr>(counter, end));
            continue_labels.push_back(start);
            break_labels.push_back(end);
            for (const auto& s : node->body) process(s.get());
            emit_expr(std::make_shared<MirGotoExpr>(start));
            emit_label(end);
            if (counted)
                emit(std::make_shared<MirAssign>(counter,
                    std::make_shared<MirLiteralExpr>(MirLiteralKind::Null, "")));
            continue_labels.pop_back();
            break_labels.pop_back();
            break;
        }
        default:
            break;
        }
    }

    void build_native_decl(NativeFuncDeclNode *node) const noexcept {
        std::vector<runtime::NativeAbiKind> params;
        std::vector<std::shared_ptr<Type>> contracts;
        const bool builtin = node->symbol.starts_with('@') && module_.lib_name == "liblamina";
        params.reserve(node->params->stmts.size());
        contracts.reserve(node->params->stmts.size());
        for (const auto& ty : node->params->stmts | std::views::values) {
            params.push_back(builtin ? runtime::NativeAbiKind::Value : native_abi_kind(ty));
            contracts.push_back(ty);
        }
        auto ret_ty = builtin ? runtime::NativeAbiKind::Value : native_abi_kind(node->return_type);
        if (!builtin && node->return_type->kind == TypeKind::Basic &&
            std::static_pointer_cast<BasicType>(node->return_type)->type == runtime::ValueKind::Null)
            ret_ty = runtime::NativeAbiKind::Void;
        emit(std::make_shared<MirNativeFuncDefine>(node->compiled_symbol, node->symbol,
            std::move(params), ret_ty, std::move(contracts), node->return_type));
    }



    void build(const Module *ast_mod) {

        for (auto& n : ast_mod->native_funcs) {
            build_native_decl(n.get());
        }

        for (auto &decl : ast_mod->decls) {
            process(decl.get());
        }
        for (const auto& builtin : ast_mod->builtin_functions) {
            std::vector<std::shared_ptr<MirNode>> body;
            switch (builtin.kind) {
            case SyntheticBuiltinKind::Raise:
                body.push_back(std::make_shared<MirExprNode>(
                    std::make_shared<MirRaiseExpr>(
                        std::make_shared<MirRefExpr>(
                            builtin.parameter_name, false))));
                break;
            }
            emit(std::make_shared<MirFuncDefine>(
                builtin.compiled_symbol,
                std::vector<std::string>{builtin.parameter_name},
                std::move(body),
                type_pool.function({builtin.parameter_type}, builtin.return_type)));
        }
    }
};

std::shared_ptr<MirExpr> Builder::eval(ExprNode *expr) {
    const auto* parent = std::exchange(current_expr_, expr);
    auto value = eval_value(expr);
    mark_source(value.get());
    current_expr_ = parent;
    if (expr->kind == ASTKind::Identifier && !expr->declared_type)
        return value;
    return declare_type(std::move(value), expr->declared_type ? expr->declared_type : expr->type);
}

std::shared_ptr<MirExpr> Builder::eval_value(ExprNode *expr) {
    if (expr->constant_value) {
        if (expr->kind == ASTKind::DotExpr) {
            const auto* member = static_cast<const DotExprNode*>(expr);
            if (!static_module_reference(member->expr.get()))
                emit_expr(eval(member->expr.get()));
        }
        runtime::MathScope scope;
        const auto& value = *expr->constant_value;
        if (value.kind() == lmcas::ExpressionKind::Symbol)
            return std::make_shared<MirUnaryExpr>(runtime::Opcode::Symbol,
                string_arg(std::string(value.symbol_name())));
        const auto properties = value.number_properties();
        const bool exact_rational = value.kind() == lmcas::ExpressionKind::Number &&
            properties && properties->finite && value.precision() == 0;
        return std::make_shared<MirLiteralExpr>(
            exact_rational ? MirLiteralKind::ExactRecord : MirLiteralKind::MathRecord,
            compiler_math(lmcas::encode(value, scope.context())));
    }
    switch (expr->kind) {
    case ASTKind::Literal: {
        auto *lit = reinterpret_cast<LiteralNode *>(expr);
        switch (lit->kind) {
        case LiteralNode::Kind::Integer:
            return std::make_shared<MirLiteralExpr>(
                MirLiteralKind::Integer, lit->val);
        case LiteralNode::Kind::Float:
            return std::make_shared<MirLiteralExpr>(
                MirLiteralKind::Float, lit->val);
        case LiteralNode::Kind::String:
            return std::make_shared<MirLiteralExpr>(
                MirLiteralKind::String, lit->val);
        case LiteralNode::Kind::Boolean:
            return std::make_shared<MirLiteralExpr>(
                MirLiteralKind::Boolean, lit->val);
        case LiteralNode::Kind::Null:
            return std::make_shared<MirLiteralExpr>(
                MirLiteralKind::Null, lit->val);
        }
        std::abort();
    }
    case ASTKind::Checked: {
        const auto* checked = static_cast<CheckedExprNode*>(expr);
        if (checked->check == CheckedExprNode::Check::NumericConstraint &&
            (checked->type->kind != TypeKind::Numeric ||
             std::static_pointer_cast<NumericType>(checked->type)->has_unit))
            return std::make_shared<MirCheckContractExpr>(
                ensure_temp(eval(checked->expr.get())), checked->type);
        runtime::Opcode::Opcode opcode;
        switch (checked->check) {
        case CheckedExprNode::Check::NumericConstraint: opcode = runtime::Opcode::CheckNumeric; break;
        case CheckedExprNode::Check::ConcreteInt64: opcode = runtime::Opcode::CheckInt64; break;
        case CheckedExprNode::Check::Condition: opcode = runtime::Opcode::CheckCondition; break;
        default: std::abort();
        }
        auto constraint = static_cast<uint8_t>(checked->constraint);
        return std::make_shared<MirUnaryExpr>(opcode,
            ensure_temp(eval(checked->expr.get())), constraint);
    }
    case ASTKind::Converted: {
        const auto* converted = static_cast<const ConvertedExprNode*>(expr);
        return convert_coefficient(eval(converted->expr.get()),
            converted->expr->type, converted->type);
    }
    case ASTKind::EquivalenceLiteral:
        return std::make_shared<MirLiteralExpr>(MirLiteralKind::Equivalence,
            std::to_string(static_cast<EquivalenceLiteralNode*>(expr)->state));
    case ASTKind::UnitAnnotated: {
        const auto* unit = static_cast<UnitAnnotatedExprNode*>(expr);
        return eval(unit->value.get());
    }
    case ASTKind::Identifier: {
        auto *id = reinterpret_cast<IdentifierNode *>(expr);
        if (id->id == "I" && expr->type->kind == TypeKind::Numeric)
            return std::make_shared<MirUnaryExpr>(runtime::Opcode::ImaginaryUnit, nullptr);
        return std::make_shared<MirRefExpr>(
            id->compiled_symbol.empty() ? id->id : id->compiled_symbol, false);
    }
    case ASTKind::Unary: {
        const auto* un = static_cast<UnaryNode*>(expr);
        if (un->op == UnaryNode::Op::Pos) return eval(un->expr.get());
        if (un->op == UnaryNode::Op::Neg && un->expr->kind == ASTKind::Literal) {
            const auto* literal = static_cast<LiteralNode*>(un->expr.get());
            if (literal->kind == LiteralNode::Kind::Integer ||
                literal->kind == LiteralNode::Kind::Float)
                return std::make_shared<MirLiteralExpr>(
                    literal->kind == LiteralNode::Kind::Integer
                        ? MirLiteralKind::Integer : MirLiteralKind::Float,
                    "-" + literal->val);
        }
        return std::make_shared<MirUnaryExpr>(
            un->op == UnaryNode::Op::Not ? runtime::Opcode::Not : runtime::Opcode::INeg,
            ensure_temp(eval(un->expr.get())));
    }
    case ASTKind::Binary: {
        auto *bin = reinterpret_cast<BinaryNode *>(expr);
        if (bin->op == BinaryNode::Op::In || bin->op == BinaryNode::Op::NotIn) {
            auto element = ensure_temp(eval(bin->lhs.get()));
            auto container = ensure_temp(eval(bin->rhs.get()));
            return temp_assign(std::make_shared<MirContainsExpr>(
                std::move(element), std::move(container), bin->op == BinaryNode::Op::NotIn));
        }
        const bool set_difference =
            bin->op == BinaryNode::Op::Sub &&
            is_named_type(bin->lhs->type, "set");
        if (bin->op == BinaryNode::Op::SetUnion ||
            bin->op == BinaryNode::Op::SetIntersection ||
            bin->op == BinaryNode::Op::SetSymmetricDifference ||
            bin->op == BinaryNode::Op::Subset ||
            set_difference) {
            runtime::Opcode::Opcode opcode;
            switch (bin->op) {
            case BinaryNode::Op::SetUnion:
                opcode = runtime::Opcode::SetUnion;
                break;
            case BinaryNode::Op::SetIntersection:
                opcode = runtime::Opcode::SetIntersection;
                break;
            case BinaryNode::Op::SetSymmetricDifference:
                opcode = runtime::Opcode::SetSymmetricDifference;
                break;
            case BinaryNode::Op::Subset:
                opcode = runtime::Opcode::SetSubset;
                break;
            case BinaryNode::Op::Sub:
                opcode = runtime::Opcode::SetDifference;
                break;
            default:
                std::unreachable();
            }
            auto lhs = ensure_temp(eval(bin->lhs.get()));
            auto rhs = ensure_temp(eval(bin->rhs.get()));
            return temp_assign(std::make_shared<MirBinaryExpr>(opcode, std::move(lhs), std::move(rhs)));
        }
        switch (bin->op) {
        case BinaryNode::Op::And:
        case BinaryNode::Op::Or:
            if (expr->type->kind == TypeKind::Numeric) {
                auto lhs = ensure_temp(eval(bin->lhs.get()));
                auto rhs = ensure_temp(eval(bin->rhs.get()));
                return temp_assign(std::make_shared<MirBinaryExpr>(
                    binary_opcode(bin->op), std::move(lhs), std::move(rhs)));
            }
            break;
        default: break;
        }
        switch (bin->op) {
        case BinaryNode::Op::And: {
            auto false_label = new_label();
            auto end_label = new_label();
            auto result_name = new_temp();
            auto lhs = ensure_temp(eval(bin->lhs.get()));
            emit_expr(std::make_shared<MirIfFalseExpr>(lhs, false_label));
            auto _1 = emit_to_temp(result_name, eval(bin->rhs.get()));
            emit_expr(std::make_shared<MirGotoExpr>(end_label));
            emit_label(false_label);
            auto false_lit = std::make_shared<MirLiteralExpr>(MirLiteralKind::Boolean, "false");
            auto _2 = emit_to_temp(result_name, std::move(false_lit));
            emit_label(end_label);
            auto result_ref = std::make_shared<MirRefExpr>(result_name, true);
            return result_ref;
        }
        case BinaryNode::Op::Or: {
            auto true_label = new_label();
            auto end_label = new_label();
            auto result_name = new_temp();
            auto lhs = ensure_temp(eval(bin->lhs.get()));
            emit_expr(std::make_shared<MirIfTrueExpr>(lhs, true_label));
            auto _2 = emit_to_temp(result_name, eval(bin->rhs.get()));
            emit_expr(std::make_shared<MirGotoExpr>(end_label));
            emit_label(true_label);
            auto true_lit = std::make_shared<MirLiteralExpr>(MirLiteralKind::Boolean, "true");
            auto _ = emit_to_temp(result_name, std::move(true_lit));
            emit_label(end_label);
            auto result_ref = std::make_shared<MirRefExpr>(result_name, true);
            return result_ref;
        }
        default: {
            auto lhs = ensure_temp(eval(bin->lhs.get()));
            auto rhs = ensure_temp(eval(bin->rhs.get()));
            return temp_assign(std::make_shared<MirBinaryExpr>(
                binary_opcode(bin->op), std::move(lhs), std::move(rhs)));
        }
        }
    }
    case ASTKind::LiteralPayload: {
        auto *payload = reinterpret_cast<LiteralPayloadNode *>(expr);
        std::vector<std::shared_ptr<MirRefExpr>> elements;
        elements.reserve(payload->elements.size());
        for (auto& element : payload->elements) {
            auto value = eval(element.get());
            elements.push_back(ensure_temp(std::move(value)));
        }
        const auto& arguments = std::static_pointer_cast<NamedType>(payload->type)->args;
        const bool generic_set = payload->payload_kind == LiteralPayloadNode::Kind::Set &&
            (arguments.size() != 1 || !kernel_set_element(arguments.front()));
        return std::make_shared<MirLiteralNewExpr>(
            payload->payload_kind, std::move(elements),
            payload->lower_closed, payload->upper_closed, generic_set);
    }
    case ASTKind::Block: {
        auto *block = reinterpret_cast<BlockExprNode *>(expr);
        return process_block(block);
    }
    case ASTKind::SuffixParen: {
        const auto* call = static_cast<SuffixParenNode*>(expr);
        return eval_call(call->expr.get(), call->suffix.get(), call->argument_order, call->pipe_first);
    }
    case ASTKind::SuffixBracket:
        return eval_suffix_bracket(
            reinterpret_cast<SuffixBracketNode*>(expr));
    case ASTKind::IfExpr: {
        auto *if_expr = reinterpret_cast<IfExprNode *>(expr);
        auto else_label = new_label();
        auto end_label = new_label();
        std::string result_name;
        if (expr->have_ret_value()) result_name = new_temp();


        auto cond = ensure_temp(eval(if_expr->cond.get()));
        emit_expr(std::make_shared<MirIfFalseExpr>(cond, else_label));

        if (auto e = eval(if_expr->then.get()); e) {
            auto _ = emit_to_temp(result_name, e);
        }
        emit_expr(std::make_shared<MirGotoExpr>(end_label));

        emit_label(else_label);
        if (if_expr->els) {

            if (auto e = eval(if_expr->els.get()); e) {
                auto _ = emit_to_temp(result_name, e);
            }
        }
        emit_label(end_label);
        if (expr->have_ret_value()) return std::make_shared<MirRefExpr>(result_name, true);
        return nullptr;
    }
    case ASTKind::AsExpr: {
        const auto* as = static_cast<AsExprNode*>(expr);
        auto value = ensure_temp(eval(as->expr.get()));
        switch (as->cast_kind) {
        case AsExprNode::Kind::Type: return value;
        case AsExprNode::Kind::Unit:
            return convert_coefficient(std::move(value), as->expr->type, as->type);
        case AsExprNode::Kind::Num:
            return scale_coefficient(std::move(value),
                std::static_pointer_cast<NumericType>(as->expr->type)->unit.value.scale_to_base());
        case AsExprNode::Kind::Scalar:
            return value;
        }
        std::unreachable();
    }
    case ASTKind::NativeFuncCall: {
        const auto* call = static_cast<NativeFuncCallExpr*>(expr);
        return eval_call(call->expr.get(), call->suffix.get(), call->argument_order, call->pipe_first);
    }
    case ASTKind::DotExpr: {
        const auto *dot = reinterpret_cast<DotExprNode *>(expr);
        if (dot->expr->type->kind == TypeKind::Array && dot->rhs->id == "length")
            return std::make_shared<MirUnaryExpr>(runtime::Opcode::ArrayLength,
                                                 ensure_temp(eval(dot->expr.get())));
        std::shared_ptr<MirRefExpr> mod_ref;
        std::string mod_name;
        if (dot->expr->type->kind == TypeKind::Module) {
            mod_name = static_cast<const ModuleType*>(dot->expr->type.get())->target_path;
            if (!static_module_reference(dot->expr.get()))
                emit_expr(eval(dot->expr.get()));
            mod_ref = temp_assign(
                std::make_shared<MirGetModuleExpr>(mod_name));
        } else {
            mod_ref = temp_assign(eval(dot->expr.get()));
        }
        const auto& symbol = dot->compiled_symbol.empty() ? dot->rhs->id : dot->compiled_symbol;
        return temp_assign(std::make_shared<MirGetModuleAttrExpr>(
            std::move(mod_ref), std::move(mod_name), symbol, expr->type->kind == TypeKind::NativeFunction));
    }
    case ASTKind::ArrayLiteral: {
        const auto* array = static_cast<ArrayLiteralNode*>(expr);
        return std::make_shared<MirArrayExpr>(array->is_constant(), eval_elements(array->exprs));
    }
    case ASTKind::TupleLiteral: {
        const auto* tuple = static_cast<TupleLiteralNode*>(expr);
        return std::make_shared<MirTupleExpr>(tuple->is_constant(), eval_elements(tuple->exprs));
    }
    case ASTKind::TupleGetExpr: {
        auto* tg = reinterpret_cast<TupleGetExprNode*>(expr);
        auto target = ensure_temp(eval(tg->tup.get()));
        return temp_assign(std::make_shared<MirTupleGetExpr>(std::move(target), tg->i));
    }
    default:
        std::unreachable();
    }
    std::unreachable();
    return nullptr;
}
} // namespace

MirModule MirBuilder::from_ast_module(const std::shared_ptr<Module> &ast) {
    MirModule mod;
    mod.source_name = ast->name;
    mod.lib_name = ast->lib_name;
    mod.contract_declarations = ast->contract_declarations;
    const auto add_module = [&](const auto& self, const std::shared_ptr<ModuleType>& type) -> void {
        if (!mod.imports.emplace(type->target_path, type).second) return;
        for (const auto& exported : type->exports) {
            if (exported.type->kind != TypeKind::Module) continue;
            self(self, std::static_pointer_cast<ModuleType>(exported.type));
        }
    };
    for (const auto& imported : ast->imports | std::views::values)
        add_module(add_module, imported);
    Builder builder(mod);
    builder.build(ast.get());
    return mod;
}

} // namespace lmx::mir
