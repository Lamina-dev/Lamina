#include "mir_builder.hpp"
#include <lmcas/text.hpp>
#include <cassert>
#include <cstdlib>
#include <functional>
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

    std::string new_temp() noexcept {
        return "_" + std::to_string(temp_counter_++);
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

    static std::string dotted_name(const ExprNode *expr) {
        if (expr->kind == ASTKind::Identifier) {
            return reinterpret_cast<const IdentifierNode *>(expr)->id;
        }
        if (expr->kind != ASTKind::DotExpr) {
            return {};
        }
        const auto *dot = reinterpret_cast<const DotExprNode *>(expr);
        auto lhs = dotted_name(dot->expr.get());
        if (lhs.empty()) {
            return {};
        }
        return lhs + "." + dot->rhs->id;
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




    std::shared_ptr<MirExpr> eval_match(MatchExprNode *node) {
        std::vector<std::string> pattern_locals;
        const auto save_pattern_value = [&](std::shared_ptr<MirExpr> value) {
            const auto name = new_temp();
            pattern_locals.push_back(name);
            emit(std::make_shared<MirAssign>(name, std::move(value)));
            return std::make_shared<MirRefExpr>(name, false);
        };
        const auto target = save_pattern_value(eval(node->target.get()));
        const auto end_label = new_label();
        const auto result_name = new_temp();

        std::function<void(const Pattern&, const std::shared_ptr<MirExpr>&, const std::string&)> emit_pattern;
        emit_pattern = [&](const Pattern& pattern, const std::shared_ptr<MirExpr>& value, const std::string& fail_label) {
            switch (pattern.kind) {
            case Pattern::Kind::Wildcard:
                break;
            case Pattern::Kind::Binding:
                emit(std::make_shared<MirAssign>(pattern.compiled_symbol, value));
                pattern_locals.push_back(pattern.compiled_symbol);
                break;
            case Pattern::Kind::Literal: {
                auto literal = eval(pattern.literal.get());
                emit_expr(std::make_shared<MirIfFalseExpr>(
                    std::make_shared<MirBinaryExpr>(runtime::Opcode::ICmpEq, value, literal), fail_label));
                break;
            }
            case Pattern::Kind::Constructor: {
                if (pattern.adt_type_name == "Equivalence") {
                    const auto state = pattern.name == "Equivalent" ? "0"
                        : pattern.name == "Different" ? "1" : "2";
                    emit_expr(std::make_shared<MirIfFalseExpr>(
                        std::make_shared<MirBinaryExpr>(runtime::Opcode::ICmpEq, value,
                            std::make_shared<MirLiteralExpr>(MirLiteralKind::Equivalence, state)),
                        fail_label));
                    break;
                }
                emit_expr(std::make_shared<MirIfFalseExpr>(
                    std::make_shared<MirAdtIsExpr>(value, pattern.adt_type_name, pattern.name), fail_label));
                for (size_t i = 0; i < pattern.fields.size(); ++i) {
                    auto field = save_pattern_value(declare_type(
                        std::make_shared<MirAdtGetExpr>(value, static_cast<uint8_t>(i)),
                        pattern.fields[i].type));
                    emit_pattern(pattern.fields[i], field, fail_label);
                }
                break;
            }
            }
        };

        for (size_t i = 0; i < node->arms.size(); ++i) {
            const auto next_label = new_label();
            emit_pattern(node->arms[i].pattern, target, next_label);
            if (node->arms[i].guard) {
                emit_expr(std::make_shared<MirIfFalseExpr>(eval(node->arms[i].guard.get()), next_label));
            }
            auto value = eval(node->arms[i].value.get());
            // Statement-only arms still contribute a null value to the match.
            if (!value)
                value = std::make_shared<MirLiteralExpr>(MirLiteralKind::Null, "");
            const auto result = emit_to_temp(result_name, std::move(value));
            emit_expr(std::make_shared<MirGotoExpr>(end_label));
            emit_label(next_label);
        }
        emit_label(end_label);
        for (const auto& name : pattern_locals)
            emit(std::make_shared<MirAssign>(name,
                std::make_shared<MirLiteralExpr>(MirLiteralKind::Null, "")));
        return std::make_shared<MirRefExpr>(result_name, true);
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
        case ASTKind::TypeDecl:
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
            const auto counter = new_temp();
            const auto start = new_label();
            const auto next = new_label();
            const auto end = new_label();
            if (node->expr) {
                emit(std::make_shared<MirAssign>(counter,
                    std::make_shared<MirUnaryExpr>(runtime::Opcode::CountInit,
                        ensure_temp(eval(node->expr.get())))));
            }
            continue_labels.push_back(next);
            break_labels.push_back(end);
            emit_label(start);
            if (node->expr)
                emit_expr(std::make_shared<MirCountNextExpr>(counter, end));
            for (const auto& s : node->body) process(s.get());
            emit_label(next);
            emit_expr(std::make_shared<MirGotoExpr>(start));
            emit_label(end);
            if (node->expr)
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
        for (auto &ty: node->params->stmts | std::views::values) {
            auto kind = native_abi_kind(ty);
            if (kind == runtime::NativeAbiKind::Text && node->symbol.starts_with("lmx_kernel_"))
                kind = runtime::NativeAbiKind::TextObject;
            params.push_back(kind);
            contracts.push_back(ty);
        }
        auto ret_ty = native_abi_kind(node->return_type);
        if (node->return_type->kind == TypeKind::Basic &&
            std::static_pointer_cast<BasicType>(node->return_type)->type == runtime::ValueKind::Null)
            ret_ty = runtime::NativeAbiKind::Void;
        if (ret_ty == runtime::NativeAbiKind::Text && node->symbol.starts_with("lmx_"))
            ret_ty = runtime::NativeAbiKind::TextObject;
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
    auto value = eval_value(expr);
    if (expr->kind == ASTKind::Identifier &&
        !static_cast<const IdentifierNode*>(expr)->is_zero_adt_constructor &&
        !expr->declared_type)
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
        if (id->is_zero_adt_constructor) {
            return std::make_shared<MirAdtNewExpr>(id->adt_type_name, id->id,
                                                   std::vector<std::shared_ptr<MirRefExpr>>{});
        }
        return std::make_shared<MirRefExpr>(
            id->compiled_symbol.empty() ? id->id : id->compiled_symbol, false);
    }
    case ASTKind::Unary: {
        const auto* un = static_cast<UnaryNode*>(expr);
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
        const auto count = call->suffix ? call->suffix->exprs.size() : 0;
        std::vector<std::shared_ptr<MirRefExpr>> args(count);
        if (call->pipe_first)
            args[call->argument_order.empty() ? 0 : call->argument_order[0]] =
                temp_assign(eval_argument(call->suffix->exprs[0].get()));
        std::shared_ptr<MirRefExpr> target;
        if (!call->is_adt_constructor && call->intrinsic == SuffixParenNode::Intrinsic::None)
            target = temp_assign(eval(call->expr.get()));
        for (size_t i = call->pipe_first ? 1 : 0; i < count; ++i) {
            const auto position = call->argument_order.empty() ? i : call->argument_order[i];
            args[position] = temp_assign(eval_argument(call->suffix->exprs[i].get()));
        }
        convert_arguments(call->suffix.get(), call->argument_order, args);
        if (call->is_adt_constructor)
            return std::make_shared<MirAdtNewExpr>(
                call->adt_type_name, call->adt_constructor, std::move(args),
                call->argument_contracts);
        if (call->intrinsic != SuffixParenNode::Intrinsic::None)
            return std::make_shared<MirBinaryExpr>(
                runtime::Opcode::Approximate,
                args[call->intrinsic_value_index], args[1 - call->intrinsic_value_index]);
        if (call->expr->type->kind == TypeKind::Function) {
            const auto function = std::static_pointer_cast<FunctionType>(call->expr->type);
            if (function->dynamic_arity && function->ret_ty->kind == TypeKind::Unknown)
                return std::make_shared<MirCallExpr>(std::move(target), std::move(args), true,
                    native_argument_kinds(call->suffix.get(), call->argument_order));
        }
        return std::make_shared<MirCallExpr>(std::move(target), std::move(args));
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
    case ASTKind::MatchExpr:
        return eval_match(reinterpret_cast<MatchExprNode*>(expr));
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
        const auto count = call->suffix ? call->suffix->exprs.size() : 0;
        std::vector<std::shared_ptr<MirRefExpr>> args(count);
        if (call->pipe_first)
            args[call->argument_order.empty() ? 0 : call->argument_order[0]] =
                temp_assign(eval_argument(call->suffix->exprs[0].get()));
        auto target = temp_assign(eval(call->expr.get()));
        for (size_t i = call->pipe_first ? 1 : 0; i < count; ++i) {
            const auto position = call->argument_order.empty() ? i : call->argument_order[i];
            args[position] = temp_assign(eval_argument(call->suffix->exprs[i].get()));
        }
        convert_arguments(call->suffix.get(), call->argument_order, args);
        const auto function = std::static_pointer_cast<NativeFunctionType>(call->expr->type);
        if (!function->params_ty.empty() &&
            native_abi_kind(function->params_ty.back()) == runtime::NativeAbiKind::VarArgs) {
            return std::make_shared<MirCallExpr>(std::move(target), std::move(args), true,
                native_argument_kinds(call->suffix.get(), call->argument_order));
        }
        return std::make_shared<MirCallExpr>(std::move(target), std::move(args));
    }
    case ASTKind::DotExpr: {
        const auto *dot = reinterpret_cast<DotExprNode *>(expr);
        if (dot->expr->type->kind == TypeKind::Array && dot->rhs->id == "length")
            return std::make_shared<MirUnaryExpr>(runtime::Opcode::ArrayLength,
                                                 ensure_temp(eval(dot->expr.get())));
        if (dot->is_zero_adt_constructor) {
            return std::make_shared<MirAdtNewExpr>(dot->adt_type_name, dot->rhs->id,
                                                   std::vector<std::shared_ptr<MirRefExpr>>{});
        }
        std::shared_ptr<MirRefExpr> mod_ref;
        std::string mod_name;
        if (dot->expr->type->kind == TypeKind::Module) {
            mod_name = dotted_name(dot->expr.get());
            mod_ref = temp_assign(
                std::make_shared<MirGetModuleExpr>(mod_name));
        } else {
            mod_ref = temp_assign(eval(dot->expr.get()));
        }
        const auto& symbol = dot->compiled_symbol.empty() ? dot->rhs->id : dot->compiled_symbol;
        auto attr = std::make_shared<MirGetModuleAttrExpr>(
            mod_ref, std::move(mod_name), symbol, expr->type->kind == TypeKind::NativeFunction);
         return temp_assign(attr);
         break;
    }
    case ASTKind::ArrayLiteral: {
        auto *arr = reinterpret_cast<ArrayLiteralNode *>(expr);
        std::vector<std::shared_ptr<MirExpr>> elements;
        elements.reserve(arr->exprs.size());
        for (auto &e : arr->exprs) {
            elements.push_back(eval(e.get()));
        }
        return std::make_shared<MirArrayExpr>(arr->is_constant(), std::move(elements));
    }
    case ASTKind::TupleLiteral: {
        auto* tup = reinterpret_cast<TupleLiteralNode*>(expr);
        std::vector<std::shared_ptr<MirExpr>> elements;
        elements.reserve(tup->exprs.size());
        for (auto &e : tup->exprs) {
            elements.push_back(eval(e.get()));
        }
        return std::make_shared<MirTupleExpr>(tup->is_constant(), std::move(elements));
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
    mod.lib_name = ast->lib_name;
    mod.contract_declarations = ast->contract_declarations;
    const auto add_module = [&](const auto& self, const std::string& name,
                                const std::shared_ptr<ModuleType>& type) -> void {
        if (!mod.imports.emplace(name, type).second) return;
        for (const auto& exported : type->exports) {
            if (exported.type->kind != TypeKind::Module) continue;
            self(self, name + "." + exported.name,
                 std::static_pointer_cast<ModuleType>(exported.type));
        }
    };
    for (const auto& imported : ast->imports | std::views::values)
        add_module(add_module, imported->binding_name, imported);
    Builder builder(mod);
    builder.build(ast.get());
    return mod;
}

} // namespace lmx::mir
