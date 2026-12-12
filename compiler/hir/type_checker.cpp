
#include "type_checker.hpp"

#include <algorithm>
#include <functional>
#include <ranges>
#include <limits>
#include <string_view>
#include <unordered_set>

#include "../error.hpp"
#include <lmcas/text.hpp>
#include <lmcas/numbers.hpp>
#include <lmcas/scalar_tasks.hpp>
#include <lmcas/sets.hpp>

using namespace lmx;
using namespace lmx::hir;

namespace {

using NumericConstraint = runtime::NumericConstraint;

bool same_dimension(const UnitDefinition& lhs, const UnitDefinition& rhs) noexcept {
    return lmcas::units::same_structure(lhs.value.dimension(), rhs.value.dimension());
}

bool same_scale(const UnitDefinition& lhs, const UnitDefinition& rhs) noexcept {
    return lmcas::same_structure(lhs.value.scale_to_base(), rhs.value.scale_to_base());
}

bool exact_integer(const lmcas::Expression& value) noexcept {
    const auto properties = value.number_properties();
    return properties && properties->finite && properties->integer && value.precision() == 0;
}

std::optional<std::vector<size_t>> bind_arguments(
    const std::vector<std::string>& parameters, const SuffixParenNode& call) {
    if (std::ranges::none_of(call.argument_names, [](const std::string& name) { return !name.empty(); }))
        return std::vector<size_t>{};
    const auto count = call.suffix->exprs.size();
    std::vector<size_t> order(count, count);
    bool named = false;
    for (size_t i = 0; i < count; ++i) {
        const auto name = i < call.argument_names.size()
            ? std::string_view(call.argument_names[i]) : std::string_view{};
        size_t position = i;
        if (!name.empty()) {
            named = true;
            const auto found = std::ranges::find(parameters, name);
            if (found == parameters.end()) return std::nullopt;
            position = static_cast<size_t>(found - parameters.begin());
        } else if (named) return std::nullopt;
        if (position >= count || std::find(order.begin(), order.begin() + i, position) != order.begin() + i)
            return std::nullopt;
        order[i] = position;
    }
    return order;
}

bool is_numeric_type(const std::shared_ptr<Type>& type) noexcept {
    return type && type->kind == TypeKind::Numeric;
}

bool is_basic_type(const std::shared_ptr<Type>& type, runtime::ValueKind kind) noexcept {
    return type && type->kind == TypeKind::Basic &&
           std::static_pointer_cast<BasicType>(type)->type == kind;
}

bool constraint_implies(NumericConstraint actual, NumericConstraint expected) noexcept {
    if (expected == NumericConstraint::Any || expected == NumericConstraint::Complex ||
        actual == expected) return true;
    if (actual == NumericConstraint::Integer)
        return expected == NumericConstraint::Rational || expected == NumericConstraint::Real;
    return actual == NumericConstraint::Rational && expected == NumericConstraint::Real;
}

bool same_basic_type(const std::shared_ptr<Type>& lhs,
                     const std::shared_ptr<Type>& rhs) noexcept {
    if (!lhs || !rhs || lhs->kind != rhs->kind) return false;
    if (lhs->kind == TypeKind::Numeric) return true;
    if (lhs->kind == TypeKind::Array)
        return same_basic_type(std::static_pointer_cast<ArrayType>(lhs)->type,
                               std::static_pointer_cast<ArrayType>(rhs)->type);
    if (lhs->kind == TypeKind::Nullable)
        return same_basic_type(std::static_pointer_cast<NullableType>(lhs)->value_type,
                               std::static_pointer_cast<NullableType>(rhs)->value_type);
    if (lhs->kind == TypeKind::Tuple) {
        const auto left = std::static_pointer_cast<TupleType>(lhs);
        const auto right = std::static_pointer_cast<TupleType>(rhs);
        if (left->tys.size() != right->tys.size()) return false;
        for (size_t i = 0; i < left->tys.size(); ++i)
            if (!same_basic_type(left->tys[i], right->tys[i])) return false;
        return true;
    }
    if (lhs->kind == TypeKind::Function) {
        const auto left = std::static_pointer_cast<FunctionType>(lhs);
        const auto right = std::static_pointer_cast<FunctionType>(rhs);
        if (left->dynamic_arity != right->dynamic_arity ||
            left->params_ty.size() != right->params_ty.size()) return false;
        for (size_t i = 0; i < left->params_ty.size(); ++i)
            if (!same_basic_type(left->params_ty[i], right->params_ty[i])) return false;
        return same_basic_type(left->ret_ty, right->ret_ty);
    }
    if (lhs->kind == TypeKind::Named) {
        const auto left = std::static_pointer_cast<NamedType>(lhs);
        const auto right = std::static_pointer_cast<NamedType>(rhs);
        if (left->name != right->name || left->args.size() != right->args.size()) return false;
        for (size_t i = 0; i < left->args.size(); ++i)
            if (!same_basic_type(left->args[i], right->args[i])) return false;
        return true;
    }
    return lhs->equals(rhs.get());
}

bool is_named_type(const std::shared_ptr<Type>& type, const std::string_view name) noexcept {
    return type && type->kind == TypeKind::Named &&
           std::static_pointer_cast<NamedType>(type)->name == name;
}

bool contains_static_contract(const Type* type) noexcept {
    switch (type->kind) {
    case TypeKind::Numeric:
        return static_cast<const NumericType*>(type)->has_unit;
    case TypeKind::Array:
        return contains_static_contract(static_cast<const ArrayType*>(type)->type.get());
    case TypeKind::Nullable:
        return contains_static_contract(static_cast<const NullableType*>(type)->value_type.get());
    case TypeKind::Tuple:
        for (const auto& element : static_cast<const TupleType*>(type)->tys)
            if (contains_static_contract(element.get())) return true;
        return false;
    case TypeKind::Named:
        for (const auto& argument : static_cast<const NamedType*>(type)->args)
            if (contains_static_contract(argument.get())) return true;
        return false;
    case TypeKind::Function: {
        const auto* function = static_cast<const FunctionType*>(type);
        for (const auto& parameter : function->params_ty)
            if (contains_static_contract(parameter.get())) return true;
        return contains_static_contract(function->ret_ty.get());
    }
    case TypeKind::NativeFunction: {
        const auto* function = static_cast<const NativeFunctionType*>(type);
        for (const auto& parameter : function->params_ty)
            if (contains_static_contract(parameter.get())) return true;
        return contains_static_contract(function->ret_ty.get());
    }
    default:
        return false;
    }
}

bool contains_erased_value(const Type* type) noexcept {
    switch (type->kind) {
    case TypeKind::ErasedValue:
        return true;
    case TypeKind::Array:
        return contains_erased_value(static_cast<const ArrayType*>(type)->type.get());
    case TypeKind::Nullable:
        return contains_erased_value(static_cast<const NullableType*>(type)->value_type.get());
    case TypeKind::Tuple:
        for (const auto& element : static_cast<const TupleType*>(type)->tys)
            if (contains_erased_value(element.get())) return true;
        return false;
    case TypeKind::Named:
        for (const auto& argument : static_cast<const NamedType*>(type)->args)
            if (contains_erased_value(argument.get())) return true;
        return false;
    case TypeKind::Function: {
        const auto* function = static_cast<const FunctionType*>(type);
        for (const auto& parameter : function->params_ty)
            if (contains_erased_value(parameter.get())) return true;
        return contains_erased_value(function->ret_ty.get());
    }
    case TypeKind::NativeFunction: {
        const auto* function = static_cast<const NativeFunctionType*>(type);
        for (const auto& parameter : function->params_ty)
            if (contains_erased_value(parameter.get())) return true;
        return contains_erased_value(function->ret_ty.get());
    }
    default:
        return false;
    }
}

bool is_cas_module(const std::shared_ptr<Type>& type) {
    if (!type || type->kind != TypeKind::Module) return false;
    auto path = std::static_pointer_cast<ModuleType>(type)->target_path;
    std::ranges::replace(path, '\\', '/');
    return path.ends_with("/std/cas/module.lmc");
}

bool is_dimensioned_type(const std::shared_ptr<Type>& type) noexcept;

std::optional<std::pair<bool, bool>> interval_constructor_bounds(
    const ExprNode* expression) noexcept {
    if (!expression || expression->kind != ASTKind::DotExpr) return std::nullopt;
    const auto* dot = static_cast<const DotExprNode*>(expression);
    if (!dot->expr || dot->expr->kind != ASTKind::Identifier || !dot->rhs) {
        return std::nullopt;
    }
    const auto* module = static_cast<const IdentifierNode*>(dot->expr.get());
    if (module->id != "std") return std::nullopt;
    if (dot->rhs->id == "interval_closed") return std::pair{true, true};
    if (dot->rhs->id == "interval_open") return std::pair{false, false};
    if (dot->rhs->id == "interval_closed_open") return std::pair{true, false};
    if (dot->rhs->id == "interval_open_closed") return std::pair{false, true};
    return std::nullopt;
}

std::shared_ptr<Type> unify_interval_bounds(const std::shared_ptr<Type>& lhs,
                                           const std::shared_ptr<Type>& rhs) noexcept {
    if (!is_numeric_type(lhs) || !is_numeric_type(rhs)) return nullptr;
    const auto left = std::static_pointer_cast<NumericType>(lhs);
    const auto right = std::static_pointer_cast<NumericType>(rhs);
    if (!same_dimension(left->unit, right->unit)) return nullptr;
    return left->has_unit ? type_pool.numeric(left->unit) : type_pool.numeric();
}



bool is_dimensioned_type(const std::shared_ptr<Type>& type) noexcept {
    return is_numeric_type(type) &&
           std::static_pointer_cast<NumericType>(type)->has_unit &&
           std::static_pointer_cast<NumericType>(type)->resolved;
}

void require_constant_constraint(const lmcas::Expression& value, NumericConstraint constraint,
                                 lmcas::Context& context) {
    if (constraint == NumericConstraint::Any) return;
    lmcas::NumberDomain domain;
    switch (constraint) {
    case NumericConstraint::Integer: domain = lmcas::NumberDomain::Integers; break;
    case NumericConstraint::Rational: domain = lmcas::NumberDomain::Rationals; break;
    case NumericConstraint::Real: domain = lmcas::NumberDomain::Reals; break;
    case NumericConstraint::Complex: domain = lmcas::NumberDomain::Complexes; break;
    default: std::unreachable();
    }
    auto set = compiler_math(lmcas::sets::number_domain(domain, context));
    const auto proof = compiler_math(lmcas::sets::contains(std::move(set), value, context));
    if (proof.verdict() != lmcas::semantics::Verdict::Proven)
        throw runtime::VmFault({proof.verdict() == lmcas::semantics::Verdict::Disproven
            ? runtime::MathErrorCode::DomainError : runtime::MathErrorCode::Inconclusive,
            "compiler constant", "constant does not satisfy its numeric constraint"});
}

std::optional<lmcas::Expression> constant_numeric_value(const ExprNode* expression,
                                                       bool allow_math = false) {
    if (!expression) return std::nullopt;
    if (expression->constant_value) {
        if (expression->kind == ASTKind::DotExpr &&
            !static_module_reference(static_cast<const DotExprNode*>(expression)->expr.get()))
            return std::nullopt;
        const auto& value = *expression->constant_value;
        const auto properties = value.number_properties();
        if (allow_math || (value.kind() == lmcas::ExpressionKind::Number &&
            properties && properties->finite && value.precision() == 0)) return value;
        return std::nullopt;
    }
    runtime::MathScope scope;
    auto& context = scope.context();
    switch (expression->kind) {
    case ASTKind::Identifier:
        if (allow_math && static_cast<const IdentifierNode*>(expression)->id == "I")
            return compiler_math(lmcas::scalar::imaginary_unit(context));
        return std::nullopt;
    case ASTKind::Literal: {
        const auto* literal = static_cast<const LiteralNode*>(expression);
        if (literal->kind != LiteralNode::Kind::Integer &&
            literal->kind != LiteralNode::Kind::Float) return std::nullopt;
        return exact_literal_value(literal->val);
    }
    case ASTKind::Unary: {
        const auto* unary = static_cast<const UnaryNode*>(expression);
        if (unary->op != UnaryNode::Op::Neg) return std::nullopt;
        auto value = constant_numeric_value(unary->expr.get(), allow_math);
        if (!value) return std::nullopt;
        return compiler_math(lmcas::negate(*value, context));
    }
    case ASTKind::Binary: {
        const auto* binary = static_cast<const BinaryNode*>(expression);
        auto lhs = constant_numeric_value(binary->lhs.get(), allow_math);
        auto rhs = constant_numeric_value(binary->rhs.get(), allow_math);
        if (!lhs || !rhs) return std::nullopt;
        switch (binary->op) {
        case BinaryNode::Op::Mul: return compiler_math(lmcas::multiply(*lhs, *rhs, context));
        case BinaryNode::Op::Div: return compiler_math(lmcas::divide(*lhs, *rhs, context));
        case BinaryNode::Op::Add: return compiler_math(lmcas::add(*lhs, *rhs, context));
        case BinaryNode::Op::Sub: return compiler_math(lmcas::subtract(*lhs, *rhs, context));
        case BinaryNode::Op::Mod: return compiler_math(lmcas::remainder(*lhs, *rhs, context));
        case BinaryNode::Op::Pow: {
            auto value = compiler_math(lmcas::power(*lhs, *rhs, context));
            const auto properties = value.number_properties();
            if (!allow_math && (!properties || !properties->finite || value.precision() != 0))
                return std::nullopt;
            return value;
        }
        default: return std::nullopt;
        }
    }
    case ASTKind::UnitAnnotated:
        return constant_numeric_value(
            static_cast<const UnitAnnotatedExprNode*>(expression)->value.get(), allow_math);
    case ASTKind::Converted: {
        const auto* converted = static_cast<const ConvertedExprNode*>(expression);
        auto value = constant_numeric_value(converted->expr.get(), allow_math);
        if (!value || !is_numeric_type(converted->type) ||
            !is_numeric_type(converted->expr->type)) return std::nullopt;
        const auto& source = static_cast<const NumericType*>(converted->expr->type.get())->unit;
        const auto& target = static_cast<const NumericType*>(converted->type.get())->unit;
        const auto ratio = compiler_math(lmcas::divide(source.value.scale_to_base(),
            target.value.scale_to_base(), context));
        return compiler_math(lmcas::multiply(*value, ratio, context));
    }
    case ASTKind::AsExpr: {
        const auto* cast = static_cast<const AsExprNode*>(expression);
        auto value = constant_numeric_value(cast->expr.get(), allow_math);
        if (!value || !is_numeric_type(cast->expr->type)) return value;
        const auto source = std::static_pointer_cast<NumericType>(cast->expr->type);
        if (cast->cast_kind == AsExprNode::Kind::Num)
            return compiler_math(lmcas::multiply(*value, source->unit.value.scale_to_base(), context));
        if (cast->cast_kind == AsExprNode::Kind::Unit) {
            const auto ratio = compiler_math(lmcas::divide(source->unit.value.scale_to_base(),
                cast->resolved_unit.value.scale_to_base(), context));
            return compiler_math(lmcas::multiply(*value, ratio, context));
        }
        return value;
    }
    case ASTKind::Checked: {
        if (!allow_math) return std::nullopt;
        const auto* checked = static_cast<const CheckedExprNode*>(expression);
        if (checked->check != CheckedExprNode::Check::NumericConstraint ||
            !is_numeric_type(checked->type)) return std::nullopt;
        auto value = constant_numeric_value(checked->expr.get(), true);
        if (value) require_constant_constraint(*value, checked->constraint, context);
        return value;
    }
    case ASTKind::NativeFuncCall: {
        const auto* call = static_cast<const NativeFuncCallExpr*>(expression);
        if (!allow_math || !call->kernel_constant_task || !call->suffix ||
            call->suffix->exprs.size() != 1) return std::nullopt;
        const auto* argument = call->suffix->exprs.front().get();
        if (argument->kind != ASTKind::Literal) return std::nullopt;
        const auto* literal = static_cast<const LiteralNode*>(argument);
        if (literal->kind != LiteralNode::Kind::String) return std::nullopt;
        return compiler_math(lmcas::scalar::constant(literal->val, context));
    }
    default: return std::nullopt;
    }
}

void store_constant_value(ExprNode& expression, lmcas::Expression value) {
    runtime::MathScope scope;
    auto& context = scope.context();
    if (!compiler_math(lmcas::numbers::is_concrete_scalar(value, context)) ||
        compiler_math(lmcas::semantics::query(value, lmcas::semantics::Property::Finite,
            context)).verdict() != lmcas::semantics::Verdict::Proven)
        throw runtime::VmFault({runtime::MathErrorCode::DomainError, "compiler constant",
            "constant requires a closed finite scalar"});
    expression.shape = MathShape::Scalar;
    if (const auto properties = value.number_properties(); properties && properties->finite)
        expression.proven_constraint = properties->integer ? NumericConstraint::Integer
                                                          : NumericConstraint::Rational;
    else
        expression.proven_constraint = compiler_math(lmcas::semantics::query(value,
            lmcas::semantics::Property::Real, context)).verdict() == lmcas::semantics::Verdict::Proven
            ? NumericConstraint::Real : NumericConstraint::Complex;
    expression.constant_value = std::move(value);
}


UnitDefinition combined_unit(const UnitDefinition& lhs,
                             const UnitDefinition& rhs,
                             const bool divide) {
    runtime::MathScope scope;
    auto unit = divide ? lmcas::units::divide(lhs.value, rhs.value, scope.context())
                       : lmcas::units::multiply(lhs.value, rhs.value, scope.context());
    return UnitDefinition{compiler_math(std::move(unit)),
        lhs.display_unit + (divide ? "/" : "*") + rhs.display_unit};
}


bool type_assignable(const std::shared_ptr<Type>& expected,
                     const std::shared_ptr<Type>& actual, bool checked_numeric = true) noexcept;
using TypeBindings = std::unordered_map<std::string, std::shared_ptr<Type>>;
std::shared_ptr<Type> instantiate_adt_type(const std::shared_ptr<Type>& type,
                                         const TypeBindings& bindings) noexcept;
void check_numeric_binding(std::shared_ptr<ExprNode>& expr,
                           const std::shared_ptr<Type>& expected, bool emit_check = true,
                           bool trust_type = true);
void contextualize_literal_types(const std::shared_ptr<ExprNode>& expr,
                                const std::shared_ptr<Type>& target);
void convert_numeric_binding(std::shared_ptr<ExprNode>& expr, const std::shared_ptr<Type>& target,
                             bool defer_to_call = false) {
    contextualize_literal_types(expr, target);
    if (!numeric_conversion_required(expr->type.get(), target.get())) return;
    auto converted = std::make_shared<ConvertedExprNode>(expr, target, defer_to_call);
    if (is_numeric_type(expr->type) && is_numeric_type(target) &&
        converted->proven_constraint == NumericConstraint::Integer) {
        runtime::MathScope scope;
        const auto ratio = compiler_math(lmcas::divide(
            std::static_pointer_cast<NumericType>(expr->type)->unit.value.scale_to_base(),
            std::static_pointer_cast<NumericType>(target)->unit.value.scale_to_base(), scope.context()));
        if (!exact_integer(ratio)) {
            const auto value = constant_numeric_value(converted.get());
            if (!value || !exact_integer(*value))
                converted->proven_constraint = NumericConstraint::Rational;
        }
    }
    expr = std::move(converted);
}

bool numeric_binding_proven(const ExprNode* expr, const std::shared_ptr<Type>& expected,
                            bool trust_type) {
    if (contains_erased_value(expr->type.get()))
        return expected->kind == TypeKind::ErasedValue;
    if (is_numeric_type(expected) && is_numeric_type(expr->type)) {
        const auto target = std::static_pointer_cast<NumericType>(expected);
        const auto actual = std::static_pointer_cast<NumericType>(expr->type);
        const auto constraint = target->constraint;
        if (constraint == NumericConstraint::Any) return true;
        if (expr->shape == ExprNode::MathShape::Relation) {
            throw_error(ErrorType::Analysis, "DomainError: relation is not a numeric scalar",
                        expr->line, expr->col);
            return true;
        }
        runtime::MathScope scope;
        std::optional<lmcas::Expression> ratio;
        if (!same_scale(actual->unit, target->unit))
            ratio = compiler_math(lmcas::divide(actual->unit.value.scale_to_base(),
                target->unit.value.scale_to_base(), scope.context()));
        auto proven = expr->proven_constraint;
        if (proven == NumericConstraint::Integer && ratio && !exact_integer(*ratio))
            proven = NumericConstraint::Rational;
        if (expr->shape == ExprNode::MathShape::Scalar && constraint_implies(proven, constraint))
            return true;
        if (constraint == NumericConstraint::Integer) {
            auto value = constant_numeric_value(expr);
            if (value) {
                if (ratio) value = compiler_math(lmcas::multiply(*value, *ratio, scope.context()));
                if (!exact_integer(*value))
                    throw_error(ErrorType::Analysis, "DomainError: expected integer", expr->line, expr->col);
                return true;
            }
        }
        return false;
    }
    if (expected->kind == TypeKind::Array && expr->kind == ASTKind::ArrayLiteral) {
        bool proven = true;
        for (const auto& child : static_cast<const ArrayLiteralNode*>(expr)->exprs)
            proven = numeric_binding_proven(child.get(),
                std::static_pointer_cast<ArrayType>(expected)->type, trust_type) && proven;
        return proven;
    }
    if (expected->kind == TypeKind::Tuple && expr->kind == ASTKind::TupleLiteral) {
        const auto& children = static_cast<const TupleLiteralNode*>(expr)->exprs;
        const auto tuple = std::static_pointer_cast<TupleType>(expected);
        bool proven = true;
        for (size_t i = 0; i < children.size() && i < tuple->tys.size(); ++i)
            proven = numeric_binding_proven(children[i].get(), tuple->tys[i], trust_type) && proven;
        return proven;
    }
    if (expected->kind == TypeKind::Nullable) {
        if (is_basic_type(expr->type, runtime::ValueKind::Null)) return true;
        if (expr->type->kind != TypeKind::Nullable)
            return numeric_binding_proven(expr,
                std::static_pointer_cast<NullableType>(expected)->value_type, trust_type);
    } else if (expected->kind != TypeKind::Array && expected->kind != TypeKind::Tuple) {
        return true;
    }
    return trust_type && expected->equals(expr->type.get());
}

void contextualize_literal_types(const std::shared_ptr<ExprNode>& expr,
                                const std::shared_ptr<Type>& target) {
    if (expr->kind == ASTKind::Block) {
        const auto& statements = static_cast<const BlockExprNode*>(expr.get())->stmts;
        if (!statements.empty() && statements.back()->kind == ASTKind::TailReturn)
            contextualize_literal_types(
                static_cast<const TailReturnNode*>(statements.back().get())->expr, target);
    } else if (expr->kind == ASTKind::IfExpr) {
        const auto* branches = static_cast<const IfExprNode*>(expr.get());
        contextualize_literal_types(branches->then, target);
        if (branches->els) contextualize_literal_types(branches->els, target);
    } else if (expr->kind == ASTKind::MatchExpr) {
        for (const auto& arm : static_cast<const MatchExprNode*>(expr.get())->arms)
            contextualize_literal_types(arm.value, target);
    } else if (expr->kind == ASTKind::Converted) {
        contextualize_literal_types(static_cast<const ConvertedExprNode*>(expr.get())->expr, target);
    } else if (target->kind == TypeKind::Nullable) {
        contextualize_literal_types(expr, std::static_pointer_cast<NullableType>(target)->value_type);
    } else if (expr->kind == ASTKind::ArrayLiteral && target->kind == TypeKind::Array) {
        for (const auto& child : static_cast<const ArrayLiteralNode*>(expr.get())->exprs)
            contextualize_literal_types(child, std::static_pointer_cast<ArrayType>(target)->type);
        if (!contains_erased_value(expr->type.get()) &&
            !numeric_conversion_required(expr->type.get(), target.get()))
            expr->declared_type = target;
    } else if (expr->kind == ASTKind::TupleLiteral && target->kind == TypeKind::Tuple) {
        const auto& children = static_cast<const TupleLiteralNode*>(expr.get())->exprs;
        const auto& types = std::static_pointer_cast<TupleType>(target)->tys;
        for (size_t i = 0; i < children.size() && i < types.size(); ++i)
            contextualize_literal_types(children[i], types[i]);
        if (!contains_erased_value(expr->type.get()) &&
            !numeric_conversion_required(expr->type.get(), target.get()))
            expr->declared_type = target;
    } else if (expr->kind == ASTKind::LiteralPayload && target->kind == TypeKind::Named) {
        const auto named = std::static_pointer_cast<NamedType>(target);
        const auto* payload = static_cast<const LiteralPayloadNode*>(expr.get());
        if (payload->payload_kind == LiteralPayloadNode::Kind::Table) {
            if (named->name != "table" || named->args.size() != 2) return;
            for (size_t i = 0; i < payload->elements.size(); ++i)
                contextualize_literal_types(payload->elements[i], named->args[i % 2]);
        } else {
            if (named->args.size() != 1) return;
            for (const auto& child : payload->elements)
                contextualize_literal_types(child, named->args.front());
        }
        if (!contains_erased_value(expr->type.get())) expr->type = target;
    } else if (target->kind == TypeKind::Named &&
               (expr->kind == ASTKind::SuffixParen || expr->kind == ASTKind::Identifier ||
                expr->kind == ASTKind::DotExpr)) {
        const bool constructor = expr->kind == ASTKind::SuffixParen
            ? static_cast<const SuffixParenNode*>(expr.get())->is_adt_constructor
            : expr->kind == ASTKind::Identifier
                ? static_cast<const IdentifierNode*>(expr.get())->is_zero_adt_constructor
                : static_cast<const DotExprNode*>(expr.get())->is_zero_adt_constructor;
        if (!constructor || !type_assignable(target, expr->type)) return;
        expr->type = target;
        if (expr->kind != ASTKind::SuffixParen) return;
        auto* call = static_cast<SuffixParenNode*>(expr.get());
        const auto named = std::static_pointer_cast<NamedType>(target);
        for (const auto& declaration : cur_module->contract_declarations) {
            if (declaration->qualified_name != named->name) continue;
            TypeBindings bindings;
            for (size_t i = 0; i < declaration->type_params.size(); ++i)
                bindings.emplace(declaration->type_params[i], named->args[i]);
            for (const auto& fields : declaration->constructors) {
                if (fields.name != call->adt_constructor) continue;
                call->argument_contracts.clear();
                for (size_t i = 0; i < fields.fields.size(); ++i) {
                    auto contract = instantiate_adt_type(fields.fields[i], bindings);
                    check_numeric_binding(call->suffix->exprs[i], contract, false);
                    call->argument_contracts.push_back(std::move(contract));
                }
                return;
            }
        }
    }
}

void check_numeric_binding(std::shared_ptr<ExprNode>& expr,
                           const std::shared_ptr<Type>& expected, bool emit_check,
                           bool trust_type) {
    if (!expr || !expected || !expr->type || !type_assignable(expected, expr->type)) return;
    const bool proven = numeric_binding_proven(expr.get(), expected, trust_type);
    convert_numeric_binding(expr, expected, !emit_check);
    if (proven && is_numeric_type(expected) &&
        !constraint_implies(expr->proven_constraint, std::static_pointer_cast<NumericType>(expected)->constraint))
        expr->proven_constraint = std::static_pointer_cast<NumericType>(expected)->constraint;
    if (proven || !emit_check) {
        if (proven) expr->declared_type = expected;
        return;
    }
    const auto constraint = is_numeric_type(expected)
        ? std::static_pointer_cast<NumericType>(expected)->constraint : NumericConstraint::Any;
    auto checked = std::make_shared<CheckedExprNode>(expr->line, expr->col, expr,
        CheckedExprNode::Check::NumericConstraint, constraint);
    checked->type = expected;
    checked->shape = is_numeric_type(expected) ? ExprNode::MathShape::Scalar : expr->shape;
    expr = std::move(checked);
    expr->declared_type = expected;
}

void check_condition(std::shared_ptr<ExprNode>& expr) noexcept {
    if (!expr || is_basic_type(expr->type, runtime::ValueKind::Bool)) return;
    if (!is_numeric_type(expr->type) || expr->shape == ExprNode::MathShape::Scalar) {
        throw_error(ErrorType::Analysis, "condition requires bool or mathematical relation",
                    expr->line, expr->col);
        return;
    }
    auto checked = std::make_shared<CheckedExprNode>(expr->line, expr->col, expr,
        CheckedExprNode::Check::Condition);
    checked->type = type_pool.basic(runtime::ValueKind::Bool);
    expr = std::move(checked);
}

std::shared_ptr<Type> unify_types(const std::shared_ptr<Type>& lhs,
                                  const std::shared_ptr<Type>& rhs) noexcept;

std::shared_ptr<Type> literal_payload_type(const LiteralPayloadNode& node) noexcept {
    if (node.payload_kind == LiteralPayloadNode::Kind::Table) {
        if (node.elements.size() % 2 != 0) return type_pool.unknown();
        auto value_type = type_pool.unknown();
        for (size_t i = 0; i < node.elements.size(); i += 2) {
            if (node.elements[i]->type->kind != TypeKind::String) return type_pool.unknown();
            value_type = unify_types(value_type, node.elements[i + 1]->type);
            if (!value_type) return type_pool.unknown();
        }
        return type_pool.named("table", {type_pool.string(), std::move(value_type)});
    }
    if (node.payload_kind == LiteralPayloadNode::Kind::Interval) {
        if (node.elements.size() != 2 ||
            !is_numeric_type(node.elements[0]->type) ||
            !is_numeric_type(node.elements[1]->type)) return type_pool.unknown();
        const auto bounds = unify_interval_bounds(node.elements[0]->type, node.elements[1]->type);
        return bounds ? type_pool.named("interval", {bounds}) : type_pool.unknown();
    }
    if (node.elements.empty()) return type_pool.named("set", {type_pool.unknown()});
    auto element = node.elements.front()->type;
    for (size_t i = 1; i < node.elements.size(); ++i) {
        element = unify_types(element, node.elements[i]->type);
        if (!element) return type_pool.unknown();
    }
    return type_pool.named("set", {std::move(element)});
}


bool bind_adt_type(const std::shared_ptr<Type>& expected,
                   const std::shared_ptr<Type>& actual,
                   const std::unordered_set<std::string>& params,
                   TypeBindings& bindings, bool invariant = false) noexcept {
    if (!expected || !actual) return false;
    if (actual->kind == TypeKind::Unknown) return true;
    if (actual->kind == TypeKind::Never) return true;
    if (expected->kind == TypeKind::Nullable) {
        const auto nullable = std::static_pointer_cast<NullableType>(expected);
        if (invariant && actual->kind != TypeKind::Nullable) return false;
        if (actual->kind == TypeKind::Basic &&
            std::static_pointer_cast<BasicType>(actual)->type == runtime::ValueKind::Null) return true;
        if (actual->kind == TypeKind::Nullable)
            return bind_adt_type(nullable->value_type,
                                 std::static_pointer_cast<NullableType>(actual)->value_type,
                                 params, bindings, invariant);
        return bind_adt_type(nullable->value_type, actual, params, bindings, invariant);
    }
    if (expected->kind == TypeKind::Array && actual->kind == TypeKind::Array)
        return bind_adt_type(std::static_pointer_cast<ArrayType>(expected)->type,
                             std::static_pointer_cast<ArrayType>(actual)->type, params, bindings, invariant);
    if (expected->kind == TypeKind::Tuple && actual->kind == TypeKind::Tuple) {
        const auto left = std::static_pointer_cast<TupleType>(expected);
        const auto right = std::static_pointer_cast<TupleType>(actual);
        if (left->tys.size() != right->tys.size()) return false;
        for (size_t i = 0; i < left->tys.size(); ++i)
            if (!bind_adt_type(left->tys[i], right->tys[i], params, bindings, invariant)) return false;
        return true;
    }
    if (expected->kind == TypeKind::Function &&
        (actual->kind == TypeKind::Function || actual->kind == TypeKind::NativeFunction)) {
        const auto target = std::static_pointer_cast<FunctionType>(expected);
        const auto* source = actual->kind == TypeKind::Function
            ? static_cast<const FunctionType*>(actual.get()) : nullptr;
        const auto* native = actual->kind == TypeKind::NativeFunction
            ? static_cast<const NativeFunctionType*>(actual.get()) : nullptr;
        const auto& parameters = source ? source->params_ty : native->params_ty;
        if (target->dynamic_arity != (source && source->dynamic_arity) ||
            (native && native->have_va_list()) || target->params_ty.size() != parameters.size())
            return false;
        for (size_t i = 0; i < parameters.size(); ++i)
            if (!bind_adt_type(target->params_ty[i], parameters[i], params, bindings, true))
                return false;
        return bind_adt_type(target->ret_ty, source ? source->ret_ty : native->ret_ty,
                             params, bindings, true);
    }
    if (expected->kind == TypeKind::Named) {
        const auto named = std::static_pointer_cast<NamedType>(expected);
        if (params.contains(named->name) && named->args.empty()) {
            const auto it = bindings.find(named->name);
            if (it == bindings.end()) {
                bindings[named->name] = actual;
                return true;
            }
            return it->second->equals(actual.get());
        }
        if (actual->kind == TypeKind::ErasedValue)
            return type_assignable(expected, actual);
        if (actual->kind != TypeKind::Named) return false;
        const auto actual_named = std::static_pointer_cast<NamedType>(actual);
        if (named->name != actual_named->name || named->args.size() != actual_named->args.size()) return false;
        for (size_t i = 0; i < named->args.size(); ++i) {
            if (!bind_adt_type(named->args[i], actual_named->args[i], params, bindings, true)) return false;
        }
        return true;
    }
    return type_assignable(expected, actual, !invariant);
}

bool type_assignable(const std::shared_ptr<Type>& expected,
                     const std::shared_ptr<Type>& actual, const bool checked_numeric) noexcept {
    if (!expected || !actual) return false;
    if (actual->kind == TypeKind::Never || actual->kind == TypeKind::Unknown) return true;
    if (actual->kind == TypeKind::ErasedValue)
        return (checked_numeric || expected->kind == TypeKind::ErasedValue) &&
               !contains_static_contract(expected.get());
    if (expected->kind == TypeKind::ErasedValue)
        return checked_numeric && !contains_static_contract(actual.get());
    if (is_basic_type(expected, runtime::ValueKind::Table) && is_named_type(actual, "table")) return true;
    if (is_numeric_type(expected) && is_numeric_type(actual)) {
        const auto target = std::static_pointer_cast<NumericType>(expected);
        const auto source = std::static_pointer_cast<NumericType>(actual);
        if (!checked_numeric)
            return target->constraint == source->constraint && target->has_unit == source->has_unit &&
                   same_dimension(target->unit, source->unit) &&
                   same_scale(target->unit, source->unit);
        return same_dimension(target->unit, source->unit);
    }
    if (expected->kind == TypeKind::Array && actual->kind == TypeKind::Array)
        return type_assignable(std::static_pointer_cast<ArrayType>(expected)->type,
                               std::static_pointer_cast<ArrayType>(actual)->type, checked_numeric);
    if (expected->kind == TypeKind::Tuple && actual->kind == TypeKind::Tuple) {
        const auto target = std::static_pointer_cast<TupleType>(expected);
        const auto source = std::static_pointer_cast<TupleType>(actual);
        if (target->tys.size() != source->tys.size()) return false;
        for (size_t i = 0; i < target->tys.size(); ++i)
            if (!type_assignable(target->tys[i], source->tys[i], checked_numeric)) return false;
        return true;
    }
    if (expected->kind == TypeKind::Function && actual->kind == TypeKind::Function) {
        const auto expected_function = std::static_pointer_cast<FunctionType>(expected);
        const auto actual_function = std::static_pointer_cast<FunctionType>(actual);
        if (checked_numeric && expected_function->dynamic_arity &&
            expected_function->ret_ty->kind == TypeKind::Unknown)
            return !contains_static_contract(actual.get());
        if (expected_function->params_ty.size() != actual_function->params_ty.size()) return false;
        if (expected_function->dynamic_arity != actual_function->dynamic_arity) return false;
        for (size_t i = 0; i < expected_function->params_ty.size(); ++i) {
            if (!expected_function->params_ty[i]->equals(actual_function->params_ty[i].get())) return false;
        }
        return actual_function->ret_ty->kind == TypeKind::Never ||
               expected_function->ret_ty->equals(actual_function->ret_ty.get());
    }
    if (expected->kind == TypeKind::Function && actual->kind == TypeKind::NativeFunction) {
        const auto target = std::static_pointer_cast<FunctionType>(expected);
        const auto source = std::static_pointer_cast<NativeFunctionType>(actual);
        if (checked_numeric && target->dynamic_arity && target->ret_ty->kind == TypeKind::Unknown)
            return !contains_static_contract(actual.get());
        if (target->dynamic_arity || source->have_va_list() ||
            target->params_ty.size() != source->params_ty.size())
            return false;
        for (size_t i = 0; i < target->params_ty.size(); ++i)
            if (!target->params_ty[i]->equals(source->params_ty[i].get())) return false;
        return source->ret_ty->kind == TypeKind::Never ||
               target->ret_ty->equals(source->ret_ty.get());
    }
    if (expected->kind == TypeKind::Nullable) {
        const auto nullable = std::static_pointer_cast<NullableType>(expected);
        if (actual->kind == TypeKind::Basic &&
            std::static_pointer_cast<BasicType>(actual)->type == runtime::ValueKind::Null) return true;
        if (actual->kind == TypeKind::Nullable)
            return type_assignable(nullable->value_type,
                                   std::static_pointer_cast<NullableType>(actual)->value_type, checked_numeric);
        return type_assignable(nullable->value_type, actual, checked_numeric);
    }
    if (expected->kind != TypeKind::Named || actual->kind != TypeKind::Named)
        return expected->equals(actual.get());
    const auto expected_named = std::static_pointer_cast<NamedType>(expected);
    const auto actual_named = std::static_pointer_cast<NamedType>(actual);
    if (expected_named->name != actual_named->name || expected_named->args.size() != actual_named->args.size()) return false;
    for (size_t i = 0; i < expected_named->args.size(); ++i) {
        if (actual_named->args[i]->kind == TypeKind::Unknown) continue;
        if (!type_assignable(expected_named->args[i], actual_named->args[i], false)) return false;
    }
    return true;
}


std::shared_ptr<Type> unify_types(const std::shared_ptr<Type>& lhs,
                                  const std::shared_ptr<Type>& rhs) noexcept {
    if (!lhs || !rhs) return nullptr;
    if (lhs->kind == TypeKind::Never)
        return rhs->kind == TypeKind::Never ? lhs : rhs;
    if (rhs->kind == TypeKind::Never) return lhs;
    if (lhs->kind == TypeKind::Unknown) return rhs;
    if (rhs->kind == TypeKind::Unknown) return lhs;
    if (lhs->kind == TypeKind::ErasedValue)
        return contains_static_contract(rhs.get()) ? nullptr : lhs;
    if (rhs->kind == TypeKind::ErasedValue)
        return contains_static_contract(lhs.get()) ? nullptr : rhs;
    if (is_numeric_type(lhs) && is_numeric_type(rhs))
        return lhs->equals(rhs.get()) ? lhs : unify_interval_bounds(lhs, rhs);
    const auto is_null = [](const std::shared_ptr<Type>& type) {
        return type->kind == TypeKind::Basic &&
               std::static_pointer_cast<BasicType>(type)->type == runtime::ValueKind::Null;
    };
    if (is_null(lhs)) {
        if (is_null(rhs) || rhs->kind == TypeKind::Nullable) return rhs;
        return type_pool.nullable(rhs);
    }
    if (is_null(rhs))
        return lhs->kind == TypeKind::Nullable ? lhs : type_pool.nullable(lhs);
    if (lhs->kind == TypeKind::Nullable) {
        const auto nullable = std::static_pointer_cast<NullableType>(lhs);
        auto value = rhs->kind == TypeKind::Nullable
            ? std::static_pointer_cast<NullableType>(rhs)->value_type : rhs;
        auto unified = unify_types(nullable->value_type, value);
        return unified ? type_pool.nullable(std::move(unified)) : nullptr;
    }
    if (rhs->kind == TypeKind::Nullable) return unify_types(rhs, lhs);
    if (lhs->kind == TypeKind::Array && rhs->kind == TypeKind::Array) {
        auto element = unify_types(std::static_pointer_cast<ArrayType>(lhs)->type,
                                   std::static_pointer_cast<ArrayType>(rhs)->type);
        return element ? type_pool.array(element) : nullptr;
    }
    if (lhs->kind == TypeKind::Tuple && rhs->kind == TypeKind::Tuple) {
        const auto left = std::static_pointer_cast<TupleType>(lhs);
        const auto right = std::static_pointer_cast<TupleType>(rhs);
        if (left->tys.size() != right->tys.size()) return nullptr;
        std::vector<std::shared_ptr<Type>> elements;
        for (size_t i = 0; i < left->tys.size(); ++i) {
            auto element = unify_types(left->tys[i], right->tys[i]);
            if (!element) return nullptr;
            elements.push_back(std::move(element));
        }
        return type_pool.tuple(std::move(elements));
    }
    if (lhs->kind != TypeKind::Named || rhs->kind != TypeKind::Named)
        return lhs->equals(rhs.get()) ? lhs : nullptr;
    const auto left = std::static_pointer_cast<NamedType>(lhs);
    const auto right = std::static_pointer_cast<NamedType>(rhs);
    if (left->name != right->name || left->args.size() != right->args.size()) return nullptr;
    std::vector<std::shared_ptr<Type>> args;
    args.reserve(left->args.size());
    for (size_t i = 0; i < left->args.size(); ++i) {
        if (numeric_conversion_required(left->args[i].get(), right->args[i].get())) return nullptr;
        auto unified = unify_types(left->args[i], right->args[i]);
        if (!unified) return nullptr;
        args.push_back(std::move(unified));
    }
    return type_pool.named(left->name, std::move(args));
}

bool contains_unknown_type(const std::shared_ptr<Type>& type) noexcept {
    if (!type) return false;
    if (type->kind == TypeKind::Unknown) return true;
    if (type->kind == TypeKind::Array)
        return contains_unknown_type(std::static_pointer_cast<ArrayType>(type)->type);
    if (type->kind == TypeKind::Nullable)
        return contains_unknown_type(std::static_pointer_cast<NullableType>(type)->value_type);
    if (type->kind == TypeKind::Tuple) {
        const auto tuple = std::static_pointer_cast<TupleType>(type);
        return std::any_of(tuple->tys.begin(), tuple->tys.end(), contains_unknown_type);
    }
    if (type->kind != TypeKind::Named) return false;
    const auto named = std::static_pointer_cast<NamedType>(type);
    return std::any_of(named->args.begin(), named->args.end(), contains_unknown_type);
}

std::shared_ptr<Type> instantiate_adt_type(const std::shared_ptr<Type>& type,
                                           const TypeBindings& bindings) noexcept {
    if (!type) return type;
    if (type->kind == TypeKind::Array)
        return type_pool.array(instantiate_adt_type(std::static_pointer_cast<ArrayType>(type)->type, bindings));
    if (type->kind == TypeKind::Tuple) {
        std::vector<std::shared_ptr<Type>> elements;
        for (const auto& element : std::static_pointer_cast<TupleType>(type)->tys)
            elements.push_back(instantiate_adt_type(element, bindings));
        return type_pool.tuple(std::move(elements));
    }
    if (type->kind == TypeKind::Nullable)
        return type_pool.nullable(instantiate_adt_type(
            std::static_pointer_cast<NullableType>(type)->value_type, bindings));
    if (type->kind == TypeKind::Function) {
        const auto function = std::static_pointer_cast<FunctionType>(type);
        std::vector<std::shared_ptr<Type>> parameters;
        parameters.reserve(function->params_ty.size());
        for (const auto& parameter : function->params_ty)
            parameters.push_back(instantiate_adt_type(parameter, bindings));
        return type_pool.function(std::move(parameters),
            instantiate_adt_type(function->ret_ty, bindings), function->dynamic_arity,
            function->parameter_names);
    }
    if (type->kind != TypeKind::Named) return type;
    const auto named = std::static_pointer_cast<NamedType>(type);
    if (const auto it = bindings.find(named->name); it != bindings.end() && named->args.empty()) return it->second;
    std::vector<std::shared_ptr<Type>> args;
    args.reserve(named->args.size());
    for (const auto& arg : named->args) args.push_back(instantiate_adt_type(arg, bindings));
    return type_pool.named(named->name, std::move(args));
}

} // namespace

Scope::Scope(std::string name) noexcept : name(std::move(name)) {}

Scope::Scope(const ScopeType scope) noexcept : scope(scope) {}

std::optional<Scope::Var *> TypeCkContext::find_var(const std::string &name) noexcept {
    for (auto& i : scope_stack | std::views::reverse) {
        for (auto& j : i.vars) {
            if (j.name == name) return &j;
        }
    }
    return std::nullopt;
}
std::optional<Scope::Var *> TypeCkContext::find_global(const std::string &name) noexcept {
    for (auto& i : global_scope) {
        if (i.name == name) return &i;
    }
    return std::nullopt;
}

std::shared_ptr<ModuleType> TypeCkContext::find_module_type(const std::string& name) noexcept {
    const auto dot = name.find('.');
    const auto root = find_global(name.substr(0, dot));
    if (!root || (*root)->type->kind != TypeKind::Module) return nullptr;
    auto module = std::static_pointer_cast<ModuleType>((*root)->type);
    size_t pos = dot;
    while (pos != std::string::npos) {
        const auto next = name.find('.', pos + 1);
        const auto entry = module->find_var(name.substr(pos + 1, next - pos - 1));
        if (!entry || (*entry)->type->kind != TypeKind::Module) return nullptr;
        module = std::static_pointer_cast<ModuleType>((*entry)->type);
        pos = next;
    }
    return module;
}

TypeDeclNode* TypeCkContext::find_module_adt(ModuleType* module, const std::string& name) noexcept {
    if (!module) return nullptr;
    for (const auto& declaration : module->adt_exports) {
        if (declaration->name == name || declaration->qualified_name == name) return declaration.get();
    }
    return nullptr;
}

std::pair<TypeDeclNode*, AdtConstructorDecl*> TypeCkContext::find_module_constructor(
    ModuleType* module, const std::string& name) noexcept {
    if (!module) return {nullptr, nullptr};
    for (const auto& declaration : module->adt_exports) {
        for (auto& constructor : declaration->constructors) {
            if (constructor.name == name) return {declaration.get(), &constructor};
        }
    }
    return {nullptr, nullptr};
}

std::shared_ptr<Type> TypeCkContext::resolve_type(const std::shared_ptr<Type>& type) {
    if (!type) return type;
    if (type->kind == TypeKind::Numeric) {
        const auto numeric = std::static_pointer_cast<NumericType>(type);
        if (!numeric->has_unit || numeric->resolved) return type;
        const auto resolved = unit_system.resolve(numeric->syntax);
        if (!resolved) {
            throw_error(ErrorType::Analysis,
                        "UnitInvalid: unknown or invalid unit expression `" +
                            numeric->syntax.to_string() + "`", 0, 0);
            return type_pool.unknown();
        }
        return type_pool.numeric(*resolved, numeric->constraint);
    }
    if (type->kind == TypeKind::Named) {
        const auto named = std::static_pointer_cast<NamedType>(type);
        if (template_parameters && named->args.empty() &&
            std::ranges::find(*template_parameters, named->name) != template_parameters->end())
            return type;
        std::vector<std::shared_ptr<Type>> args;
        args.reserve(named->args.size());
        for (const auto& arg : named->args) args.push_back(resolve_type(arg));
        if (named->name == "table") {
            if (args.size() != 2 || args.front()->kind != TypeKind::String) {
                throw_error(ErrorType::Analysis, "table type requires text keys and one value type", 0, 0);
                return type_pool.unknown();
            }
            return type_pool.named("table", std::move(args));
        }
        if (const auto it = adt_types.find(named->name); it != adt_types.end()) {
            if (args.size() != it->second->type_params.size()) {
                throw_error(ErrorType::Analysis, "type `" + named->name + "` expects " +
                            std::to_string(it->second->type_params.size()) + " argument(s)", 0, 0);
            }
            return type_pool.named(it->second->qualified_name, std::move(args));
        }
        if (named->name == "set") {
            if (args.size() != 1) {
                throw_error(ErrorType::Analysis,
                            "type `set` expects 1 argument(s)", 0, 0);
                return type_pool.named("set", std::move(args));
            }
            const bool unresolved_type_parameter =
                args.front()->kind == TypeKind::Named &&
                std::static_pointer_cast<NamedType>(args.front())->args.empty() &&
                (!adt_types.contains(std::static_pointer_cast<NamedType>(args.front())->name) ||
                 (template_parameters && std::ranges::find(*template_parameters,
                     std::static_pointer_cast<NamedType>(args.front())->name) != template_parameters->end()));
            if (args.front()->kind != TypeKind::Unknown &&
                !unresolved_type_parameter &&
                !is_equality_comparable(args.front())) {
                throw_error(ErrorType::Analysis,
                            "SetElementNotHashable", 0, 0);
            }
            return type_pool.named("set", std::move(args));
        }
        if (named->name == "interval" || named->name == "vector" ||
            named->name == "matrix" || named->name == "tensor" ||
            named->name == "quantity") {
            if (args.size() != 1)
                throw_error(ErrorType::Analysis,
                            "type `" + named->name + "` expects 1 argument(s)", 0, 0);
            return type_pool.named(named->name, std::move(args));
        }
        if (const auto dot = named->name.rfind('.'); dot != std::string::npos) {
            const auto module_name = named->name.substr(0, dot);
            const auto type_name = named->name.substr(dot + 1);
            if (const auto module = find_module_type(module_name)) {
                if (auto* declaration = find_module_adt(module.get(), type_name)) {
                    if (args.size() != declaration->type_params.size()) {
                        throw_error(ErrorType::Analysis, "type `" + named->name + "` expects " +
                                    std::to_string(declaration->type_params.size()) + " argument(s)", 0, 0);
                    }
                    return type_pool.named(declaration->qualified_name, std::move(args));
                }
            }
        }
        return type_pool.named(named->name, std::move(args));
    }
    if (type->kind == TypeKind::Nullable) {
        const auto nullable = std::static_pointer_cast<NullableType>(type);
        return type_pool.nullable(resolve_type(nullable->value_type));
    }
    if (type->kind == TypeKind::Array) {
        const auto array = std::static_pointer_cast<ArrayType>(type);
        return type_pool.array(resolve_type(array->type));
    }
    if (type->kind == TypeKind::Tuple) {
        const auto tuple = std::static_pointer_cast<TupleType>(type);
        std::vector<std::shared_ptr<Type>> elements;
        elements.reserve(tuple->tys.size());
        for (const auto& element : tuple->tys) elements.push_back(resolve_type(element));
        return type_pool.tuple(std::move(elements));
    }
    if (type->kind == TypeKind::Function) {
        const auto function = std::static_pointer_cast<FunctionType>(type);
        std::vector<std::shared_ptr<Type>> params;
        params.reserve(function->params_ty.size());
        for (const auto& param : function->params_ty) params.push_back(resolve_type(param));
        return type_pool.function(std::move(params), resolve_type(function->ret_ty),
            function->dynamic_arity, function->parameter_names);
    }
    if (type->kind == TypeKind::NativeFunction) {
        const auto function = std::static_pointer_cast<NativeFunctionType>(type);
        std::vector<std::shared_ptr<Type>> params;
        params.reserve(function->params_ty.size());
        for (const auto& param : function->params_ty) params.push_back(resolve_type(param));
        return type_pool.native_function(std::move(params), resolve_type(function->ret_ty),
            function->name, function->parameter_names, function->kernel_task);
    }
    return type;
}
bool TypeCkContext::is_equality_comparable(const std::shared_ptr<Type>& type) noexcept {
    std::unordered_set<std::string> visiting;
    std::function<bool(const std::shared_ptr<Type>&)> comparable;
    comparable = [&](const std::shared_ptr<Type>& current) {
        if (!current || current->kind == TypeKind::Unknown || current->kind == TypeKind::ErasedValue ||
            current->kind == TypeKind::None ||
            current->kind == TypeKind::Function || current->kind == TypeKind::NativeFunction ||
            current->kind == TypeKind::Module || current->kind == TypeKind::AdtConstructor) return false;
        if (current->kind == TypeKind::Array)
            return comparable(std::static_pointer_cast<ArrayType>(current)->type);
        if (current->kind == TypeKind::Numeric || current->kind == TypeKind::Equivalence) return true;
        if (current->kind == TypeKind::Nullable)
            return comparable(std::static_pointer_cast<NullableType>(current)->value_type);
        if (current->kind == TypeKind::Tuple) {
            const auto tuple = std::static_pointer_cast<TupleType>(current);
            return std::all_of(tuple->tys.begin(), tuple->tys.end(), comparable);
        }
        if (current->kind == TypeKind::Basic) {
            return std::static_pointer_cast<BasicType>(current)->type != runtime::ValueKind::C_VaList;
        }
        if (current->kind == TypeKind::String) return true;
        if (current->kind != TypeKind::Named) return false;
        const auto named = std::static_pointer_cast<NamedType>(current);
        if (named->name == "set" || named->name == "interval" ||
            named->name == "vector" || named->name == "matrix" ||
            named->name == "quantity" || named->name == "tensor") {
            return named->args.size() == 1 && comparable(named->args.front());
        }
        if (named->name == "table")
            return named->args.size() == 2 && comparable(named->args[0]) && comparable(named->args[1]);
        const auto declaration_it = adt_types.find(named->name);
        if (declaration_it == adt_types.end()) return false;
        auto* declaration = declaration_it->second;
        if (named->args.size() != declaration->type_params.size()) return false;
        const auto key = Type::to_string(current.get());
        if (!visiting.insert(key).second) return true;
        TypeBindings bindings;
        for (size_t i = 0; i < declaration->type_params.size(); ++i)
            bindings[declaration->type_params[i]] = named->args[i];
        for (const auto& constructor : declaration->constructors) {
            for (const auto& field : constructor.fields) {
                if (!comparable(instantiate_adt_type(field, bindings))) {
                    visiting.erase(key);
                    return false;
                }
            }
        }
        visiting.erase(key);
        return true;
    };
    return comparable(type);
}
TypeCkContext::TypeCkContext(ModuleResolver* module_resolver)
    : module_resolver(module_resolver) {
    scope_stack.emplace_back("@GLOBAL");
}

std::shared_ptr<Type> TypeCkContext::inference_type(ExprNode* type) {
    if (!type) return type_pool.unknown();
    switch (type->kind) {
    case ASTKind::Literal: {
        const auto node = reinterpret_cast<LiteralNode*>(type);
        switch (node->kind) {
        case LiteralNode::Kind::Integer: {
            return type_pool.numeric(NumericConstraint::Integer);
        }
        case LiteralNode::Kind::Float: {
            return type_pool.numeric(NumericConstraint::Rational);
        }
        case LiteralNode::Kind::String: {
            return type_pool.string();
        }
        case LiteralNode::Kind::Boolean: {
            return type_pool.basic(runtime::ValueKind::Bool);
        }
        case LiteralNode::Kind::Null: {
            return type_pool.basic(runtime::ValueKind::Null);
        }
        }
        break;
    }
    case ASTKind::Identifier: {
        const auto node = reinterpret_cast<IdentifierNode*>(type);
        if (node->id == "I") {
            return type_pool.numeric(NumericConstraint::Complex);
        }
        if (node->type && node->type->kind != TypeKind::Unknown) return node->type;
        if (find_var(node->id).has_value())return (*find_var(node->id))->type;
        if (find_global(node->id).has_value())
            return (*find_global(node->id))->type;
        break;
    }
    case ASTKind::Unary:
        return inference_type(static_cast<UnaryNode*>(type)->expr.get());
    case ASTKind::Binary: {
        const auto* node = static_cast<BinaryNode*>(type);
        if (node->type && node->type->kind != TypeKind::Unknown) return node->type;
        auto lhs = inference_type(node->lhs.get());
        auto rhs = inference_type(node->rhs.get());
        if (node->op == BinaryNode::Op::Equivalent) return type_pool.equivalence();
        if (node->op == BinaryNode::Op::Bind) return type_pool.basic(runtime::ValueKind::Rule);
        if (is_numeric_type(lhs) && is_numeric_type(rhs)) return type_pool.numeric();
        return lhs && rhs && lhs->equals(rhs.get()) ? lhs : type_pool.unknown();
    }
    case ASTKind::LiteralPayload: {
        return literal_payload_type(*reinterpret_cast<LiteralPayloadNode*>(type));
    }
    case ASTKind::UnitAnnotated:
        return type->type ? type->type : type_pool.unknown();
    case ASTKind::MatchExpr: {
        return type->type ? type->type : type_pool.unknown();
    }
    case ASTKind::Block: {
        if (const auto node = reinterpret_cast<BlockExprNode*>(type);
            node->stmts.back()->kind == ASTKind::TailReturn)
        {
            const auto tail_ret = std::reinterpret_pointer_cast<TailReturnNode>(node->stmts.back());
            if (tail_ret->expr &&
                !Type::is_null_type(tail_ret->expr->type.get()) &&
                tail_ret->expr->type->kind != TypeKind::Unknown

                ) return tail_ret->expr->type;
            return inference_type(tail_ret->expr.get());
        } //否则就是Block没有返回值
        return type_pool.none();
        break;
    }
    case ASTKind::SuffixParen: {
        const auto* node = static_cast<SuffixParenNode*>(type);
        if (node->type && node->type->kind != TypeKind::Unknown) return node->type;
        const auto target = inference_type(node->expr.get());
        if (target && target->kind == TypeKind::Function) {
            const auto function = std::static_pointer_cast<FunctionType>(target);
            return function->dynamic_arity && function->ret_ty->kind == TypeKind::Unknown
                ? type_pool.erased_value() : function->ret_ty;
        }
        return type_pool.unknown();
    }
    case ASTKind::SuffixBracket: {
        const auto node = reinterpret_cast<SuffixBracketNode*>(type);
        const auto left_t = inference_type(node->expr.get());
        if (left_t->kind == TypeKind::Array) {
            return std::reinterpret_pointer_cast<ArrayType>(left_t)->type;
        }
        if (is_named_type(left_t, "table")) {
            const auto& arguments = std::static_pointer_cast<NamedType>(left_t)->args;
            if (arguments.size() == 2) return arguments[1];
        }
        break;
    }
    case ASTKind::IfExpr: {
        const auto node = reinterpret_cast<IfExprNode*>(type);

        return inference_type(node->then.get());
    }
    case ASTKind::AsExpr: {
        const auto node = reinterpret_cast<AsExprNode*>(type);
        return node->type ? node->type
                          : (node->cast_type ? node->cast_type : type_pool.unknown());
    }
    case ASTKind::DotExpr: {
        const auto node = reinterpret_cast<DotExprNode*>(type);
        const auto left_type = inference_type(node->expr.get());
        if (left_type && left_type->kind == TypeKind::Array && node->rhs->id == "length")
            return type_pool.numeric(NumericConstraint::Integer);
        if (!left_type || left_type->kind != TypeKind::Module)
            return type_pool.unknown();
        const auto left = std::static_pointer_cast<ModuleType>(left_type);
        const auto found = left->find_var(node->rhs->id);
        return found ? (*found)->type : type_pool.unknown();
    }
    case ASTKind::NativeFuncCall: {
        const auto node = reinterpret_cast<NativeFuncCallExpr*>(type);
        const auto left_ty = std::reinterpret_pointer_cast<NativeFunctionType>(inference_type(node->expr.get()));
        return left_ty->ret_ty;
        break;
    }
    case ASTKind::ArrayLiteral: {
        const auto node = reinterpret_cast<ArrayLiteralNode*>(type);
        if (node->exprs.empty()) return type_pool.array(type_pool.unknown());
        const auto elem_ty = node->exprs[0]->type->kind == TypeKind::Unknown
            ? inference_type(node->exprs[0].get())
            : node->exprs[0]->type;
        for (size_t i = 1; i < node->exprs.size(); i++) {
            const auto& ety = node->exprs[i]->type->kind == TypeKind::Unknown
                ? inference_type(node->exprs[i].get())
                : node->exprs[i]->type;
            if (!elem_ty->equals(ety.get())) return type_pool.unknown();
        }
        if (Type::is_null_type(elem_ty.get())) return type_pool.unknown();
        return type_pool.array(elem_ty);
    }
    case ASTKind::TupleLiteral: {
        const auto node = reinterpret_cast<TupleLiteralNode*>(type);
        std::vector<std::shared_ptr<Type>> elements;
        elements.reserve(node->exprs.size());
        for (const auto& expression : node->exprs) {
            auto element = expression->type && expression->type->kind != TypeKind::Unknown
                ? expression->type : inference_type(expression.get());
            if (!element || Type::is_null_type(element.get())) return type_pool.unknown();
            elements.push_back(std::move(element));
        }
        return type_pool.tuple(std::move(elements));
    }
    case ASTKind::TupleGetExpr: {
        break;
    }
    case ASTKind::Checked:
    case ASTKind::Converted:
    case ASTKind::EquivalenceLiteral:
        return type->type;
    default: std::unreachable();
    }
    return type_pool.unknown();
}






std::vector<Scope::Var> TypeCkContext::check_module(const std::shared_ptr<Module> &mod) {
    struct RestoreModule {
        std::shared_ptr<Module> saved;
        ~RestoreModule() { cur_module = std::move(saved); }
    } restore{cur_module};
    cur_module = mod;
    mod->adt_exports.clear();
    mod->contract_declarations.clear();
    mod->unit_exports.clear();

    if (!mod->native_funcs.empty() && mod->lib_name.empty()) {
        throw_error(ErrorType::Analysis, "module not `static` declare dynamic library, cannot declare native function", 0 , 0);
        return {};
    }
    static const auto builtin_adts = [] {
        std::vector<std::shared_ptr<TypeDeclNode>> declarations;
        declarations.push_back(std::make_shared<TypeDeclNode>(0, 0, "Option",
            std::vector<std::string>{"T"},
            std::vector<AdtConstructorDecl>{
                {"Some", {type_pool.named("T")}},
                {"None", {}}
            }));
        declarations.push_back(std::make_shared<TypeDeclNode>(0, 0, "Result",
            std::vector<std::string>{"T", "E"},
            std::vector<AdtConstructorDecl>{
                {"Ok", {type_pool.named("T")}},
                {"Err", {type_pool.named("E")}}
            }));
        declarations.push_back(std::make_shared<TypeDeclNode>(0, 0, "Binding",
            std::vector<std::string>{"K", "V"},
            std::vector<AdtConstructorDecl>{{"Binding", {
                type_pool.named("K"), type_pool.named("V")
            }}}));
        return declarations;
    }();
    for (const auto& declaration_ptr : builtin_adts) {
        auto* declaration = declaration_ptr.get();
        mod->contract_declarations.push_back(declaration_ptr);
        adt_types[declaration->name] = declaration;
        for (auto& constructor : declaration->constructors) {
            adt_constructors[constructor.name] = {declaration, &constructor};
            new_global_var(constructor.name, type_pool.adt_constructor(
                declaration->qualified_name, constructor.name, declaration->type_params, constructor.fields));
        }
    }
    for (auto& node : mod->decls) {
        if (node->kind == ASTKind::ImportStmt) check_stmt(node);
        if (errd) return {};
    }
    for (auto& node : mod->decls) {
        if (node->kind == ASTKind::UnitDecl) check_stmt(node);
        if (errd) return {};
    }
    for (const auto& node : mod->decls) {
        if (node->kind != ASTKind::TypeDecl) continue;
        auto* declaration = reinterpret_cast<TypeDeclNode*>(node.get());
        if (adt_types.contains(declaration->name)) {
            throw_error(ErrorType::Analysis, "duplicate ADT `" + declaration->name + "`", declaration->line, declaration->col);
            return {};
        }
        declaration->qualified_name = (mod->nominal_namespace.empty() ? mod->name : mod->nominal_namespace) +
            "::" + declaration->name;
        adt_types[declaration->name] = declaration;
        adt_types[declaration->qualified_name] = declaration;
        mod->adt_exports.push_back(std::static_pointer_cast<TypeDeclNode>(node));
        mod->contract_declarations.push_back(std::static_pointer_cast<TypeDeclNode>(node));
        for (auto& constructor : declaration->constructors) {
            if (adt_constructors.contains(constructor.name)) {
                throw_error(ErrorType::Analysis, "duplicate constructor `" + constructor.name + "`", declaration->line, declaration->col);
                return {};
            }
            adt_constructors[constructor.name] = {declaration, &constructor};
            new_global_var(constructor.name, type_pool.adt_constructor(
                declaration->qualified_name, constructor.name, declaration->type_params, constructor.fields));
        }
    }
    for (const auto& node : mod->decls) {
        if (node->kind != ASTKind::TypeDecl) continue;
        auto* declaration = reinterpret_cast<TypeDeclNode*>(node.get());
        template_parameters = &declaration->type_params;
        std::unordered_set<std::string> parameters;
        for (const auto& parameter : declaration->type_params) {
            if (!parameters.insert(parameter).second)
                throw_error(ErrorType::Analysis, "duplicate type parameter `" + parameter + "`", declaration->line, declaration->col);
        }
        if (errd) return {};
        std::function<void(const std::shared_ptr<Type>&)> validate_type;
        validate_type = [&](const std::shared_ptr<Type>& type) {
            if (!type) return;
            if (type->kind == TypeKind::Nullable) {
                validate_type(std::static_pointer_cast<NullableType>(type)->value_type);
                return;
            }
            if (type->kind == TypeKind::Array) {
                validate_type(std::static_pointer_cast<ArrayType>(type)->type);
                return;
            }
            if (type->kind == TypeKind::Tuple) {
                for (const auto& element : std::static_pointer_cast<TupleType>(type)->tys)
                    validate_type(element);
                return;
            }
            if (type->kind == TypeKind::Function) {
                const auto function = std::static_pointer_cast<FunctionType>(type);
                for (const auto& parameter : function->params_ty) validate_type(parameter);
                validate_type(function->ret_ty);
                return;
            }
            if (type->kind != TypeKind::Named) return;
            const auto named = std::static_pointer_cast<NamedType>(type);
            if (parameters.contains(named->name)) {
                if (!named->args.empty())
                    throw_error(ErrorType::Analysis, "type parameter `" + named->name + "` cannot have arguments", declaration->line, declaration->col);
                return;
            }
            if (named->name == "set" || named->name == "interval" ||
                named->name == "vector" || named->name == "matrix" ||
                named->name == "tensor" || named->name == "quantity") {
                if (named->args.size() != 1) {
                    throw_error(ErrorType::Analysis, "type `" + named->name + "` expects 1 argument(s)",
                                declaration->line, declaration->col);
                    return;
                }
                validate_type(named->args.front());
                return;
            }
            if (named->name == "table") {
                for (const auto& argument : named->args) validate_type(argument);
                return;
            }
            const auto referenced = adt_types.find(named->name);
            if (referenced == adt_types.end()) {
                throw_error(ErrorType::Analysis, "unknown field type `" + named->name + "`", declaration->line, declaration->col);
                return;
            }
            if (named->args.size() != referenced->second->type_params.size()) {
                throw_error(ErrorType::Analysis, "type `" + named->name + "` expects " +
                            std::to_string(referenced->second->type_params.size()) + " argument(s)",
                            declaration->line, declaration->col);
                return;
            }
            for (const auto& argument : named->args) validate_type(argument);
        };
        for (auto& constructor : declaration->constructors) {
            for (auto& field : constructor.fields) {
                field = resolve_type(field);
                if (errd) return {};
                validate_type(field);
                if (errd) return {};
            }
            if (const auto constructor_it = adt_constructors.find(constructor.name);
                constructor_it != adt_constructors.end() && constructor_it->second.first == declaration) {
                constructor_it->second = {declaration, &constructor};
                if (const auto global = find_global(constructor.name); global.has_value()) {
                    (*global)->type = type_pool.adt_constructor(
                        declaration->qualified_name, constructor.name,
                        declaration->type_params, constructor.fields);
                }
            }
        }
        template_parameters = nullptr;
    }
    std::unordered_set<std::string> local_adt_names;
    std::unordered_set<std::string> exported_adt_identities;
    for (const auto& declaration : mod->adt_exports) {
        local_adt_names.insert(declaration->name);
        exported_adt_identities.insert(declaration->qualified_name);
    }
    for (const auto& imported_module : mod->imports | std::views::values) {
        for (const auto& declaration : imported_module->adt_exports) {
            if (local_adt_names.contains(declaration->name) ||
                !exported_adt_identities.insert(
                    declaration->qualified_name).second)
                continue;
            mod->adt_exports.push_back(declaration);
        }
    }
    mod->function_slots.clear();
    std::unordered_map<std::string, std::vector<std::pair<size_t, FuncImplNode*>>>
        regular_function_groups;
    for (size_t declaration_order = 0; declaration_order < mod->decls.size();
         ++declaration_order) {
        const auto& declaration = mod->decls[declaration_order];
        if (declaration->kind != ASTKind::FuncImpl) continue;
        auto* function = static_cast<FuncImplNode*>(declaration.get());
        if (function->func_id == "raise") {
            throw_error(ErrorType::Analysis,
                        "cannot redefine builtin `raise`",
                        function->line, function->col);
            return {};
        }
        for (auto& [name, type] : function->params->stmts) {
            type = resolve_type(type);
            if (errd) return {};
        }
        function->return_type = resolve_type(function->return_type);
        if (errd) return {};
        regular_function_groups[function->func_id].emplace_back(
            declaration_order, function);
    }
    for (const auto& [name, declarations] : regular_function_groups) {
        for (size_t i = 0; i < declarations.size(); ++i) {
            const auto* lhs = declarations[i].second;
            for (size_t j = i + 1; j < declarations.size(); ++j) {
                const auto* rhs = declarations[j].second;
                if (lhs->params->stmts.size() != rhs->params->stmts.size()) continue;
                bool duplicate = true;
                for (size_t parameter = 0; parameter < lhs->params->stmts.size();
                     ++parameter) {
                    if (!same_basic_type(lhs->params->stmts[parameter].second,
                                         rhs->params->stmts[parameter].second)) {
                        duplicate = false;
                        break;
                    }
                }
                if (duplicate) {
                    throw_error(ErrorType::Analysis,
                                "duplicate function parameter signature `" + name + "`",
                                rhs->line, rhs->col);
                    return {};
                }
            }
        }
    }
    for (size_t declaration_order = 0; declaration_order < mod->decls.size();
         ++declaration_order) {
        const auto& declaration = mod->decls[declaration_order];
        if (declaration->kind != ASTKind::FuncImpl) continue;
        auto* function = static_cast<FuncImplNode*>(declaration.get());
        const auto& group = regular_function_groups[function->func_id];
        function->compiled_symbol = group.size() == 1
            ? function->func_id
            : function->func_id + "\x1f" + std::to_string(declaration_order);
        mod->function_slots.push_back(function->compiled_symbol);
    }
    mod->builtin_functions.clear();
    const auto add_raise_builtin = [&](std::string symbol,
                                       std::shared_ptr<Type> parameter_type,
                                       const bool is_export) {
        SyntheticBuiltinSpec builtin{
            SyntheticBuiltinKind::Raise,
            "raise",
            std::move(symbol),
            "value",
            std::move(parameter_type),
            type_pool.never(),
            is_export,
        };
        auto type = type_pool.function(
            {builtin.parameter_type}, builtin.return_type, false, {builtin.parameter_name});
        new_global_var(builtin.source_name, std::move(type), false,
                       builtin.compiled_symbol, builtin.is_export);
        mod->function_slots.push_back(builtin.compiled_symbol);
        mod->builtin_functions.push_back(std::move(builtin));
    };
    add_raise_builtin("@builtin.raise.text", type_pool.string(), false);
    if (mod->nominal_namespace == "std.mathematics_error") {
        add_raise_builtin(
            "@builtin.raise.mathematics_error",
            resolve_type(type_pool.named("MathError")),
            true);
    }
    if (errd) return {};
    std::unordered_map<std::string, size_t> native_function_counts;
    for (const auto& n : mod->native_funcs) ++native_function_counts[n->func_id];
    for (size_t declaration_order = 0; declaration_order < mod->native_funcs.size();
         ++declaration_order) {
        const auto& n = mod->native_funcs[declaration_order];
        n->compiled_symbol = native_function_counts[n->func_id] == 1 &&
            !regular_function_groups.contains(n->func_id)
            ? n->func_id
            : n->func_id + "\x1f" + std::to_string(mod->decls.size() + declaration_order);
        for (auto& [name, type] : n->params->stmts) {
            type = resolve_type(type);
            if (errd) return {};
        }
        n->return_type = resolve_type(n->return_type);
        if (errd) return {};
        for (const auto& existing : global_scope) {
            if (existing.name != n->func_id || existing.type->kind != TypeKind::NativeFunction) continue;
            const auto callable = std::static_pointer_cast<NativeFunctionType>(existing.type);
            if (callable->params_ty.size() != n->params->stmts.size()) continue;
            bool duplicate = true;
            for (size_t i = 0; i < callable->params_ty.size(); ++i)
                duplicate = duplicate && same_basic_type(callable->params_ty[i], n->params->stmts[i].second);
            if (duplicate)
                throw_error(ErrorType::Analysis, "duplicate function parameter signature `" + n->func_id + "`",
                            n->line, n->col);
        }
        if (errd) return {};
        const bool constant_task = mod->lib_name == "liblamina" &&
            n->symbol == "lmx_kernel_math_constant_value" &&
            n->params->stmts.size() == 1 && n->params->stmts.front().second->kind == TypeKind::String &&
            is_numeric_type(n->return_type) &&
            !std::static_pointer_cast<NumericType>(n->return_type)->has_unit &&
            std::static_pointer_cast<NumericType>(n->return_type)->constraint == NumericConstraint::Any;
        const bool symbolic_parameters = mod->lib_name == "liblamina" &&
            n->params->stmts.size() == 2 && n->params->stmts[0].second->kind == TypeKind::String &&
            is_numeric_type(n->params->stmts[1].second) &&
            !std::static_pointer_cast<NumericType>(n->params->stmts[1].second)->has_unit &&
            std::static_pointer_cast<NumericType>(n->params->stmts[1].second)->constraint == NumericConstraint::Integer;
        const bool symbolic_function_task = symbolic_parameters &&
            n->symbol == "lmx_kernel_cas_symbolic_function" &&
            n->return_type->kind == TypeKind::Function &&
            std::static_pointer_cast<FunctionType>(n->return_type)->dynamic_arity &&
            (std::static_pointer_cast<FunctionType>(n->return_type)->ret_ty->kind == TypeKind::Unknown ||
             std::static_pointer_cast<FunctionType>(n->return_type)->ret_ty->equals(type_pool.numeric().get()));
        if (symbolic_function_task) n->return_type = type_pool.function({}, type_pool.numeric(), true);
        if (symbolic_parameters && n->symbol == "lmx_kernel_cas_symbolic_function_result" &&
            is_named_type(n->return_type, "Result")) {
            const auto result = std::static_pointer_cast<NamedType>(n->return_type);
            if (result->args.size() == 2 && result->args[0]->kind == TypeKind::Function) {
                const auto function = std::static_pointer_cast<FunctionType>(result->args[0]);
                if (function->dynamic_arity && function->ret_ty->kind == TypeKind::Unknown)
                    n->return_type = type_pool.named(result->name,
                        {type_pool.function({}, type_pool.numeric(), true), result->args[1]});
            }
        }
        new_global_var(n->func_id, n->make_type(constant_task ? KernelNativeTask::Constant :
            symbolic_function_task ? KernelNativeTask::SymbolicFunction : KernelNativeTask::None),
            false, n->compiled_symbol);
    }
    for (auto& node : mod->decls) {
        if (node->kind == ASTKind::ImportStmt || node->kind == ASTKind::UnitDecl) continue;
        check_stmt(node);
        if (errd) return {};
    }

    std::vector<Scope::Var> result;

    // Module exports include imported modules so packages can expose
    // hierarchical APIs such as std.cas and std.math.
    for (const auto& v : get_global()) {
        if (v.is_export &&
            (v.type->kind == TypeKind::Function ||
             v.type->kind == TypeKind::NativeFunction ||
             v.type->kind == TypeKind::Module || v.constant_value.has_value())) {
            result.push_back(v);
        }
    }
    return result;
}
void TypeCkContext::check_expr(std::shared_ptr<ExprNode>& expr) {
    if (!expr) return;
    switch (expr->kind) {
    case ASTKind::Literal: {
        expr->type = inference_type(expr.get());
        if (is_numeric_type(expr->type)) {
            expr->shape = ExprNode::MathShape::Scalar;
            expr->proven_constraint = std::static_pointer_cast<NumericType>(expr->type)->constraint;
        }
        break;
    }
    case ASTKind::UnitAnnotated: {
        auto* node = static_cast<UnitAnnotatedExprNode*>(expr.get());
        check_expr(node->value);
        if (!is_numeric_type(node->value->type)) {
            throw_error(ErrorType::Analysis,
                        "UnitTypeMismatch: units can only annotate numeric literals",
                        node->line, node->col);
            break;
        }
        const auto resolved = unit_system.resolve(node->unit_syntax);
        if (!resolved) {
            throw_error(ErrorType::Analysis,
                        "UnitInvalid: unknown or invalid unit expression `" +
                            node->unit_syntax.to_string() + "`",
                        node->line, node->col);
            break;
        }
        node->resolved_unit = *resolved;
        node->proven_constraint = node->value->proven_constraint;
        node->type = type_pool.numeric(*resolved, node->proven_constraint);
        node->shape = ExprNode::MathShape::Scalar;
        break;
    }
    case ASTKind::Identifier: {
        auto* node = reinterpret_cast<IdentifierNode*>(expr.get());
        if (node->id == "I") {
            node->type = type_pool.numeric(NumericConstraint::Complex);
            node->shape = ExprNode::MathShape::Scalar;
            node->proven_constraint = NumericConstraint::Complex;
            break;
        }
        if (const auto re = find_var(node->id); re.has_value()) {
            node->type = (*re)->type;
            node->shape = (*re)->shape;
            node->proven_constraint = (*re)->proven_constraint;
            node->constant_value = (*re)->constant_value;
            node->callable_arity = (*re)->callable_arity;
            node->compiled_symbol = (*re)->symbol;
            break;
        }
        Scope::Var* resolved = nullptr;
        size_t regular_function_count = 0;
        for (auto& global : global_scope) {
            if (global.name != node->id) continue;
            if (!resolved) resolved = &global;
            if (global.type->kind == TypeKind::Function || global.type->kind == TypeKind::NativeFunction)
                ++regular_function_count;
        }
        if (regular_function_count > 1) {
            throw_error(ErrorType::Analysis, "ambiguous overloaded function",
                        node->line, node->col);
            break;
        }
        if (resolved) {
            if (resolved->type->kind == TypeKind::AdtConstructor) {
                const auto constructor =
                    std::static_pointer_cast<AdtConstructorType>(resolved->type);
                if (!constructor->fields.empty()) {
                    node->type = resolved->type;
                    break;
                }
                node->is_zero_adt_constructor = true;
                node->adt_type_name = constructor->type_name;
                std::vector<std::shared_ptr<Type>> args(
                    constructor->type_params.size(), type_pool.unknown());
                node->type = type_pool.named(constructor->type_name,
                                             std::move(args));
                break;
            }
            node->type = resolved->type;
            node->constant_value = resolved->constant_value;
            node->callable_arity = resolved->callable_arity;
            node->shape = resolved->shape;
            node->proven_constraint = resolved->proven_constraint;
            node->compiled_symbol = resolved->symbol;
            break;
        }
        throw_error(ErrorType::Analysis, "undefined var `" + node->id + "`", node->line, node->col);
        break;
    }
    case ASTKind::Unary: {
        auto* node = static_cast<UnaryNode*>(expr.get());
        check_expr(node->expr);
        if (node->op == UnaryNode::Op::Neg) {
            if (!is_numeric_type(node->expr->type) ||
                node->expr->shape == ExprNode::MathShape::Relation) {
                throw_error(ErrorType::Analysis, "unary `-` requires numeric scalar", node->line, node->col);
                break;
            }
        } else if (!is_basic_type(node->expr->type, runtime::ValueKind::Bool) &&
                   (!is_numeric_type(node->expr->type) ||
                    node->expr->shape == ExprNode::MathShape::Scalar)) {
            throw_error(ErrorType::Analysis, "unary `not` requires bool or relation", node->line, node->col);
            break;
        }
        node->type = node->expr->type;
        node->shape = node->expr->shape;
        node->proven_constraint = node->expr->proven_constraint;
        break;
    }
    case ASTKind::Binary: {
        auto* node = static_cast<BinaryNode*>(expr.get());
        check_expr(node->lhs);
        check_expr(node->rhs);
        const auto lty = node->lhs->type;
        const auto rty = node->rhs->type;
        if (Type::is_null_type(lty.get()) || Type::is_null_type(rty.get())) break;
        const bool equality = node->op == BinaryNode::Op::Eq || node->op == BinaryNode::Op::Ne;
        const bool comparison = equality || node->op == BinaryNode::Op::Gt ||
            node->op == BinaryNode::Op::Ge || node->op == BinaryNode::Op::Lt ||
            node->op == BinaryNode::Op::Le;
        if (node->op == BinaryNode::Op::Bind) {
            if (!is_numeric_type(lty) || !is_numeric_type(rty) ||
                !type_assignable(type_pool.numeric(), lty) ||
                !type_assignable(type_pool.numeric(), rty)) {
                throw_error(ErrorType::Analysis, "rule operands must be dimensionless num values",
                            node->line, node->col);
                break;
            }
            convert_numeric_binding(node->lhs, type_pool.numeric());
            convert_numeric_binding(node->rhs, type_pool.numeric());
            node->type = type_pool.basic(runtime::ValueKind::Rule);
            break;
        }
        if (node->op == BinaryNode::Op::Equivalent) {
            if ((!is_numeric_type(lty) && !is_named_type(lty, "quantity")) ||
                (!is_numeric_type(rty) && !is_named_type(rty, "quantity")))
                goto binary_type_mismatch;
            if (is_numeric_type(lty) && is_numeric_type(rty)) {
                const auto left = std::static_pointer_cast<NumericType>(lty);
                const auto right = std::static_pointer_cast<NumericType>(rty);
                if (!same_dimension(left->unit, right->unit)) {
                    throw_error(ErrorType::Analysis, "DimensionMismatch", node->line, node->col);
                    break;
                }
                convert_numeric_binding(node->rhs, lty);
            }
            node->type = type_pool.equivalence();
            break;
        }
        if (node->op == BinaryNode::Op::In || node->op == BinaryNode::Op::NotIn) {
            if (is_named_type(rty, "set")) {
                const auto set = std::static_pointer_cast<NamedType>(rty);
                if (set->args.size() != 1 || !type_assignable(set->args.front(), lty))
                    goto binary_type_mismatch;
                convert_numeric_binding(node->lhs, set->args.front());
                node->type = type_pool.basic(runtime::ValueKind::Bool);
            } else if (is_named_type(rty, "interval") && is_numeric_type(lty)) {
                const auto interval = std::static_pointer_cast<NamedType>(rty);
                if (interval->args.size() != 1 || !type_assignable(interval->args.front(), lty))
                    goto binary_type_mismatch;
                convert_numeric_binding(node->lhs, interval->args.front());
                node->type = type_pool.numeric();
                node->shape = ExprNode::MathShape::Relation;
            } else goto binary_type_mismatch;
            break;
        }
        if (node->op == BinaryNode::Op::SetUnion ||
            node->op == BinaryNode::Op::SetIntersection ||
            node->op == BinaryNode::Op::SetSymmetricDifference ||
            node->op == BinaryNode::Op::Subset ||
            (node->op == BinaryNode::Op::Sub &&
             (is_named_type(lty, "set") || is_named_type(rty, "set")))) {
            if (!is_named_type(lty, "set") || !is_named_type(rty, "set")) {
                throw_error(ErrorType::Analysis, "SetOperandTypeMismatch", node->line, node->col);
                break;
            }
            const auto left = std::static_pointer_cast<NamedType>(lty);
            const auto right = std::static_pointer_cast<NamedType>(rty);
            if (left->args.size() != 1 || right->args.size() != 1) goto binary_type_mismatch;
            auto element = unify_types(left->args.front(), right->args.front());
            if (!element || numeric_conversion_required(left->args.front().get(), right->args.front().get())) {
                throw_error(ErrorType::Analysis, "SetElementTypeMismatch", node->line, node->col);
                break;
            }
            const auto set = type_pool.named("set", {element});
            if (contains_unknown_type(lty)) node->lhs->type = set;
            if (contains_unknown_type(rty)) node->rhs->type = set;
            node->type = node->op == BinaryNode::Op::Subset
                ? type_pool.basic(runtime::ValueKind::Bool) : set;
            break;
        }
        if (node->op == BinaryNode::Op::And || node->op == BinaryNode::Op::Or) {
            if (is_basic_type(lty, runtime::ValueKind::Bool) ||
                is_basic_type(rty, runtime::ValueKind::Bool)) {
                auto& other = is_basic_type(lty, runtime::ValueKind::Bool) ? node->rhs : node->lhs;
                if (!is_basic_type(other->type, runtime::ValueKind::Bool) &&
                    other->shape != ExprNode::MathShape::Relation) goto binary_type_mismatch;
                check_condition(other);
                node->type = type_pool.basic(runtime::ValueKind::Bool);
            } else if (is_numeric_type(lty) && is_numeric_type(rty) &&
                       node->lhs->shape != ExprNode::MathShape::Scalar &&
                       node->rhs->shape != ExprNode::MathShape::Scalar) {
                node->type = type_pool.numeric();
                node->shape = ExprNode::MathShape::Relation;
            } else goto binary_type_mismatch;
            break;
        }
        if (is_numeric_type(lty) && is_numeric_type(rty)) {
            const auto left = std::static_pointer_cast<NumericType>(lty);
            const auto right = std::static_pointer_cast<NumericType>(rty);
            if (node->lhs->shape == ExprNode::MathShape::Relation ||
                node->rhs->shape == ExprNode::MathShape::Relation) goto binary_type_mismatch;
            if (comparison || node->op == BinaryNode::Op::Add ||
                node->op == BinaryNode::Op::Sub || node->op == BinaryNode::Op::Mod) {
                if (!same_dimension(left->unit, right->unit)) {
                    throw_error(ErrorType::Analysis, "DimensionMismatch", node->line, node->col);
                    break;
                }
                node->type = comparison ? type_pool.numeric()
                    : left->has_unit ? type_pool.numeric(left->unit) : type_pool.numeric();
                convert_numeric_binding(node->rhs, left->has_unit
                    ? type_pool.numeric(left->unit, right->constraint)
                    : type_pool.numeric(right->constraint));
            } else if (node->op == BinaryNode::Op::Mul || node->op == BinaryNode::Op::Div) {
                if (!left->has_unit && !right->has_unit) {
                    node->type = type_pool.numeric();
                } else {
                    const auto unit = combined_unit(left->unit, right->unit,
                        node->op == BinaryNode::Op::Div);
                    node->type = type_pool.numeric(unit);
                }
            } else if (node->op == BinaryNode::Op::Pow) {
                if (!right->unit.value.dimension().is_dimensionless()) goto binary_type_mismatch;
                convert_numeric_binding(node->rhs, type_pool.numeric(right->constraint));
                if (left->unit.value.dimension().is_dimensionless()) {
                    convert_numeric_binding(node->lhs, type_pool.numeric(left->constraint));
                    node->type = type_pool.numeric();
                } else {
                    const auto exponent = constant_numeric_value(node->rhs.get());
                    if (!exponent || !exact_integer(*exponent)) {
                        throw_error(ErrorType::Analysis, "DimensionExponentMustBeConstantInteger",
                                    node->line, node->col);
                        break;
                    }
                    runtime::MathScope scope;
                    UnitDefinition unit{
                        compiler_math(lmcas::units::power(left->unit.value, *exponent, scope.context())),
                        left->unit.display_unit + "^(" +
                            compiler_math(lmcas::display(*exponent, scope.context())) + ")"};
                    node->type = type_pool.numeric(unit);
                }
            } else goto binary_type_mismatch;
            node->shape = comparison ? ExprNode::MathShape::Relation : ExprNode::MathShape::Scalar;
            if (!comparison && node->op != BinaryNode::Op::Pow &&
                constraint_implies(node->lhs->proven_constraint, NumericConstraint::Rational) &&
                constraint_implies(node->rhs->proven_constraint, NumericConstraint::Rational)) {
                node->proven_constraint = node->op != BinaryNode::Op::Div &&
                    node->lhs->proven_constraint == NumericConstraint::Integer &&
                    node->rhs->proven_constraint == NumericConstraint::Integer
                    ? NumericConstraint::Integer : NumericConstraint::Rational;
            }
            if (!comparison && (node->op == BinaryNode::Op::Mul ||
                node->op == BinaryNode::Op::Div || node->op == BinaryNode::Op::Pow)) {
                const auto output = std::static_pointer_cast<NumericType>(node->type);
                if (output->unit.value.dimension().is_dimensionless()) {
                    convert_numeric_binding(expr, type_pool.numeric());
                    expr->type = type_pool.numeric();
                }
            }
            break;
        }
        if (equality) {
            auto unified = unify_types(lty, rty);
            if (unified && is_equality_comparable(unified)) {
                if (contains_unknown_type(lty)) node->lhs->type = unified;
                if (contains_unknown_type(rty)) node->rhs->type = unified;
                const bool mathematical = is_named_type(unified, "interval") ||
                    is_named_type(unified, "vector") ||
                    is_named_type(unified, "matrix") ||
                    is_named_type(unified, "quantity") ||
                    is_named_type(unified, "tensor");
                node->type = mathematical ? type_pool.numeric() : type_pool.basic(runtime::ValueKind::Bool);
                if (is_numeric_type(node->type)) node->shape = ExprNode::MathShape::Relation;
                break;
            }
        }
        binary_type_mismatch:
        throw_error(ErrorType::Analysis, "binary operation cannot applied to this type", expr->line, expr->col);
        break;
    }
    case ASTKind::LiteralPayload: {
        const auto node = reinterpret_cast<LiteralPayloadNode*>(expr.get());
        if (node->payload_kind == LiteralPayloadNode::Kind::Table &&
            node->elements.size() > std::numeric_limits<std::uint8_t>::max()) {
            throw_error(ErrorType::Analysis, "table literal exceeds bytecode operand capacity", node->line, node->col);
            break;
        }
        for (auto& element : node->elements) {
            check_expr(element);
        }
        node->type = literal_payload_type(*node);
        if (node->type->kind == TypeKind::Unknown) {
            const char* diagnostic = node->payload_kind == LiteralPayloadNode::Kind::Set
                ? "SetElementTypeMismatch"
                : node->payload_kind == LiteralPayloadNode::Kind::Table
                    ? "TableEntryTypeMismatch: keys must be text and values must have a common type"
                    : "IntervalBoundTypeMismatch: interval bounds cannot be unified";
            throw_error(ErrorType::Analysis, diagnostic, node->line, node->col);
            break;
        }
        const auto payload = std::static_pointer_cast<NamedType>(node->type);
        if (payload->args.size() == 1)
            for (auto& element : node->elements) convert_numeric_binding(element, payload->args.front());
        else if (node->payload_kind == LiteralPayloadNode::Kind::Table)
            for (size_t i = 1; i < node->elements.size(); i += 2)
                convert_numeric_binding(node->elements[i], payload->args[1]);
        if (node->payload_kind == LiteralPayloadNode::Kind::Set) {
            const auto set = std::static_pointer_cast<NamedType>(node->type);
            if (set->args.size() == 1 &&
                set->args.front()->kind != TypeKind::Unknown &&
                !is_equality_comparable(set->args.front())) {
                throw_error(ErrorType::Analysis, "SetElementNotHashable",
                            node->line, node->col);
                break;
            }
        }
        break;
    }
    case ASTKind::Block: {
        const auto node = reinterpret_cast<BlockExprNode*>(expr.get());
        scope_stack.emplace_back(Scope::ScopeType::Block);
        for (auto& s : node->stmts) check_stmt(s);
        expr->type = scope_stack.back().return_type;
        scope_stack.pop_back();
        break;
    }
    case ASTKind::SuffixParen: {
        const auto node = static_cast<SuffixParenNode*>(expr.get());
        if (const auto bounds = interval_constructor_bounds(node->expr.get())) {
            const auto standard_module = find_global("std");
            if (standard_module.has_value() &&
                (*standard_module)->type->kind == TypeKind::Module) {
                if (!node->suffix || node->suffix->exprs.size() != 2 ||
                    std::ranges::any_of(node->argument_names, [](const std::string& name) { return !name.empty(); })) {
                    throw_error(ErrorType::Analysis,
                                "IntervalArityMismatch: interval constructors require two bounds",
                                node->line, node->col);
                    break;
                }
                expr = std::make_shared<LiteralPayloadNode>(
                    node->line, node->col, LiteralPayloadNode::Kind::Interval,
                    std::move(node->suffix->exprs), bounds->first, bounds->second);
                check_expr(expr);
                break;
            }
        }
        if (node->expr->kind == ASTKind::DotExpr) {
            const auto* dot = static_cast<const DotExprNode*>(node->expr.get());
            if (dot->expr->kind == ASTKind::Identifier &&
                static_cast<const IdentifierNode*>(dot->expr.get())->id == "std" &&
                dot->rhs->id == "approximate") {
                const auto standard_module = find_global("std");
                if (!standard_module || (*standard_module)->type->kind != TypeKind::Module) {
                    throw_error(ErrorType::Analysis, "expected module `std`", node->line, node->col);
                    break;
                }
                if (node->suffix->exprs.size() != 2) {
                    throw_error(ErrorType::Analysis, dot->rhs->id + " requires two arguments",
                                node->line, node->col);
                    break;
                }
                constexpr std::string_view first_name = "value";
                constexpr std::string_view second_name = "precision";
                size_t positions[2]{2, 2};
                bool named = false;
                bool valid = true;
                for (size_t i = 0; i < 2; ++i) {
                    const auto name = i < node->argument_names.size()
                        ? std::string_view(node->argument_names[i]) : std::string_view{};
                    size_t position = i;
                    if (!name.empty()) {
                        named = true;
                        if (name == first_name) position = 0;
                        else if (name == second_name) position = 1;
                        else { valid = false; break; }
                    } else if (named) { valid = false; break; }
                    if (positions[position] != 2) { valid = false; break; }
                    positions[position] = i;
                }
                if (!valid || positions[0] == 2 || positions[1] == 2) {
                    throw_error(ErrorType::Analysis, "invalid or duplicate named argument", node->line, node->col);
                    break;
                }
                node->intrinsic_value_index = positions[0];
                for (auto& arg : node->suffix->exprs) check_expr(arg);
                auto& first = node->suffix->exprs[positions[0]];
                auto& second = node->suffix->exprs[positions[1]];
                if (!type_assignable(type_pool.numeric(NumericConstraint::Integer), second->type)) {
                    throw_error(ErrorType::Analysis, "expected numeric control argument", node->line, node->col);
                    break;
                }
                check_numeric_binding(second, type_pool.numeric(NumericConstraint::Integer), false);
                if (!is_numeric_type(first->type) &&
                    !is_named_type(first->type, "vector") && !is_named_type(first->type, "matrix") &&
                    !is_named_type(first->type, "quantity") && !is_named_type(first->type, "tensor")) {
                    throw_error(ErrorType::Analysis, "approximate requires mathematical value", node->line, node->col);
                    break;
                }
                node->intrinsic = SuffixParenNode::Intrinsic::Approximate;
                node->type = first->type;
                if (is_numeric_type(first->type)) {
                    const auto numeric = std::static_pointer_cast<NumericType>(first->type);
                    node->type = numeric->has_unit ? type_pool.numeric(numeric->unit) : type_pool.numeric();
                }
                node->shape = first->shape;
                break;
            }
        }
        if (node->expr->kind == ASTKind::Identifier) {
            const auto id = reinterpret_cast<IdentifierNode*>(node->expr.get());
            if (const auto found = find_global(id->id);
                found.has_value() && (*found)->type->kind == TypeKind::AdtConstructor) {
                if (std::ranges::any_of(node->argument_names, [](const std::string& name) { return !name.empty(); })) {
                    throw_error(ErrorType::Analysis, "constructor fields have no declared parameter names", node->line, node->col);
                    break;
                }
                const auto constructor = std::static_pointer_cast<AdtConstructorType>((*found)->type);
                if (constructor->fields.size() != node->suffix->exprs.size()) {
                    throw_error(ErrorType::Analysis, "constructor `" + constructor->constructor + "` expects " +
                                std::to_string(constructor->fields.size()) + " field(s)", node->line, node->col);
                    break;
                }
                const std::unordered_set<std::string> params(constructor->type_params.begin(), constructor->type_params.end());
                TypeBindings bindings;
                for (size_t i = 0; i < node->suffix->exprs.size(); ++i) {
                    check_expr(node->suffix->exprs[i]);
                    if (!bind_adt_type(constructor->fields[i], node->suffix->exprs[i]->type, params, bindings)) {
                        throw_error(ErrorType::Analysis, "constructor field type mismatch", node->line, node->col);
                    }
                }
                for (const auto& parameter : constructor->type_params)
                    bindings.try_emplace(parameter, type_pool.unknown());
                for (size_t i = 0; i < constructor->fields.size(); ++i) {
                    auto contract = instantiate_adt_type(constructor->fields[i], bindings);
                    check_numeric_binding(node->suffix->exprs[i], contract, false);
                    node->argument_contracts.push_back(std::move(contract));
                }
                std::vector<std::shared_ptr<Type>> args;
                for (const auto& param : constructor->type_params) {
                    const auto it = bindings.find(param);
                    args.push_back(it == bindings.end() ? type_pool.unknown() : it->second);
                }
                node->is_adt_constructor = true;
                node->adt_type_name = constructor->type_name;
                node->adt_constructor = constructor->constructor;
                node->type = type_pool.named(constructor->type_name, std::move(args));
                break;
            }
        }
        node->can_fast = false;
        bool selected_callable = false;
        for (auto& argument : node->suffix->exprs) {
            check_expr(argument);
            if (errd) break;
            if (argument->type->kind == TypeKind::None)
                throw_error(ErrorType::Analysis, "call argument has no value", argument->line, argument->col);
        }
        if (errd) break;
        if (node->suffix->exprs.size() > std::numeric_limits<std::uint8_t>::max()) {
            throw_error(ErrorType::Analysis, "call argument count exceeds bytecode capacity", node->line, node->col);
            break;
        }
        const auto parameters_match = [&](const auto& params, const auto& names) {
            const bool variadic = !params.empty() &&
                is_basic_type(params.back(), runtime::ValueKind::C_VaList);
            const size_t fixed = params.size() - (variadic ? 1 : 0);
            if ((!variadic && params.size() != node->suffix->exprs.size()) ||
                (variadic && node->suffix->exprs.size() < fixed)) return false;
            const auto order = bind_arguments(names, *node);
            if (!order) return false;
            for (std::size_t index = 0; index < fixed; ++index) {
                const auto parameter = order->empty() ? index : (*order)[index];
                const auto& argument = node->suffix->exprs[index]->type;
                if (!contains_unknown_type(argument) &&
                    !same_basic_type(params[parameter], argument) &&
                    !type_assignable(params[parameter], argument))
                    return false;
            }
            return true;
        };
        const auto choose_candidate = [&](auto& scope, const std::string& name) -> Scope::Var* {
            Scope::Var* chosen = nullptr;
            bool callable_name = false;
            for (auto& candidate : scope) {
                if (candidate.name != name) continue;
                bool matches = false;
                if (candidate.type->kind == TypeKind::Function) {
                    callable_name = true;
                    const auto function = std::static_pointer_cast<FunctionType>(candidate.type);
                    matches = parameters_match(function->params_ty, function->parameter_names);
                } else if (candidate.type->kind == TypeKind::NativeFunction) {
                    callable_name = true;
                    const auto function = std::static_pointer_cast<NativeFunctionType>(candidate.type);
                    matches = parameters_match(function->params_ty, function->parameter_names);
                }
                if (!matches) continue;
                if (chosen) {
                    throw_error(ErrorType::Analysis, "ambiguous overloaded function", node->line, node->col);
                    return nullptr;
                }
                chosen = &candidate;
            }
            if (!chosen && callable_name)
                throw_error(ErrorType::Analysis, "no matching overload", node->line, node->col);
            return chosen;
        };
        if (node->expr->kind == ASTKind::Identifier) {
            auto* id = static_cast<IdentifierNode*>(node->expr.get());
            if (!find_var(id->id).has_value()) {
                if (auto* chosen = choose_candidate(global_scope, id->id)) {
                    id->type = chosen->type;
                    id->compiled_symbol = chosen->symbol;
                    id->callable_arity = chosen->callable_arity;
                    node->can_fast = chosen->type->kind == TypeKind::Function;
                    selected_callable = true;
                }
            }
        } else if (node->expr->kind == ASTKind::DotExpr) {
            auto* dot = static_cast<DotExprNode*>(node->expr.get());
            const auto owner_type = inference_type(dot->expr.get());
            if (owner_type && owner_type->kind == TypeKind::Module) {
                dot->expr->type = owner_type;
                const auto module = std::static_pointer_cast<ModuleType>(owner_type);
                if (auto* chosen = choose_candidate(module->exports, dot->rhs->id)) {
                    dot->rhs->type = chosen->type;
                    dot->type = chosen->type;
                    dot->compiled_symbol = chosen->symbol;
                    dot->callable_arity = chosen->callable_arity;
                    if (chosen->type->kind == TypeKind::NativeFunction)
                        node->adt_constructor = std::static_pointer_cast<NativeFunctionType>(chosen->type)->name;
                    selected_callable = true;
                }
            }
        }
        if (errd) break;
        if (!selected_callable) check_expr(node->expr);
        const auto left = node->expr->type;
        if (Type::is_null_type(left.get())) break;
        if (left->kind == TypeKind::Function || left->kind == TypeKind::NativeFunction) {
            const auto& names = left->kind == TypeKind::Function
                ? std::static_pointer_cast<FunctionType>(left)->parameter_names
                : std::static_pointer_cast<NativeFunctionType>(left)->parameter_names;
            auto order = bind_arguments(names, *node);
            if (!order) {
                throw_error(ErrorType::Analysis, "invalid or duplicate named argument", node->line, node->col);
                break;
            }
            node->argument_order = std::move(*order);
        } else if (std::ranges::any_of(node->argument_names, [](const std::string& name) { return !name.empty(); })) {
            throw_error(ErrorType::Analysis, "named argument has no declared parameter", node->line, node->col);
            break;
        }
        if (left->kind == TypeKind::AdtConstructor) {
            const auto constructor = std::static_pointer_cast<AdtConstructorType>(left);
            if (constructor->fields.size() != node->suffix->exprs.size()) {
                throw_error(ErrorType::Analysis, "constructor field count mismatch", node->line, node->col);
                break;
            }
            const std::unordered_set<std::string> params(constructor->type_params.begin(), constructor->type_params.end());
            TypeBindings bindings;
            for (size_t i = 0; i < node->suffix->exprs.size(); ++i) {
                if (!bind_adt_type(constructor->fields[i], node->suffix->exprs[i]->type, params, bindings))
                    throw_error(ErrorType::Analysis, "constructor field type mismatch", node->line, node->col);
            }
            for (const auto& parameter : constructor->type_params)
                bindings.try_emplace(parameter, type_pool.unknown());
            for (size_t i = 0; i < constructor->fields.size(); ++i) {
                auto contract = instantiate_adt_type(constructor->fields[i], bindings);
                check_numeric_binding(node->suffix->exprs[i], contract, false);
                node->argument_contracts.push_back(std::move(contract));
            }
            std::vector<std::shared_ptr<Type>> args;
            for (const auto& param : constructor->type_params) {
                const auto it = bindings.find(param);
                args.push_back(it == bindings.end() ? type_pool.unknown() : it->second);
            }
            node->is_adt_constructor = true;
            node->adt_type_name = constructor->type_name;
            node->adt_constructor = constructor->constructor;
            node->type = type_pool.named(constructor->type_name, std::move(args));
        } else if (left->kind == TypeKind::Function) {
            const auto func_ty = std::reinterpret_pointer_cast<FunctionType>(left);
            if (node->expr->callable_arity && *node->expr->callable_arity != node->suffix->exprs.size()) {
                throw_error(ErrorType::Analysis, "symbolic function argument count mismatch", node->line, node->col);
                break;
            }
            if (!func_ty->dynamic_arity && func_ty->params_ty.size() != node->suffix->exprs.size()) {
                throw_error(ErrorType::Analysis,
                    "mismatch args count in function calling, (param(s)"
                    + std::to_string(func_ty->params_ty.size()) +
                    " != arg(s)" +
                    std::to_string(node->suffix->exprs.size()) + ")",
                    node->line, node->col
                    );
                break;
            }
            const auto len = node->suffix->exprs.size();
            for (std::size_t i = 0; i < len; i++) {
                if (func_ty->dynamic_arity && func_ty->ret_ty->kind == TypeKind::Unknown) {
                    if (contains_static_contract(node->suffix->exprs[i]->type.get()))
                        throw_error(ErrorType::Analysis,
                            "TypeContractErasure: erased callable arguments cannot contain units",
                            node->line, node->col);
                    continue;
                }
                const auto parameter = node->argument_order.empty() ? i : node->argument_order[i];
                const auto param = func_ty->dynamic_arity ? type_pool.numeric() : func_ty->params_ty[parameter];
                auto& argument = node->suffix->exprs[i];
                if (contains_unknown_type(argument->type) && !contains_erased_value(argument->type.get()) &&
                    type_assignable(param, argument->type)) {
                    argument->type = param;
                }
                if (!type_assignable(param, argument->type)) {
                    throw_error(ErrorType::Analysis, "function argument contract mismatch",
                                node->line, node->col);
                    break;
                }
                check_numeric_binding(argument, param, false);
            }
            node->type = func_ty->dynamic_arity && func_ty->ret_ty->kind == TypeKind::Unknown
                ? type_pool.erased_value() : func_ty->ret_ty;
            if (is_numeric_type(node->type)) {
                node->proven_constraint = std::static_pointer_cast<NumericType>(node->type)->constraint;
                node->shape = node->proven_constraint == NumericConstraint::Any
                    ? MathShape::None : MathShape::Scalar;
            }
        } else if (left->kind == TypeKind::NativeFunction) {
            expr = std::make_shared<NativeFuncCallExpr>(node);
            const auto node = static_cast<NativeFuncCallExpr*>(expr.get());
            const auto func_ty = std::reinterpret_pointer_cast<NativeFunctionType>(left);
            const bool owned_call = selected_callable &&
                (node->expr->kind == ASTKind::Identifier ||
                 (node->expr->kind == ASTKind::DotExpr &&
                  static_module_reference(static_cast<const DotExprNode*>(node->expr.get())->expr.get())));
            node->kernel_constant_task = owned_call && func_ty->kernel_task == KernelNativeTask::Constant;
            bool has_va_list = false;
            size_t fixed_arg_cnt = func_ty->params_ty.size();
            for (const auto& p : func_ty->params_ty) {
                if (p->kind == TypeKind::Basic &&
                    reinterpret_cast<BasicType*>(p.get())->type == runtime::ValueKind::C_VaList) {
                    if (p.get() != func_ty->params_ty.back().get()) {
                        throw_error(ErrorType::Analysis, "c_valist must be last type", node->line, node->col);
                        goto suffix_paren_break;
                    }
                    has_va_list = true;
                    fixed_arg_cnt = func_ty->params_ty.size() - 1;
                }
            }

            if ((!has_va_list && func_ty->params_ty.size() != node->suffix->exprs.size()) ||
                (has_va_list && node->suffix->exprs.size() < fixed_arg_cnt)) {
                throw_error(ErrorType::Analysis,
                    "mismatch args count in function calling,(param(s): "
                    + std::to_string(func_ty->params_ty.size()) +
                    " != arg(s): " +
                    std::to_string(node->suffix->exprs.size()) + ")",
                    node->line, node->col
                    );
                break;
            }
            for (size_t i = 0; i < fixed_arg_cnt; ++i) {
                const auto parameter = node->argument_order.empty() ? i : node->argument_order[i];
                const auto param = func_ty->params_ty[parameter];
                auto& argument = node->suffix->exprs[i];
                if (!type_assignable(param, argument->type)) {
                    throw_error(
                        ErrorType::Analysis,
                        "type mismatch arg " + std::to_string(i) +
                            " in function calling: " +
                            Type::to_string(argument->type.get()) +
                            " is not assignable to " +
                            Type::to_string(param.get()),
                        node->line, node->col);
                    break;
                }
                check_numeric_binding(argument, param, false);
            }

            node->type = std::reinterpret_pointer_cast<NativeFunctionType>(left)->ret_ty;
            if (owned_call && func_ty->kernel_task == KernelNativeTask::SymbolicFunction) {
                node->type = type_pool.function({}, type_pool.numeric(), true);
                for (size_t i = 0; i < node->suffix->exprs.size(); ++i) {
                    const auto parameter = node->argument_order.empty() ? i : node->argument_order[i];
                    if (parameter != 1) continue;
                    const auto arity_value = constant_numeric_value(node->suffix->exprs[i].get(), true);
                    if (!arity_value) break;
                    runtime::MathScope scope;
                    const auto arity = compiler_math(lmcas::numbers::to_int64(*arity_value, scope.context()));
                    if (!arity || *arity < 0 ||
                        static_cast<std::uint64_t>(*arity) > std::numeric_limits<size_t>::max()) {
                        throw_error(ErrorType::Analysis, "symbolic function arity must be a nonnegative integer",
                                    node->line, node->col);
                        break;
                    }
                    node->callable_arity = static_cast<size_t>(*arity);
                    // Materialize signatures only for arities the bytecode can call.
                    if (*node->callable_arity <= std::numeric_limits<std::uint8_t>::max())
                        node->type = type_pool.function(std::vector<std::shared_ptr<Type>>(
                            *node->callable_arity, type_pool.numeric()), type_pool.numeric());
                    break;
                }
            }
            const auto result_type = node->type;
            if (is_numeric_type(result_type)) {
                const auto constraint = std::static_pointer_cast<NumericType>(result_type)->constraint;
                if (constraint != NumericConstraint::Any) {
                    expr->proven_constraint = constraint;
                    expr->shape = MathShape::Scalar;
                }
            }
        } else {
            throw_error(ErrorType::Analysis, "not a function type", node->line, node->col);
            break;
        }

        break;
        suffix_paren_break:
        break;
    }
    case ASTKind::SuffixBracket: {
        const auto node = reinterpret_cast<SuffixBracketNode*>(expr.get());
        check_expr(node->expr);
        check_expr(node->suffix);
        const auto left = node->expr->type;
        if (is_named_type(left, "table")) {
            const auto& arguments = std::static_pointer_cast<NamedType>(left)->args;
            if (arguments.size() != 2 || !type_assignable(arguments[0], node->suffix->type)) {
                throw_error(ErrorType::Analysis, "table key type mismatch", node->line, node->col);
                break;
            }
            check_numeric_binding(node->suffix, arguments[0]);
            node->type = arguments[1];
        } else if (left->kind == TypeKind::Array) {
            if (!is_numeric_type(node->suffix->type) ||
                !type_assignable(type_pool.numeric(), node->suffix->type)) {
                throw_error(ErrorType::Analysis, "array index must be int", node->line, node->col);
                break;
            }
            node->suffix = std::make_shared<CheckedExprNode>(node->suffix->line, node->suffix->col,
                node->suffix, CheckedExprNode::Check::ConcreteInt64);
            node->type = std::static_pointer_cast<ArrayType>(left)->type;
        } else {
            throw_error(ErrorType::Analysis, "indexing requires an array or typed table", node->line, node->col);
            break;
        }
        if (is_numeric_type(node->type)) {
            node->proven_constraint = std::static_pointer_cast<NumericType>(node->type)->constraint;
            node->shape = node->proven_constraint == NumericConstraint::Any
                ? MathShape::None : MathShape::Scalar;
        }
        break;
    }
    case ASTKind::IfExpr: {
        const auto node = reinterpret_cast<IfExprNode*>(expr.get());
        check_expr(node->cond);
        check_condition(node->cond);
        check_expr(node->then);
        if (node->els) {
            check_expr(node->els);
            if (node->then->have_ret_value() && node->els->have_ret_value()) {
                auto unified = unify_types(node->then->type, node->els->type);
                if (!unified) {
                    throw_error(ErrorType::Analysis, "if express then and else cannot type mismatch", node->line, node->col);
                    break;
                }
                node->type = std::move(unified);
                convert_numeric_binding(node->then, node->type);
                convert_numeric_binding(node->els, node->type);
            } else {
                node->type = node->then->type;
            }
        } else {
            node->type = node->then->type;
        }
        break;
    }
    case ASTKind::AsExpr: {
        auto* node = static_cast<AsExprNode*>(expr.get());
        check_expr(node->expr);
        if (node->cast_kind == AsExprNode::Kind::Unit) {
            if (!is_numeric_type(node->expr->type)) {
                throw_error(ErrorType::Analysis, "UnitTypeMismatch", node->line, node->col);
                break;
            }
            const auto target = unit_system.resolve(node->unit_syntax);
            if (!target) {
                throw_error(ErrorType::Analysis, "UnitInvalid", node->line, node->col);
                break;
            }
            const auto source = std::static_pointer_cast<NumericType>(node->expr->type);
            if (!same_dimension(source->unit, *target)) {
                throw_error(ErrorType::Analysis, "DimensionMismatch", node->line, node->col);
                break;
            }
            node->resolved_unit = *target;
        } else if (node->cast_kind == AsExprNode::Kind::Num ||
                   node->cast_kind == AsExprNode::Kind::Scalar) {
            if (!is_numeric_type(node->expr->type)) {
                throw_error(ErrorType::Analysis, "UnitStripTypeMismatch", node->line, node->col);
                break;
            }
            node->type = type_pool.numeric();
        } else {
            node->cast_type = resolve_type(node->cast_type);
            if (!type_assignable(node->cast_type, node->expr->type)) {
                throw_error(ErrorType::Analysis, "cast type mismatch", node->line, node->col);
                break;
            }
            check_numeric_binding(node->expr, node->cast_type);
            node->type = node->cast_type;
        }
        node->shape = node->expr->shape;
        node->proven_constraint = node->expr->proven_constraint;
        if (is_numeric_type(node->expr->type)) {
            const auto source = std::static_pointer_cast<NumericType>(node->expr->type);
            auto constraint = source->constraint;
            if (node->proven_constraint == NumericConstraint::Integer ||
                (node->cast_kind == AsExprNode::Kind::Unit && constraint == NumericConstraint::Integer)) {
                runtime::MathScope scope;
                auto& context = scope.context();
                auto ratio = compiler_math(lmcas::integer(1, context));
                if (node->cast_kind == AsExprNode::Kind::Num && source->has_unit)
                    ratio = source->unit.value.scale_to_base();
                else if (node->cast_kind == AsExprNode::Kind::Unit)
                    ratio = compiler_math(lmcas::divide(source->unit.value.scale_to_base(),
                        node->resolved_unit.value.scale_to_base(), context));
                if (!exact_integer(ratio)) {
                    auto value = constant_numeric_value(node);
                    if (!value || !exact_integer(*value)) {
                        if (node->proven_constraint == NumericConstraint::Integer)
                            node->proven_constraint = NumericConstraint::Rational;
                        if (constraint == NumericConstraint::Integer)
                            constraint = NumericConstraint::Rational;
                    }
                }
            }
            if (node->cast_kind == AsExprNode::Kind::Unit)
                node->type = type_pool.numeric(node->resolved_unit, constraint);
        }
        break;
    }
    case ASTKind::DotExpr: {
        const auto node = reinterpret_cast<DotExprNode*>(expr.get());
        if (node->expr->kind == ASTKind::Identifier) {
            const auto* lhs = reinterpret_cast<IdentifierNode*>(node->expr.get());
            if (lhs->id == "Equivalence" &&
                (node->rhs->id == "Equivalent" || node->rhs->id == "Different" ||
                 node->rhs->id == "Unknown")) {
                const uint8_t state = node->rhs->id == "Equivalent" ? 0 :
                    node->rhs->id == "Different" ? 1 : 2;
                expr = std::make_shared<EquivalenceLiteralNode>(node->line, node->col, state);
                expr->type = type_pool.equivalence();
                break;
            }
            const auto type_it = adt_types.find(lhs->id);
            const auto constructor_it = adt_constructors.find(node->rhs->id);
            if (type_it != adt_types.end() && constructor_it != adt_constructors.end() &&
                constructor_it->second.first == type_it->second) {
                auto* declaration = type_it->second;
                auto* constructor = constructor_it->second.second;
                node->expr->type = type_pool.named(declaration->qualified_name);
                node->rhs->type = type_pool.adt_constructor(declaration->qualified_name, constructor->name,
                                                            declaration->type_params, constructor->fields);
                if (constructor->fields.empty()) {
                    node->is_zero_adt_constructor = true;
                    node->adt_type_name = declaration->qualified_name;
                    std::vector<std::shared_ptr<Type>> args(declaration->type_params.size(), type_pool.unknown());
                    node->type = type_pool.named(declaration->qualified_name, std::move(args));
                } else {
                    node->type = node->rhs->type;
                }
                break;
            }
        }
        check_expr(node->expr);
        if (node->expr->type->kind == TypeKind::Array && node->rhs->id == "length") {
            node->type = type_pool.numeric(NumericConstraint::Integer);
            node->proven_constraint = NumericConstraint::Integer;
            node->shape = MathShape::Scalar;
            break;
        }
        if (!Type::is_null_type(node->expr->type.get()) && node->expr->type->kind != TypeKind::Module) {
            throw_error(ErrorType::Analysis, "must be module type", node->line, node->col);
            break;
        }
        const auto left_ty = std::reinterpret_pointer_cast<ModuleType>(node->expr->type);
        if (Type::is_null_type(left_ty.get())) break;
        if (is_cas_module(left_ty) &&
            (node->rhs->id == "Equivalent" || node->rhs->id == "Different" ||
             node->rhs->id == "Unknown")) {
            const uint8_t state = node->rhs->id == "Equivalent" ? 0 :
                node->rhs->id == "Different" ? 1 : 2;
            expr = std::make_shared<EquivalenceLiteralNode>(node->line, node->col, state);
            expr->type = type_pool.equivalence();
            break;
        }
        if (const auto [declaration, constructor] = find_module_constructor(left_ty.get(), node->rhs->id);
            declaration && constructor) {
            node->rhs->type = type_pool.adt_constructor(
                declaration->qualified_name, constructor->name,
                declaration->type_params, constructor->fields);
            if (constructor->fields.empty()) {
                node->is_zero_adt_constructor = true;
                node->adt_type_name = declaration->qualified_name;
                std::vector<std::shared_ptr<Type>> args(
                    declaration->type_params.size(), type_pool.unknown());
                node->type = type_pool.named(declaration->qualified_name, std::move(args));
            } else {
                node->type = node->rhs->type;
            }
        } else {
            Scope::Var* resolved = nullptr;
            size_t regular_function_count = 0;
            for (auto& exported : left_ty->exports) {
                if (exported.name != node->rhs->id) continue;
                if (!resolved) resolved = &exported;
                if (exported.type->kind == TypeKind::Function || exported.type->kind == TypeKind::NativeFunction)
                    ++regular_function_count;
            }
            if (regular_function_count > 1) {
                throw_error(ErrorType::Analysis, "ambiguous overloaded function",
                            node->line, node->col);
                break;
            }
            if (resolved) {
                node->rhs->type = resolved->type;
                node->type = resolved->type;
                node->compiled_symbol = resolved->symbol;
                node->constant_value = resolved->constant_value;
                node->callable_arity = resolved->callable_arity;
                node->shape = resolved->shape;
                node->proven_constraint = resolved->proven_constraint;
                break;
            }
            throw_error(ErrorType::Analysis, "module not have var `" +
                        node->rhs->id + "`", node->line, node->col);
            break;
        }
        break;
    }
    case ASTKind::MatchExpr: {
        auto* node = reinterpret_cast<MatchExprNode*>(expr.get());
        check_expr(node->target);
        if (errd) break;
        bool catch_all = false;
        bool null_excluded = false;
        std::vector<Pattern> unguarded_patterns;
        std::shared_ptr<Type> result_type;
        auto target_named = node->target->type && node->target->type->kind == TypeKind::Named
            ? std::static_pointer_cast<NamedType>(node->target->type) : nullptr;

        for (auto& arm : node->arms) {
            if (catch_all) {
                throw_error(ErrorType::Analysis, "UnreachablePattern", arm.pattern.line, arm.pattern.col);
                break;
            }
            scope_stack.emplace_back(Scope::ScopeType::Block);
            std::function<void(Pattern&, const std::shared_ptr<Type>&)> check_pattern;
            check_pattern = [&](Pattern& pattern, const std::shared_ptr<Type>& expected) {
                pattern.type = expected;
                if (pattern.kind == Pattern::Kind::Wildcard) return;
                if (expected && expected->kind == TypeKind::Equivalence &&
                    (pattern.kind == Pattern::Kind::Binding || pattern.kind == Pattern::Kind::Constructor) &&
                    (pattern.name == "Equivalent" || pattern.name == "Different" ||
                     pattern.name == "Unknown") && pattern.fields.empty()) {
                    if (!pattern.adt_type_name.empty() && pattern.adt_type_name != "Equivalence" &&
                        !is_cas_module(find_module_type(pattern.adt_type_name))) {
                        throw_error(ErrorType::Analysis, "unknown equivalence state",
                                    pattern.line, pattern.col);
                        return;
                    }
                    pattern.kind = Pattern::Kind::Constructor;
                    pattern.adt_type_name = "Equivalence";
                    return;
                }
                if (pattern.kind == Pattern::Kind::Binding) {
                    if (const auto constructor_it = adt_constructors.find(pattern.name);
                        constructor_it != adt_constructors.end() && constructor_it->second.second->fields.empty()) {
                        pattern.kind = Pattern::Kind::Constructor;
                        pattern.adt_type_name = constructor_it->second.first->qualified_name;
                        return;
                    }
                    new_cur_scope_var(pattern.name, expected);
                    pattern.compiled_symbol = scope_stack.back().vars.back().symbol;
                    return;
                }
                if (pattern.kind == Pattern::Kind::Literal) {
                    std::shared_ptr<ExprNode> literal = pattern.literal;
                    check_expr(literal);
                    if (errd) return;
                    if (!type_assignable(expected, literal->type)) {
                        throw_error(ErrorType::Analysis, "PatternTypeMismatch", pattern.line, pattern.col);
                    }
                    return;
                }
                TypeDeclNode* declaration = nullptr;
                AdtConstructorDecl* constructor = nullptr;
                if (!pattern.adt_type_name.empty()) {
                    if (auto module = find_module_type(pattern.adt_type_name)) {
                        std::tie(declaration, constructor) = find_module_constructor(module.get(), pattern.name);
                        if (declaration && constructor) pattern.adt_type_name = declaration->qualified_name;
                    }
                }
                if (!declaration || !constructor) {
                    const auto it = adt_constructors.find(pattern.name);
                    if (it != adt_constructors.end()) {
                        declaration = it->second.first;
                        constructor = it->second.second;
                    }
                }
                if (!declaration || !constructor) {
                    throw_error(ErrorType::Analysis, "unknown constructor `" + pattern.name + "`", pattern.line, pattern.col);
                    return;
                }
                if (!pattern.adt_type_name.empty() && pattern.adt_type_name != declaration->name &&
                    pattern.adt_type_name != declaration->qualified_name) {
                    throw_error(ErrorType::Analysis, "PatternTypeMismatch", pattern.line, pattern.col);
                    return;
                }
                pattern.adt_type_name = declaration->qualified_name;
                if (!expected || expected->kind != TypeKind::Named ||
                    std::static_pointer_cast<NamedType>(expected)->name != declaration->qualified_name) {
                    throw_error(ErrorType::Analysis, "PatternTypeMismatch", pattern.line, pattern.col);
                    return;
                }
                if (constructor->fields.size() != pattern.fields.size()) {
                    throw_error(ErrorType::Analysis, "constructor pattern field count mismatch", pattern.line, pattern.col);
                    return;
                }
                TypeBindings bindings;
                const auto expected_named = std::static_pointer_cast<NamedType>(expected);
                for (size_t i = 0; i < declaration->type_params.size() && i < expected_named->args.size(); ++i) {
                    bindings[declaration->type_params[i]] = expected_named->args[i];
                }
                for (size_t i = 0; i < pattern.fields.size(); ++i) {
                    check_pattern(pattern.fields[i], instantiate_adt_type(constructor->fields[i], bindings));
                    if (errd) return;
                }

            };
            const auto pattern_type = null_excluded && node->target->type->kind == TypeKind::Nullable
                ? std::static_pointer_cast<NullableType>(node->target->type)->value_type
                : node->target->type;
            check_pattern(arm.pattern, pattern_type);
            if (errd) {
                scope_stack.pop_back();
                break;
            }

            std::function<bool(const Pattern&, const Pattern&)> subsumes;
            subsumes = [&](const Pattern& previous, const Pattern& current) {
                if (previous.kind == Pattern::Kind::Wildcard || previous.kind == Pattern::Kind::Binding) return true;
                if (previous.kind != current.kind) return false;
                if (previous.kind == Pattern::Kind::Literal) {
                    return previous.literal && current.literal &&
                           previous.literal->kind == current.literal->kind &&
                           previous.literal->val == current.literal->val;
                }
                if (previous.kind != Pattern::Kind::Constructor ||
                    previous.adt_type_name != current.adt_type_name ||
                    previous.name != current.name ||
                    previous.fields.size() != current.fields.size()) return false;
                for (size_t i = 0; i < previous.fields.size(); ++i) {
                    if (!subsumes(previous.fields[i], current.fields[i])) return false;
                }
                return true;
            };
            if (std::any_of(unguarded_patterns.begin(), unguarded_patterns.end(),
                            [&](const Pattern& previous) { return subsumes(previous, arm.pattern); })) {
                throw_error(ErrorType::Analysis, "UnreachablePattern", arm.pattern.line, arm.pattern.col);
            }
            if (!arm.guard) unguarded_patterns.push_back(arm.pattern);
            if (!arm.guard && arm.pattern.kind == Pattern::Kind::Literal &&
                arm.pattern.literal && arm.pattern.literal->kind == LiteralNode::Kind::Null)
                null_excluded = true;
            if ((arm.pattern.kind == Pattern::Kind::Wildcard || arm.pattern.kind == Pattern::Kind::Binding) && !arm.guard) catch_all = true;
            if (arm.guard) {
                check_expr(arm.guard);
                if (errd) {
                    scope_stack.pop_back();
                    break;
                }
                check_condition(arm.guard);
            }
            if (errd) {
                scope_stack.pop_back();
                break;
            }
            check_expr(arm.value);
            if (errd) {
                scope_stack.pop_back();
                break;
            }
            const auto arm_type = !arm.value->type || arm.value->type->kind == TypeKind::None
                ? type_pool.basic(runtime::ValueKind::Null) : arm.value->type;
            if (!result_type) {
                result_type = arm_type;
            } else if (auto unified = unify_types(result_type, arm_type)) {
                result_type = std::move(unified);
            } else {
                throw_error(ErrorType::Analysis, "MatchBranchTypeMismatch", arm.value->line, arm.value->col);
            }
            scope_stack.pop_back();
            if (errd) break;
        }
        if (errd) break;
        if (!catch_all) {
            using PatternRow = std::vector<Pattern>;
            using PatternMatrix = std::vector<PatternRow>;
            std::function<bool(const PatternMatrix&, const std::vector<std::shared_ptr<Type>>&)> exhaustive;
            exhaustive = [&](const PatternMatrix& matrix, const std::vector<std::shared_ptr<Type>>& types) -> bool {
                if (types.empty()) return !matrix.empty();
                const auto& head_type = types.front();
                auto tail_types = std::vector<std::shared_ptr<Type>>(types.begin() + 1, types.end());
                const auto make_wildcards = [](size_t count) {
                    PatternRow row;
                    row.reserve(count);
                    for (size_t i = 0; i < count; ++i)
                        row.emplace_back(Pattern::Kind::Wildcard, 0, 0);
                    return row;
                };
                const auto specialize_default = [&] {
                    PatternMatrix specialized;
                    for (const auto& row : matrix) {
                        if (row.empty()) continue;
                        if (row.front().kind != Pattern::Kind::Wildcard && row.front().kind != Pattern::Kind::Binding) continue;
                        specialized.emplace_back(row.begin() + 1, row.end());
                    }
                    return specialized;
                };

                auto default_matrix = specialize_default();
                if (!default_matrix.empty() && exhaustive(default_matrix, tail_types)) return true;

                if (head_type && head_type->kind == TypeKind::Equivalence) {
                    for (const auto state : {"Equivalent", "Different", "Unknown"}) {
                        PatternMatrix specialized;
                        for (const auto& row : matrix) {
                            if (row.empty()) continue;
                            const auto& head = row.front();
                            if (head.kind == Pattern::Kind::Wildcard || head.kind == Pattern::Kind::Binding ||
                                (head.kind == Pattern::Kind::Constructor &&
                                 head.adt_type_name == "Equivalence" && head.name == state))
                                specialized.emplace_back(row.begin() + 1, row.end());
                        }
                        if (!exhaustive(specialized, tail_types)) return false;
                    }
                    return true;
                }
                if (head_type && head_type->kind == TypeKind::Named) {
                    const auto named = std::static_pointer_cast<NamedType>(head_type);
                    if (const auto declaration_it = adt_types.find(named->name); declaration_it != adt_types.end()) {
                        auto* declaration = declaration_it->second;
                        TypeBindings bindings;
                        for (size_t i = 0; i < declaration->type_params.size() && i < named->args.size(); ++i)
                            bindings[declaration->type_params[i]] = named->args[i];
                        for (const auto& constructor : declaration->constructors) {
                            PatternMatrix specialized;
                            for (const auto& row : matrix) {
                                if (row.empty()) continue;
                                PatternRow next;
                                const auto& head = row.front();
                                if (head.kind == Pattern::Kind::Wildcard || head.kind == Pattern::Kind::Binding) {
                                    next = make_wildcards(constructor.fields.size());
                                } else if (head.kind == Pattern::Kind::Constructor && head.name == constructor.name) {
                                    next = head.fields;
                                } else {
                                    continue;
                                }
                                next.insert(next.end(), row.begin() + 1, row.end());
                                specialized.push_back(std::move(next));
                            }
                            std::vector<std::shared_ptr<Type>> specialized_types;
                            specialized_types.reserve(constructor.fields.size() + tail_types.size());
                            for (const auto& field : constructor.fields)
                                specialized_types.push_back(instantiate_adt_type(field, bindings));
                            specialized_types.insert(specialized_types.end(), tail_types.begin(), tail_types.end());
                            if (!exhaustive(specialized, specialized_types)) return false;
                        }
                        return true;
                    }
                }

                if (is_basic_type(head_type, runtime::ValueKind::Bool)) {
                    for (const auto value : {"true", "false"}) {
                        PatternMatrix specialized;
                        for (const auto& row : matrix) {
                            if (row.empty()) continue;
                            const auto& head = row.front();
                            if (head.kind == Pattern::Kind::Wildcard || head.kind == Pattern::Kind::Binding ||
                                (head.kind == Pattern::Kind::Literal && head.literal && head.literal->val == value)) {
                                specialized.emplace_back(row.begin() + 1, row.end());
                            }
                        }
                        if (!exhaustive(specialized, tail_types)) return false;
                    }
                    return true;
                }

                return false;
            };

            PatternMatrix matrix;
            for (const auto& arm : node->arms) {
                if (!arm.guard) matrix.push_back({arm.pattern});
            }
            if (!exhaustive(matrix, {node->target->type}))
                throw_error(ErrorType::Analysis, "MissingWildcard", node->line, node->col);
        }
        node->type = result_type ? result_type : type_pool.none();
        if (result_type)
            for (auto& arm : node->arms)
                if (arm.value->type && arm.value->type->kind != TypeKind::None)
                    convert_numeric_binding(arm.value, result_type);
        break;
    }
    case ASTKind::ArrayLiteral: {
        auto* node = reinterpret_cast<ArrayLiteralNode*>(expr.get());
        std::shared_ptr<Type> element_type;
        for (auto& element : node->exprs) {
            check_expr(element);
            const auto& candidate = element->type;
            if (Type::is_null_type(candidate.get())) continue;
            if (!element_type) {
                element_type = candidate;
            } else {
                auto unified = unify_types(element_type, candidate);
                if (!unified) {
                    throw_error(ErrorType::Analysis, "array literal element type mismatch",
                                node->line, node->col);
                    break;
                }
                element_type = std::move(unified);
            }
        }
        if (element_type)
            for (auto& element : node->exprs) convert_numeric_binding(element, element_type);
        node->type = type_pool.array(element_type ? element_type : type_pool.unknown());
        break;
    }
    case ASTKind::PipeExpr: {
        const auto* node = static_cast<const PipeExprNode*>(expr.get());
        std::shared_ptr<SuffixParenNode> call;
        if (node->rhs->kind == ASTKind::SuffixParen) {
            call = std::static_pointer_cast<SuffixParenNode>(node->rhs);
            call->suffix->exprs.insert(call->suffix->exprs.begin(), node->lhs);
            call->argument_names.insert(call->argument_names.begin(), std::string{});
        } else {
            call = std::make_shared<SuffixParenNode>(node->line, node->col, node->rhs,
                std::make_shared<ExprsNode>(node->line, node->col,
                    std::vector<std::shared_ptr<ExprNode>>{node->lhs}));
        }
        call->pipe_first = true;
        expr = std::move(call);
        check_expr(expr);
        break;
    }
    case ASTKind::TupleLiteral: {
        const auto node = reinterpret_cast<TupleLiteralNode*>(expr.get());
        decltype(TupleType::tys) tys;
        for (auto& e : node->exprs) {
            check_expr(e);
            tys.push_back(e->type);
        }
        node->type = type_pool.tuple(std::move(tys));
        break;
    }
    case ASTKind::TupleGetExpr: {
        auto* node = reinterpret_cast<TupleGetExprNode*>(expr.get());
        check_expr(node->tup);
        if (node->tup->type->kind != TypeKind::Tuple) {
            throw_error(ErrorType::Analysis,
                        "TupleTypeMismatch: position access requires a tuple",
                        node->line, node->col);
            break;
        }
        const auto* tup_ty = reinterpret_cast<TupleType*>(node->tup->type.get());
        if (node->i >= tup_ty->tys.size()) {
            throw_error(ErrorType::Analysis,
                "TupleIndexOutOfBounds: tuple has " +
                    std::to_string(tup_ty->tys.size()) +
                    " elements but position " + std::to_string(node->i + 1) +
                    " was requested",
                node->line, node->col
                );
            break;
        }
        node->type = tup_ty->tys[node->i];
        break;
    }
    case ASTKind::Checked:
    case ASTKind::Converted:
        break;
    case ASTKind::EquivalenceLiteral:
        expr->type = type_pool.equivalence();
        break;
    default: std::unreachable();
    }
}

bool TypeCkContext::check_writable_path(const ExprNode* expr) noexcept {
    if (expr->kind == ASTKind::Identifier) {
        const auto* id = static_cast<const IdentifierNode*>(expr);
        const auto var = find_var(id->id);
        if (var && (*var)->is_mut) return true;
        throw_error(ErrorType::Analysis, "cannot assign to immutable var `" + id->id + "`",
                    expr->line, expr->col);
    } else if (expr->kind == ASTKind::SuffixBracket) {
        const auto* index = static_cast<const SuffixBracketNode*>(expr);
        if (index->expr->type->kind == TypeKind::Array || is_named_type(index->expr->type, "table"))
            return check_writable_path(index->expr.get());
        throw_error(ErrorType::Analysis, "assignment path must contain only array or table indices",
                    expr->line, expr->col);
    } else if (expr->kind == ASTKind::TupleGetExpr) {
        throw_error(ErrorType::Analysis, "TupleAssignment: tuple element bindings are immutable",
                    expr->line, expr->col);
    } else {
        throw_error(ErrorType::Analysis, "assignment path must start with a mutable variable",
                    expr->line, expr->col);
    }
    return false;
}

void TypeCkContext::check_stmt(std::shared_ptr<StmtNode>& stmt) {
    switch (stmt->kind) {
    case ASTKind::TypeDecl:
        break;
    case ASTKind::ExprStmt: {
        auto* node = reinterpret_cast<ExprStmtNode*>(stmt.get());
        check_expr(node->expr);
        if (node->expr && contains_unknown_type(node->expr->type))
            throw_error(ErrorType::Analysis, "cannot infer ADT type arguments", node->line, node->col);
        break;
    }
    case ASTKind::ImportStmt: {
        const auto* node = reinterpret_cast<ImportStmtNode*>(stmt.get());
        if (!module_resolver) {
            throw_error(ErrorType::Analysis, "module resolver is unavailable for `" + node->name + "`", node->line, node->col);
            break;
        }
        const auto resolved = module_resolver->resolve_module({
            node->name,
            cur_module->name,
            node->line,
            node->col,
        });
        if (!resolved || errd) break;
        if (cur_module->module_is_imported(resolved->source_path)) break;

        std::unordered_set<std::string> declarations;
        for (const auto& declaration : cur_module->contract_declarations)
            declarations.insert(declaration->qualified_name);
        for (const auto& declaration : resolved->type->contract_declarations) {
            adt_types[declaration->qualified_name] = declaration.get();
            if (declarations.insert(declaration->qualified_name).second)
                cur_module->contract_declarations.push_back(declaration);
        }
        for (const auto& [name, definition] : resolved->type->unit_exports)
            unit_system.import_unit(resolved->binding_name + "." + name, definition);
        new_global_var(resolved->binding_name, resolved->type);
        cur_module->imports[resolved->source_path] = resolved->type;
        break;
    }
    case ASTKind::UnitDecl: {
        auto* node = static_cast<UnitDeclNode*>(stmt.get());
        if (!is_global_scope()) {
            throw_error(ErrorType::Analysis, "unit declarations must be module scoped",
                        node->line, node->col);
            break;
        }
        if (!node->definition) {
            if (!unit_system.declare_base(
                    node->name, cur_module->name + "::" + node->name)) {
                throw_error(ErrorType::Analysis, "UnitRedefined: `" + node->name + "`",
                            node->line, node->col);
                break;
            }
            node->resolved_unit = *unit_system.resolve(node->name);
        } else {
            check_expr(node->definition);
            if (!is_dimensioned_type(node->definition->type)) {
                throw_error(ErrorType::Analysis,
                            "UnitInvalid: derived unit requires a dimensioned constant",
                            node->line, node->col);
                break;
            }
            const auto scale = constant_numeric_value(node->definition.get());
            if (!scale || !scale->number_properties() ||
                scale->number_properties()->zero || scale->number_properties()->signbit) {
                throw_error(ErrorType::Analysis,
                            "UnitInvalid: derived unit scale must be a positive compile-time constant",
                            node->line, node->col);
                break;
            }
            const auto dimensioned =
                std::static_pointer_cast<NumericType>(node->definition->type);
            runtime::MathScope scope;
            const auto base_scale = compiler_math(lmcas::multiply(*scale,
                dimensioned->unit.value.scale_to_base(), scope.context()));
            UnitDefinition definition{compiler_math(lmcas::units::definition(
                dimensioned->unit.value.dimension(), base_scale, scope.context())), node->name};
            if (!unit_system.declare_derived(node->name, definition)) {
                throw_error(ErrorType::Analysis, "UnitRedefined: `" + node->name + "`",
                            node->line, node->col);
                break;
            }
            node->resolved_unit = *unit_system.resolve(node->name);
        }
        cur_module->unit_exports.emplace_back(node->name, node->resolved_unit);
        break;
    }
    case ASTKind::SymDecl: {
        const auto* node = reinterpret_cast<SymDeclNode*>(stmt.get());
        for (const auto& id : node->ids) {
            if (id == "I") {
                throw_error(ErrorType::Analysis, "ImaginaryUnitReserved", node->line, node->col);
                break;
            }
            if (is_global_scope()) {
                new_global_var(id, type_pool.numeric(), false, {}, false);
            } else {
                new_cur_scope_var(id, type_pool.numeric());
            }
            auto var = is_global_scope() ? find_global(id) : find_var(id);
            if (var) {
                runtime::MathScope scope;
                (*var)->shape = MathShape::Scalar;
                (*var)->constant_value = compiler_math(lmcas::symbol(id, scope.context()));
            }
        }
        break;
    }
    case ASTKind::FuncImpl: {
        auto* node = reinterpret_cast<FuncImplNode*>(stmt.get());
        if (!is_global_scope()) throw_error(ErrorType::Analysis, "function only define in GlobalScope", stmt->line, stmt->col);

        for (auto& [name, type] : node->params->stmts) type = resolve_type(type);
        node->return_type = resolve_type(node->return_type);
        for (const auto& existing : global_scope) {
            if (existing.name != node->func_id || existing.type->kind != TypeKind::NativeFunction) continue;
            const auto native = std::static_pointer_cast<NativeFunctionType>(existing.type);
            if (native->params_ty.size() != node->params->stmts.size()) continue;
            bool duplicate = true;
            for (size_t i = 0; i < native->params_ty.size(); ++i)
                duplicate = duplicate && same_basic_type(native->params_ty[i], node->params->stmts[i].second);
            if (duplicate)
                throw_error(ErrorType::Analysis, "duplicate function parameter signature `" + node->func_id + "`",
                            node->line, node->col);
        }
        new_global_var(node->func_id, node->make_type(), false,
                       node->compiled_symbol);
        auto& ref = global_scope.back();
        Scope scope;
        scope.name = node->func_id;
        scope.return_type = node->return_type;
        for (const auto& [name, type] : node->params->stmts) {
            scope.vars.emplace_back(name, type, false);
            if (is_numeric_type(type)) {
                scope.vars.back().proven_constraint = std::static_pointer_cast<NumericType>(type)->constraint;
                scope.vars.back().shape = scope.vars.back().proven_constraint == NumericConstraint::Any
                    ? MathShape::None : MathShape::Scalar;
            }
        }
        scope_stack.push_back(scope);

        if (node->block->kind == ASTKind::Block) {
            for (auto* block = reinterpret_cast<BlockExprNode*>(node->block.get());
                auto& s : block->stmts) {

                check_stmt(s);
                if (errd) break;
            }
        } else check_expr(node->block);
        if (errd) {
            scope_stack.pop_back();
            break;
        }
        if (!node->return_type->equals(scope_stack.back().return_type.get())) {
            node->return_type = scope_stack.back().return_type;
        }

        scope_stack.pop_back();
        ref.type = node->make_type();
        break;
    }
    case ASTKind::Return: {
        const auto node = reinterpret_cast<ReturnNode*>(stmt.get());
        if (!node->expr) break;
        check_expr(node->expr);
        if (errd) break;
        for (auto& s : scope_stack | std::views::reverse) {
            if (s.scope == Scope::ScopeType::Function) {
                if (Type::is_null_type(s.return_type.get())) {
                    s.return_type = node->expr->type;
                    break;
                }
                if (contains_unknown_type(node->expr->type) && !contains_erased_value(node->expr->type.get()) &&
                    type_assignable(s.return_type, node->expr->type))
                    node->expr->type = s.return_type;
                check_numeric_binding(node->expr, s.return_type);
                if (!type_assignable(s.return_type, node->expr->type)) {
                    throw_error(ErrorType::Analysis, "return type mismatch in function `" + s.name + "`", node->line, node->col);
                    goto return_fail_break;
                }
                break;
            }
        }
        return_fail_break:
        break;
    }
    case ASTKind::TailReturn: {
        const auto node = reinterpret_cast<TailReturnNode*>(stmt.get());
        check_expr(node->expr);
        if (errd) break;
        if (Type::is_null_type(scope_stack.back().return_type.get()))
            scope_stack.back().return_type = node->expr->type;
        else {
            if (contains_unknown_type(node->expr->type) && !contains_erased_value(node->expr->type.get()) &&
                type_assignable(scope_stack.back().return_type, node->expr->type))
                node->expr->type = scope_stack.back().return_type;
            check_numeric_binding(node->expr, scope_stack.back().return_type);
            if (!type_assignable(scope_stack.back().return_type, node->expr->type)) {
                throw_error(ErrorType::Analysis, "return type is inconsistent with the above", node->line, node->col);
                break;
            }
        }
        break;
    }
    case ASTKind::VarDecl: {
        const auto node = reinterpret_cast<VarDeclNode*>(stmt.get());
        if (node->id == "I") {
            auto module_path = cur_module->name;
            std::ranges::replace(module_path, '\\', '/');
            if (!node->is_constant || !is_global_scope() ||
                !module_path.ends_with("modules/std/math/module.lm")) {
                throw_error(ErrorType::Analysis, "ImaginaryUnitReserved", node->line, node->col);
                break;
            }
        }
        if (!Type::is_null_type(node->type.get())) node->type = resolve_type(node->type);
        check_expr(node->init_value);
        if (errd) break;
        if (node->is_constant) {
            const auto value = constant_numeric_value(node->init_value.get(), true);
            if (!value) {
                throw_error(ErrorType::Analysis, "constant initializer is not a compile-time mathematical value",
                    node->line, node->col);
                break;
            }
            if (node->id == "I") {
                runtime::MathScope scope;
                const auto imaginary = compiler_math(lmcas::scalar::imaginary_unit(scope.context()));
                if (!lmcas::same_structure(*value, imaginary)) {
                    throw_error(ErrorType::Analysis, "ImaginaryUnitReserved", node->line, node->col);
                    break;
                }
            }
            store_constant_value(*node->init_value, *value);
        }
        if (Type::is_null_type(node->type.get())) {
            if (!node->init_value) {
                throw_error(ErrorType::Analysis, "the var `" + node->id + "` type not found", node->line, node->col);
                break;
            } else {
                node->type = node->init_value->type;
                if (is_numeric_type(node->type)) {
                    const auto number = std::static_pointer_cast<NumericType>(node->type);
                    node->type = number->has_unit ? type_pool.numeric(number->unit) : type_pool.numeric();
                }
                if (contains_unknown_type(node->type)) {
                    throw_error(ErrorType::Analysis, "cannot infer ADT type arguments for `" + node->id + "`", node->line, node->col);
                    break;
                }
            }
        } else {
            if (contains_unknown_type(node->init_value->type) &&
                !contains_erased_value(node->init_value->type.get()) &&
                type_assignable(node->type, node->init_value->type)) {
                node->init_value->type = node->type;
            } else if (!type_assignable(node->type, node->init_value->type)) {
                throw_error(ErrorType::Analysis, "the var `" + node->id + "` type mismatch with the initialization type", node->line, node->col);
                break;
            }
        }
        check_numeric_binding(node->init_value, node->type);
        if (node->is_constant) {
            if (errd) break;
            const auto value = constant_numeric_value(node->init_value.get(), true);
            if (!value) {
                throw_error(ErrorType::Analysis, "constant conversion is not compile-time evaluable",
                    node->line, node->col);
                break;
            }
            if (!node->init_value->constant_value)
                store_constant_value(*node->init_value, *value);
        }
        new_cur_scope_var(node->id, node->type, node->is_mutable);
        node->compiled_symbol = scope_stack.back().vars.back().symbol;
        if (!node->is_mutable && node->init_value) {
            scope_stack.back().vars.back().shape = node->init_value->shape;
            scope_stack.back().vars.back().proven_constraint = node->init_value->proven_constraint;
            scope_stack.back().vars.back().callable_arity = node->init_value->callable_arity;
            if (node->is_constant) {
                auto& binding = scope_stack.back().vars.back();
                binding.constant_value = node->init_value->constant_value;
                if (is_global_scope()) global_scope.push_back(binding);
            }
        }
        break;
    }
    case ASTKind::AssignStmt: {
        const auto node = reinterpret_cast<AssignStmtNode*>(stmt.get());
        check_expr(node->lhs);
        check_expr(node->rhs);
        if (!check_writable_path(node->lhs.get())) break;
        if (!type_assignable(node->lhs->type, node->rhs->type)) {
            throw_error(ErrorType::Analysis, "assignment type mismatch", node->line, node->col);
        }
        check_numeric_binding(node->rhs, node->lhs->type);
        break;
    }
    case ASTKind::BreakStmt:
    case ASTKind::ContinueStmt:{
        bool in_loop = false;
        for (const auto& s : scope_stack | std::views::reverse) {
            if (s.scope == Scope::ScopeType::Loop) {
                in_loop = true;
                break;
            }
        }
        if (!in_loop) {
            throw_error(ErrorType::Analysis, "break stmt must be in loop body", stmt->line, stmt->col);
            break;
        }
        break;
    }
    case ASTKind::LoopStmt: {
        auto node = std::reinterpret_pointer_cast<LoopStmtNode>(stmt);
        if (node->expr) {
            check_expr(node->expr);
            if (!is_numeric_type(node->expr->type) ||
                !type_assignable(type_pool.numeric(), node->expr->type)) {
                throw_error(ErrorType::Analysis, "loop count must be int", node->line, node->col);
                break;
            }
        }
        scope_stack.emplace_back(Scope::ScopeType::Loop);
        for (auto& s : node->body) {
            check_stmt(s);
        }
        scope_stack.pop_back();
        break;
    }
    default: std::unreachable();
    }
}

bool TypeCkContext::is_global_scope() const noexcept {
    return scope_stack.size() == 1;
}

void TypeCkContext::new_var(std::string name, std::shared_ptr<Type> type, Scope *scope, bool is_mut) noexcept {
    scope->vars.emplace_back(std::move(name), std::move(type), is_mut);
    if (is_numeric_type(scope->vars.back().type)) {
        scope->vars.back().proven_constraint =
            std::static_pointer_cast<NumericType>(scope->vars.back().type)->constraint;
        scope->vars.back().shape = scope->vars.back().proven_constraint == NumericConstraint::Any
            ? MathShape::None : MathShape::Scalar;
    }
}

void TypeCkContext::new_cur_scope_var(std::string name, std::shared_ptr<Type> type, bool is_mut) noexcept {
    new_var(std::move(name), std::move(type), &scope_stack.back(), is_mut);
    if (!is_global_scope())
        scope_stack.back().vars.back().symbol = ".v" + std::to_string(binding_counter++);
}

void TypeCkContext::new_global_var(std::string name, std::shared_ptr<Type> type,
                                   bool is_mut, std::string symbol,
                                   bool is_export) noexcept {
    global_scope.emplace_back(std::move(name), std::move(type), is_mut,
                              std::move(symbol), is_export);
}

std::vector<Scope::Var> &TypeCkContext::get_global() noexcept {
    return global_scope;
}

