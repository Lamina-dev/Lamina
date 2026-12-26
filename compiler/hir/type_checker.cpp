
#include "type_checker.hpp"

#include <algorithm>
#include <unordered_map>
#include <ranges>
#include <limits>
#include <string_view>

#include "../../bridge/adt_types.hpp"
#include "../../runtime/builtin.hpp"
#include "../error.hpp"
#include <lmcas/text.hpp>
#include <lmcas/numbers.hpp>
#include <lmcas/scalar_tasks.hpp>
#include <lmcas/semantics.hpp>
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

void append_text_argument(SuffixParenNode& call, const char* value) {
    auto literal = std::make_shared<LiteralNode>(call.line, call.col, value, LiteralNode::Kind::String);
    literal->type = type_pool.string();
    call.suffix->exprs.push_back(std::move(literal));
}

bool bind_print_arguments(SuffixParenNode& call) {
    bool has_separator = false;
    bool has_end = false;
    auto& order = call.argument_order;
    const auto count = call.suffix->exprs.size();
    order.reserve(count + 2);
    // Keep expressions in source order. Only the native ABI puts sep and end first.
    for (size_t i = 0; i < count; ++i) {
        const auto name = i < call.argument_names.size()
            ? std::string_view(call.argument_names[i]) : std::string_view{};
        if (name.empty() && !has_separator && !has_end) {
            order.push_back(i + 2);
        } else if (name == "sep" && !has_separator) {
            order.push_back(0);
            has_separator = true;
        } else if (name == "end" && !has_end) {
            order.push_back(1);
            has_end = true;
        } else {
            return false;
        }
    }
    if (!has_separator) {
        order.push_back(0);
        append_text_argument(call, " ");
    }
    if (!has_end) {
        order.push_back(1);
        append_text_argument(call, "\n");
    }
    return true;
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

const char* linalg_operation(const BinaryNode& node) noexcept {
    const auto& left = node.lhs->type;
    const auto& right = node.rhs->type;
    const bool matrix = is_named_type(left, "matrix");
    const bool container = matrix || is_named_type(left, "vector");
    if (!container && !is_named_type(right, "matrix") && !is_named_type(right, "vector"))
        return nullptr;
    const bool scalar = is_numeric_type(left) || is_numeric_type(right);
    using Op = BinaryNode::Op;
    switch (node.op) {
    case Op::Mul: return matrix ? "multiply" : nullptr;
    case Op::LeftDiv: return matrix ? "solve_left" : nullptr;
    case Op::Div: return matrix ? "solve_right" : nullptr;
    case Op::Pow: return matrix ? "matrix_power" : nullptr;
    case Op::Add: return "add";
    case Op::Sub: return "subtract";
    case Op::DotAdd: return scalar ? "add_scalar" : "add";
    case Op::DotSub: return scalar ? "subtract_scalar" : "subtract";
    case Op::DotMul:
        if (scalar) return "multiply_scalar";
        return matrix ? "elementwise_multiply" : "multiply";
    case Op::DotDiv:
        if (scalar) return "divide_scalar";
        return matrix ? "elementwise_divide" : "divide";
    case Op::DotPow: return matrix && !scalar ? "elementwise_pow" : "pow";
    default: return nullptr;
    }
}

std::shared_ptr<DotExprNode> module_member(const ASTNode& site, std::shared_ptr<ModuleType> module,
                                           std::shared_ptr<IdentifierNode> member) {
    auto owner = std::make_shared<IdentifierNode>(site.line, site.col, module->binding_name);
    owner->type = std::move(module);
    return std::make_shared<DotExprNode>(site.line, site.col, std::move(owner), std::move(member));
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
        if (unary->op == UnaryNode::Op::Pos) return constant_numeric_value(unary->expr.get(), allow_math);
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
    value = compiler_math(lmcas::semantics::normalize(std::move(value), context));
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
    if (is_named_type(expr->type, "tensor") &&
        (is_numeric_type(expected) || is_named_type(expected, "matrix"))) return false;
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
    // A tensor's rank can be determined at runtime. Narrow only at checked
    // bindings; the element type is still invariant in a matrix contract.
    if (checked_numeric && is_named_type(actual, "tensor")) {
        const auto& element = std::static_pointer_cast<NamedType>(actual)->args.front();
        if (is_numeric_type(expected) && is_numeric_type(element))
            return type_assignable(expected, element, false);
        if (is_named_type(expected, "matrix"))
            return type_assignable(std::static_pointer_cast<NamedType>(expected)->args.front(), element, false);
    }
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

Scope::Var* TypeCkContext::current_binding(const std::string& name) noexcept {
    auto& vars = scope_stack.back().vars;
    const auto found = std::ranges::find(vars, name, &Scope::Var::name);
    if (found != vars.end()) return &*found;
    return is_global_scope() ? find_global(name).value_or(nullptr) : nullptr;
}

bool TypeCkContext::check_binding(const std::string& name, const ASTNode& node) {
    if (name == "I" && !(node.kind == ASTKind::VarDecl && is_global_scope() &&
                         static_cast<const VarDeclNode&>(node).is_constant &&
                         cur_module && cur_module->nominal_namespace == "std.math")) {
        throw_error(ErrorType::Analysis, "ImaginaryUnitReserved", node.line, node.col);
        return false;
    }
    if (node.kind == ASTKind::ParamsDeclNode) return true;
    if (is_global_scope() && node.kind != ASTKind::UnitDecl && unit_system.declared(name)) {
        throw_error(ErrorType::Analysis, "duplicate binding `" + name + "`", node.line, node.col);
        return false;
    }
    const auto* previous = current_binding(name);
    if (!previous) return true;
    if (node.kind == ASTKind::FuncImpl || node.kind == ASTKind::NativeFuncDecl) {
        const auto kind = previous->type->kind;
        if ((kind == TypeKind::Function || kind == TypeKind::NativeFunction) &&
            previous->is_export && !previous->symbol.empty()) return true;
        // A standard package can expose both a submodule and its namesake native operation.
        if (node.kind == ASTKind::NativeFuncDecl && kind == TypeKind::Module &&
            !cur_module->nominal_namespace.empty() && previous->imported_member.empty() &&
            static_cast<const ModuleType&>(*previous->type).binding_name == name) return true;
    }
    throw_error(ErrorType::Analysis, "duplicate binding `" + name + "`", node.line, node.col);
    return false;
}

std::pair<const Scope::Var*, bool> TypeCkContext::null_test(const ExprNode* condition) noexcept {
    if (condition->kind != ASTKind::Binary) return {};
    const auto* test = static_cast<const BinaryNode*>(condition);
    if (test->op != BinaryNode::Op::Eq && test->op != BinaryNode::Op::Ne) return {};
    const auto* value = test->lhs.get();
    const auto* other = test->rhs.get();
    if (value->kind == ASTKind::Literal) std::swap(value, other);
    if (value->kind != ASTKind::Identifier || value->type->kind != TypeKind::Nullable ||
        other->kind != ASTKind::Literal ||
        static_cast<const LiteralNode*>(other)->kind != LiteralNode::Kind::Null) return {};
    return {find_var(static_cast<const IdentifierNode*>(value)->id).value_or(nullptr),
            test->op == BinaryNode::Op::Ne};
}

std::optional<UnitDefinition> TypeCkContext::resolve_unit(const UnitSpec& spec) {
    if (spec.factors.empty()) return UnitDefinition{};
    UnitDefinition result;
    result.display_unit = spec.to_string();
    runtime::MathScope scope;
    auto& context = scope.context();
    for (const auto& factor : spec.factors) {
        std::optional<UnitDefinition> definition;
        const auto dot = factor.name.find('.');
        if (dot == std::string::npos) {
            definition = unit_system.resolve(factor.name);
        } else {
            const auto owner = factor.name.substr(0, dot);
            auto binding = find_var(owner);
            if (!binding) binding = find_global(owner);
            if (!binding || (*binding)->type->kind != TypeKind::Module ||
                !(*binding)->imported_member.empty()) return std::nullopt;
            const auto& module = static_cast<const ModuleType&>(*(*binding)->type);
            const auto name = std::string_view(factor.name).substr(dot + 1);
            for (const auto& [unit, value] : module.unit_exports) {
                if (unit == name) {
                    definition = value;
                    break;
                }
            }
        }
        if (!definition) return std::nullopt;
        auto power = compiler_math(lmcas::units::power(definition->value,
            compiler_math(lmcas::integer(factor.exponent, context)), context));
        result.value = compiler_math(lmcas::units::multiply(result.value, power, context));
    }
    return result;
}

std::shared_ptr<ModuleType> TypeCkContext::import_module(const std::string& name, const ASTNode& node) {
    if (!module_resolver) {
        throw_error(ErrorType::Analysis, "module resolver is unavailable for `" + name + "`", node.line, node.col);
        return nullptr;
    }
    const auto resolved = module_resolver->resolve_module({name, cur_module->name, node.line, node.col});
    if (!resolved || errd) return nullptr;
    cur_module->imports.emplace(resolved->source_path, resolved->type);
    return resolved->type;
}

void TypeCkContext::qualify_import(std::shared_ptr<ExprNode>& expr) {
    std::shared_ptr<ModuleType> module;
    std::shared_ptr<IdentifierNode> member;
    if (expr->kind == ASTKind::Identifier) {
        const auto id = std::static_pointer_cast<IdentifierNode>(expr);
        if (id->type && id->type->kind == TypeKind::Module) return;
        if (const auto found = find_var(id->id)) {
            if ((*found)->imported_member.empty()) return;
            module = std::static_pointer_cast<ModuleType>((*found)->type);
            member = std::make_shared<IdentifierNode>(id->line, id->col, (*found)->imported_member);
        } else {
            if (id->id != "print" || find_global(id->id)) return;
            member = id;
        }
    } else if (expr->kind == ASTKind::DotExpr) {
        const auto* dot = static_cast<const DotExprNode*>(expr.get());
        if (dot->rhs->id != "print" || dot->expr->kind != ASTKind::DotExpr) return;
        const auto* io = static_cast<const DotExprNode*>(dot->expr.get());
        if (io->rhs->id != "io" || io->expr->kind != ASTKind::Identifier ||
            static_cast<const IdentifierNode*>(io->expr.get())->id != "std" ||
            find_var("std") || find_global("std")) return;
        member = dot->rhs;
    } else {
        return;
    }
    if (!module) {
        if (!print_module) print_module = import_module("std.io", *expr);
        if (!print_module) return;
        module = print_module;
    }
    expr = module_member(*expr, std::move(module), std::move(member));
}
std::shared_ptr<Type> TypeCkContext::resolve_type(const std::shared_ptr<Type>& type) {
    if (!type) return type;
    if (type->kind == TypeKind::Numeric) {
        const auto numeric = std::static_pointer_cast<NumericType>(type);
        if (!numeric->has_unit || numeric->resolved) return type;
        const auto resolved = resolve_unit(numeric->syntax);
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
        if (named->name == bridge::adt_type::Condition && named->args.empty()) return type;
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
        if (named->name == "set") {
            if (args.size() != 1) {
                throw_error(ErrorType::Analysis,
                            "type `set` expects 1 argument(s)", 0, 0);
                return type_pool.named("set", std::move(args));
            }
            if (args.front()->kind != TypeKind::Unknown &&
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
        throw_error(ErrorType::Analysis, "unknown type `" + named->name + "`", 0, 0);
        return type_pool.unknown();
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
    if (!type) return false;
    switch (type->kind) {
    case TypeKind::Numeric:
    case TypeKind::Equivalence:
    case TypeKind::String:
        return true;
    case TypeKind::Basic:
        return !is_basic_type(type, runtime::ValueKind::C_VaList);
    case TypeKind::Array:
        return is_equality_comparable(std::static_pointer_cast<ArrayType>(type)->type);
    case TypeKind::Nullable:
        return is_equality_comparable(std::static_pointer_cast<NullableType>(type)->value_type);
    case TypeKind::Tuple:
        for (const auto& element : std::static_pointer_cast<TupleType>(type)->tys)
            if (!is_equality_comparable(element)) return false;
        return true;
    case TypeKind::Named: {
        const auto named = std::static_pointer_cast<NamedType>(type);
        if (named->name == bridge::adt_type::Condition) return true;
        for (const auto& argument : named->args)
            if (!is_equality_comparable(argument)) return false;
        return true;
    }
    default:
        return false;
    }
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
    case ASTKind::Block: {
        if (const auto node = reinterpret_cast<BlockExprNode*>(type);
            !node->stmts.empty() && node->stmts.back()->kind == ASTKind::TailReturn)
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
        node->expr->type = left;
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
    mod->contract_declarations.clear();
    mod->unit_exports.clear();

    if (!mod->native_funcs.empty() && mod->lib_name.empty()) {
        throw_error(ErrorType::Analysis, "module not `static` declare dynamic library, cannot declare native function", 0 , 0);
        return {};
    }
    static const auto condition = [] {
        const auto number = type_pool.numeric();
        const auto text = type_pool.string();
        const auto boolean = type_pool.basic(runtime::ValueKind::Bool);
        const auto interval = type_pool.named("interval", {number});
        return std::make_shared<TypeDeclNode>(TypeDeclNode{
            "condition", bridge::adt_type::Condition, {}, {
                {"Condition", {number, text, boolean}},
                {"ScopedCondition", {number, text, boolean, number, interval}},
                {"VectorCondition", {type_pool.named("vector", {number}), text, boolean}},
                {"MatrixCondition", {type_pool.named("matrix", {number}), text, boolean}},
                {"SetCondition", {type_pool.named("set", {number}), text, boolean}},
                {"IntervalCondition", {interval, text, boolean}},
                {"TensorCondition", {type_pool.named("tensor", {number}), text, boolean}}
            }});
    }();
    mod->contract_declarations.push_back(condition);
    SyntheticBuiltinSpec raise{
        SyntheticBuiltinKind::Raise, "raise", "@builtin.raise.text", "value",
        type_pool.string(), type_pool.never(), false,
    };
    auto raise_type = type_pool.function(
        {raise.parameter_type}, raise.return_type, false, {raise.parameter_name});
    new_global_var(raise.source_name, std::move(raise_type), false, raise.compiled_symbol, false);
    for (auto& node : mod->decls) {
        if (node->kind == ASTKind::ImportStmt) check_stmt(node);
        if (errd) return {};
    }
    for (auto& node : mod->decls) {
        if (node->kind == ASTKind::UnitDecl) check_stmt(node);
        if (errd) return {};
    }
    mod->function_slots.clear();
    const auto check_parameters = [&](ParamsDeclNode& params) {
        for (size_t i = 0; i < params.stmts.size(); ++i) {
            auto& [name, type] = params.stmts[i];
            if (!check_binding(name, params)) return false;
            for (size_t j = 0; j < i; ++j) {
                if (params.stmts[j].first == name) {
                    throw_error(ErrorType::Analysis, "duplicate parameter `" + name + "`",
                                params.line, params.col);
                    return false;
                }
            }
            type = resolve_type(type);
            if (errd) return false;
        }
        return true;
    };
    std::unordered_map<std::string, std::vector<std::pair<size_t, FuncImplNode*>>>
        regular_function_groups;
    for (size_t declaration_order = 0; declaration_order < mod->decls.size();
         ++declaration_order) {
        const auto& declaration = mod->decls[declaration_order];
        if (declaration->kind != ASTKind::FuncImpl) continue;
        auto* function = static_cast<FuncImplNode*>(declaration.get());
        if (!check_parameters(*function->params)) return {};
        if (function->func_id == "raise") {
            throw_error(ErrorType::Analysis,
                        "cannot redefine builtin `raise`",
                        function->line, function->col);
            return {};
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
    mod->function_slots.push_back(raise.compiled_symbol);
    mod->builtin_functions.push_back(std::move(raise));
    std::unordered_map<std::string, size_t> native_function_counts;
    for (const auto& n : mod->native_funcs) ++native_function_counts[n->func_id];
    for (size_t declaration_order = 0; declaration_order < mod->native_funcs.size();
         ++declaration_order) {
        const auto& n = mod->native_funcs[declaration_order];
        if (!check_binding(n->func_id, *n)) return {};
        const runtime::Builtin* builtin = nullptr;
        if (mod->lib_name == "liblamina" && n->symbol.starts_with('@')) {
            builtin = runtime::find_builtin(n->symbol);
            if (!builtin || builtin->module != mod->nominal_namespace || builtin->name != n->func_id) {
                throw_error(ErrorType::Analysis, "invalid builtin `" + n->symbol + "`", n->line, n->col);
                return {};
            }
        }
        n->compiled_symbol = native_function_counts[n->func_id] == 1 &&
            !regular_function_groups.contains(n->func_id)
            ? n->func_id
            : n->func_id + "\x1f" + std::to_string(mod->decls.size() + declaration_order);
        if (builtin && builtin->signature.starts_with("T->") &&
            n->params->stmts.size() == 1 && is_named_type(n->params->stmts.front().second, "T"))
            n->params->stmts.front().second = type_pool.erased_value();
        if (!check_parameters(*n->params)) return {};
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
        auto task = KernelNativeTask::None;
        if (builtin && builtin->module == "std.math") {
            if (builtin->name == "evalf") task = KernelNativeTask::Evalf;
            else if (builtin->name == "constant" && n->params->stmts.size() == 1 &&
                     n->params->stmts.front().second->kind == TypeKind::String &&
                     n->return_type->equals(type_pool.numeric().get()))
                task = KernelNativeTask::Constant;
        } else if (builtin && builtin->module == "std.cas" && builtin->name == "symbolic_function" &&
                   n->params->stmts.size() == 2 && n->params->stmts[0].second->kind == TypeKind::String &&
                   n->params->stmts[1].second->equals(type_pool.numeric(NumericConstraint::Integer).get()) &&
                   n->return_type->kind == TypeKind::Function) {
            const auto& function = static_cast<const FunctionType&>(*n->return_type);
            if (function.dynamic_arity && (function.ret_ty->kind == TypeKind::Unknown ||
                                           function.ret_ty->equals(type_pool.numeric().get()))) {
                n->return_type = type_pool.function({}, type_pool.numeric(), true);
                task = KernelNativeTask::SymbolicFunction;
            }
        } else if (mod->nominal_namespace == "std.io" && n->symbol == "lmx_print") {
            task = KernelNativeTask::Print;
        }
        new_global_var(n->func_id, n->make_type(task), false, n->compiled_symbol);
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
    qualify_import(expr);
    if (errd) return;
    const bool binary = expr->kind == ASTKind::Binary;
    if (binary) {
        auto* node = static_cast<BinaryNode*>(expr.get());
        check_expr(node->lhs);
        check_expr(node->rhs);
        if (errd) return;
        const auto narrow_tensor = [&](std::shared_ptr<ExprNode>& operand, const std::shared_ptr<Type>& other) {
            if (!is_named_type(operand->type, "tensor")) return;
            using Op = BinaryNode::Op;
            if (is_named_type(other, "matrix") || is_named_type(other, "vector") ||
                node->op == Op::LeftDiv || node->op == Op::DotAdd || node->op == Op::DotSub ||
                node->op == Op::DotMul || node->op == Op::DotDiv || node->op == Op::DotPow)
                check_numeric_binding(operand, type_pool.named("matrix", {type_pool.numeric()}));
            else if (is_numeric_type(other))
                check_numeric_binding(operand, type_pool.numeric());
        };
        narrow_tensor(node->lhs, node->rhs->type);
        narrow_tensor(node->rhs, node->lhs->type);
        if (const auto* operation = linalg_operation(*node)) {
            if (!linalg_module) linalg_module = import_module("std.linalg", *node);
            if (!linalg_module) return;
            auto callee = module_member(*node, linalg_module,
                std::make_shared<IdentifierNode>(node->line, node->col, operation));
            auto args = std::make_shared<ExprsNode>(node->line, node->col,
                std::vector<std::shared_ptr<ExprNode>>{node->lhs, node->rhs});
            expr = std::make_shared<SuffixParenNode>(node->line, node->col, std::move(callee), std::move(args));
        }
    }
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
        const auto resolved = resolve_unit(node->unit_syntax);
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
        if (node->type && node->type->kind == TypeKind::Module) break;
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
            if (node->type->kind == TypeKind::Nullable &&
                std::ranges::find(non_null, *re) != non_null.end()) {
                node->type = std::static_pointer_cast<NullableType>(node->type)->value_type;
                if (is_numeric_type(node->type)) {
                    node->proven_constraint = std::static_pointer_cast<NumericType>(node->type)->constraint;
                    if (node->proven_constraint != NumericConstraint::Any) node->shape = MathShape::Scalar;
                }
            }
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
        if (errd) break;
        if (is_named_type(node->expr->type, "tensor") && node->op != UnaryNode::Op::Not)
            check_numeric_binding(node->expr, type_pool.numeric());
        if (node->op != UnaryNode::Op::Not) {
            if (!is_numeric_type(node->expr->type) ||
                node->expr->shape == ExprNode::MathShape::Relation) {
                const auto op = node->op == UnaryNode::Op::Pos ? '+' : '-';
                throw_error(ErrorType::Analysis, "unary `" << op << "` requires numeric scalar", node->line, node->col);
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
                if (is_numeric_type(set->args.front()) || is_named_type(set->args.front(), "vector")) {
                    node->type = type_pool.numeric();
                    node->shape = ExprNode::MathShape::Relation;
                } else node->type = type_pool.basic(runtime::ValueKind::Bool);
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
        if (is_named_type(lty, "tensor") && is_named_type(rty, "tensor") && lty->equals(rty.get()) &&
            (node->op == BinaryNode::Op::Add || node->op == BinaryNode::Op::Sub ||
             node->op == BinaryNode::Op::Mul || node->op == BinaryNode::Op::Div)) {
            node->type = lty;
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
            if ((lty->kind == TypeKind::Nullable && is_basic_type(rty, runtime::ValueKind::Null)) ||
                (rty->kind == TypeKind::Nullable && is_basic_type(lty, runtime::ValueKind::Null))) {
                node->type = type_pool.basic(runtime::ValueKind::Bool);
                break;
            }
            auto unified = unify_types(lty, rty);
            if (unified && is_equality_comparable(unified)) {
                if (contains_unknown_type(lty)) node->lhs->type = unified;
                if (contains_unknown_type(rty)) node->rhs->type = unified;
                const bool mathematical = is_named_type(unified, "interval") ||
                    (is_named_type(unified, "set") &&
                     (is_numeric_type(std::static_pointer_cast<NamedType>(unified)->args.front()) ||
                      is_named_type(std::static_pointer_cast<NamedType>(unified)->args.front(), "vector"))) ||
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
        expr->type = scope_stack.back().return_type ? scope_stack.back().return_type : type_pool.none();
        scope_stack.pop_back();
        break;
    }
    case ASTKind::SuffixParen: {
        const auto node = static_cast<SuffixParenNode*>(expr.get());
        if (const auto bounds = interval_constructor_bounds(node->expr.get())) {
            auto standard_module = find_var("std");
            if (!standard_module) standard_module = find_global("std");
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
        qualify_import(node->expr);
        if (errd) break;
        node->can_fast = false;
        bool selected_callable = false;
        for (auto& argument : node->suffix->exprs) {
            if (!binary) check_expr(argument);
            if (errd) break;
            if (!argument->have_ret_value())
                throw_error(ErrorType::Analysis, "call argument has no value", argument->line, argument->col);
        }
        if (errd) break;
        const auto match_cost = [&](const auto& params, const auto& names,
                                    KernelNativeTask task) -> std::optional<size_t> {
            if (task == KernelNativeTask::Print) return 0;
            const bool variadic = !params.empty() &&
                is_basic_type(params.back(), runtime::ValueKind::C_VaList);
            const auto count = node->suffix->exprs.size();
            const auto fixed = params.size() - (variadic ? 1 : 0);
            const bool default_mode = task == KernelNativeTask::Evalf && count == 2;
            if (variadic ? count < fixed : count + default_mode != fixed) return std::nullopt;
            const auto order = bind_arguments(names, *node);
            if (!order) return std::nullopt;
            size_t cost = variadic ? 1 : 0;
            for (size_t i = 0; i < count; ++i) {
                const auto parameter = order->empty() ? i : (*order)[i];
                if (parameter >= fixed) continue;
                const auto& actual = node->suffix->exprs[i]->type;
                const auto& expected = params[parameter];
                if (expected->kind == TypeKind::ErasedValue) continue;
                if (task == KernelNativeTask::Evalf && parameter == 0 &&
                    is_numeric_type(expected) && is_numeric_type(actual)) continue;
                if (!type_assignable(expected, actual)) return std::nullopt;
                if (!same_basic_type(expected, actual)) ++cost;
            }
            return cost;
        };
        const auto choose_candidate = [&](auto& scope, const std::string& name) -> Scope::Var* {
            Scope::Var* chosen = nullptr;
            size_t best = std::numeric_limits<size_t>::max();
            bool ambiguous = false;
            bool callable_name = false;
            for (auto& candidate : scope) {
                if (candidate.name != name) continue;
                std::optional<size_t> cost;
                if (candidate.type->kind == TypeKind::Function) {
                    callable_name = true;
                    const auto function = std::static_pointer_cast<FunctionType>(candidate.type);
                    cost = match_cost(function->params_ty, function->parameter_names, KernelNativeTask::None);
                } else if (candidate.type->kind == TypeKind::NativeFunction) {
                    callable_name = true;
                    const auto function = std::static_pointer_cast<NativeFunctionType>(candidate.type);
                    cost = match_cost(function->params_ty, function->parameter_names, function->kernel_task);
                }
                if (!cost || *cost > best) continue;
                ambiguous = *cost == best;
                best = *cost;
                chosen = &candidate;
            }
            if (ambiguous) {
                throw_error(ErrorType::Analysis, "ambiguous overloaded function", node->line, node->col);
            } else if (!chosen && callable_name) {
                throw_error(ErrorType::Analysis, "no matching overload", node->line, node->col);
            }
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
            qualify_import(dot->expr);
            if (errd) break;
            const auto owner_type = inference_type(dot->expr.get());
            if (owner_type && owner_type->kind == TypeKind::Module) {
                dot->expr->type = owner_type;
                const auto module = std::static_pointer_cast<ModuleType>(owner_type);
                if (auto* chosen = choose_candidate(module->exports, dot->rhs->id)) {
                    dot->rhs->type = chosen->type;
                    dot->type = chosen->type;
                    dot->compiled_symbol = chosen->symbol;
                    dot->callable_arity = chosen->callable_arity;
                    selected_callable = true;
                }
            }
        }
        if (errd) break;
        if (!selected_callable) check_expr(node->expr);
        const auto left = node->expr->type;
        if (Type::is_null_type(left.get())) break;
        const auto task = left->kind == TypeKind::NativeFunction
            ? std::static_pointer_cast<NativeFunctionType>(left)->kernel_task : KernelNativeTask::None;
        if (task == KernelNativeTask::Print) {
            if (!bind_print_arguments(*node)) {
                throw_error(ErrorType::Analysis, "invalid or duplicate print argument", node->line, node->col);
                break;
            }
        } else if (left->kind == TypeKind::Function || left->kind == TypeKind::NativeFunction) {
            const auto& names = left->kind == TypeKind::Function
                ? std::static_pointer_cast<FunctionType>(left)->parameter_names
                : std::static_pointer_cast<NativeFunctionType>(left)->parameter_names;
            auto order = bind_arguments(names, *node);
            if (!order) {
                throw_error(ErrorType::Analysis, "invalid or duplicate named argument", node->line, node->col);
                break;
            }
            node->argument_order = std::move(*order);
            if (task == KernelNativeTask::Evalf && node->suffix->exprs.size() == 2) {
                append_text_argument(*node, "final");
                if (!node->argument_order.empty()) node->argument_order.push_back(2);
            }
        } else if (std::ranges::any_of(node->argument_names, [](const std::string& name) { return !name.empty(); })) {
            throw_error(ErrorType::Analysis, "named argument has no declared parameter", node->line, node->col);
            break;
        }
        if (node->suffix->exprs.size() > std::numeric_limits<std::uint8_t>::max()) {
            throw_error(ErrorType::Analysis, "call argument count exceeds bytecode capacity", node->line, node->col);
            break;
        }
        if (left->kind == TypeKind::Function) {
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
            node->type = func_ty->ret_ty;
            for (size_t i = 0; i < node->suffix->exprs.size(); ++i) {
                const auto parameter = node->argument_order.empty() ? i : node->argument_order[i];
                if (parameter >= fixed_arg_cnt) continue;
                const auto param = func_ty->params_ty[parameter];
                auto& argument = node->suffix->exprs[i];
                if (param->kind == TypeKind::ErasedValue) continue;
                if (task == KernelNativeTask::Evalf && parameter == 0 &&
                    is_numeric_type(param) && is_numeric_type(argument->type)) {
                    const auto numeric = std::static_pointer_cast<NumericType>(argument->type);
                    if (numeric->has_unit) node->type = type_pool.numeric(numeric->unit);
                    node->shape = argument->shape;
                    continue;
                }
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
        if (errd) break;
        check_expr(node->suffix);
        if (errd) break;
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
        if (errd) break;
        const auto [narrowed, then_non_null] = null_test(node->cond.get());
        const auto check_branch = [&](std::shared_ptr<ExprNode>& branch, bool non_null_branch) {
            if (narrowed && non_null_branch) non_null.push_back(narrowed);
            check_expr(branch);
            if (narrowed && non_null_branch) non_null.pop_back();
        };
        check_branch(node->then, then_non_null);
        if (errd) break;
        if (node->els) {
            check_branch(node->els, !then_non_null);
            if (errd) break;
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
            const auto target = resolve_unit(node->unit_syntax);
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
        }
        check_expr(node->expr);
        if (errd) break;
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
        if (node->exprs.size() > std::numeric_limits<std::uint8_t>::max()) {
            throw_error(ErrorType::Analysis, "tuple exceeds bytecode operand capacity", node->line, node->col);
            break;
        }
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
        if (errd) break;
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
    case ASTKind::ExprStmt: {
        auto* node = reinterpret_cast<ExprStmtNode*>(stmt.get());
        check_expr(node->expr);
        if (node->expr && contains_unknown_type(node->expr->type))
            throw_error(ErrorType::Analysis, "cannot infer type arguments", node->line, node->col);
        break;
    }
    case ASTKind::ImportStmt: {
        const auto* node = reinterpret_cast<ImportStmtNode*>(stmt.get());
        const auto module = import_module(node->name, *node);
        if (!module) break;
        if (node->members.empty()) {
            const auto& binding = node->alias.empty() ? module->binding_name : node->alias;
            const auto* previous = current_binding(binding);
            if (node->alias.empty() && previous && previous->type == module &&
                previous->imported_member.empty() && previous->symbol.empty()) break;
            if (!check_binding(binding, *node)) break;
            if (is_global_scope()) new_global_var(binding, module);
            else scope_stack.back().vars.emplace_back(binding, module, false);
            break;
        }
        for (const auto& [name, alias] : node->members) {
            const auto& binding = alias.empty() ? name : alias;
            const bool state = (name == "Equivalent" || name == "Different" || name == "Unknown") &&
                is_cas_module(module);
            if (!module->find_var(name) && !state) {
                throw_error(ErrorType::Analysis, "module `" + node->name + "` has no member `" + name + "`",
                            node->line, node->col);
                break;
            }
            // std.math exports the predefined I; importing it introduces no binding.
            if (name == "I" && alias.empty() && node->name == "std.math") continue;
            if (!check_binding(binding, *node)) break;
            auto& imported = scope_stack.back().vars.emplace_back(binding, module, false);
            imported.imported_member = name;
        }
        break;
    }
    case ASTKind::UnitDecl: {
        auto* node = static_cast<UnitDeclNode*>(stmt.get());
        if (!check_binding(node->name, *node)) break;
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
            if (!check_binding(id, *node)) break;
            new_cur_scope_var(id, type_pool.numeric());
            auto& binding = scope_stack.back().vars.back();
            runtime::MathScope scope;
            binding.shape = MathShape::Scalar;
            binding.constant_value = compiler_math(lmcas::symbol(id, scope.context()));
        }
        break;
    }
    case ASTKind::FuncImpl: {
        auto* node = reinterpret_cast<FuncImplNode*>(stmt.get());
        if (!is_global_scope()) {
            throw_error(ErrorType::Analysis, "function only define in GlobalScope", stmt->line, stmt->col);
            break;
        }
        if (!check_binding(node->func_id, *node)) break;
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
        for (const auto& [name, type] : node->params->stmts)
            new_var(name, type, &scope);
        scope_stack.push_back(std::move(scope));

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
        if (Type::is_null_type(scope_stack.back().return_type.get()))
            scope_stack.back().return_type = type_pool.basic(runtime::ValueKind::Null);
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
    case ASTKind::TupleDecl: {
        auto* node = static_cast<TupleDeclNode*>(stmt.get());
        check_expr(node->init_value);
        if (errd) break;
        const auto& type = node->init_value->type;
        if (!type || type->kind != TypeKind::Tuple) {
            throw_error(ErrorType::Analysis, "destructuring requires a tuple", node->line, node->col);
            break;
        }
        const auto& elements = static_cast<const TupleType*>(type.get())->tys;
        if (elements.size() != node->bindings.size()) {
            throw_error(ErrorType::Analysis, "tuple binding count mismatch", node->line, node->col);
            break;
        }
        for (size_t i = 0; i < elements.size(); ++i) {
            auto& binding = *node->bindings[i];
            binding.type = elements[i];
            if (binding.id == "_") continue;
            if (!check_binding(binding.id, binding)) break;
            if (contains_unknown_type(binding.type)) {
                throw_error(ErrorType::Analysis, "cannot infer type of `" + binding.id + "`", binding.line, binding.col);
                break;
            }
            new_cur_scope_var(binding.id, binding.type);
            binding.compiled_symbol = scope_stack.back().vars.back().symbol;
        }
        break;
    }
    case ASTKind::VarDecl: {
        const auto node = reinterpret_cast<VarDeclNode*>(stmt.get());
        if (!check_binding(node->id, *node)) break;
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
                    throw_error(ErrorType::Analysis, "cannot infer type arguments for `" + node->id + "`", node->line, node->col);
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
        if (node->lhs->kind == ASTKind::Identifier && !non_null.empty()) {
            const auto* id = static_cast<const IdentifierNode*>(node->lhs.get());
            const auto* target = *find_var(id->id);
            node->lhs->type = target->type;
            for (auto& known : non_null)
                if (known == target) known = nullptr;
        }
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
        auto* node = static_cast<LoopStmtNode*>(stmt.get());
        if (node->expr && !node->conditional) {
            check_expr(node->expr);
            if (errd) break;
            if (!is_numeric_type(node->expr->type) ||
                !type_assignable(type_pool.numeric(), node->expr->type)) {
                throw_error(ErrorType::Analysis, "loop count must be int", node->line, node->col);
                break;
            }
        }
        // An assignment on one iteration can invalidate a test outside the loop.
        for (auto& known : non_null)
            if (known && known->is_mut) known = nullptr;
        if (node->conditional) {
            check_expr(node->expr);
            if (errd) break;
            check_condition(node->expr);
            if (errd) break;
        }
        const auto [narrowed, when_true] = node->conditional
            ? null_test(node->expr.get()) : std::pair<const Scope::Var*, bool>{};
        if (narrowed && when_true) non_null.push_back(narrowed);
        scope_stack.emplace_back(Scope::ScopeType::Loop);
        for (auto& s : node->body) {
            check_stmt(s);
            if (errd) break;
        }
        scope_stack.pop_back();
        if (narrowed && when_true) non_null.pop_back();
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

