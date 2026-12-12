#include "bridge/value.hpp"
#include "bridge/result.hpp"
#include "bridge/conversions.hpp"
#include "runtime/math_context.hpp"
#include "runtime/object/assumptions.hpp"
#include "runtime/object/rule.hpp"
#include <lmcas/scalar_tasks.hpp>
#include <lmcas/text.hpp>
#include <lmcas/functions.hpp>
#include <lmcas/rules.hpp>
#include <limits>

using namespace lmx::bridge;
using lmx::runtime::AssumptionsObj;
using lmx::runtime::MathScope;
using lmx::runtime::math_context;

namespace {
Value symbolic_function(const StringObj* name, LmInt arity, const char* operation) {
    if (arity < 0 || static_cast<std::uint64_t>(arity) > std::numeric_limits<std::size_t>::max())
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "invalid symbolic function arity"});
    auto function = kernel_take(lmcas::symbolic_function(name->value(),
        static_cast<std::size_t>(arity), math_context()), operation);
    return take_object_value(make_owned_object<lmx::runtime::SymbolicFunctionObj>(
        std::move(function)), ValueKind::Obj);
}

const lmcas::Rule& saved_rule(const Value& value, const char* operation) {
    if (value.kind != ValueKind::Rule || !value.obj ||
        value.obj->get_kind() != lmx::runtime::ObjectKind::Rule)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "expected replacement rule"});
    return static_cast<const lmx::runtime::RuleObj*>(value.obj)->rule();
}

lmcas::Expression parse_text(const StringObj* source, const char* operation) {
    auto parsed = lmcas::parse(source->value(), math_context());
    if (!parsed && (parsed.error().code == lmcas::ErrorCode::InvalidArgument ||
                    parsed.error().code == lmcas::ErrorCode::UnknownName))
        throw lmx::runtime::VmFault({MathErrorCode::ParseError, operation, parsed.error().message});
    return kernel_take(std::move(parsed), operation);
}

Value parsed_value(lmcas::Expression expression, lmcas::ShapeKind expected,
    const char* operation, bool interval = false) {
    if (expected == lmcas::ShapeKind::Scalar) {
        auto value = Value(std::move(expression));
        lmx::runtime::require_numeric_constraint(value, lmx::runtime::NumericConstraint::Any);
        return value;
    }
    const auto shape = expression.shape();
    if (!shape)
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "parsed value shape is unresolved"});
    if (shape->kind != expected || (expected == lmcas::ShapeKind::Set &&
        (expression.kind() == lmcas::ExpressionKind::Interval) != interval))
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "parsed value has the wrong mathematical shape"});
    return Value(std::move(expression));
}
}

extern "C" LM_API LmValue* lmx_kernel_cas_symbol(const StringObj* name) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::symbol(name->value(), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_parse(const StringObj* source) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(parsed_value(parse_text(source, __func__), lmcas::ShapeKind::Scalar, __func__));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_serialize_expr(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(new StringObj(kernel_take(lmcas::encode(math_argument(value), math_context()), __func__)), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_parse_serialized_expr(const StringObj* source) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(parsed_value(kernel_take(lmcas::decode(source->value(), math_context()), __func__), lmcas::ShapeKind::Scalar, __func__));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_pi() noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::scalar::pi(math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_euler_number() noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::scalar::euler_number(math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_golden_ratio() noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::scalar::golden_ratio(math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_symbolic_function(const StringObj* name, LmInt arity) noexcept {
    return abi_value_call(__func__, [&] { return symbolic_function(name, arity, __func__); });
}

extern "C" LM_API LmValue* lmx_kernel_cas_symbolic_function_result(const StringObj* name, LmInt arity) noexcept {
    return abi_result_call(__func__, [&] { return result_ok(symbolic_function(name, arity, __func__)); });
}

extern "C" LM_API LmValue* lmx_kernel_cas_symbolic_arity(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        const auto& function = borrow_value(value);
        if (function.kind != ValueKind::Obj || !function.obj ||
            function.obj->get_kind() != lmx::runtime::ObjectKind::SymbolicFunction)
            return result_error(MathErrorCode::InvalidArgument, __func__, "expected symbolic function");
        const auto arity = static_cast<const lmx::runtime::SymbolicFunctionObj*>(function.obj)->function().arity();
        if (arity > static_cast<std::uint64_t>(std::numeric_limits<LmInt>::max()))
            return result_error(MathErrorCode::NumericalRange, __func__, "symbolic function arity exceeds native range");
        return result_ok(static_cast<LmInt>(arity));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_simplify_formal(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(project_result(kernel_take(lmcas::semantics::formal_simplify(
            math_argument(value), math_context()), __func__), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_free_variables(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(expressions_value(kernel_take(lmcas::free_variables(math_argument(value), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_equivalence_proof(const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        auto proof = kernel_take(lmcas::semantics::equivalent(math_argument(lhs), math_argument(rhs), math_context()), __func__);
        return result_ok(new AdtObj(adt_type::Proof, "Proof",
            {Value(proof.verdict()), conditions_value(proof.conditions())}), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_equivalence_proof_with_assumptions(
    const LmValue* context, const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        const auto* assumptions = checked_object<AssumptionsObj>(context);
        MathScope scope(math_context().budget(), math_context().numerical(), assumptions->snapshot());
        auto proof = kernel_take(lmcas::semantics::equivalent(math_argument(lhs), math_argument(rhs), math_context()), __func__);
        return result_ok(new AdtObj(adt_type::Proof, "Proof",
            {Value(proof.verdict()), conditions_value(proof.conditions())}), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_substitute(
    const LmValue* expr, const LmValue* replacement) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::substitute(math_argument(expr),
            saved_rule(borrow_value(replacement), __func__), math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_substitute_rules(
    const LmValue* expr, const LmValue* replacements) noexcept {
    return abi_result_call(__func__, [&] {
        const auto* set = checked_object<lmx::runtime::LiteralObj>(replacements);
        if (set->literal_kind() != lmx::runtime::LiteralObj::Kind::Set)
            return result_error(MathErrorCode::InvalidArgument, __func__, "expected replacement rule set");
        std::vector<lmcas::Rule> rules;
        rules.reserve(set->elements().size());
        for (const auto& value : set->elements()) rules.push_back(saved_rule(value, __func__));
        return result_ok(Value(kernel_take(lmcas::substitute(math_argument(expr), rules, math_context()), __func__)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_rewrite(
    const LmValue* expr, const LmValue* replacement, const LmValue* variables) noexcept {
    return abi_result_call(__func__, [&] {
        if (math_argument(variables).kind() != lmcas::ExpressionKind::FiniteSet)
            return result_error(MathErrorCode::InvalidPatternVariables, __func__, "expected finite pattern-variable set");
        return result_ok(Value(kernel_take(lmcas::rewrite(math_argument(expr),
            saved_rule(borrow_value(replacement), __func__), expression_elements(variables, __func__),
            math_context()), __func__)));
    });
}


extern "C" LM_API LmValue* lmx_kernel_cas_parse_set(const StringObj* source) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(parsed_value(parse_text(source, __func__),
            lmcas::ShapeKind::Set, __func__));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_parse_serialized_set(const StringObj* source) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(parsed_value(kernel_take(lmcas::decode(source->value(), math_context()), __func__),
            lmcas::ShapeKind::Set, __func__));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_parse_interval(const StringObj* source) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(parsed_value(parse_text(source, __func__),
            lmcas::ShapeKind::Set, __func__, true));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_parse_serialized_interval(const StringObj* source) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(parsed_value(kernel_take(lmcas::decode(source->value(), math_context()), __func__),
            lmcas::ShapeKind::Set, __func__, true));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_parse_vector(const StringObj* source) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(parsed_value(parse_text(source, __func__),
            lmcas::ShapeKind::Vector, __func__));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_parse_serialized_vector(const StringObj* source) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(parsed_value(kernel_take(lmcas::decode(source->value(), math_context()), __func__),
            lmcas::ShapeKind::Vector, __func__));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_parse_matrix(const StringObj* source) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(parsed_value(parse_text(source, __func__),
            lmcas::ShapeKind::Matrix, __func__));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_parse_serialized_matrix(const StringObj* source) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(parsed_value(kernel_take(lmcas::decode(source->value(), math_context()), __func__),
            lmcas::ShapeKind::Matrix, __func__));
    });
}
