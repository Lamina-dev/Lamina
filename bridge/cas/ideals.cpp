#include "bridge/cas/solutions.hpp"
#include "bridge/conversions.hpp"
#include "runtime/builtin.hpp"
#include <lmcas/collections.hpp>
#include <lmcas/ideals.hpp>

namespace lmx::runtime::builtins {
namespace {
using namespace lmx::bridge;
using lmcas::algebra::GroebnerBasis;
using lmcas::algebra::MonomialOrder;
using lmcas::semantics::Verdict;

MonomialOrder monomial_order(const Value& input, const char* operation) {
    const auto& name = static_cast<const StringObj*>(input.obj)->value();
    if (name == "Lex") return MonomialOrder::Lex;
    if (name == "GradedLex") return MonomialOrder::GradedLex;
    if (name == "GradedReverseLex") return MonomialOrder::GradedReverseLex;
    throw VmFault({MathErrorCode::InvalidArgument, operation, "unknown monomial order"});
}

GroebnerBasis build(const Value& generators, std::vector<lmcas::Expression> unknowns,
    const char* operation, MonomialOrder order = MonomialOrder::Lex) {
    auto polynomials = array_expressions(static_cast<const ArrayObj*>(generators.obj), operation);
    return require_value(kernel_take(lmcas::algebra::groebner_basis(
        std::move(polynomials), std::move(unknowns), order, math_context()), operation), operation);
}

Value groebner(BuiltinArgs args, bool names, const Value* order = nullptr) {
    constexpr auto operation = "groebner_basis";
    return Value(build(args[0], cas::symbols(&args[1], names, operation), operation,
        order ? monomial_order(*order, operation) : MonomialOrder::Lex));
}

Value reduced(BuiltinArgs args, bool names, const Value* order = nullptr) {
    constexpr auto operation = "reduced_groebner_basis";
    auto basis = build(args[0], cas::symbols(&args[1], names, operation), operation,
        order ? monomial_order(*order, operation) : MonomialOrder::Lex);
    return Value(kernel_take(lmcas::algebra::reduce_basis(basis, math_context()), operation));
}

Value polynomials(const GroebnerBasis& basis, const char* operation) {
    return Value(kernel_take(lmcas::collections::finite_set(basis.polynomials(), math_context()), operation));
}

Value fglm(BuiltinArgs args, bool names) {
    constexpr auto operation = "fglm";
    auto target = monomial_order(args[2], operation);
    auto unknowns = cas::symbols(&args[1], names, operation);
    return Value(kernel_take(lmcas::algebra::fglm_convert(
        args[0].as_basis(), target, unknowns, math_context()), operation));
}

Value membership(BuiltinArgs args, size_t count, const GroebnerBasis& basis) {
    constexpr auto operation = "ideal_membership";
    cas::Conditions premises;
    for (size_t i = 0; i < count; ++i) collect_conditions(args[i], premises);
    if (!premises.empty()) {
        const auto valid = kernel_take(lmcas::semantics::check_conditions(premises, math_context()), operation);
        if (valid != Verdict::Proven)
            throw VmFault({valid == Verdict::Disproven ? MathErrorCode::DomainError : MathErrorCode::Inconclusive,
                operation, "ideal membership requires valid operands"});
    }
    auto proof = require_value(kernel_take(lmcas::algebra::ideal_membership(
        numeric_expression(args[0]), basis, math_context()), operation), operation);
    const auto verdict = numeric_verdict(proof, operation);
    if (verdict == Verdict::Undetermined)
        throw VmFault({MathErrorCode::Inconclusive, operation, "ideal membership is unresolved"});
    return Value(verdict == Verdict::Proven);
}

Value membership_from_generators(BuiltinArgs args, bool names) {
    constexpr auto operation = "ideal_membership";
    auto unknowns = cas::symbols(&args[2], names, operation);
    return membership(args, 3, build(args[1], std::move(unknowns), operation));
}

size_t elimination_count(const Value& value, size_t size) {
    const auto count = concrete_integer(value, "elimination_ideal");
    if (count < 0 || static_cast<std::uint64_t>(count) > size)
        throw VmFault({MathErrorCode::InvalidArgument, "elimination_ideal", "invalid elimination count"});
    return static_cast<size_t>(count);
}

Value eliminate(const GroebnerBasis& basis, size_t count) {
    constexpr auto operation = "elimination_ideal";
    return polynomials(kernel_take(lmcas::algebra::eliminate(basis, count, math_context()), operation), operation);
}

Value eliminate_from_generators(BuiltinArgs args, bool names) {
    constexpr auto operation = "elimination_ideal";
    auto unknowns = cas::symbols(&args[1], names, operation);
    const auto count = elimination_count(args[2], unknowns.size());
    return eliminate(build(args[0], std::move(unknowns), operation), count);
}
}

Value cas_equation_solving_groebner_names(BuiltinArgs args) { return groebner(args, true); }
Value cas_equation_solving_groebner_symbols(BuiltinArgs args) { return groebner(args, false); }
Value cas_equation_solving_groebner_order_names(BuiltinArgs args) { return groebner(args, true, &args[2]); }
Value cas_equation_solving_groebner_order_symbols(BuiltinArgs args) { return groebner(args, false, &args[2]); }
Value cas_equation_solving_reduced_names(BuiltinArgs args) { return reduced(args, true); }
Value cas_equation_solving_reduced_symbols(BuiltinArgs args) { return reduced(args, false); }
Value cas_equation_solving_reduced_order_names(BuiltinArgs args) { return reduced(args, true, &args[2]); }
Value cas_equation_solving_reduced_order_symbols(BuiltinArgs args) { return reduced(args, false, &args[2]); }

Value cas_equation_solving_polynomials(BuiltinArgs args) {
    return polynomials(args[0].as_basis(), "polynomials");
}

Value cas_equation_solving_normal_form(BuiltinArgs args) {
    constexpr auto operation = "normal_form";
    return Value(require_value(kernel_take(lmcas::algebra::normal_form(
        numeric_expression(args[0]), args[1].as_basis(), math_context()), operation), operation));
}

Value cas_equation_solving_quotient_dimension(BuiltinArgs args) {
    constexpr auto operation = "quotient_dimension";
    auto dimension = kernel_take(lmcas::algebra::quotient_dimension(args[0].as_basis(), math_context()), operation);
    if (auto* finite = std::get_if<lmcas::algebra::FiniteQuotientDimension>(&dimension))
        return Value(std::move(finite->value));
    return Value(kernel_take(lmcas::infinity(lmcas::InfinitySign::Positive, math_context()), operation));
}

Value cas_equation_solving_fglm_names(BuiltinArgs args) { return fglm(args, true); }
Value cas_equation_solving_fglm_symbols(BuiltinArgs args) { return fglm(args, false); }

Value cas_equation_solving_membership(BuiltinArgs args) {
    return membership(args, 2, args[1].as_basis());
}

Value cas_equation_solving_membership_names(BuiltinArgs args) { return membership_from_generators(args, true); }
Value cas_equation_solving_membership_symbols(BuiltinArgs args) { return membership_from_generators(args, false); }

Value cas_equation_solving_eliminate(BuiltinArgs args) {
    const auto& basis = args[0].as_basis();
    return eliminate(basis, elimination_count(args[1], basis.variables().size()));
}

Value cas_equation_solving_eliminate_names(BuiltinArgs args) { return eliminate_from_generators(args, true); }
Value cas_equation_solving_eliminate_symbols(BuiltinArgs args) { return eliminate_from_generators(args, false); }
}
