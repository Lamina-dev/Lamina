#pragma once

#include "object/value.hpp"
#include "opcode.hpp"
#include <lmcas/solution_set.hpp>
#include <span>

namespace lmx::runtime {


Value solution_value(lmcas::solve::SolutionSet set, std::vector<lmcas::semantics::Condition> conditions = {},
                     bool unevaluated = false);
const SolutionData* solution_data(const Value& set);
const lmcas::solve::SolutionPoint* solution_point(const Value& set, const lmcas::Expression& value);
bool same_solution_structure(const Value& left, const Value& right);
Value math_finite_set(std::span<const Value> elements, const char* operation);
lmcas::semantics::Verdict math_set_equivalence(const Value& left, const Value& right);
Value math_set_equal(const Value& left, const Value& right, bool negate);
Value root_multiplicity(const Value& set, const Value& member);
Value finite_solutions(std::vector<lmcas::Expression> values, std::vector<lmcas::solve::SolutionPoint> points,
                       std::vector<lmcas::semantics::Condition> conditions, const char* operation);
Value predicate_set(lmcas::Expression variable, lmcas::Expression domain, lmcas::Expression predicate,
                    SolutionData data, std::vector<lmcas::semantics::Condition> conditions, const char* operation);
Value math_membership(const Value& set, const Value& member, bool negate);
Value math_set_operation(Opcode::Opcode operation, const Value& left, const Value& right);
std::string display_math_set(const Value& set);

}
