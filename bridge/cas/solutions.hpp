#pragma once

#include "bridge/result.hpp"
#include "runtime/math_set.hpp"
#include <lmcas/solve.hpp>

namespace lmx::bridge::cas {

using Conditions = lmcas::solve::Conditions;

Conditions inherited_conditions(std::initializer_list<const lmx::runtime::Value*> inputs);
std::vector<lmcas::solve::Inequality> inequality_arguments(
    const Value* expressions, const Value* relations, const char* operation);
Value region_solutions(lmcas::Expression variable, lmcas::solve::SolutionRegion region, Conditions premises,
    const char* operation, std::vector<lmcas::solve::RealSolutionFamily> families = {});

std::vector<lmcas::Expression> symbols(const lmx::runtime::Value* input, bool names, const char* operation);

}
