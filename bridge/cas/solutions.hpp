#pragma once

#include "bridge/result.hpp"

namespace lmx::bridge::cas {

std::vector<lmcas::Expression> symbols(const LmValue* input, bool names, const char* operation);

AdtObj* solve(lmcas::Expression expression, lmcas::Expression variable,
              bool equality, bool structured, const char* operation);

}
