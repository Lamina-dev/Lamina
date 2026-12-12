#pragma once

#include "bridge/value.hpp"

namespace lmx::bridge::cas {

lmcas::semantics::Condition condition_argument(const LmValue* value, const char* operation);

} // namespace lmx::bridge::cas
