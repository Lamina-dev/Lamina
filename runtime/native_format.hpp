#pragma once

#include "dyncall/dyncall.h"
#include "object/value.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace lmx::runtime {

std::string display_value(const Value& value);
std::string display_condition(const lmcas::semantics::Condition& condition);

// The first two registers hold sep and end; remaining arguments are the values.
std::string format_print_args(const Value* arguments_end, uint8_t argc);

// Arguments occupy descending VM registers; the format is arguments_end[-1].
// Temporary display strings must outlive the native call.
void native_format_args(DCCallVM* call_vm, const Value* arguments_end, uint8_t argc,
                        std::vector<std::string>& temporary_text);

}
