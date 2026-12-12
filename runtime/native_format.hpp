#pragma once

#include "dyncall/dyncall.h"
#include "object/value.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace lmx::runtime {

// Arguments occupy descending VM registers; the format is arguments_end[-1].
// Temporary display strings must outlive the native call.
void native_format_args(DCCallVM* call_vm, const Value* arguments_end, uint8_t argc,
                        std::vector<std::string>& temporary_text);

}
