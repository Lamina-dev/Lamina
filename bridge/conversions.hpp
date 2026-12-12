#pragma once

#include "bridge/value.hpp"
#include "runtime/object/array.hpp"
#include "runtime/object/StringObj.hpp"
#include "runtime/object/table.hpp"
#include "runtime/object/tuple.hpp"

#include <string>
#include <vector>

namespace lmx::bridge {

using runtime::AdtObj;
using runtime::ArrayObj;
using runtime::StringObj;
using runtime::TableObj;
using runtime::TupleObj;
using runtime::Value;
using runtime::ValueKind;

std::vector<lmcas::Expression> array_expressions(const ArrayObj* array, const char* operation);
std::vector<lmcas::Expression> expression_elements(const LmValue* value, const char* operation);
std::vector<std::string> array_strings(const ArrayObj* array, const char* operation);
lmcas::Expression checked_symbol(lmcas::Expression value, const char* operation);
lmcas::Expression matrix_argument(const LmValue* value, const char* operation);

} // namespace lmx::bridge
