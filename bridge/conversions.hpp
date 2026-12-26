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

void sequence_budget(std::size_t count, const char* operation);
std::vector<lmcas::Expression> array_expressions(const ArrayObj* array, const char* operation);
std::vector<lmcas::Expression> expression_elements(const lmx::runtime::Value* value, const char* operation);
std::vector<std::string> array_strings(const ArrayObj* array, const char* operation);
lmcas::Expression checked_symbol(lmcas::Expression value, const char* operation);
lmcas::Expression matrix_argument(const lmx::runtime::Value* value, const char* operation);
Value condition_value(const lmcas::semantics::Condition& condition);

template<class Row>
std::vector<Row> expression_triples(const Value* value, const char* operation) {
    const auto& rows = checked_object<ArrayObj>(value)->values();
    sequence_budget(rows.size(), operation);
    std::vector<Row> result;
    result.reserve(rows.size());
    for (const auto& row : rows) {
        const auto& fields = *checked_object<TupleObj>(&row);
        if (fields.size() != 3)
            throw runtime::VmFault({MathErrorCode::DimensionMismatch, operation, "expected three entries"});
        result.push_back({math_argument(&fields[0]), math_argument(&fields[1]), math_argument(&fields[2])});
    }
    return result;
}

} // namespace lmx::bridge
