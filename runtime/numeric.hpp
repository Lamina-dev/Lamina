#pragma once

#include "object/value.hpp"
#include "opcode.hpp"
#include <lmcas/semantics.hpp>
#include <memory>
#include <optional>
#include <vector>

namespace lmx::runtime {

enum class NumericConstraint : uint8_t { Any, Integer, Rational, Real, Complex };
enum class NativeAbiKind : uint8_t;
struct ParsedContract;
struct NativeContract {
    const uint8_t* descriptor{};
    size_t size{};
    bool nullable{};
    std::shared_ptr<const ParsedContract> parsed;
};

struct NumericConversion {
    enum class Kind { Identity, Scale, Nullable, Array, Tuple };
    Kind kind = Kind::Identity;
    std::optional<lmcas::Expression> scale;
    std::vector<NumericConversion> children;
};
Value numeric_unary(Opcode::Opcode op, const Value& value);
Value numeric_binary(Opcode::Opcode op, const Value& lhs, const Value& rhs);
Value numeric_approximate(const Value& value, const Value& precision);
void require_numeric_constraint(const Value& value, NumericConstraint constraint);
void require_native_numeric_constraint(const Value& value, NumericConstraint constraint);
void validate_numeric_contract(const uint8_t* descriptor, size_t size);
void require_numeric_contract(const Value& value, const uint8_t* descriptor, size_t size);
void require_numeric_contract(const Value& value, const NativeContract& contract);
NumericConversion parse_numeric_conversion(const uint8_t* descriptor, size_t size);
Value convert_numeric_contract(const Value& value, const NumericConversion& conversion);
NativeContract native_numeric_contract(const uint8_t* descriptor, size_t size);
void apply_native_contract(const Value& value, const NativeContract& contract,
                           NativeAbiKind abi);
// Validate the complete value before atomically publishing retained type metadata.
void declare_value_type(Value& value, const NativeContract& contract);
bool function_contract_matches_arity(const NativeContract& contract, uint8_t arity);
bool same_declared_type(const std::shared_ptr<const ParsedContract>& lhs,
                        const std::shared_ptr<const ParsedContract>& rhs);
size_t declared_type_hash(const std::shared_ptr<const ParsedContract>& contract);
LmInt concrete_integer(const Value& value, const char* operation);
bool condition_value(const Value& value);
lmcas::semantics::Verdict numeric_verdict(const lmcas::semantics::Proof& proof, const char* operation);
Value equivalence_status(const Value& lhs, const Value& rhs, const lmcas::semantics::Proof& proof);
double numeric_real(const Value& value, const char* operation);
lmcas::Expression numeric_expression(const Value& value);
Value numeric_value(lmcas::Expression expression);
Value symbolic_call(const Value& target, const Value* arguments_end, size_t count);

}
