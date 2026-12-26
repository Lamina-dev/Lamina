#include "numeric.hpp"
#include "builtin.hpp"
#include "../bridge/adt_types.hpp"

#include "error.hpp"
#include "math_context.hpp"
#include "math_set.hpp"
#include "object/code_module.hpp"
#include "object/StringObj.hpp"
#include "object/math_error.hpp"
#include "object/literal.hpp"
#include "object/array.hpp"
#include "object/tuple.hpp"
#include "object/adt.hpp"
#include "object/table.hpp"
#include <lmcas/functions.hpp>
#include <lmcas/numbers.hpp>
#include <lmcas/units.hpp>
#include <lmcas/relations.hpp>
#include <lmcas/sets.hpp>
#include <lmcas/text.hpp>
#include <cassert>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace lmx::runtime {

struct ContractRegistry;
using ContractPtr = std::shared_ptr<const ParsedContract>;

struct ParsedContract {
    uint8_t tag{};
    uint8_t mode{};
    uint8_t object_kind = 255;
    ValueKind value_kind = ValueKind::Null;
    NumericConstraint constraint = NumericConstraint::Any;
    bool materialize{};
    bool has_units{};
    bool has_generic{};
    std::string name;
    std::optional<lmcas::units::UnitDefinition> unit;
    std::optional<lmcas::Expression> element_domain;
    bool has_parameter{};
    uint32_t parameter{};
    size_t type_hash{};
    std::vector<ContractPtr> children;
    ContractPtr reference;
    std::shared_ptr<const ContractRegistry> registry;
};

struct ContractConstructor {
    std::string name;
    std::vector<ContractPtr> fields;
};

struct ContractDefinition {
    uint32_t parameters{};
    std::vector<ContractConstructor> constructors;
};

struct ContractRegistry {
    std::unordered_map<std::string, ContractDefinition> definitions;
};

const char* math_error_name(const MathErrorCode code) noexcept {
    switch (code) {
#define LMX_MATH_NAME(name) case MathErrorCode::name: return #name;
    LMX_MATH_NAME(InvalidArgument) LMX_MATH_NAME(ParseError)
    LMX_MATH_NAME(UnboundSymbol) LMX_MATH_NAME(DomainError)
    LMX_MATH_NAME(DimensionMismatch) LMX_MATH_NAME(UnitInvalid)
    LMX_MATH_NAME(UnitStripTypeMismatch) LMX_MATH_NAME(SetElementTypeMismatch)
    LMX_MATH_NAME(SetOperandTypeMismatch) LMX_MATH_NAME(SetElementNotHashable)
    LMX_MATH_NAME(UnsupportedExpression) LMX_MATH_NAME(Inconclusive)
    LMX_MATH_NAME(ResourceLimit) LMX_MATH_NAME(Cancelled)
    LMX_MATH_NAME(NumericalFailure) LMX_MATH_NAME(SingularMatrix)
    LMX_MATH_NAME(NotPositiveDefinite) LMX_MATH_NAME(ConvergenceFailure)
    LMX_MATH_NAME(IndexOutOfBounds) LMX_MATH_NAME(EmptyInput)
    LMX_MATH_NAME(CallbackFailure) LMX_MATH_NAME(InternalError)
    LMX_MATH_NAME(ConflictingRules) LMX_MATH_NAME(InvalidPatternVariables)
    LMX_MATH_NAME(AllocationFailure) LMX_MATH_NAME(NumericalRange)
#undef LMX_MATH_NAME
    }
    return "InternalError";
}

MathErrorCode math_error_code(const lmcas::Failure& error) noexcept {
    MathErrorCode code = MathErrorCode::InternalError;
    switch (error.code) {
    case lmcas::ErrorCode::InvalidArgument: code = MathErrorCode::InvalidArgument; break;
    case lmcas::ErrorCode::Domain: code = MathErrorCode::DomainError; break;
    case lmcas::ErrorCode::ResourceLimit: code = MathErrorCode::ResourceLimit; break;
    case lmcas::ErrorCode::AllocationFailure: code = MathErrorCode::AllocationFailure; break;
    case lmcas::ErrorCode::Cancelled: code = MathErrorCode::Cancelled; break;
    case lmcas::ErrorCode::UnknownName: code = MathErrorCode::UnboundSymbol; break;
    case lmcas::ErrorCode::CorruptEncoding: code = MathErrorCode::ParseError; break;
    case lmcas::ErrorCode::NumericalRange: code = MathErrorCode::NumericalRange; break;
    case lmcas::ErrorCode::Nonconvergence: code = MathErrorCode::ConvergenceFailure; break;
    case lmcas::ErrorCode::ConflictingRules: code = MathErrorCode::ConflictingRules; break;
    case lmcas::ErrorCode::InvalidPatternVariables: code = MathErrorCode::InvalidPatternVariables; break;
    case lmcas::ErrorCode::WrongThread:
    case lmcas::ErrorCode::InternalInvariant: break;
    }
    if (error.code == lmcas::ErrorCode::Domain || error.code == lmcas::ErrorCode::InvalidArgument ||
        error.code == lmcas::ErrorCode::NumericalRange) {
        switch (error.reason) {
        case lmcas::FailureReason::None: break;
        case lmcas::FailureReason::SingularMatrix: code = MathErrorCode::SingularMatrix; break;
        case lmcas::FailureReason::NotPositiveDefinite: code = MathErrorCode::NotPositiveDefinite; break;
        case lmcas::FailureReason::DimensionMismatch: code = MathErrorCode::DimensionMismatch; break;
        }
    }
    return code;
}

MathError math_error(const lmcas::Failure& error, const char* operation) {
    return {math_error_code(error), operation, error.message, {}, {}, error.offset, error.numeric_status};
}

std::string MathError::to_string() const {
    std::string text = std::string(math_error_name(code)) + ": " + operation + ": ";
    if (cause) {
        text += error_str[static_cast<std::size_t>(*cause)];
        text += "Error: ";
    }
    text += message;
    return text;
}

namespace {
[[noreturn]] void fail(const MathErrorCode code, const char* operation, const char* message) {
    throw VmFault(MathError{code, operation, message});
}

template<class T> T checked(lmcas::Outcome<T> result, const char* operation) {
    if (!result) throw VmFault(math_error(result.error(), operation));
    return std::move(result).value();
}

void require_verdict(lmcas::semantics::Verdict verdict, const char* operation) {
    if (verdict == lmcas::semantics::Verdict::Disproven)
        fail(MathErrorCode::DomainError, operation, "numeric constraint is false");
    if (verdict == lmcas::semantics::Verdict::Undetermined)
        fail(MathErrorCode::Inconclusive, operation, "numeric constraint is unknown");
}

void require_proof(const lmcas::semantics::Proof& proof, const char* operation) {
    require_verdict(numeric_verdict(proof, operation), operation);
}

void require_premises(const Value& value, const char* operation) {
    if (!value.math_info) return;
    require_verdict(checked(lmcas::semantics::check_conditions(value.math_info->conditions,
        math_context()), operation), operation);
}

lmcas::Expression scalar_expression(const Value& value, const char* operation) {
    auto expression = numeric_expression(value);
    const auto shape = expression.shape();
    if (!shape)
        fail(MathErrorCode::Inconclusive, operation, "numeric shape is unknown");
    if (shape->kind != lmcas::ShapeKind::Scalar || expression.kind() == lmcas::ExpressionKind::Quantity)
        fail(MathErrorCode::DomainError, operation, "expected a numeric scalar");
    return expression;
}

lmcas::Expression logical_expression(const Value& value) {
    if (value.kind != ValueKind::Bool) return numeric_expression(value);
    auto zero = checked(lmcas::integer(0, math_context()), "condition");
    return checked(lmcas::relations::relation(value.bool_val ? lmcas::RelationOp::Equal :
        lmcas::RelationOp::NotEqual, zero, zero, math_context()), "condition");
}

Opcode::Opcode arithmetic_opcode(const Opcode::Opcode op) noexcept {
    switch (op) {
    case Opcode::FAdd: return Opcode::IAdd;
    case Opcode::FSub: return Opcode::ISub;
    case Opcode::FMul: return Opcode::IMul;
    case Opcode::FDiv: return Opcode::IDiv;
    case Opcode::FMod: return Opcode::IMod;
    case Opcode::FNeg: return Opcode::INeg;
    case Opcode::FCmpEq: return Opcode::ICmpEq;
    case Opcode::FCmpNe: return Opcode::ICmpNe;
    case Opcode::FCmpLt: return Opcode::ICmpLt;
    case Opcode::FCmpLe: return Opcode::ICmpLe;
    case Opcode::FCmpGt: return Opcode::ICmpGt;
    case Opcode::FCmpGe: return Opcode::ICmpGe;
    default: return op;
    }
}

uint32_t read_size(const uint8_t*& p, const uint8_t* end) {
    if (end - p < 4)
        fail(MathErrorCode::InvalidArgument, "contract", "truncated unit contract");
    uint32_t size = 0;
    for (unsigned shift = 0; shift < 32; shift += 8)
        size |= static_cast<uint32_t>(*p++) << shift;
    return size;
}

std::string_view read_text(const uint8_t*& p, const uint8_t* end) {
    const auto size = read_size(p, end);
    if (!size || size > static_cast<size_t>(end - p))
        fail(MathErrorCode::InvalidArgument, "contract", "invalid unit contract text");
    const std::string_view text(reinterpret_cast<const char*>(p), size);
    p += size;
    return text;
}

lmcas::units::UnitDefinition read_unit_definition(const uint8_t*& p, const uint8_t* end) {
    auto& context = math_context();
    auto scale = checked(lmcas::decode(read_text(p, end), context), "contract");
    const auto count = read_size(p, end);
    if (count > static_cast<size_t>(end - p) / 8)
        fail(MathErrorCode::InvalidArgument, "contract", "truncated dimension contract");
    if (count > context.budget().max_output_nodes)
        fail(MathErrorCode::ResourceLimit, "contract", "dimension contract exceeds node limit");
    std::vector<lmcas::units::DimensionPower> powers;
    powers.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        std::string name(read_text(p, end));
        auto exponent = checked(lmcas::decode(read_text(p, end), context), "contract");
        powers.push_back({std::move(name), std::move(exponent)});
    }
    auto dimension = checked(lmcas::units::dimension(std::move(powers), context), "contract");
    return checked(lmcas::units::definition(std::move(dimension), std::move(scale), context), "contract");
}

void contract_depth(const size_t depth) {
    if (depth >= math_context().budget().max_depth)
        fail(MathErrorCode::ResourceLimit, "contract", "numeric contract depth limit exceeded");
}

const ParsedContract& resolved_contract(const ParsedContract& contract) {
    return contract.reference ? *contract.reference : contract;
}

bool builtin_contract(const std::string& name) {
    return name == "vector" || name == "matrix" || name == "tensor" ||
           name == "quantity" || name == "set" || name == "interval" || name == "table";
}

void contract_nodes(size_t& nodes, const size_t count = 1) {
    if (count > math_context().budget().max_output_nodes - nodes)
        fail(MathErrorCode::ResourceLimit, "contract", "numeric contract exceeds node limit");
    nodes += count;
}

size_t contract_hash(const ParsedContract& contract) {
    if (contract.reference) return contract.reference->type_hash;
    size_t hash = contract.tag;
    const auto combine = [&](const size_t value) { hash ^= value + 0x9e3779b9 + (hash << 6) + (hash >> 2); };
    combine(contract.mode);
    combine(static_cast<size_t>(contract.value_kind));
    combine(contract.object_kind);
    combine(static_cast<size_t>(contract.constraint));
    combine(std::hash<std::string>{}(contract.name));
    for (const auto& child : contract.children) combine(child->type_hash);
    // Unit labels and encodings are not semantic identity.
    return hash;
}

ParsedContract parse_contract(const uint8_t*& p, const uint8_t* end, size_t& nodes,
                              const bool scalar_native = true, const size_t depth = 0,
                              const std::optional<uint32_t> parameters = {}) {
    contract_depth(depth);
    if (p == end)
        fail(MathErrorCode::InvalidArgument, "contract", "truncated numeric contract");
    contract_nodes(nodes);
    ParsedContract result;
    result.tag = *p++;
    const auto reserve_children = [&](const size_t count, const size_t minimum_bytes) {
        if (count > static_cast<size_t>(end - p) / minimum_bytes)
            fail(MathErrorCode::InvalidArgument, "contract", "truncated contract children");
        if (count > math_context().budget().max_output_nodes - nodes)
            fail(MathErrorCode::ResourceLimit, "contract", "numeric contract exceeds node limit");
        result.children.reserve(count);
    };
    const auto read_child = [&](const bool native, const bool sized) {
        const auto* child_end = end;
        if (sized) {
            const auto size = read_size(p, end);
            if (!size || size > static_cast<size_t>(end - p))
                fail(MathErrorCode::InvalidArgument, "contract", "invalid contract child size");
            child_end = p + size;
        }
        result.children.push_back(std::make_shared<const ParsedContract>(
            parse_contract(p, child_end, nodes, native, depth + 1, parameters)));
        if (sized && p != child_end)
            fail(MathErrorCode::InvalidArgument, "contract", "trailing contract child data");
        result.has_units |= result.children.back()->has_units;
        result.has_generic |= result.children.back()->has_generic;
        result.has_parameter |= result.children.back()->has_parameter;
    };
    switch (result.tag) {
    case 0: break;
    case 1:
        if (p == end)
            fail(MathErrorCode::InvalidArgument, "contract", "invalid numeric constraint");
        result.materialize = (*p & 0x80) != 0;
        result.constraint = static_cast<NumericConstraint>(*p++ & 0x7f);
        if (result.constraint > NumericConstraint::Complex ||
            (result.materialize && (!scalar_native ||
             (result.constraint != NumericConstraint::Rational &&
              result.constraint != NumericConstraint::Complex))))
            fail(MathErrorCode::InvalidArgument, "contract", "invalid numeric constraint");
        break;
    case 2:
    case 4:
        reserve_children(1, 1);
        read_child(result.tag == 4 && scalar_native, false);
        break;
    case 3: {
        if (p == end)
            fail(MathErrorCode::InvalidArgument, "contract", "truncated tuple contract");
        const auto count = *p++;
        reserve_children(count, 1);
        for (uint8_t i = 0; i < count; ++i) read_child(false, false);
        break;
    }
    case 5:
        (void)read_text(p, end);
        result.unit = read_unit_definition(p, end);
        result.has_units = true;
        if (end - p < 2 || *p != 1)
            fail(MathErrorCode::InvalidArgument, "contract", "unit contract requires a numeric scalar");
        reserve_children(1, 1);
        read_child(scalar_native, false);
        break;
    case 6:
        if (end - p < 2)
            fail(MathErrorCode::InvalidArgument, "contract", "truncated kind contract");
        result.value_kind = static_cast<ValueKind>(*p++);
        result.object_kind = *p++;
        if (result.value_kind > ValueKind::Basis ||
            (result.object_kind != 255 &&
             (!is_object_value_kind(result.value_kind) || result.object_kind > ObjectKind::Rule)))
            fail(MathErrorCode::InvalidArgument, "contract", "invalid kind contract");
        break;
    case 7: {
        result.name = read_text(p, end);
        const auto count = read_size(p, end);
        result.has_generic = count != 0;
        reserve_children(count, 5);
        for (uint32_t i = 0; i < count; ++i) read_child(false, true);
        const auto& name = result.name;
        if (((name == "vector" || name == "matrix" || name == "tensor" || name == "quantity" ||
              name == "set" || name == "interval") && count != 1) ||
            (name == "table" && count != 2))
            throw VmFault(MathError{MathErrorCode::InvalidArgument, "contract",
                "invalid named contract arguments: " + name + " has " + std::to_string(count)});
        if (name == "set") {
            const auto* element = result.children.front().get();
            while (element->tag == 4 || element->tag == 5) element = element->children.front().get();
            if (element->tag == 1) {
                lmcas::NumberDomain domain;
                switch (element->constraint) {
                case NumericConstraint::Integer: domain = lmcas::NumberDomain::Integers; break;
                case NumericConstraint::Rational: domain = lmcas::NumberDomain::Rationals; break;
                case NumericConstraint::Real: domain = lmcas::NumberDomain::Reals; break;
                case NumericConstraint::Complex: domain = lmcas::NumberDomain::Complexes; break;
                default: domain = lmcas::NumberDomain::NumericExpressions; break;
                }
                result.element_domain = checked(lmcas::sets::number_domain(domain, math_context()), "contract");
            }
        }
        break;
    }
    case 8: {
        if (p == end || *p > 3)
            fail(MathErrorCode::InvalidArgument, "contract", "invalid callable contract mode");
        result.mode = *p++;
        if (result.mode == 1 || result.mode == 2) break;
        const size_t count = read_size(p, end);
        reserve_children(count + 1, 5);
        for (size_t i = 0; i <= count; ++i) read_child(true, true);
        break;
    }
    case 9:
    case 10:
    case 13:
        break;
    case 12:
        result.parameter = read_size(p, end);
        if (!parameters || result.parameter >= *parameters)
            fail(MathErrorCode::InvalidArgument, "contract", "invalid generic parameter");
        result.has_parameter = true;
        break;
    default:
        fail(MathErrorCode::InvalidArgument, "contract", "invalid numeric contract");
    }
    result.type_hash = contract_hash(result);
    return result;
}

void validate_named_contracts(const ParsedContract& contract, const ContractRegistry* registry,
                             const size_t depth = 0) {
    contract_depth(depth);
    if (contract.tag == 7 && !builtin_contract(contract.name)) {
        if (!registry)
            fail(MathErrorCode::InvalidArgument, "contract", "missing nominal schema");
        const auto definition = registry->definitions.find(contract.name);
        if (definition == registry->definitions.end())
            fail(MathErrorCode::InvalidArgument, "contract", "missing nominal schema");
        if (definition->second.parameters != contract.children.size())
            fail(MathErrorCode::InvalidArgument, "contract", "nominal parameter count mismatch");
    }
    for (const auto& child : contract.children)
        validate_named_contracts(*child, registry, depth + 1);
}

ContractPtr parse_contract_root(const uint8_t*& p, const uint8_t* end, size_t& nodes) {
    std::shared_ptr<ContractRegistry> registry;
    if (*p == 11) {
        ++p;
        contract_nodes(nodes);
        registry = std::make_shared<ContractRegistry>();
        const auto count = read_size(p, end);
        if (count > static_cast<size_t>(end - p) / 13)
            fail(MathErrorCode::InvalidArgument, "contract", "truncated nominal schemas");
        contract_nodes(nodes, count);
        for (uint32_t i = 0; i < count; ++i) {
            std::string name(read_text(p, end));
            if (builtin_contract(name))
                fail(MathErrorCode::InvalidArgument, "contract", "reserved nominal schema name");
            ContractDefinition definition;
            definition.parameters = read_size(p, end);
            if (definition.parameters > math_context().budget().max_output_nodes)
                fail(MathErrorCode::ResourceLimit, "contract", "generic parameter limit exceeded");
            const auto constructors = read_size(p, end);
            if (constructors > static_cast<size_t>(end - p) / 9)
                fail(MathErrorCode::InvalidArgument, "contract", "invalid nominal constructors");
            contract_nodes(nodes, constructors);
            definition.constructors.reserve(constructors);
            std::unordered_set<std::string_view> constructor_names;
            for (uint32_t j = 0; j < constructors; ++j) {
                ContractConstructor constructor;
                const auto constructor_name = read_text(p, end);
                if (!constructor_names.emplace(constructor_name).second)
                    fail(MathErrorCode::InvalidArgument, "contract", "duplicate nominal constructor");
                constructor.name = constructor_name;
                const auto fields = read_size(p, end);
                if (fields > static_cast<size_t>(end - p) / 5)
                    fail(MathErrorCode::InvalidArgument, "contract", "truncated nominal fields");
                if (fields > math_context().budget().max_output_nodes - nodes)
                    fail(MathErrorCode::ResourceLimit, "contract", "nominal field limit exceeded");
                constructor.fields.reserve(fields);
                for (uint32_t k = 0; k < fields; ++k) {
                    const auto size = read_size(p, end);
                    if (!size || size > static_cast<size_t>(end - p))
                        fail(MathErrorCode::InvalidArgument, "contract", "invalid nominal field size");
                    const auto* field_end = p + size;
                    constructor.fields.push_back(std::make_shared<const ParsedContract>(
                        parse_contract(p, field_end, nodes, false, 0, definition.parameters)));
                    if (p != field_end)
                        fail(MathErrorCode::InvalidArgument, "contract", "trailing nominal field data");
                }
                definition.constructors.push_back(std::move(constructor));
            }
            if (!registry->definitions.emplace(std::move(name), std::move(definition)).second)
                fail(MathErrorCode::InvalidArgument, "contract", "duplicate nominal schema");
        }
        const auto size = read_size(p, end);
        if (!size || size != static_cast<size_t>(end - p))
            fail(MathErrorCode::InvalidArgument, "contract", "invalid root contract size");
    }
    auto root = parse_contract(p, end, nodes);
    validate_named_contracts(root, registry.get());
    if (registry) {
        for (const auto& entry : registry->definitions)
            for (const auto& constructor : entry.second.constructors)
                for (const auto& field : constructor.fields)
                    validate_named_contracts(*field, registry.get());
        root.registry = std::move(registry);
    }
    return std::make_shared<const ParsedContract>(std::move(root));
}

using ContractPair = std::pair<const ParsedContract*, const ParsedContract*>;
struct ContractPairHash {
    size_t operator()(const ContractPair& pair) const {
        const auto lhs = std::hash<const ParsedContract*>{}(pair.first);
        return lhs ^ (std::hash<const ParsedContract*>{}(pair.second) +
                      0x9e3779b9 + (lhs << 6) + (lhs >> 2));
    }
};
using ComparedContracts = std::unordered_set<ContractPair, ContractPairHash>;

bool same_contract(const ParsedContract& expected_node, const ParsedContract& actual_node,
                   const size_t depth = 0, const bool inference = false, size_t* steps = nullptr,
                   ComparedContracts* compared = nullptr, const bool shared = false) {
    if (!compared) {
        ComparedContracts pairs;
        return same_contract(expected_node, actual_node, depth, inference, steps, &pairs);
    }
    contract_depth(depth);
    size_t local_steps = 0;
    if (!steps) steps = &local_steps;
    if (*steps >= math_context().budget().max_steps)
        fail(MathErrorCode::ResourceLimit, "contract", "type comparison exceeds step limit");
    ++*steps;
    const auto& expected = resolved_contract(expected_node);
    const auto& actual = resolved_contract(actual_node);
    if (&expected == &actual || (inference && (expected.tag == 0 || actual.tag == 0))) return true;
    if (!inference && expected.type_hash != actual.type_hash) return false;
    if (expected.tag != actual.tag || expected.mode != actual.mode ||
        expected.value_kind != actual.value_kind || expected.object_kind != actual.object_kind ||
        expected.constraint != actual.constraint || expected.name != actual.name ||
        expected.children.size() != actual.children.size() ||
        expected.unit.has_value() != actual.unit.has_value()) return false;
    const auto pair = std::make_pair(&expected, &actual);
    const bool cache = shared && !expected.children.empty();
    if (cache && compared->find(pair) != compared->end()) return true;
    if (expected.unit) {
        if ((!lmcas::units::same_structure(expected.unit->dimension(), actual.unit->dimension()) &&
             checked(lmcas::units::compare(expected.unit->dimension(), actual.unit->dimension(),
                     math_context()), "contract") != 0) ||
            (!lmcas::same_structure(expected.unit->scale_to_base(), actual.unit->scale_to_base()) &&
             !checked(lmcas::numeric_equal(expected.unit->scale_to_base(),
                      actual.unit->scale_to_base(), math_context()), "contract"))) return false;
    }
    for (size_t i = 0; i < expected.children.size(); ++i)
        if (!same_contract(*expected.children[i], *actual.children[i], depth + 1, inference, steps,
                           compared, expected.children[i].use_count() > 1 &&
                           actual.children[i].use_count() > 1)) return false;
    if (cache) {
        if (compared->size() >= math_context().budget().max_output_nodes)
            fail(MathErrorCode::ResourceLimit, "contract", "type comparison exceeds node limit");
        compared->insert(pair);
    }
    return true;
}

bool compatible_parameter(const ParsedContract& expected_node, const ParsedContract& actual_node,
                          const size_t depth, size_t& steps) {
    contract_depth(depth);
    if (steps >= math_context().budget().max_steps)
        fail(MathErrorCode::ResourceLimit, "contract", "type comparison exceeds step limit");
    ++steps;
    const auto& expected = resolved_contract(expected_node);
    const auto& actual = resolved_contract(actual_node);
    if (&expected == &actual || expected.tag == 0 || actual.tag == 0 || actual.tag == 9)
        return true;
    if (expected.tag == 4) {
        if (actual.tag == 6 && actual.value_kind == ValueKind::Null) return true;
        return compatible_parameter(*expected.children.front(),
            actual.tag == 4 ? *actual.children.front() : actual, depth + 1, steps);
    }
    if (expected.tag != actual.tag) return false;
    if (expected.tag == 2 || expected.tag == 3 || expected.tag == 7) {
        if (expected.name != actual.name || expected.children.size() != actual.children.size()) return false;
        for (size_t i = 0; i < expected.children.size(); ++i)
            if (!compatible_parameter(*expected.children[i], *actual.children[i], depth + 1, steps))
                return false;
        return true;
    }
    if (expected.tag == 8) {
        if (expected.mode != actual.mode || expected.children.size() != actual.children.size()) return false;
        for (size_t i = 0; i < expected.children.size(); ++i) {
            if (i + 1 == expected.children.size() && resolved_contract(*actual.children[i]).tag == 9)
                continue;
            if (!same_contract(*expected.children[i], *actual.children[i], depth + 1, true, &steps))
                return false;
        }
        return true;
    }
    return same_contract(expected, actual, depth + 1, true, &steps);
}

bool compatible_identity(const ParsedContract& expected_node, const ParsedContract& actual_node,
                         const size_t depth = 0, size_t* steps = nullptr,
                         const bool structural = false) {
    contract_depth(depth);
    size_t local_steps = 0;
    if (!steps) steps = &local_steps;
    if (*steps >= math_context().budget().max_steps)
        fail(MathErrorCode::ResourceLimit, "contract", "type comparison exceeds step limit");
    ++*steps;
    const auto& expected = resolved_contract(expected_node);
    const auto& actual = resolved_contract(actual_node);
    if (&expected == &actual || expected.tag == 0 || actual.tag == 0) return true;
    if (structural && (expected.tag == 13 || actual.tag == 13)) return true;
    if (expected.tag == 4)
        return compatible_identity(*expected.children.front(), actual, depth + 1, steps, structural);
    if (actual.tag == 4)
        return compatible_identity(expected, *actual.children.front(), depth + 1, steps, structural);
    if (expected.tag == 7 && actual.tag == 7 && expected.name == "matrix" && actual.name == "tensor")
        return compatible_parameter(*expected.children.front(), *actual.children.front(), depth + 1, *steps);
    if (expected.tag == 7 || actual.tag == 7)
        return compatible_parameter(expected, actual, depth + 1, *steps);
    if (expected.tag == 2 || expected.tag == 3 || actual.tag == 2 || actual.tag == 3) {
        if (expected.tag != actual.tag || expected.children.size() != actual.children.size()) return false;
        for (size_t i = 0; i < expected.children.size(); ++i)
            if (!compatible_identity(*expected.children[i], *actual.children[i], depth + 1, steps, true)) return false;
    }
    return true;
}

bool numeric_signature(const ParsedContract& contract) noexcept {
    return contract.tag == 1 && contract.constraint == NumericConstraint::Any;
}

bool callable_contract(const Value& value, const ParsedContract& expected, const size_t depth,
                       size_t& steps) {
    if (value.kind == ValueKind::Function && value.c_ptr) {
        const auto* function = static_cast<const FuncObj*>(value.c_ptr);
        if (!function->callable_contract || !function->callable_contract->parsed) return false;
        const auto& actual = *function->callable_contract->parsed;
        if (actual.tag != 8 || actual.mode != 0 ||
            actual.children.size() != static_cast<size_t>(function->arity) + 1) return false;
        if (expected.mode == 2) return !actual.has_units;
        if (expected.mode != 0 || expected.children.size() != actual.children.size()) return false;
        for (size_t i = 0; i + 1 < expected.children.size(); ++i)
            if (!same_contract(*expected.children[i], *actual.children[i], depth + 1, true, &steps)) return false;
        return actual.children.back()->tag == 9 ||
               same_contract(*expected.children.back(), *actual.children.back(), depth + 1, true, &steps);
    }
    if (value.kind == ValueKind::NativeFunction && value.c_ptr) {
        const auto* function = static_cast<const NativeFuncObj*>(value.c_ptr);
        if (function->contracts.size() != static_cast<size_t>(function->args_ty_len) + 1 ||
            (function->args_ty_len && !function->args_ty)) return false;
        const bool variadic = function->args_ty_len &&
            function->args_ty[function->args_ty_len - 1] == NativeAbiKind::VarArgs;
        const size_t count = function->args_ty_len - (variadic ? 1 : 0);
        for (const auto& contract : function->contracts)
            if (!contract.parsed ||
                (expected.mode == 2 && contract.parsed->has_units)) return false;
        if (expected.mode == 2) return true;
        if (expected.mode != (variadic ? 3 : 0) || expected.children.size() != count + 1) return false;
        for (size_t i = 0; i < count; ++i)
            if (!same_contract(*expected.children[i], *function->contracts[i].parsed, depth + 1, true, &steps)) return false;
        const auto& result = *function->contracts.back().parsed;
        return result.tag == 9 || same_contract(*expected.children.back(), result, depth + 1, true, &steps);
    }
    if (value.kind == ValueKind::Obj && value.obj &&
        value.obj->get_kind() == ObjectKind::SymbolicFunction) {
        const auto& function = static_cast<const SymbolicFunctionObj*>(value.obj)->function();
        if (!function) return false;
        if (expected.mode == 1 || expected.mode == 2) return true;
        if (expected.mode != 0 || expected.children.size() != function.arity() + 1) return false;
        for (const auto& child : expected.children)
            if (!numeric_signature(resolved_contract(*child))) return false;
        return true;
    }
    return false;
}

struct ContractState {
    std::shared_ptr<const ContractRegistry> registry;
    bool allow_missing{};
    size_t steps{};
    size_t nodes{};

    void step(const size_t depth) {
        contract_depth(depth);
        if (steps >= math_context().budget().max_steps)
            fail(MathErrorCode::ResourceLimit, "contract", "numeric contract exceeds step limit");
        ++steps;
    }
};

struct ContractStamp {
    size_t index{};
    ContractPtr type;
    ContractPtr nominal;
    std::vector<ContractStamp> children;

    bool empty() const { return !type && !nominal && children.empty(); }
};

void merge_stamp(ContractStamp& expected, ContractStamp&& actual, ContractState& state,
                 const size_t depth) {
    state.step(depth);
    if (actual.type) expected.type = std::move(actual.type);
    if (actual.nominal) expected.nominal = std::move(actual.nominal);
    if (actual.children.empty()) return;
    if (expected.children.empty()) {
        expected.children = std::move(actual.children);
        return;
    }
    std::vector<ContractStamp> children;
    const auto count = expected.children.size() + actual.children.size();
    contract_nodes(state.nodes, count);
    children.reserve(count);
    size_t i = 0, j = 0;
    while (i < expected.children.size() || j < actual.children.size()) {
        if (j == actual.children.size() ||
            (i < expected.children.size() && expected.children[i].index < actual.children[j].index)) {
            children.push_back(std::move(expected.children[i++]));
        } else if (i == expected.children.size() || actual.children[j].index < expected.children[i].index) {
            children.push_back(std::move(actual.children[j++]));
        } else {
            merge_stamp(expected.children[i], std::move(actual.children[j++]), state, depth + 1);
            children.push_back(std::move(expected.children[i++]));
        }
    }
    expected.children = std::move(children);
}

ContractPtr owned_contract(const ContractPtr& contract, ContractState& state,
                           const std::shared_ptr<const ContractRegistry>& registry = {}) {
    const auto& owner = registry ? registry : state.registry;
    if (!owner || contract->registry) return contract;
    contract_nodes(state.nodes);
    ParsedContract result;
    result.reference = contract->reference ? contract->reference : contract;
    result.registry = owner;
    result.type_hash = contract_hash(result);
    return std::make_shared<const ParsedContract>(std::move(result));
}

ContractPtr substitute_contract(const ContractPtr& node, const std::vector<ContractPtr>& arguments,
                                ContractState& state, const size_t depth) {
    state.step(depth);
    const auto& contract = resolved_contract(*node);
    if (contract.tag == 12) return arguments[contract.parameter];
    if (!contract.has_parameter) return node;
    contract_nodes(state.nodes);
    ParsedContract result = contract;
    result.has_parameter = false;
    result.has_generic = result.tag == 7 && !result.children.empty();
    result.has_units = result.tag == 5;
    for (auto& child : result.children) {
        child = substitute_contract(child, arguments, state, depth + 1);
        const auto& concrete = resolved_contract(*child);
        result.has_generic |= concrete.has_generic;
        result.has_units |= concrete.has_units;
    }
    result.type_hash = contract_hash(result);
    return std::make_shared<const ParsedContract>(std::move(result));
}

void check_contract(const Value& value, const ContractPtr& node, ContractState& state,
                    ContractStamp* stamp = nullptr, size_t depth = 0);

void check_child(const Value& value, const ContractPtr& contract, ContractState& state,
                 ContractStamp* stamp, const size_t index, const size_t depth) {
    ContractStamp child;
    check_contract(value, contract, state, stamp ? &child : nullptr, depth);
    if (stamp && !child.empty()) {
        contract_nodes(state.nodes);
        child.index = index;
        stamp->children.push_back(std::move(child));
    }
}

bool text_contract(const ParsedContract& node, const size_t depth) {
    contract_depth(depth);
    const auto& contract = resolved_contract(node);
    if (contract.tag == 0 || contract.tag == 13) return true;
    if (contract.tag == 4) return text_contract(*contract.children.front(), depth + 1);
    return contract.tag == 6 && contract.value_kind == ValueKind::Obj &&
        (contract.object_kind == 255 || contract.object_kind == ObjectKind::String);
}

void check_named_contract(const Value& value, const ContractPtr& node, ContractState& state,
                          ContractStamp* stamp, const size_t depth) {
    const auto& contract = resolved_contract(*node);
    const auto& name = contract.name;
    if (name == "table") {
        if (!is_object_value_kind(value.kind) || !value.obj || value.obj->get_kind() != ObjectKind::Table)
            fail(MathErrorCode::DomainError, "contract", "expected table");
        const auto& entries = static_cast<const TableObj*>(value.obj)->entries();
        if (!entries.empty() && !text_contract(*contract.children[0], depth + 1))
            fail(MathErrorCode::DomainError, "contract", "table key type mismatch");
        for (size_t i = 0; i < entries.size(); ++i)
            check_child(entries[i].second, contract.children[1], state, stamp, i, depth + 1);
        return;
    }
    if (name == "set" && is_object_value_kind(value.kind) && value.obj &&
        value.obj->get_kind() == ObjectKind::Literal &&
        static_cast<const LiteralObj*>(value.obj)->literal_kind() == LiteralObj::Kind::Set) {
        const auto& elements = static_cast<const LiteralObj*>(value.obj)->elements();
        for (size_t i = 0; i < elements.size(); ++i)
            check_child(elements[i], contract.children.front(), state, stamp, i, depth + 1);
        return;
    }
    if (name == "vector" || name == "matrix" || name == "tensor" || name == "quantity" ||
        name == "set" || name == "interval") {
        const auto expression = numeric_expression(value);
        if (name == "quantity") {
            if (!expression.quantity())
                fail(MathErrorCode::DomainError, "contract", "expected quantity");
            const bool allow_missing = state.allow_missing;
            state.allow_missing = true;
            check_contract(Value(checked(expression.child(0), "contract")),
                           contract.children.front(), state, nullptr, depth + 1);
            state.allow_missing = allow_missing;
            return;
        }
        const auto shape = expression.shape();
        if (!shape)
            fail(MathErrorCode::Inconclusive, "contract", "mathematical shape is unknown");
        // Rank-zero and rank-two reductions retain their native scalar and
        // matrix representations. Validate their entries just as for tensors.
        if (name == "tensor" && shape->kind == lmcas::ShapeKind::Scalar && !expression.quantity()) {
            check_contract(value, contract.children.front(), state, nullptr, depth + 1);
            return;
        }
        const bool matches = name == "vector" ? shape->kind == lmcas::ShapeKind::Vector && !expression.quantity() :
            name == "matrix" ? shape->kind == lmcas::ShapeKind::Matrix && !expression.quantity() :
            name == "tensor" ? (shape->kind == lmcas::ShapeKind::Tensor ||
                                 shape->kind == lmcas::ShapeKind::Matrix) && !expression.quantity() :
            name == "interval" ? expression.kind() == lmcas::ExpressionKind::Interval :
            shape->kind == lmcas::ShapeKind::Set && !expression.quantity();
        if (!matches)
            fail(MathErrorCode::DomainError, "contract", "mathematical shape mismatch");
        const auto* element = &resolved_contract(*contract.children.front());
        while (element->tag == 4 || element->tag == 5)
            element = &resolved_contract(*element->children.front());
        if (element->tag == 0 || element->tag == 13) return;
        if (expression.kind() == lmcas::ExpressionKind::IntervalUnion &&
            element->tag == 1 && element->constraint == NumericConstraint::Any)
            return;
        if (name == "vector" || name == "matrix" || name == "tensor") {
            if (element->tag == 1) {
                lmcas::NumberDomain domain;
                switch (element->constraint) {
                case NumericConstraint::Integer: domain = lmcas::NumberDomain::Integers; break;
                case NumericConstraint::Rational: domain = lmcas::NumberDomain::Rationals; break;
                case NumericConstraint::Real: domain = lmcas::NumberDomain::Reals; break;
                case NumericConstraint::Complex: domain = lmcas::NumberDomain::Complexes; break;
                default: domain = lmcas::NumberDomain::NumericExpressions; break;
                }
                require_proof(checked(lmcas::semantics::elements_in_domain(expression, domain,
                    math_context()), "contract"), "contract");
                return;
            }
            if (expression.kind() != lmcas::ExpressionKind::Vector &&
                expression.kind() != lmcas::ExpressionKind::Matrix &&
                expression.kind() != lmcas::ExpressionKind::Tensor)
                fail(MathErrorCode::Inconclusive, "contract", "aggregate element type is unknown");
        }
        if (name == "interval" || expression.kind() == lmcas::ExpressionKind::FiniteSet ||
            expression.kind() == lmcas::ExpressionKind::Vector ||
            expression.kind() == lmcas::ExpressionKind::Matrix ||
            expression.kind() == lmcas::ExpressionKind::Tensor) {
            // Kernel children have no Value carrier; their declared type comes from the parent.
            const bool allow_missing = state.allow_missing;
            state.allow_missing = true;
            for (size_t i = 0; i < expression.child_count(); ++i)
                check_contract(Value(checked(expression.child(i), "contract")),
                               contract.children.front(), state, nullptr, depth + 1);
            state.allow_missing = allow_missing;
            return;
        }
        if (name == "set" && element->name == "vector" && element->children.size() == 1) {
            const auto& scalar = resolved_contract(*element->children.front());
            const auto* data = solution_data(value);
            if (data && data->system && scalar.tag == 1 && scalar.constraint == NumericConstraint::Any) return;
        }
        auto domain = contract.element_domain;
        if (!domain && element->tag == 1) {
            lmcas::NumberDomain kind;
            switch (element->constraint) {
            case NumericConstraint::Integer: kind = lmcas::NumberDomain::Integers; break;
            case NumericConstraint::Rational: kind = lmcas::NumberDomain::Rationals; break;
            case NumericConstraint::Real: kind = lmcas::NumberDomain::Reals; break;
            case NumericConstraint::Complex: kind = lmcas::NumberDomain::Complexes; break;
            default: kind = lmcas::NumberDomain::NumericExpressions; break;
            }
            domain = checked(lmcas::sets::number_domain(kind, math_context()), "contract");
        }
        if (!domain)
            fail(MathErrorCode::DomainError, "contract", "set element type mismatch");
        require_proof(checked(lmcas::sets::subset(expression, *domain,
                      math_context()), "contract"), "contract");
        return;
    }
    if (!is_object_value_kind(value.kind) || !value.obj || value.obj->get_kind() != ObjectKind::Adt)
        throw VmFault(MathError{MathErrorCode::DomainError, "contract",
            "nominal type mismatch: expected `" + name + "`, got a non-ADT value"});
    const auto* adt = static_cast<const AdtObj*>(value.obj);
    if (adt->type_name() != name)
        throw VmFault(MathError{MathErrorCode::DomainError, "contract",
            "nominal type mismatch: expected `" + name + "`, got `" + adt->type_name() + "`"});
    const auto& actual_owner = value.declared_type ? value.declared_type : adt->declared_type();
    auto actual_nominal = actual_owner;
    if (actual_nominal) {
        while (resolved_contract(*actual_nominal).tag == 4)
            actual_nominal = resolved_contract(*actual_nominal).children.front();
        if (!contract.has_generic &&
            !same_contract(contract, *actual_nominal, depth + 1, true, &state.steps))
            fail(MathErrorCode::DomainError, "contract", "nominal generic identity mismatch");
        if (adt->declared_type() &&
            !same_contract(*actual_nominal, *adt->declared_type(), depth + 1, true, &state.steps))
            fail(MathErrorCode::DomainError, "contract", "conflicting nominal generic identity");
    }
    if (!state.registry)
        fail(MathErrorCode::InvalidArgument, "contract", "missing nominal schema");
    const auto definition = state.registry->definitions.find(name);
    if (definition == state.registry->definitions.end())
        fail(MathErrorCode::InvalidArgument, "contract", "missing nominal schema");
    const ContractConstructor* constructor = nullptr;
    for (const auto& candidate : definition->second.constructors) {
        state.step(depth);
        if (candidate.name == adt->constructor()) {
            constructor = &candidate;
            break;
        }
    }
    if (!constructor || constructor->fields.size() != adt->fields().size())
        fail(MathErrorCode::DomainError, "contract", "nominal constructor mismatch");
    const bool check_actual = actual_nominal &&
        !same_contract(contract, *actual_nominal, depth + 1, false, &state.steps);
    for (size_t i = 0; i < constructor->fields.size(); ++i) {
        const auto field = substitute_contract(constructor->fields[i], contract.children, state, depth + 1);
        if (!check_actual) {
            check_child(adt->fields()[i], field, state, stamp, i, depth + 1);
            continue;
        }
        ContractStamp child;
        check_contract(adt->fields()[i], field, state, stamp ? &child : nullptr, depth + 1);
        const auto actual_field = substitute_contract(constructor->fields[i],
            resolved_contract(*actual_nominal).children, state, depth + 1);
        const auto registry = state.registry;
        if (actual_owner->registry) state.registry = actual_owner->registry;
        ContractStamp actual_child;
        check_contract(adt->fields()[i], actual_field, state, stamp ? &actual_child : nullptr, depth + 1);
        state.registry = registry;
        if (stamp) {
            merge_stamp(child, std::move(actual_child), state, depth + 1);
            if (!child.empty()) {
                contract_nodes(state.nodes);
                child.index = i;
                stamp->children.push_back(std::move(child));
            }
        }
    }
    if (stamp && contract.has_generic && !adt->declared_type()) {
        const auto& nominal = actual_nominal ? actual_nominal : node;
        stamp->nominal = owned_contract(nominal, state, actual_owner ? actual_owner->registry : state.registry);
    }
}

void check_contract(const Value& value, const ContractPtr& node, ContractState& state,
                    ContractStamp* stamp, const size_t depth) {
    state.step(depth);
    const auto& contract = resolved_contract(*node);
    const bool carries_identity = contract.has_generic &&
        (contract.tag == 2 || contract.tag == 3 || contract.tag == 4 || contract.tag == 7);
    const ContractPtr* actual = &value.declared_type;
    if (!*actual && is_object_value_kind(value.kind) && value.obj &&
        value.obj->get_kind() == ObjectKind::Adt)
        actual = &static_cast<const AdtObj*>(value.obj)->declared_type();
    if (carries_identity) {
        if (*actual) {
            if (!compatible_identity(contract, **actual, depth, &state.steps))
                fail(MathErrorCode::DomainError, "contract", "declared generic identity mismatch");
        } else if (!state.allow_missing) {
            fail(MathErrorCode::DomainError, "contract", "missing declared generic identity");
        }
    }
    switch (contract.tag) {
    case 0: return;
    case 13: return;
    case 1:
        if (contract.materialize) require_native_numeric_constraint(value, contract.constraint);
        else require_numeric_constraint(value, contract.constraint);
        return;
    case 2: {
        if (!is_object_value_kind(value.kind) || !value.obj || value.obj->get_kind() != ObjectKind::Array)
            fail(MathErrorCode::DomainError, "contract", "expected array");
        const auto& values = static_cast<const ArrayObj*>(value.obj)->values();
        for (size_t i = 0; i < values.size(); ++i)
            check_child(values[i], contract.children.front(), state, stamp, i, depth + 1);
        break;
    }
    case 3: {
        const TupleObj* tuple = nullptr;
        const LiteralObj* literal = nullptr;
        if (is_object_value_kind(value.kind) && value.obj) {
            if (value.obj->get_kind() == ObjectKind::Tuple) tuple = static_cast<const TupleObj*>(value.obj);
            if (value.obj->get_kind() == ObjectKind::Literal &&
                static_cast<const LiteralObj*>(value.obj)->literal_kind() == LiteralObj::Kind::Tuple)
                literal = static_cast<const LiteralObj*>(value.obj);
        }
        if ((!tuple && !literal) ||
            (tuple ? tuple->size() : literal->elements().size()) != contract.children.size())
            fail(MathErrorCode::DomainError, "contract", "tuple shape mismatch");
        for (size_t i = 0; i < contract.children.size(); ++i)
            check_child(tuple ? tuple->get(i) : literal->elements()[i],
                        contract.children[i], state, stamp, i, depth + 1);
        break;
    }
    case 4:
        if (value.kind != ValueKind::Null)
            check_contract(value, contract.children.front(), state, stamp, depth + 1);
        break;
    case 5:
        check_contract(value, contract.children.front(), state, stamp, depth + 1);
        return;
    case 6:
        if (value.kind != contract.value_kind ||
            (contract.object_kind != 255 && (!value.obj || value.obj->get_kind() != contract.object_kind)))
            fail(MathErrorCode::DomainError, "contract", "language kind mismatch");
        return;
    case 7:
        check_named_contract(value, node, state, stamp, depth);
        break;
    case 8:
        if (!callable_contract(value, contract, depth, state.steps))
            fail(MathErrorCode::DomainError, "contract", "callable signature mismatch");
        return;
    case 9:
        fail(MathErrorCode::DomainError, "contract", "never cannot return a value");
    case 10:
        if (value.kind != ValueKind::Null)
            fail(MathErrorCode::DomainError, "contract", "expected void return");
        return;
    default:
        fail(MathErrorCode::InternalError, "contract", "invalid parsed numeric contract");
    }
    if (stamp && carries_identity && !value.declared_type && !stamp->type)
        stamp->type = *actual ? *actual :
            (contract.tag == 7 && stamp->nominal ? stamp->nominal : owned_contract(node, state));
}


void require_descriptor(const uint8_t* descriptor, size_t size) {
    if (!descriptor || !size)
        fail(MathErrorCode::InvalidArgument, "contract", "empty numeric contract");
    if (size > math_context().budget().max_input_bytes)
        fail(MathErrorCode::ResourceLimit, "contract", "numeric contract exceeds input limit");
}

lmcas::Expression conversion_scale(std::string_view record) {
    auto& context = math_context();
    auto scale = checked(lmcas::decode(record, context), "conversion");
    auto unit = checked(lmcas::units::definition({}, std::move(scale), context), "conversion");
    return unit.scale_to_base();
}

struct ConversionState {
    size_t output_nodes = 0;

    void allocate(size_t count) {
        const auto limit = math_context().budget().max_output_nodes;
        if (count > limit - output_nodes)
            fail(MathErrorCode::ResourceLimit, "conversion", "container conversion exceeds node limit");
        output_nodes += count;
    }
};

NumericConversion parse_conversion(const uint8_t*& p, const uint8_t* end,
                                   ConversionState& state, const size_t depth = 0) {
    if (depth >= math_context().budget().max_depth)
        fail(MathErrorCode::ResourceLimit, "conversion", "numeric conversion depth limit exceeded");
    if (p == end)
        fail(MathErrorCode::InvalidArgument, "conversion", "truncated numeric conversion");
    state.allocate(1);
    const auto tag = *p++;
    NumericConversion result;
    switch (tag) {
    case 0: return result;
    case 1: {
        auto scale = conversion_scale(read_text(p, end));
        auto one = checked(lmcas::integer(1, math_context()), "conversion");
        if (!checked(lmcas::numeric_equal(scale, std::move(one), math_context()), "conversion")) {
            result.kind = NumericConversion::Kind::Scale;
            result.scale = std::move(scale);
        }
        return result;
    }
    case 2:
    case 3:
        result.kind = tag == 2 ? NumericConversion::Kind::Nullable : NumericConversion::Kind::Array;
        result.children.push_back(parse_conversion(p, end, state, depth + 1));
        return result;
    case 4: {
        const auto count = read_size(p, end);
        if (count > static_cast<size_t>(end - p))
            fail(MathErrorCode::InvalidArgument, "conversion", "truncated tuple conversion");
        if (count > math_context().budget().max_output_nodes - state.output_nodes)
            fail(MathErrorCode::ResourceLimit, "conversion", "tuple conversion exceeds node limit");
        result.kind = NumericConversion::Kind::Tuple;
        result.children.reserve(count);
        for (uint32_t i = 0; i < count; ++i)
            result.children.push_back(parse_conversion(p, end, state, depth + 1));
        return result;
    }
    default: fail(MathErrorCode::InvalidArgument, "conversion", "invalid numeric conversion");
    }
}

struct ConvertedValue {
    Value value;
    bool changed = false;
};

ConvertedValue convert_contract(const Value& value, const NumericConversion& conversion,
                                ConversionState& state, const size_t depth = 0) {
    if (depth >= math_context().budget().max_depth)
        fail(MathErrorCode::ResourceLimit, "conversion", "numeric conversion depth limit exceeded");
    ConvertedValue result{value};
    switch (conversion.kind) {
    case NumericConversion::Kind::Identity: return result;
    case NumericConversion::Kind::Scale: {
        auto expression = scalar_expression(value, "conversion");
        auto converted = checked(lmcas::multiply(expression, *conversion.scale, math_context()), "conversion");
        result.changed = !lmcas::same_structure(expression, converted);
        result.value = numeric_value(std::move(converted));
        result.value.math_info = value.math_info;
        return result;
    }
    case NumericConversion::Kind::Nullable:
        if (value.kind == ValueKind::Null) return result;
        return convert_contract(value, conversion.children.front(), state, depth + 1);
    case NumericConversion::Kind::Array: {
        if (!is_object_value_kind(value.kind) || !value.obj || value.obj->get_kind() != ObjectKind::Array)
            fail(MathErrorCode::DomainError, "conversion", "expected array");
        const auto* array = static_cast<const ArrayObj*>(value.obj);
        const auto& values = array->values();
        const auto& child = conversion.children.front();
        if (child.kind == NumericConversion::Kind::Identity) return result;
        for (size_t i = 0; i < values.size(); ++i) {
            auto item = convert_contract(values[i], child, state, depth + 1);
            if (!item.changed) continue;
            if (!result.changed) {
                state.allocate(values.size());
                result.value = Value(array->clone());
                result.value.math_info = value.math_info;
                result.changed = true;
            }
            static_cast<ArrayObj*>(result.value.obj)->store(static_cast<LmInt>(i), std::move(item.value));
        }
        return result;
    }
    case NumericConversion::Kind::Tuple: {
        const auto count = conversion.children.size();
        const TupleObj* tuple = nullptr;
        const LiteralObj* literal = nullptr;
        if (is_object_value_kind(value.kind) && value.obj) {
            if (value.obj->get_kind() == ObjectKind::Tuple)
                tuple = static_cast<const TupleObj*>(value.obj);
            if (value.obj->get_kind() == ObjectKind::Literal &&
                static_cast<const LiteralObj*>(value.obj)->literal_kind() == LiteralObj::Kind::Tuple)
                literal = static_cast<const LiteralObj*>(value.obj);
        }
        if ((!tuple && !literal) || (tuple ? tuple->size() : literal->elements().size()) != count)
            fail(MathErrorCode::DomainError, "conversion", "tuple shape mismatch");
        std::vector<Value> elements;
        for (size_t i = 0; i < count; ++i) {
            const auto& source = tuple ? tuple->get(i) : literal->elements()[i];
            auto item = convert_contract(source, conversion.children[i], state, depth + 1);
            if (item.changed && !result.changed) {
                state.allocate(count);
                if (tuple) {
                    result.value = Value(new TupleObj(count), value.kind);
                    auto* output = static_cast<TupleObj*>(result.value.obj);
                    for (size_t j = 0; j < i; ++j) output->set(j, tuple->get(j));
                } else {
                    elements.reserve(count);
                    elements.insert(elements.end(), literal->elements().begin(), literal->elements().begin() + i);
                }
                result.changed = true;
            }
            if (result.changed) {
                if (tuple) static_cast<TupleObj*>(result.value.obj)->set(i, item.value);
                else elements.push_back(std::move(item.value));
            }
        }
        if (literal && result.changed)
            result.value = Value(new LiteralObj(LiteralObj::Kind::Tuple, std::move(elements)), value.kind);
        if (result.changed) result.value.math_info = value.math_info;
        return result;
    }
    default: fail(MathErrorCode::InternalError, "conversion", "invalid parsed numeric conversion");
    }
}
}

void validate_numeric_contract(const uint8_t* descriptor, const size_t size) {
    (void)native_numeric_contract(descriptor, size);
}

void require_numeric_contract(const Value& value, const uint8_t* descriptor, const size_t size) {
    MathScope scope;
    require_numeric_contract(value, native_numeric_contract(descriptor, size));
}

void require_numeric_contract(const Value& value, const NativeContract& contract) {
    MathScope scope;
    if (!contract.parsed)
        fail(MathErrorCode::InvalidArgument, "contract", "missing parsed numeric contract");
    ContractState state{contract.parsed->registry};
    check_contract(value, contract.parsed, state);
}

void declare_value_type(Value& value, const NativeContract& contract) {
    MathScope scope;
    if (!contract.parsed)
        fail(MathErrorCode::InvalidArgument, "contract", "missing parsed numeric contract");
    ContractState state{contract.parsed->registry, true};
    ContractStamp stamp;
    check_contract(value, contract.parsed, state, &stamp);
    if (stamp.empty()) return;
    if (stamp.children.empty() && !stamp.nominal) {
        value.declared_type = std::move(stamp.type);
        return;
    }
    const auto apply = [&](auto&& self, Value& target, const ContractStamp& plan,
                           const size_t depth) -> void {
        state.step(depth);
        if (!plan.children.empty() || plan.nominal) {
            const auto metadata = target.declared_type;
            const auto math_info = target.math_info;
            switch (target.obj->get_kind()) {
            case ObjectKind::Array: {
                auto* array = static_cast<ArrayObj*>(target.obj);
                if (array->get_rc() != 1) {
                    contract_nodes(state.nodes, array->arr.size());
                    target = Value(array->clone(), target.kind);
                    array = static_cast<ArrayObj*>(target.obj);
                }
                for (const auto& child : plan.children) {
                    assert(array->get_rc() == 1 && child.index < array->arr.size());
                    self(self, array->arr[child.index], child, depth + 1);
                }
                break;
            }
            case ObjectKind::Tuple: {
                auto* tuple = static_cast<TupleObj*>(target.obj);
                if (tuple->get_rc() != 1) {
                    contract_nodes(state.nodes, tuple->len_);
                    Value copy(new TupleObj(tuple->len_), target.kind);
                    auto* output = static_cast<TupleObj*>(copy.obj);
                    for (size_t i = 0; i < tuple->len_; ++i) output->data[i] = tuple->data[i];
                    target = std::move(copy);
                    tuple = output;
                }
                for (const auto& child : plan.children) {
                    assert(tuple->get_rc() == 1 && child.index < tuple->len_);
                    self(self, tuple->data[child.index], child, depth + 1);
                }
                break;
            }
            case ObjectKind::Adt: {
                auto* adt = static_cast<AdtObj*>(target.obj);
                if (adt->get_rc() != 1) {
                    contract_nodes(state.nodes, adt->fields_.size());
                    target = Value(new AdtObj(adt->type_name(), adt->constructor(), adt->fields_,
                                             adt->declared_type_), target.kind);
                    adt = static_cast<AdtObj*>(target.obj);
                }
                assert(adt->get_rc() == 1);
                for (const auto& child : plan.children) {
                    assert(child.index < adt->fields_.size());
                    self(self, adt->fields_[child.index], child, depth + 1);
                }
                if (plan.nominal) adt->declared_type_ = plan.nominal;
                break;
            }
            case ObjectKind::Table: {
                const auto* table = static_cast<const TableObj*>(target.obj);
                contract_nodes(state.nodes, table->entries().size());
                auto entries = table->entries();
                for (const auto& child : plan.children)
                    self(self, entries[child.index].second, child, depth + 1);
                target = Value(new TableObj(std::move(entries)), target.kind);
                break;
            }
            case ObjectKind::Literal: {
                const auto* literal = static_cast<const LiteralObj*>(target.obj);
                contract_nodes(state.nodes, literal->elements().size());
                auto elements = literal->elements();
                for (const auto& child : plan.children)
                    self(self, elements[child.index], child, depth + 1);
                target = Value(new LiteralObj(literal->literal_kind(), std::move(elements)), target.kind);
                break;
            }
            default:
                fail(MathErrorCode::InternalError, "contract", "invalid identity container");
            }
            target.declared_type = metadata;
            target.math_info = math_info;
        }
        if (plan.type) target.declared_type = plan.type;
    };
    Value result = value;
    apply(apply, result, stamp, 0);
    value = std::move(result);
}

bool builtin_signature_matches(std::span<const NativeContract> contracts, std::string_view signature) {
    const auto consume = [&](std::string_view token) {
        if (!signature.starts_with(token)) return false;
        signature.remove_prefix(token.size());
        return true;
    };
    const auto match = [&](const auto& self, const ParsedContract& type, bool result = false) -> bool {
        const auto children = [&](size_t count) {
            for (size_t i = 0; i < count; ++i)
                if ((i && !consume(",")) || !self(self, *type.children[i])) return false;
            return true;
        };
        switch (type.tag) {
        case 1:
            switch (type.constraint) {
            case NumericConstraint::Any: return consume("num");
            case NumericConstraint::Integer: return consume("int");
            case NumericConstraint::Rational: return consume("frac");
            case NumericConstraint::Real: return consume("real");
            case NumericConstraint::Complex: return consume("complex");
            }
            return false;
        case 2: return consume("array<") && self(self, *type.children.front()) && consume(">");
        case 3: return consume("(") && children(type.children.size()) && consume(")");
        case 4: return self(self, *type.children.front()) && consume("?");
        case 6:
            if (type.value_kind == ValueKind::Obj && type.object_kind == ObjectKind::String) return consume("text");
            if (type.value_kind == ValueKind::Rule && type.object_kind == ObjectKind::Rule) return consume("rule");
            if (type.object_kind != UINT8_MAX) return false;
            switch (type.value_kind) {
            case ValueKind::Basis: return consume("basis");
            case ValueKind::Bool: return consume("bool");
            case ValueKind::Assumptions: return consume("assumptions");
            case ValueKind::Equivalence: return consume("Equivalence");
            case ValueKind::Random: return consume("rng");
            case ValueKind::Sparse: return consume("sparse");
            case ValueKind::Table: return consume("table");
            default: return false;
            }
        case 7:
            if (type.name == bridge::adt_type::Condition)
                return type.children.empty() && consume("condition");
            return builtin_contract(type.name) && consume(type.name) && consume("<") &&
                   children(type.children.size()) && consume(">");
        case 8:
            // Bare func accepts any callable as input, but symbolic_function returns a numeric callable.
            if (type.mode != 0) return type.mode == (result ? 1 : 2) && consume("func");
            return consume("func(") && children(type.children.size() - 1) &&
                   consume(")->") && self(self, *type.children.back());
        case 13: return consume("T");
        default: return false;
        }
    };
    if (contracts.empty()) return false;
    for (size_t i = 0; i + 1 < contracts.size(); ++i) {
        if (i && !consume(",")) return false;
        if (!contracts[i].parsed || !match(match, *contracts[i].parsed)) return false;
    }
    return consume("->") && contracts.back().parsed &&
           match(match, *contracts.back().parsed, true) && signature.empty();
}

bool function_contract_matches_arity(const NativeContract& contract, const uint8_t arity) {
    if (!contract.parsed) return false;
    const auto& root = resolved_contract(*contract.parsed);
    return root.tag == 8 && root.mode == 0 && root.children.size() == static_cast<size_t>(arity) + 1;
}

bool same_declared_type(const ContractPtr& lhs, const ContractPtr& rhs) {
    if (lhs == rhs) return true;
    if (!lhs || !rhs) return false;
    MathScope scope;
    return same_contract(*lhs, *rhs);
}

size_t declared_type_hash(const ContractPtr& contract) {
    return contract ? contract->type_hash : 0;
}

NumericConversion parse_numeric_conversion(const uint8_t* descriptor, const size_t size) {
    MathScope scope;
    require_descriptor(descriptor, size);
    ConversionState state;
    const auto* p = descriptor;
    auto result = parse_conversion(p, descriptor + size, state);
    if (p != descriptor + size)
        fail(MathErrorCode::InvalidArgument, "conversion", "trailing numeric conversion data");
    return result;
}

Value convert_numeric_contract(const Value& value, const NumericConversion& conversion) {
    MathScope scope;
    ConversionState state;
    return convert_contract(value, conversion, state).value;
}

NativeContract native_numeric_contract(const uint8_t* descriptor, const size_t size) {
    MathScope scope;
    require_descriptor(descriptor, size);
    NativeContract contract;
    contract.descriptor = descriptor;
    contract.size = size;
    const auto* p = descriptor;
    size_t nodes = 0;
    contract.parsed = parse_contract_root(p, descriptor + size, nodes);
    if (p != descriptor + size)
        fail(MathErrorCode::InvalidArgument, "contract", "trailing numeric contract data");
    contract.nullable = contract.parsed->tag == 4;
    return contract;
}

void apply_native_contract(const Value& value, const NativeContract& contract,
                           const NativeAbiKind abi) {
    MathScope scope;
    if (!contract.parsed)
        fail(MathErrorCode::InvalidArgument, "native", "missing parsed numeric contract");
    if (contract.nullable && value.kind == ValueKind::Null && !contract.parsed->has_generic) return;
    const auto* scalar = contract.parsed.get();
    while (scalar->tag == 4 || scalar->tag == 5) scalar = scalar->children.front().get();
    const bool primitive = scalar->tag == 1 &&
        ((abi == NativeAbiKind::Int64 && scalar->constraint == NumericConstraint::Integer) ||
         (abi == NativeAbiKind::Double && scalar->constraint == NumericConstraint::Real));
    if (!primitive) {
        ContractState state{contract.parsed->registry, false};
        check_contract(value, contract.parsed, state);
    }
}

lmcas::Expression numeric_expression(const Value& value) {
    if (value.kind == ValueKind::MathError && value.obj &&
        value.obj->get_kind() == ObjectKind::MathError)
        throw VmFault(static_cast<const MathErrorObj*>(value.obj)->error());
    if (value.kind != ValueKind::Math)
        fail(MathErrorCode::DomainError, "numeric", "value is not mathematical");
    if (!value.math_val)
        fail(MathErrorCode::InvalidArgument, "numeric", "empty mathematical value");
    return value.math_val;
}

Value numeric_value(lmcas::Expression expression) {
    if (!expression) fail(MathErrorCode::InvalidArgument, "numeric", "empty mathematical value");
    return Value(std::move(expression));
}

void require_numeric_constraint(const Value& value, const NumericConstraint constraint) {
    MathScope scope;
    if (constraint == NumericConstraint::Any) {
        const auto expression = numeric_expression(value);
        const auto shape = expression.shape();
        if (!shape) {
            auto domain = checked(lmcas::sets::number_domain(lmcas::NumberDomain::NumericExpressions,
                scope.context()), "constraint");
            require_proof(checked(lmcas::sets::contains(std::move(domain), expression,
                scope.context()), "constraint"), "constraint");
            return;
        }
        if ((shape->kind != lmcas::ShapeKind::Scalar &&
             shape->kind != lmcas::ShapeKind::Proposition) ||
            expression.kind() == lmcas::ExpressionKind::Quantity)
            fail(MathErrorCode::DomainError, "constraint", "expected num");
        return;
    }
    auto expression = scalar_expression(value, "constraint");
    if (constraint == NumericConstraint::Rational) {
        auto set = checked(lmcas::sets::number_domain(lmcas::NumberDomain::Rationals,
            scope.context()), "constraint");
        require_proof(checked(lmcas::sets::contains(std::move(set), std::move(expression),
            scope.context()), "constraint"), "constraint");
        return;
    }
    lmcas::semantics::Property property;
    switch (constraint) {
    case NumericConstraint::Integer: property = lmcas::semantics::Property::Integer; break;
    case NumericConstraint::Real: property = lmcas::semantics::Property::Real; break;
    case NumericConstraint::Complex: property = lmcas::semantics::Property::Finite; break;
    default: fail(MathErrorCode::InvalidArgument, "constraint", "invalid numeric constraint");
    }
    require_proof(checked(lmcas::semantics::query(expression, property, scope.context()),
        "constraint"), "constraint");
}

void require_native_numeric_constraint(const Value& value, const NumericConstraint constraint) {
    MathScope scope;
    require_premises(value, "native");
    if (constraint != NumericConstraint::Rational && constraint != NumericConstraint::Complex)
        fail(MathErrorCode::InvalidArgument, "native", "invalid materialization constraint");
    require_numeric_constraint(value, constraint);
    auto expression = numeric_expression(value);
    if (!checked(lmcas::numbers::is_concrete_scalar(expression, scope.context()), "native"))
        fail(MathErrorCode::Inconclusive, "native", "numeric value is not concrete");
    if (constraint == NumericConstraint::Rational) {
        if (expression.precision() != 0)
            fail(MathErrorCode::DomainError, "native", "expected a concrete exact rational");
        (void)checked(lmcas::numbers::rational_parts(std::move(expression), scope.context()), "native");
    }
}

LmInt concrete_integer(const Value& value, const char* operation) {
    MathScope scope;
    require_premises(value, operation);
    auto expression = scalar_expression(value, operation);
    const auto integer = checked(lmcas::numbers::to_int64(std::move(expression), scope.context()), operation);
    if (!integer) fail(MathErrorCode::Inconclusive, operation, "integer value is not concrete");
    return *integer;
}

lmcas::semantics::Verdict numeric_verdict(const lmcas::semantics::Proof& proof, const char* operation) {
    MathScope scope;
    return checked(lmcas::semantics::resolve(proof, scope.context()), operation);
}

Value equivalence_status(const Value& lhs, const Value& rhs, const lmcas::semantics::Proof& proof) {
    using lmcas::semantics::Verdict;
    if (!same_conditions(lhs, rhs)) {
        for (const auto* value : {&lhs, &rhs}) {
            if (value->math_info && checked(lmcas::semantics::check_conditions(
                    value->math_info->conditions, math_context()), "equivalent") != Verdict::Proven)
                return Value(Verdict::Undetermined);
        }
    }
    // Identical expressions have identical domains, even for a partial function.
    if (lhs == rhs) return with_conditions(Value(Verdict::Proven), proof.conditions());
    if (lhs.kind == ValueKind::Math && rhs.kind == ValueKind::Math) {
        const auto a = lhs.math_val.shape();
        const auto b = rhs.math_val.shape();
        if (a && b && a->kind == lmcas::ShapeKind::Set && b->kind == lmcas::ShapeKind::Set)
            return Value(math_set_equivalence(lhs, rhs));
    }
    return Value(numeric_verdict(proof, "equivalent"));
}

bool condition_value(const Value& value) {
    MathScope scope;
    require_premises(value, "condition");
    if (value.kind == ValueKind::Bool) return value.bool_val;
    const auto answer = checked(lmcas::relations::truth(numeric_expression(value), scope.context()), "condition");
    const auto verdict = numeric_verdict(answer, "condition");
    if (verdict == lmcas::semantics::Verdict::Undetermined)
        fail(MathErrorCode::Inconclusive, "condition", "condition is unknown");
    return verdict == lmcas::semantics::Verdict::Proven;
}

double numeric_real(const Value& value, const char* operation) {
    MathScope scope;
    require_premises(value, operation);
    require_numeric_constraint(value, NumericConstraint::Real);
    auto expression = numeric_expression(value);
    if (!checked(lmcas::numbers::is_concrete_scalar(expression, scope.context()), operation))
        fail(MathErrorCode::Inconclusive, operation, "real value is not concrete");
    const auto result = checked(lmcas::export_binary64(std::move(expression), scope.context()), operation);
    if (!std::isfinite(result))
        fail(MathErrorCode::NumericalRange, operation, "value is outside finite binary64 range");
    return result;
}

Value numeric_approximate(const Value& value, const Value& precision) {
    MathScope scope;
    LmInt requested;
    try {
        requested = concrete_integer(precision, "approximate");
    } catch (const VmFault& error) {
        if (error.math_error() && error.math_error()->code == MathErrorCode::DomainError)
            fail(MathErrorCode::InvalidArgument, "approximate", "precision must be an integer");
        if (error.math_error() && error.math_error()->code == MathErrorCode::NumericalRange) {
            const auto positive = checked(lmcas::semantics::query(
                numeric_expression(precision), lmcas::semantics::Property::Positive,
                scope.context()), "approximate");
            if (numeric_verdict(positive, "approximate") == lmcas::semantics::Verdict::Disproven)
                fail(MathErrorCode::InvalidArgument, "approximate", "precision must be positive");
        }
        throw;
    }
    if (requested <= 0)
        fail(MathErrorCode::InvalidArgument, "approximate", "precision must be positive");
    return inherit_math_info(numeric_value(checked(lmcas::approximate(numeric_expression(value),
        requested, scope.context()), "approximate")), value, precision);
}

Value numeric_unary(const Opcode::Opcode opcode, const Value& value) {
    MathScope scope;
    if (arithmetic_opcode(opcode) != Opcode::INeg)
        fail(MathErrorCode::InternalError, "numeric", "invalid unary opcode");
    auto expression = checked(lmcas::negate(numeric_expression(value), scope.context()), "negate");
    return inherit_math_info(numeric_value(checked(lmcas::semantics::normalize(
        std::move(expression), scope.context()), "negate")), value);
}

Value numeric_binary(const Opcode::Opcode opcode, const Value& lhs, const Value& rhs) {
    MathScope scope;
    auto& context = scope.context();
    if (lhs.kind == ValueKind::MathError) (void)numeric_expression(lhs);
    if (rhs.kind == ValueKind::MathError) (void)numeric_expression(rhs);
    const auto op = arithmetic_opcode(opcode);
    const auto result = [&](lmcas::Outcome<lmcas::Expression> expression, const char* operation) {
        auto output = checked(std::move(expression), operation);
        if (op < Opcode::ICmpEq || op > Opcode::ICmpGe)
            output = checked(lmcas::semantics::normalize(std::move(output), context), operation);
        return inherit_math_info(numeric_value(std::move(output)), lhs, rhs);
    };
    if (op >= Opcode::ICmpEq && op <= Opcode::ICmpGe) {
        if (lhs.kind != ValueKind::Math && rhs.kind != ValueKind::Math) {
            if (lhs.kind == ValueKind::Bool && rhs.kind == ValueKind::Bool &&
                (op == Opcode::ICmpEq || op == Opcode::ICmpNe))
                return inherit_math_info(Value((lhs.bool_val == rhs.bool_val) == (op == Opcode::ICmpEq)), lhs, rhs);
            if (lhs.kind == ValueKind::Equivalence && rhs.kind == ValueKind::Equivalence &&
                (op == Opcode::ICmpEq || op == Opcode::ICmpNe))
                return Value((lhs.equivalence_val == rhs.equivalence_val) == (op == Opcode::ICmpEq));
            if (op == Opcode::ICmpEq) return Value(lhs == rhs);
            if (op == Opcode::ICmpNe) return Value(lhs != rhs);
            fail(MathErrorCode::DomainError, "compare", "ordered comparison requires numbers");
        }
        if (lhs.kind == ValueKind::Null || rhs.kind == ValueKind::Null) {
            if (op == Opcode::ICmpEq) return Value(false);
            if (op == Opcode::ICmpNe) return Value(true);
        }
        if ((op == Opcode::ICmpEq || op == Opcode::ICmpNe) &&
            lhs.kind == ValueKind::Math && rhs.kind == ValueKind::Math &&
            lhs.math_val.shape() && lhs.math_val.shape()->kind == lmcas::ShapeKind::Set &&
            rhs.math_val.shape() && rhs.math_val.shape()->kind == lmcas::ShapeKind::Set)
            return math_set_equal(lhs, rhs, op == Opcode::ICmpNe);
        lmcas::RelationOp relation;
        switch (op) {
        case Opcode::ICmpEq: relation = lmcas::RelationOp::Equal; break;
        case Opcode::ICmpNe: relation = lmcas::RelationOp::NotEqual; break;
        case Opcode::ICmpLt: relation = lmcas::RelationOp::Less; break;
        case Opcode::ICmpLe: relation = lmcas::RelationOp::LessEqual; break;
        case Opcode::ICmpGt: relation = lmcas::RelationOp::Greater; break;
        default: relation = lmcas::RelationOp::GreaterEqual; break;
        }
        return result(lmcas::relations::relation(relation,
            numeric_expression(lhs), numeric_expression(rhs), context), "compare");
    }
    if (op == Opcode::And || op == Opcode::Or) {
        if (lhs.kind == ValueKind::Bool && rhs.kind == ValueKind::Bool)
            return inherit_math_info(Value(op == Opcode::And ? lhs.bool_val && rhs.bool_val :
                                           lhs.bool_val || rhs.bool_val), lhs, rhs);
        auto a = logical_expression(lhs), b = logical_expression(rhs);
        return result(op == Opcode::And
            ? lmcas::relations::logical_and(std::move(a), std::move(b), context)
            : lmcas::relations::logical_or(std::move(a), std::move(b), context), "condition");
    }
    auto a = numeric_expression(lhs), b = numeric_expression(rhs);
    switch (op) {
    case Opcode::IAdd: return result(lmcas::add(std::move(a), std::move(b), context), "add");
    case Opcode::ISub: return result(lmcas::subtract(std::move(a), std::move(b), context), "subtract");
    case Opcode::IMul: return result(lmcas::multiply(std::move(a), std::move(b), context), "multiply");
    case Opcode::IDiv: return result(lmcas::divide(std::move(a), std::move(b), context), "divide");
    case Opcode::IPow: return result(lmcas::power(std::move(a), std::move(b), context), "power");
    case Opcode::IMod: return result(lmcas::remainder(std::move(a), std::move(b), context), "remainder");
    default: fail(MathErrorCode::InternalError, "numeric", "invalid binary opcode");
    }
}


Value symbolic_call(const Value& target, const Value* arguments_end, const size_t count) {
    MathScope scope;
    if (target.kind != ValueKind::Obj || !target.obj ||
        target.obj->get_kind() != ObjectKind::SymbolicFunction)
        fail(MathErrorCode::DomainError, "symbolic_call", "expected a symbolic function");
    const auto& function = static_cast<const SymbolicFunctionObj*>(target.obj)->function();
    if (count != function.arity() || (count && !arguments_end))
        fail(MathErrorCode::InvalidArgument, "symbolic_call", "argument count mismatch");
    std::vector<lmcas::Expression> arguments;
    arguments.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const auto& argument = arguments_end[-1 - static_cast<std::ptrdiff_t>(i)];
        require_numeric_constraint(argument, NumericConstraint::Complex);
        arguments.push_back(numeric_expression(argument));
    }
    return inherit_math_info(numeric_value(checked(lmcas::apply(function, std::move(arguments),
        scope.context()), "symbolic_call")), arguments_end, count);
}

}
