#include "value.hpp"

#include "adt.hpp"
#include "array.hpp"
#include "StringObj.hpp"
#include "math_error.hpp"
#include "literal.hpp"
#include "tuple.hpp"
#include "table.hpp"
#include "sparse.hpp"
#include "assumptions.hpp"
#include "rule.hpp"
#include "../numeric.hpp"
#include "code_module.hpp"
#include "../math_context.hpp"
#include "../math_set.hpp"
#include <lmcas/text.hpp>

#include <algorithm>
#include <functional>
#include <array>
#include <type_traits>

using namespace lmx::runtime;

Value::Value(const Value& other) noexcept
    : kind(other.kind), declared_type(other.declared_type), math_info(other.math_info) {
    if (is_object_value_kind(kind)) {
        obj = other.obj ? other.obj->get() : nullptr;
    } else {
        switch (kind) {
        case ValueKind::Null: c_ptr = nullptr; break;
        case ValueKind::Math: new (&math_val) lmcas::Expression(other.math_val); break;
        case ValueKind::Basis: new (&basis_val) lmcas::algebra::GroebnerBasis(other.basis_val); break;
        case ValueKind::Bool: bool_val = other.bool_val; break;
        case ValueKind::Equivalence: equivalence_val = other.equivalence_val; break;
        case ValueKind::LoopCounter: remaining_iterations = other.remaining_iterations; break;
        default: c_ptr = other.c_ptr; break;
        }
    }
}

Value::Value(Value&& other) noexcept
    : kind(other.kind), declared_type(std::move(other.declared_type)),
      math_info(std::move(other.math_info)) {
    if (is_object_value_kind(kind)) {
        obj = other.obj;
    } else {
        switch (kind) {
        case ValueKind::Null: c_ptr = nullptr; break;
        case ValueKind::Math:
            new (&math_val) lmcas::Expression(std::move(other.math_val));
            other.math_val.~Expression();
            break;
        case ValueKind::Basis:
            new (&basis_val) lmcas::algebra::GroebnerBasis(std::move(other.basis_val));
            other.basis_val.~GroebnerBasis();
            break;
        case ValueKind::Bool: bool_val = other.bool_val; break;
        case ValueKind::Equivalence: equivalence_val = other.equivalence_val; break;
        case ValueKind::LoopCounter: remaining_iterations = other.remaining_iterations; break;
        default: c_ptr = other.c_ptr; break;
        }
    }
    other.kind = ValueKind::Null;
    other.c_ptr = nullptr;
}

Value& Value::operator=(const Value& other) noexcept {
    return this == &other ? *this : replace_from(other);
}

Value& Value::operator=(Value&& other) noexcept {
    return this == &other ? *this : replace_from(std::move(other));
}

template<class Other>
LMX_INLINE Value& Value::replace_from(Other&& other) noexcept {
    constexpr bool moving = std::is_rvalue_reference_v<Other&&>;
    const auto incoming_kind = other.kind;
    auto incoming_type = std::forward_like<Other>(other.declared_type);
    auto incoming_info = std::forward_like<Other>(other.math_info);
    const auto replace = [&] {
        if constexpr (moving) {
            if (incoming_kind == ValueKind::Math) other.math_val.~Expression();
            else if (incoming_kind == ValueKind::Basis) other.basis_val.~GroebnerBasis();
            other.kind = ValueKind::Null;
            other.c_ptr = nullptr;
        }
        this->~Value();
        new (this) Value();
        declared_type = std::move(incoming_type);
        math_info = std::move(incoming_info);
        kind = incoming_kind;
    };
    // Capture the active payload before releasing an object that may own other.
    if (is_object_value_kind(incoming_kind)) {
        auto* incoming = other.obj;
        if constexpr (!moving)
            if (incoming) incoming = incoming->get();
        replace();
        obj = incoming;
    } else {
        switch (incoming_kind) {
        case ValueKind::Math: {
            auto incoming = std::forward_like<Other>(other.math_val);
            replace();
            new (&math_val) lmcas::Expression(std::move(incoming));
            break;
        }
        case ValueKind::Basis: {
            auto incoming = std::forward_like<Other>(other.basis_val);
            replace();
            new (&basis_val) lmcas::algebra::GroebnerBasis(std::move(incoming));
            break;
        }
        case ValueKind::Bool: {
            const auto incoming = other.bool_val;
            replace();
            bool_val = incoming;
            break;
        }
        case ValueKind::Equivalence: {
            const auto incoming = other.equivalence_val;
            replace();
            equivalence_val = incoming;
            break;
        }
        case ValueKind::LoopCounter: {
            const auto incoming = other.remaining_iterations;
            replace();
            remaining_iterations = incoming;
            break;
        }
        default: {
            auto* incoming = other.c_ptr;
            replace();
            c_ptr = incoming;
            break;
        }
        }
    }
    return *this;
}

Value::~Value() noexcept {
    if (kind == ValueKind::Math) math_val.~Expression();
    else if (kind == ValueKind::Basis) basis_val.~GroebnerBasis();
    else if (is_object_value_kind(kind) && obj) obj->release();
}


Value::Value(lmcas::algebra::GroebnerBasis value) {
    if (!value) throw VmFault(MathError{MathErrorCode::InvalidArgument, "basis", "empty basis handle"});
    new (&basis_val) lmcas::algebra::GroebnerBasis(std::move(value));
    kind = ValueKind::Basis;
}

const lmcas::algebra::GroebnerBasis& Value::as_basis() const {
    if (kind != ValueKind::Basis)
        throw VmFault(MathError{MathErrorCode::DomainError, "basis", "expected a Groebner basis"});
    return basis_val;
}

Value::Value(const LmInt value) {
    MathScope scope;
    auto result = lmcas::integer(value, scope.context());
    if (!result) throw VmFault(math_error(result.error(), "integer"));
    new (&math_val) lmcas::Expression(std::move(result).value());
    kind = ValueKind::Math;
}

Value::Value(const double value) {
    MathScope scope;
    auto result = lmcas::import_binary64(value, scope.context());
    if (!result) throw VmFault(math_error(result.error(), "import_binary64"));
    new (&math_val) lmcas::Expression(std::move(result).value());
    kind = ValueKind::Math;
}

Value::Value(const int numerator, const int denominator) {
    MathScope scope;
    auto n = lmcas::integer(numerator, scope.context());
    if (!n) throw VmFault(math_error(n.error(), "rational"));
    auto d = lmcas::integer(denominator, scope.context());
    if (!d) throw VmFault(math_error(d.error(), "rational"));
    auto result = lmcas::rational(std::move(n).value(), std::move(d).value(), scope.context());
    if (!result) throw VmFault(math_error(result.error(), "rational"));
    new (&math_val) lmcas::Expression(std::move(result).value());
    kind = ValueKind::Math;
}


void lmx::runtime::store_array_path(
    Value& root, const Value* indices_end, const size_t count,
    Value&& replacement) {
    if (count == 0) {
        VM_ERROR(RuntimeErrorType::Runtime, "array path must not be empty");
    }
    MathScope scope;
    std::array<LmInt, 8> local_indices;
    std::unique_ptr<LmInt[]> allocated_indices;
    if (count > local_indices.size()) allocated_indices.reset(new LmInt[count]);
    LmInt* indices = allocated_indices ? allocated_indices.get() : local_indices.data();
    const Value* slot = &root;
    for (size_t depth = 0; depth < count; ++depth) {
        if (!is_object_value_kind(slot->kind) || !slot->obj)
            VM_ERROR(RuntimeErrorType::Runtime, "indexed path requires an array or table");
        const Value& index = indices_end[-1 - static_cast<std::ptrdiff_t>(depth)];
        if (slot->obj->get_kind() == ObjectKind::Array) {
            indices[depth] = concrete_integer(index, "array index");
            slot = &static_cast<const ArrayObj*>(slot->obj)->at(indices[depth]);
        } else if (slot->obj->get_kind() == ObjectKind::Table) {
            if (index.kind != ValueKind::Obj || !index.obj ||
                index.obj->get_kind() != ObjectKind::String)
                throw VmFault(MathError{MathErrorCode::DomainError, "table index", "expected text key"});
            const auto* table = static_cast<const TableObj*>(slot->obj);
            const auto position = table->find_index(static_cast<const StringObj*>(index.obj)->value());
            if (position == table->entries_.size())
                throw VmFault(MathError{MathErrorCode::IndexOutOfBounds, "table index", "unknown table key"});
            indices[depth] = static_cast<LmInt>(position);
            slot = &table->entries_[position].second;
        } else {
            VM_ERROR(RuntimeErrorType::Runtime, "indexed path requires an array or table");
        }
    }

    const auto store = [&](auto&& self, Value& value, const size_t depth) -> void {
        const bool is_table = value.obj->get_kind() == ObjectKind::Table;
        if (value.obj->get_rc() != 1) {
            Object* cloned = is_table
                ? static_cast<Object*>(static_cast<TableObj*>(value.obj)->clone())
                : static_cast<Object*>(static_cast<ArrayObj*>(value.obj)->clone());
            Value copy(cloned, value.kind);
            copy.declared_type = value.declared_type;
            copy.math_info = value.math_info;
            self(self, copy, depth);
            value = std::move(copy);
            return;
        }
        Value& child = is_table
            ? static_cast<TableObj*>(value.obj)->entries_[static_cast<size_t>(indices[depth])].second
            : static_cast<ArrayObj*>(value.obj)->writable_at(indices[depth]);
        if (depth + 1 == count) {
            child = std::move(replacement);
        } else {
            self(self, child, depth + 1);
        }
    };
    store(store, root, 0);
}

bool Value::operator==(const Value &other) const {
    if (kind != other.kind || !same_conditions(*this, other)) return false;
    switch (kind) {
    case ValueKind::Function:
    case ValueKind::NativeFunction: return c_ptr == other.c_ptr;
    case ValueKind::Null: return true;
    case ValueKind::LoopCounter: return remaining_iterations == other.remaining_iterations;
    case ValueKind::C_Ptr: return c_ptr == other.c_ptr;
    case ValueKind::Obj:
    case ValueKind::MathError:
    case ValueKind::Tuple:
    case ValueKind::Set:
    case ValueKind::Table:
    case ValueKind::Random:
    case ValueKind::Sparse:
    case ValueKind::Assumptions:
    case ValueKind::Rule:
        if (obj == other.obj) return true;
        if (obj && other.obj && kind == ValueKind::Tuple) {
            const auto size = [](const Object* item) -> size_t {
                if (item->get_kind() == ObjectKind::Tuple)
                    return static_cast<const TupleObj*>(item)->size();
                return static_cast<const LiteralObj*>(item)->elements().size();
            };
            const auto at = [](const Object* item, const size_t i) -> const Value& {
                if (item->get_kind() == ObjectKind::Tuple)
                    return static_cast<const TupleObj*>(item)->get(i);
                return static_cast<const LiteralObj*>(item)->elements()[i];
            };
            const auto count = size(obj);
            if (count != size(other.obj)) return false;
            for (size_t i = 0; i < count; ++i)
                if (at(obj, i) != at(other.obj, i)) return false;
            return true;
        }
        if (!obj || !other.obj || obj->get_kind() != other.obj->get_kind()) return false;
        if (obj->get_kind() == ObjectKind::Array) {
            return static_cast<const ArrayObj*>(obj)->values() ==
                   static_cast<const ArrayObj*>(other.obj)->values();
        }
        if (obj->get_kind() == ObjectKind::SymbolicFunction) {
            const auto& lhs = *static_cast<const SymbolicFunctionObj*>(obj);
            const auto& rhs = *static_cast<const SymbolicFunctionObj*>(other.obj);
            return lmcas::same_structure(lhs.function(), rhs.function());
        }
        if (obj->get_kind() == ObjectKind::Rule)
            return lmcas::same_structure(static_cast<const RuleObj*>(obj)->rule(),
                                         static_cast<const RuleObj*>(other.obj)->rule());
        if (obj->get_kind() == ObjectKind::Adt) {
            return reinterpret_cast<const AdtObj*>(obj)->equals(*reinterpret_cast<const AdtObj*>(other.obj));
        }
        if (obj->get_kind() == ObjectKind::String) {
            return reinterpret_cast<const StringObj*>(obj)->equals(other.obj);
        }
        if (obj->get_kind() == ObjectKind::Literal) {
            return reinterpret_cast<const LiteralObj*>(obj)->equals(
                *reinterpret_cast<const LiteralObj*>(other.obj));
        }
        if (obj->get_kind() == ObjectKind::MathError) {
            return static_cast<const MathErrorObj*>(obj)->equals(
                *static_cast<const MathErrorObj*>(other.obj));
        }
        if (obj->get_kind() == ObjectKind::Tuple) {
            return reinterpret_cast<const TupleObj*>(obj)->equals(
                *reinterpret_cast<const TupleObj*>(other.obj));
        }
        if (obj->get_kind() == ObjectKind::Table) {
            return reinterpret_cast<const TableObj*>(obj)->equals(
                *reinterpret_cast<const TableObj*>(other.obj));
        }
        if (obj->get_kind() == ObjectKind::Sparse) {
            return reinterpret_cast<const SparseMatrixObj*>(obj)->equals(
                *reinterpret_cast<const SparseMatrixObj*>(other.obj));
        }
        if (obj->get_kind() == ObjectKind::Assumptions) {
            return reinterpret_cast<const AssumptionsObj*>(obj)->equals(
                *reinterpret_cast<const AssumptionsObj*>(other.obj));
        }
        return false;
    case ValueKind::Math:
        return lmcas::same_structure(math_val, other.math_val) && same_solution_structure(*this, other);
    case ValueKind::Basis: {
        const auto same = [](const auto& a, const auto& b) { return lmcas::same_structure(a, b); };
        return basis_val.order() == other.basis_val.order() &&
            std::ranges::equal(basis_val.variables(), other.basis_val.variables(), same) &&
            std::ranges::equal(basis_val.polynomials(), other.basis_val.polynomials(), same);
    }
    case ValueKind::Bool: return bool_val == other.bool_val;
    case ValueKind::Equivalence: return equivalence_val == other.equivalence_val;
    case ValueKind::C_VaList:
    case ValueKind::C_ValueRef:
    case ValueKind::C_TextObj: return c_ptr == other.c_ptr;
    }
    return false;
}

std::size_t Value::hash() const {
    switch (kind) {
    case ValueKind::Function:
    case ValueKind::NativeFunction: return std::hash<void*>{}(c_ptr);
    case ValueKind::Null: return 0;
    case ValueKind::LoopCounter: return std::hash<LmInt>{}(remaining_iterations);
    case ValueKind::C_Ptr: return std::hash<void*>{}(c_ptr);
    case ValueKind::Math:
    case ValueKind::Basis: {
        auto seed = kind == ValueKind::Math ? lmcas::structural_hash(math_val) :
            static_cast<uint64_t>(basis_val.order());
        const auto combine = [&](uint64_t hash) {
            seed ^= hash + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
        };
        if (kind == ValueKind::Basis) {
            combine(basis_val.variables().size());
            for (const auto& variable : basis_val.variables()) combine(lmcas::structural_hash(variable));
            for (const auto& polynomial : basis_val.polynomials()) combine(lmcas::structural_hash(polynomial));
        }
        if (math_info)
            for (const auto& condition : math_info->conditions)
                combine(lmcas::semantics::structural_hash(condition));
        return seed;
    }
    case ValueKind::Bool: return std::hash<bool>{}(bool_val);
    case ValueKind::Equivalence: return std::hash<unsigned>{}(static_cast<unsigned>(equivalence_val));
    case ValueKind::Obj:
    case ValueKind::MathError:
    case ValueKind::Tuple:
    case ValueKind::Set:
    case ValueKind::Table:
    case ValueKind::Random:
    case ValueKind::Sparse:
    case ValueKind::Assumptions:
    case ValueKind::Rule:
        if (!obj) return 0;
        switch (obj->get_kind()) {
        case ObjectKind::SymbolicFunction: {
            const auto& function = *static_cast<const SymbolicFunctionObj*>(obj);
            return lmcas::structural_hash(function.function());
        }
        case ObjectKind::Rule:
            return lmcas::structural_hash(static_cast<const RuleObj*>(obj)->rule());
        case ObjectKind::Array: {
            std::size_t seed = 0;
            for (const auto& value : static_cast<const ArrayObj*>(obj)->values())
                seed ^= value.hash() + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
            return seed;
        }
        case ObjectKind::String:
            return reinterpret_cast<const StringObj*>(obj)->hash();
        case ObjectKind::Literal:
            return reinterpret_cast<const LiteralObj*>(obj)->hash();
        case ObjectKind::Adt:
            return reinterpret_cast<const AdtObj*>(obj)->hash();
        case ObjectKind::MathError:
            return static_cast<const MathErrorObj*>(obj)->hash();
        case ObjectKind::Tuple:
            return reinterpret_cast<const TupleObj*>(obj)->hash();
        case ObjectKind::Table:
            return reinterpret_cast<const TableObj*>(obj)->hash();
        case ObjectKind::Sparse:
            return reinterpret_cast<const SparseMatrixObj*>(obj)->hash();
        case ObjectKind::Assumptions:
            return reinterpret_cast<const AssumptionsObj*>(obj)->hash();
        default:
            return std::hash<const Object*>{}(obj);
        }
    case ValueKind::C_VaList:
    case ValueKind::C_ValueRef:
    case ValueKind::C_TextObj:
        return std::hash<void*>{}(c_ptr);
    }
    return 0;
}

namespace lmx::runtime {

lmcas::semantics::Property condition_property(std::string_view name, const char* operation) {
    const auto parsed = lmcas::semantics::property_from_name(name);
    if (!parsed)
        throw VmFault({MathErrorCode::InvalidArgument, operation, "unknown assumption property"});
    return *parsed;
}

const char* condition_constructor(const lmcas::semantics::Condition& condition, const char* operation) {
    const auto shape = condition.subject.shape();
    if (!shape)
        throw VmFault({MathErrorCode::Inconclusive, operation, "condition subject shape is unresolved"});
    if (condition.scope) {
        if (shape->kind != lmcas::ShapeKind::Scalar ||
            condition.scope->variable.kind() != lmcas::ExpressionKind::Symbol ||
            condition.scope->interval.kind() != lmcas::ExpressionKind::Interval)
            throw VmFault({MathErrorCode::InvalidArgument, operation, "invalid functional condition scope"});
        return "ScopedCondition";
    }
    switch (shape->kind) {
    case lmcas::ShapeKind::Scalar:
    case lmcas::ShapeKind::Proposition: return "Condition";
    case lmcas::ShapeKind::Vector: return "VectorCondition";
    case lmcas::ShapeKind::Matrix: return "MatrixCondition";
    case lmcas::ShapeKind::Set: return condition.subject.kind() == lmcas::ExpressionKind::Interval
        ? "IntervalCondition" : "SetCondition";
    case lmcas::ShapeKind::Tensor: return "TensorCondition";
    }
    throw VmFault({MathErrorCode::InvalidArgument, operation, "invalid condition subject"});
}

lmcas::semantics::Condition as_condition(const Value& value, const char* operation) {
    if (value.kind != ValueKind::Obj || !value.obj || value.obj->get_kind() != ObjectKind::Adt)
        throw VmFault({MathErrorCode::InvalidArgument, operation, "expected mathematical condition"});
    const auto* object = static_cast<const AdtObj*>(value.obj);
    const auto& fields = object->fields();
    const bool scoped = object->constructor() == "ScopedCondition";
    if (object->type_name() != "std.cas.conditions::Condition" ||
        fields.size() != (scoped ? 5 : 3) ||
        fields[1].kind != ValueKind::Obj || !fields[1].obj ||
        fields[1].obj->get_kind() != ObjectKind::String || fields[2].kind != ValueKind::Bool)
        throw VmFault({MathErrorCode::InvalidArgument, operation, "invalid mathematical condition fields"});
    const auto* name = static_cast<const StringObj*>(fields[1].obj);
    lmcas::semantics::Condition result{
        numeric_expression(fields[0]), condition_property(name->value(), operation), condition_value(fields[2])};
    if (scoped)
        result.scope = lmcas::semantics::FunctionalScope{
            numeric_expression(fields[3]), numeric_expression(fields[4])};
    if (object->constructor() != condition_constructor(result, operation))
        throw VmFault({MathErrorCode::InvalidArgument, operation, "condition subject shape mismatch"});
    return result;
}

bool same_conditions(const Value& lhs, const Value& rhs) {
    if (lhs.math_info == rhs.math_info) return true;
    if (!lhs.math_info) return rhs.math_info->conditions.empty();
    if (!rhs.math_info) return lhs.math_info->conditions.empty();
    return std::ranges::equal(lhs.math_info->conditions, rhs.math_info->conditions,
        [](const auto& a, const auto& b) { return lmcas::semantics::same_structure(a, b); });
}

void collect_conditions(const Value& input, std::vector<lmcas::semantics::Condition>& conditions) {
    if (input.math_info) {
        for (const auto& condition : input.math_info->conditions)
            if (std::ranges::none_of(conditions, [&](const auto& item) {
                    return lmcas::semantics::same_structure(item, condition);
                }))
                conditions.push_back(condition);
    }
    if (input.kind == ValueKind::Obj && input.obj && input.obj->get_kind() == ObjectKind::Array) {
        for (const auto& item : static_cast<const ArrayObj*>(input.obj)->values())
            collect_conditions(item, conditions);
    } else if (input.kind == ValueKind::Tuple && input.obj) {
        if (input.obj->get_kind() == ObjectKind::Tuple) {
            for (const auto& item : static_cast<const TupleObj*>(input.obj)->values())
                collect_conditions(item, conditions);
        } else {
            for (const auto& item : static_cast<const LiteralObj*>(input.obj)->elements())
                collect_conditions(item, conditions);
        }
    }
}

namespace {
void merge_conditions(Value& value, const std::vector<lmcas::semantics::Condition>& conditions,
                      const bool unevaluated) {
    const auto& current = value.math_info;
    const auto contains = [](const MathInfo& info, const auto& condition) {
        return std::ranges::any_of(info.conditions, [&](const auto& existing) {
            return lmcas::semantics::same_structure(existing, condition);
        });
    };
    auto first = conditions.begin();
    if (current)
        while (first != conditions.end() && contains(*current, *first)) ++first;
    if (first == conditions.end() && (!unevaluated || (current && current->unevaluated)))
        return;
    auto info = std::make_shared<MathInfo>();
    info->conditions.reserve((current ? current->conditions.size() : 0) +
        static_cast<size_t>(conditions.end() - first));
    if (current) *info = *current;
    info->unevaluated |= unevaluated;
    for (; first != conditions.end(); ++first) {
        if (!contains(*info, *first)) info->conditions.push_back(*first);
    }
    value.math_info = std::move(info);
}

void inherit(Value& value, const Value& input) {
    const auto& info = input.math_info;
    if (!info || info == value.math_info) return;
    // An operation inherits its operands' premises, not their ODE or set representation.
    const bool held = info->unevaluated && value.kind == ValueKind::Math &&
        value.math_val.kind() != lmcas::ExpressionKind::Number &&
        value.math_val.kind() != lmcas::ExpressionKind::Symbol &&
        (value.math_val.has_pending_operation() || input.kind != ValueKind::Math ||
         !input.math_val.has_pending_operation());
    if (!value.math_info && !info->source && !info->solutions && held == info->unevaluated)
        value.math_info = info;
    else
        merge_conditions(value, info->conditions, held);
}
}

Value with_conditions(Value value, const std::vector<lmcas::semantics::Condition>& conditions,
                      const bool unevaluated) {
    merge_conditions(value, conditions, unevaluated);
    return value;
}

Value inherit_math_info(Value value, const Value& input) {
    inherit(value, input);
    return value;
}

Value inherit_math_info(Value value, const Value& lhs, const Value& rhs) {
    inherit(value, lhs);
    inherit(value, rhs);
    return value;
}

Value inherit_math_info(Value value, const Value* args_end, const size_t argc,
                        const ConditionPolicy policy) {
    if (!argc || policy == ConditionPolicy::Consume || value.kind == ValueKind::Null ||
        value.kind == ValueKind::Bool || value.kind == ValueKind::Assumptions ||
        (value.kind == ValueKind::Obj && value.obj && value.obj->get_kind() == ObjectKind::String))
        return value;
    const bool aggregate = policy == ConditionPolicy::Aggregate ||
        (policy != ConditionPolicy::Elementwise && (value.kind == ValueKind::Math ||
         value.kind == ValueKind::Basis || value.kind == ValueKind::Sparse));
    if (value.kind == ValueKind::Math && value.math_val.has_pending_operation() &&
        !(value.math_info && value.math_info->solutions))
        merge_conditions(value, {}, true);
    for (size_t i = 0; i < argc; ++i) {
        if ((i == 0 && (policy == ConditionPolicy::Substitute || policy == ConditionPolicy::BindBoth)) ||
            (i == 1 && (policy == ConditionPolicy::BindSecond || policy == ConditionPolicy::BindBoth)))
            continue;
        const auto& input = args_end[-1 - static_cast<std::ptrdiff_t>(i)];
        if (policy == ConditionPolicy::Operand) {
            inherit(value, input);
            continue;
        }
        if (input.math_info) merge_conditions(value, input.math_info->conditions, false);
        if (aggregate && (input.kind == ValueKind::Tuple ||
            (input.kind == ValueKind::Obj && input.obj && input.obj->get_kind() == ObjectKind::Array))) {
            std::vector<lmcas::semantics::Condition> conditions;
            collect_conditions(input, conditions);
            merge_conditions(value, conditions, false);
        }
    }
    return value;
}

Value Value::operator+(const Value& other) const { return numeric_binary(Opcode::IAdd, *this, other); }
Value Value::operator-(const Value& other) const { return numeric_binary(Opcode::ISub, *this, other); }
Value Value::operator*(const Value& other) const { return numeric_binary(Opcode::IMul, *this, other); }
Value Value::operator/(const Value& other) const { return numeric_binary(Opcode::IDiv, *this, other); }
Value Value::operator%(const Value& other) const { return numeric_binary(Opcode::IMod, *this, other); }
Value Value::operator-() const { return numeric_unary(Opcode::INeg, *this); }
Value& Value::operator+=(const Value& other) { return *this = *this + other; }
Value& Value::operator-=(const Value& other) { return *this = *this - other; }
Value& Value::operator*=(const Value& other) { return *this = *this * other; }
Value& Value::operator/=(const Value& other) { return *this = *this / other; }
Value& Value::operator%=(const Value& other) { return *this = *this % other; }
bool Value::operator<(const Value& other) const { return condition_value(numeric_binary(Opcode::ICmpLt, *this, other)); }
bool Value::operator<=(const Value& other) const { return condition_value(numeric_binary(Opcode::ICmpLe, *this, other)); }
bool Value::operator>(const Value& other) const { return condition_value(numeric_binary(Opcode::ICmpGt, *this, other)); }
bool Value::operator>=(const Value& other) const { return condition_value(numeric_binary(Opcode::ICmpGe, *this, other)); }
bool Value::operator!() const { return !condition_value(*this); }
Value::operator bool() const { return condition_value(*this); }

std::string Value::to_string() const {
    switch (kind) {
    case ValueKind::Bool: return bool_val ? "true" : "false";
    case ValueKind::NativeFunction: return "native_function";
    case ValueKind::LoopCounter: return "LoopCounter";
    case ValueKind::Equivalence:
        switch (equivalence_val) {
        case lmcas::semantics::Verdict::Proven: return "Equivalent";
        case lmcas::semantics::Verdict::Disproven: return "Different";
        case lmcas::semantics::Verdict::Undetermined: return "Unknown";
        }
        return {};
    case ValueKind::Math: {
        MathScope scope;
        auto result = lmcas::display(math_val, scope.context());
        if (!result) throw VmFault(math_error(result.error(), "display"));
        return std::move(result).value();
    }
    case ValueKind::Basis: {
        using lmcas::algebra::MonomialOrder;
        MathScope scope;
        std::string out = "basis(";
        switch (basis_val.order()) {
        case MonomialOrder::Lex: out += "Lex"; break;
        case MonomialOrder::GradedLex: out += "GradedLex"; break;
        case MonomialOrder::GradedReverseLex: out += "GradedReverseLex"; break;
        }
        const auto append = [&](const auto& expressions) {
            out += ", [";
            for (size_t i = 0; i < expressions.size(); ++i) {
                if (i) out += ", ";
                auto result = lmcas::display(expressions[i], scope.context());
                if (!result) throw VmFault(math_error(result.error(), "display"));
                out += result.value();
            }
            out += ']';
        };
        append(basis_val.variables());
        append(basis_val.polynomials());
        out += ')';
        return out;
    }
    case ValueKind::Obj: return Object::to_string(obj);
    case ValueKind::MathError: return Object::to_string(obj);
    case ValueKind::Tuple: return Object::to_string(obj);
    case ValueKind::Set: return Object::to_string(obj);
    case ValueKind::Table: return Object::to_string(obj);
    case ValueKind::Random: return Object::to_string(obj);
    case ValueKind::Sparse: return Object::to_string(obj);
    case ValueKind::Assumptions: return Object::to_string(obj);
    case ValueKind::Rule: return Object::to_string(obj);
    case ValueKind::Function: return "Function";
    case ValueKind::C_Ptr: return "RawPtr";
    case ValueKind::Null: return "Null";
    case ValueKind::C_VaList: return "VaList";
    case ValueKind::C_ValueRef: return "ValueRef";
    case ValueKind::C_TextObj: return "TextObj";
    }

    return {};
}

}
