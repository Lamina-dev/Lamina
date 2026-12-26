#include "../runtime/object/literal.hpp"
#include "../runtime/object/array.hpp"
#include "../runtime/object/tuple.hpp"
#include "../runtime/object/table.hpp"
#include "../runtime/object/sparse.hpp"
#include "../runtime/object/assumptions.hpp"
#include "../runtime/object/code_module.hpp"
#include "../runtime/math_context.hpp"
#include "../runtime/native_format.hpp"
#include <lmcas/text.hpp>
#include <lmcas/functions.hpp>
#include <lmcas/tensor.hpp>
#include <lmcas/quantity.hpp>
#include <lmcas/modular.hpp>
#include "../runtime/object/value.hpp"
#include "allocation_probe.hpp"
#include "../runtime/numeric.hpp"
#include "../runtime/object/math_error.hpp"
#include "../runtime/object/StringObj.hpp"
#include <bit>

#include <exception>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <iostream>
#include <vector>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <algorithm>
#include <type_traits>
#include <utility>

using lmx::runtime::LiteralObj;
using lmx::runtime::ArrayObj;
using lmx::runtime::Object;
using lmx::runtime::TupleObj;
using lmx::runtime::Value;
using lmx::runtime::ValueKind;
using lmx::runtime::TableObj;
using lmx::runtime::SparseMatrixObj;
using lmx::runtime::AssumptionsObj;
using lmx::runtime::store_array_path;
using lmx::runtime::VmFault;
using lmx::runtime::RuntimeErrorType;
using lmx::test::AllocationProbeScope;
using lmx::runtime::math_context;
using lmx::runtime::concrete_integer;

template<class T>
T take(lmcas::Outcome<T> result) {
    if (!result) throw VmFault(lmx::runtime::math_error(result.error(), "test"));
    return std::move(result).value();
}

Value parsed(std::string_view text) {
    return Value(take(lmcas::parse(text, math_context())));
}

Value approximate(std::string_view text, LmInt precision) {
    return lmx::runtime::numeric_approximate(parsed(text), Value(precision));
}

namespace {
bool require(const bool condition, const char* message) {
    if (condition) return true;
    std::cerr << message << '\n';
    return false;
}

template <typename Error, typename Operation>
bool require_throws(Operation&& operation, const char* message) {
    try {
        operation();
    } catch (const Error&) {
        return true;
    } catch (...) {
    }
    std::cerr << message << '\n';
    return false;
}
}

Value make_array(std::initializer_list<Value> values) {
    Value result(new ArrayObj());
    for (const auto& value : values)
        static_cast<ArrayObj*>(result.obj)->append(value);
    return result;
}

const ArrayObj& array_value(const Value& value) {
    return *static_cast<const ArrayObj*>(value.obj);
}

bool array_copy_values() {
    static_assert(std::is_same_v<
        decltype(std::declval<ArrayObj&>().at(0)), const Value&>);
    static_assert(std::is_same_v<
        decltype(std::declval<TupleObj&>().get(0)), const Value&>);
    static_assert(std::is_same_v<
        decltype(std::declval<TupleObj&>()[0]), const Value&>);
    Value source = make_array({Value(LmInt{1}), Value(LmInt{2})});
    Value snapshot = source;
    Value clone(array_value(source).clone());
    if (!require(clone.obj->get_rc() == 1 && source.obj->get_rc() == 2,
                 "array clones must start with a fresh reference count"))
        return false;
    clone = Value{};
    const Value indices[] = {Value(LmInt{-1})};
    store_array_path(source, indices + 1, 1, Value(LmInt{9}));
    if (!require(source.obj != snapshot.obj &&
                     array_value(source).at(1) == Value(LmInt{9}) &&
                     array_value(snapshot).at(-1) == Value(LmInt{2}) &&
                     source.obj->get_rc() == 1 && snapshot.obj->get_rc() == 1,
                 "array path writes must detach aliases and retain negative indices"))
        return false;
    const auto modify = [&](Value argument) {
        store_array_path(argument, indices + 1, 1, Value(LmInt{7}));
        return argument;
    };
    Value returned = modify(source);
    if (!require(array_value(source).at(1) == Value(LmInt{9}) &&
                     array_value(returned).at(1) == Value(LmInt{7}),
                 "parameter copies and returned arrays must preserve source values"))
        return false;
    source = Value{};
    return require(array_value(snapshot).at(1) == Value(LmInt{2}) &&
                       array_value(returned).at(1) == Value(LmInt{7}),
                   "array snapshots and return values must outlive the source binding");
}

bool nested_array_values() {
    Value child = make_array({Value(LmInt{1}), Value(LmInt{2})});
    Value source = make_array({child, child});
    Value snapshot = source;
    const Value indices[] = {Value(LmInt{-1}), Value(LmInt{0})};
    store_array_path(source, indices + 2, 2, Value(LmInt{9}));
    const auto& changed = array_value(source).at(0);
    return require(source.obj != snapshot.obj &&
                       changed.obj != child.obj &&
                       array_value(changed).at(1) == Value(LmInt{9}) &&
                       array_value(source).at(1).obj == child.obj &&
                       array_value(array_value(source).at(1)).at(1) == Value(LmInt{2}) &&
                       array_value(snapshot).at(0).obj == child.obj &&
                       array_value(child).at(1) == Value(LmInt{2}),
                   "nested writes must detach only the chosen path and preserve repeated children");
}

bool array_snapshot_values() {
    Value source = make_array({Value(LmInt{1})});
    Value tuple(new TupleObj(1), ValueKind::Tuple);
    static_cast<TupleObj*>(tuple.obj)->set(0, source);
    Value literal_tuple(new LiteralObj(
        LiteralObj::Kind::Tuple, std::vector<Value>{source}), ValueKind::Tuple);
    Value set(new LiteralObj(
        LiteralObj::Kind::Set, std::vector<Value>{source}), ValueKind::Set);
    const Value indices[] = {Value(LmInt{0})};
    store_array_path(source, indices + 1, 1, Value(LmInt{9}));
    const Value& tuple_child = static_cast<const TupleObj*>(tuple.obj)->get(0);
    const auto& literal_child =
        static_cast<const LiteralObj*>(literal_tuple.obj)->elements()[0];
    const auto& set_child =
        static_cast<const LiteralObj*>(set.obj)->elements()[0];
    if (!require(array_value(source).at(0) == Value(LmInt{9}) &&
                     array_value(tuple_child).at(0) == Value(LmInt{1}) &&
                     array_value(literal_child).at(0) == Value(LmInt{1}) &&
                     array_value(set_child).at(0) == Value(LmInt{1}),
                 "tuple and set captures must keep array snapshots"))
        return false;
    Value extracted = tuple_child;
    tuple = Value{};
    store_array_path(extracted, indices + 1, 1, Value(LmInt{7}));
    return require(array_value(extracted).at(0) == Value(LmInt{7}) &&
                       array_value(set_child).at(0) == Value(LmInt{1}),
                   "extracted container values must outlive their owner without mutating snapshots");
}

bool value_assignment_aliases() {
    for (const bool move : {false, true}) {
        auto* element = new Value[1]{Value(LmInt{7})};
        auto* field = new Value[1]{
            Value(new TupleObj(element, 1), ValueKind::Tuple)};
        Value owner(new TupleObj(field, 1), ValueKind::Tuple);
        if (move) owner = std::move(*field);
        else owner = *field;
        if (!require(owner.kind == ValueKind::Tuple && owner.obj->get_rc() == 1 &&
                         static_cast<const TupleObj*>(owner.obj)->get(0) == Value(LmInt{7}),
                     "assignment from an owned child must retain its object and subtype"))
            return false;

        Value& alias = owner;
        owner = alias;
        owner = std::move(alias);
        if (!require(owner.kind == ValueKind::Tuple && owner.obj->get_rc() == 1,
                     "self assignment must preserve object ownership"))
            return false;

        if (move) owner = std::move(*element);
        else owner = *element;
        owner = alias;
        owner = std::move(alias);
        if (!require(owner.kind == ValueKind::Math && owner == Value(LmInt{7}),
                     "assignment from an owned child and self assignment must retain mathematics"))
            return false;
    }
    return true;
}

bool array_path_errors() {
    const Value paths[][2] = {
        {Value(LmInt{2}), Value(LmInt{0})},
        {Value(std::numeric_limits<LmInt>::min()), Value(LmInt{0})},
        {Value(false), Value(LmInt{0})},
        {Value(LmInt{0}), Value(LmInt{1})},
        {Value(LmInt{0}), Value(LmInt{2})},
    };
    for (std::size_t test = 0; test < std::size(paths); ++test) {
        Value child = make_array({Value(LmInt{1})});
        Value tuple(new TupleObj(1), ValueKind::Tuple);
        static_cast<TupleObj*>(tuple.obj)->set(0, child);
        Value source = make_array({child, Value(LmInt{3}), tuple});
        Object* const root = source.obj;
        Value replacement(new TupleObj(0), ValueKind::Tuple);
        bool caught = false;
        try {
            store_array_path(source, paths[test] + 2, 2,
                             std::move(replacement));
        } catch (const VmFault& fault) {
            caught = fault.type() == (test < 2
                ? RuntimeErrorType::IndexOutOfRange : RuntimeErrorType::Runtime);
        }
        if (!require(caught && source.obj == root &&
                         array_value(source).at(0).obj == child.obj &&
                         array_value(child).at(0) == Value(LmInt{1}) &&
                         replacement.kind == ValueKind::Tuple &&
                         child.obj->get_rc() == 3,
                     "invalid array paths must preserve the root, references, and replacement"))
            return false;
    }
    Value source = make_array({Value(LmInt{1})});
    Value scalar(LmInt{1});
    const Value index[] = {Value(LmInt{0})};
    return require_throws<VmFault>(
               [&] { store_array_path(source, index + 1, 0, Value{}); },
               "empty array paths must be rejected") &&
           require_throws<VmFault>(
               [&] { store_array_path(scalar, index + 1, 1, Value{}); },
               "array paths must reject non-array roots");
}

bool unique_array_allocation_probe() {
    Value source = make_array({make_array({make_array({Value(LmInt{1})})})});
    const Value indices[] = {Value(LmInt{0}), Value(LmInt{0}), Value(LmInt{0})};
    Object* const root = source.obj;
    const Object* const middle = array_value(source).at(0).obj;
    const Object* const leaf = array_value(array_value(source).at(0)).at(0).obj;
    Value replacement(LmInt{9});
    std::size_t count = 0;
    {
        const AllocationProbeScope probe;
        store_array_path(source, indices + 3, 3, std::move(replacement));
        count = probe.count();
    }
    return require(count == 0 && source.obj == root &&
                       array_value(source).at(0).obj == middle &&
                       array_value(array_value(source).at(0)).at(0).obj == leaf &&
                       array_value(array_value(array_value(source).at(0)).at(0))
                           .at(0) == Value(LmInt{9}),
                   "unique nested array writes must update in place without allocations");
}

bool array_path_allocation_probe() {
    const Value indices[] = {
        Value(LmInt{0}), Value(LmInt{0}), Value(LmInt{0}), Value(LmInt{0})};
    const Value one(LmInt{1});
    for (const bool unique_root : {false, true}) {
        for (std::size_t depth = 1; depth <= 3; ++depth) {
            std::size_t count = 0;
            for (std::size_t ordinal = 0; ordinal <= count; ++ordinal) {
                Value original = make_array({Value(LmInt{1})});
                for (std::size_t level = 1; level < depth; ++level)
                    original = make_array({original});
                Value root = unique_root ? make_array({original}) : original;
                Object* const old_root = root.obj;
                Value replacement(new TupleObj(0), ValueKind::Tuple);
                Object* const old_replacement = replacement.obj;
                bool caught = false;
                bool correct = true;
                {
                    const AllocationProbeScope probe(
                        ordinal == 0 ? std::numeric_limits<std::size_t>::max()
                                     : ordinal);
                    try {
                        store_array_path(root, indices + depth + unique_root,
                                         depth + unique_root,
                                         std::move(replacement));
                    } catch (const std::bad_alloc&) {
                        caught = true;
                    } catch (const VmFault& error) {
                        caught = error.math_error() &&
                            error.math_error()->code == lmx::runtime::MathErrorCode::AllocationFailure;
                    }
                    if (ordinal == 0) count = probe.count();
                    if (ordinal != 0) {
                        correct = caught && probe.failed() && root.obj == old_root &&
                                  replacement.obj == old_replacement &&
                                  replacement.obj->get_rc() == 1;
                    } else {
                        const Value* slot = &root;
                        for (std::size_t level = 0; level < depth + unique_root; ++level)
                            slot = &array_value(*slot).at(0);
                        correct = !caught && slot->obj == old_replacement &&
                                  replacement.kind == ValueKind::Null &&
                                  count != 0;
                    }
                    const Value* slot = &original;
                    for (std::size_t level = 0; level < depth; ++level)
                        slot = &array_value(*slot).at(0);
                    correct = correct && *slot == one;
                    if (ordinal != 0 && unique_root)
                        correct = correct && array_value(root).at(0).obj == original.obj;
                    root = Value{};
                    correct = correct && probe.outstanding() == 0 &&
                              original.obj->get_rc() == 1;
                }
                if (!require(correct,
                             "allocation failure at every cloned array layer must preserve the root and release partial clones"))
                    return false;
            }
        }
    }
    return true;
}

lmcas::sparse::Matrix make_sparse() {
    auto result = take(lmcas::sparse::from_triplets(2, 2,
        {{0, 0, parsed("4").math_val}, {0, 1, parsed("1").math_val},
         {1, 1, parsed("3").math_val}}, math_context()));
    if (!result) throw std::runtime_error("concrete sparse construction is unresolved");
    return std::move(*result);
}

bool dense_owner_values() {
    Value vector = parsed("vector(1,2,3)");
    Value matrix = parsed("matrix(2,2,1,2,3,4)");
    Value copied_vector, copied_matrix;
    {
        const AllocationProbeScope probe;
        copied_vector = vector;
        copied_matrix = matrix;
        if (!require(probe.count() == 0, "immutable mathematical copies must not allocate"))
            return false;
    }
    vector = Value{};
    matrix = Value{};
    return require(!lmcas::matrix(std::numeric_limits<std::size_t>::max(), 2, {}, math_context()) &&
                       copied_vector == parsed("vector(1,2,3)") &&
                       copied_matrix == parsed("matrix(2,2,1,2,3,4)") &&
                       copied_vector.hash() == parsed("vector(1,2,3)").hash() &&
                       copied_matrix.hash() == parsed("matrix(2,2,1,2,3,4)").hash(),
                   "mathematical copies must retain structure after source release");
}

bool dense_owner_lifecycle() {
    Value vector, matrix;
    {
        lmx::runtime::MathScope scope({}, {});
        vector = parsed("vector(7,8)");
        matrix = parsed("matrix(1,2,8,9)");
    }
    return require(Value(take(vector.math_val.child(0))) == Value(LmInt{7}) &&
                       Value(take(matrix.math_val.child(1))) == Value(LmInt{9}),
                   "mathematical values must outlive their creating context");
}

bool scalar_execution_values() {
    using namespace lmx::runtime;
    const auto sum = numeric_binary(Opcode::IAdd, Value(LmInt{40}), Value(LmInt{2}));
    const auto product = numeric_binary(Opcode::IMul, sum, Value(LmInt{3}));
    const auto fraction = numeric_binary(Opcode::IDiv, Value(LmInt{3}), Value(LmInt{2}));
    const auto small_power = numeric_binary(Opcode::IPow, Value(LmInt{3}), Value(LmInt{5}));
    const auto min_power = numeric_binary(Opcode::IPow, Value(LmInt{-1}), Value(std::numeric_limits<LmInt>::min()));
    const auto min_divide = numeric_binary(Opcode::IDiv, Value(std::numeric_limits<LmInt>::min()), Value(LmInt{-2}));
    const auto mixed = numeric_binary(Opcode::FAdd, Value(1, 2), Value(LmInt{2}));
    const auto rounded = numeric_binary(Opcode::FAdd, approximate("0.33333", 5), approximate("0.000006", 5));
    const auto mixed_real = numeric_binary(Opcode::FAdd, Value(0.25), Value(LmInt{2}));
    const auto binary_fraction = numeric_binary(Opcode::FMul, Value(0.25), Value(3, 4));
    if (!require(sum == Value(LmInt{42}) && product == Value(LmInt{126}) &&
        fraction == Value(3, 2) && small_power == Value(LmInt{243}) &&
        mixed == Value(5, 2) && min_power == Value(LmInt{1}) &&
        min_divide == Value(LmInt{4611686018427387904}) &&
        numeric_real(rounded, "test") == 0.33334 && rounded.math_val.precision() == 5 &&
        numeric_real(mixed_real, "test") == 2.25 &&
        numeric_real(binary_fraction, "test") == 0.1875,
        "scalar arithmetic must retain exact values and local decimal precision")) return false;
    const auto big = numeric_binary(Opcode::IAdd, Value(std::numeric_limits<LmInt>::max()), Value(LmInt{1}));
    const auto power = numeric_binary(Opcode::IPow, Value(LmInt{3}), Value(LmInt{34}));
    const auto negative_power = numeric_binary(Opcode::IPow, Value(LmInt{2}), Value(LmInt{-2}));
    const auto negated_min = numeric_unary(Opcode::INeg, Value(std::numeric_limits<LmInt>::min()));
    const auto fraction_overflow = numeric_binary(Opcode::FAdd,
        Value(std::numeric_limits<int32_t>::max(), 1), Value(1, 1));
    if (!require(big == parsed("9223372036854775808") &&
                 power == parsed("16677181699666569") &&
                 negative_power == Value(1, 4) && big == negated_min &&
                 fraction_overflow == Value(LmInt{2147483648}),
                 "overflow and negative powers must retain arbitrary-precision exact arithmetic")) return false;
    if (!require(numeric_binary(Opcode::IMod, Value(std::numeric_limits<LmInt>::min()), Value(LmInt{-1})) == Value(LmInt{0}),
                 "signed remainder overflow must yield exact zero") ||
        !require_throws<VmFault>([] { (void)numeric_binary(Opcode::IDiv, Value(LmInt{1}), Value(LmInt{0})); },
                                 "division by zero must report a mathematical fault")) return false;
    const auto x = parsed("x");
    const auto unknown = numeric_binary(Opcode::ICmpEq, x, Value(LmInt{0}));
    require_numeric_constraint(unknown, NumericConstraint::Any);
    bool inconclusive = false;
    try { (void)condition_value(unknown); }
    catch (const VmFault& error) {
        inconclusive = error.math_error() && error.math_error()->code == MathErrorCode::Inconclusive;
    }
    return require(inconclusive &&
        condition_value(numeric_binary(Opcode::ICmpEq, Value(0.5), Value(1, 2))) &&
        !condition_value(numeric_binary(Opcode::ICmpEq, Value(0.1), Value(1, 10))),
        "relations must compare lossless values and report unknown truth") &&
        require_throws<VmFault>([] { (void)condition_value(Value(LmInt{1})); },
                                "ordinary numeric values must not become booleans");
}

bool conditional_bool_values() {
    using namespace lmx::runtime;
    using lmcas::semantics::Property;
    const auto x = parsed("x").math_val;
    const auto flag = with_conditions(Value(true), {{x, Property::Nonzero}});
    const auto both = numeric_binary(Opcode::And, flag, Value(true));
    const auto either = numeric_binary(Opcode::Or, Value(false), flag);
    const auto equal = numeric_binary(Opcode::ICmpEq, flag, Value(true));
    const auto different = numeric_binary(Opcode::ICmpNe, Value(true), flag);
    for (const auto* value : {&flag, &both, &either, &equal, &different}) {
        try {
            (void)condition_value(*value);
            return require(false, "conditional boolean accepted without its premise");
        } catch (const VmFault& error) {
            if (!error.math_error() || error.math_error()->code != MathErrorCode::Inconclusive) throw;
        }
    }
    const auto hypotheses = take(lmcas::Assumptions::create({{x, Property::Nonzero}}, math_context()));
    const MathScope active({}, {}, hypotheses);
    return require(condition_value(both) && condition_value(either) && condition_value(equal) &&
                   !condition_value(different), "proven premises must permit boolean operations");
}

bool scalar_structure_values() {
    using namespace lmx::runtime;
    const Value original(-0.0);
    Value copied = original;
    Value moved = std::move(copied);
    const auto restored = numeric_value(numeric_expression(original));
    const auto encoded = take(lmcas::encode(original.math_val, math_context()));
    const Value decoded(take(lmcas::decode(encoded, math_context())));
    if (!require(moved.math_val.precision() == 15 && restored.math_val.precision() == 15 &&
                 std::bit_cast<uint64_t>(numeric_real(restored, "test")) == std::bit_cast<uint64_t>(-0.0) &&
                 restored == original && original == decoded &&
                 original.hash() == decoded.hash() &&
                 original != Value(0.0) && original != approximate("-0.0", 7) &&
                 condition_value(numeric_binary(Opcode::ICmpEq, original, Value(0.0))),
                 "approximate structure must preserve payload and precision independently of equality")) return false;
    const Value integer(LmInt{2}), rational(4, 2);
    const Value boxed_integer = parsed("2");
    if (!require(integer == rational && integer == boxed_integer &&
                 integer.hash() == rational.hash() && integer.hash() == boxed_integer.hash(),
                 "exact construction routes must share structural equality and hashing")) return false;
    auto first = make_array({integer, approximate("0.5", 5)});
    auto second = make_array({rational, approximate("0.5", 5)});
    if (!require(first == second && first.hash() == second.hash(),
                 "array structure must recurse through the common numeric leaf rules")) return false;
    auto* tuple = new TupleObj(2);
    tuple->set(0, integer);
    tuple->set(1, first);
    const Value fixed_tuple(tuple, ValueKind::Tuple);
    const Value literal_tuple(new LiteralObj(LiteralObj::Kind::Tuple, {rational, second}), ValueKind::Tuple);
    if (!require(fixed_tuple == literal_tuple && fixed_tuple.hash() == literal_tuple.hash(),
                 "both tuple representations must share recursive structural semantics")) return false;
    std::vector<Value> elements{integer, rational, boxed_integer, approximate("0.5", 5), approximate("0.5", 15)};
    bool compacted;
    {
        const AllocationProbeScope probe;
        LiteralObj set(LiteralObj::Kind::Set, std::move(elements));
        compacted = set.elements().size() == 3 && probe.count() == 0;
    }
    const uint8_t descriptor[] = {2, 4, 1, static_cast<uint8_t>(NumericConstraint::Integer)};
    auto valid = make_array({Value(LmInt{1}), Value{}, Value(4, 2)});
    require_numeric_contract(valid, descriptor, sizeof(descriptor));
    auto invalid = make_array({Value(1, 2)});
    return require(compacted, "set deduplication must compact evaluated owned storage without allocating") &&
        require_throws<VmFault>([&] { require_numeric_contract(invalid, descriptor, sizeof(descriptor)); },
                                "nested numeric contracts must check array leaves") &&
        require_throws<VmFault>([] {
            const uint8_t malformed[] = {3, 1, 1};
            validate_numeric_contract(malformed, sizeof(malformed));
        }, "truncated numeric contracts must fail at ingestion");
}

bool symbolic_callable_values() {
    using namespace lmx::runtime;
    const auto declaration = take(lmcas::symbolic_function("sin", 1, math_context()));
    const Value function(new SymbolicFunctionObj(declaration));
    const Value arguments[] = {Value(1, 2)};
    const auto result = symbolic_call(function, arguments + 1, 1);
    const auto expected = take(lmcas::apply(declaration, {numeric_expression(arguments[0])}, math_context()));
    return require(lmcas::same_structure(numeric_expression(result), expected),
                   "explicit symbolic functions must keep uninterpreted identity") &&
        require_throws<VmFault>([&] { (void)symbolic_call(function, arguments + 1, 0); },
                                "symbolic calls must enforce their declared arity");
}


bool scalar_boundary_values() {
    using namespace lmx::runtime;
    const std::pair<const char*, double> cases[] = {
        {"1+1/2^53+1/2^200", std::nextafter(1.0, 2.0)},
        {"1+1/2^53-1/2^200", 1.0},
        {"1+1/2^53", 1.0},
        {"1/2^1074", std::numeric_limits<double>::denorm_min()}
    };
    for (const auto& [text, expected] : cases) {
        const MathScope scope({}, {});
        if (!require(numeric_real(parsed(text), text) == expected,
                     "machine real extraction must use exact ties-even rounding")) return false;
    }
    if (!require(std::signbit(numeric_real(Value(-0.0), "test")),
                 "machine real extraction must preserve stored bits")) return false;
    bool range_error = false;
    {
        MathScope scope({}, {});
        const auto underflow = parsed("1/2^1075");
        try { (void)numeric_real(underflow, "test"); }
        catch (const VmFault& error) {
            range_error = error.math_error() && error.math_error()->code == MathErrorCode::NumericalRange &&
                error.math_error()->numeric_status != 0 &&
                error.math_error()->numeric_status == scope.context().numeric_status();
            if (!range_error) std::cerr << error.what() << '\n';
        }
    }
    if (!require(range_error, "nonzero real underflow must retain NumericalRange and its status")) return false;
    const Value failure(new MathErrorObj(MathError{MathErrorCode::Cancelled, "test.operation", "cancelled test"}), ValueKind::MathError);
    bool preserved = false;
    try { (void)numeric_expression(failure); }
    catch (const VmFault& error) {
        preserved = error.math_error() && error.math_error()->code == MathErrorCode::Cancelled &&
            error.math_error()->operation == "test.operation" && error.math_error()->message == "cancelled test";
    }
    const auto sqrt_two = parsed("sqrt(2)");
    const auto rounded = numeric_approximate(Value(1, 3), Value(LmInt{5}));
    return require(range_error && preserved &&
                   numeric_real(sqrt_two, "test") == std::sqrt(2.0) &&
                   numeric_real(rounded, "test") == 0.33333 && rounded.math_val.precision() == 5,
                   "scalar boundaries must preserve errors and certified real rounding") &&
        require_throws<VmFault>([] { (void)condition_value(Value(lmcas::semantics::Verdict::Undetermined)); },
                                "equivalence states must not become booleans");
}

bool display_values() {
    using namespace lmx::runtime;
    using lmcas::semantics::Property;
    const auto x = parsed("x");
    const auto positive = numeric_binary(Opcode::ICmpGt, x, Value(LmInt{0}));
    const auto conditional = with_conditions(Value(1, 3), {{x.math_val, Property::Nonzero}});
    const auto hypotheses = take(lmcas::Assumptions::create({{x.math_val, Property::Positive}}, math_context()));
    const MathScope active({}, {}, hypotheses);
    if (!require(display_value(positive) == "x > 0" &&
                 display_value(conditional) == "1/3 where x != 0",
                 "display must not resolve relations or discharge conditions")) return false;
    const auto third = approximate("1/3", 35);
    if (!require(display_value(third).find("33333333333333333333333333333333333") != std::string::npos,
                 "display must preserve precision beyond machine reals")) return false;
    const Value text(new StringObj("x\0y", 3));
    const Value table(new TableObj({{"a\"b", make_array({text, Value(false)})}}), ValueKind::Table);
    const Value failure(new MathErrorObj({MathErrorCode::DomainError, "log", "invalid input"}),
                        ValueKind::MathError);
    return require(display_value(text) == std::string("x\0y", 3) &&
                   display_value(table) == R"({"a\"b": ["x\x00y", false]})",
                   "top-level text must be raw and nested text escaped") &&
           require(display_value(failure) == "DomainError: log: invalid input",
                   "display must preserve error details");
}

bool scoped_assumption_values() {
    using lmcas::semantics::Property;
    const auto x = parsed("scope_x").math_val;
    const auto y = parsed("scope_y").math_val;
    const auto hypotheses = take(lmcas::Assumptions::create({{x, Property::Positive}}, math_context()));
    const lmx::runtime::MathScope active({}, {}, hypotheses);
    AssumptionsObj empty;
    AssumptionsObj explicit_empty(take(lmcas::Assumptions::empty(math_context())));
    if (!require(empty.equals(explicit_empty) && empty.hash() == explicit_empty.hash(),
                 "empty assumptions must have one structural identity")) return false;
    empty.push();
    if (!require(empty.depth() == 2 && empty.snapshot()->facts().empty(),
                 "pushing an empty facade must isolate active hypotheses")) return false;
    empty.replace(take(empty.snapshot()->with_facts({{x, Property::Negative}}, math_context())));
    std::unique_ptr<AssumptionsObj> saved(empty.copy());
    empty.pop();
    using lmx::runtime::MathScope;
    using lmcas::semantics::Verdict;
    const auto before = math_context().steps_used();
    struct LeaveSnapshot {};
    try {
        MathScope negative(saved->snapshot());
        const auto proof = take(lmcas::semantics::query(x, Property::Negative, math_context()));
        if (!require(proof.verdict() == Verdict::Proven, "replacement must shadow the outer snapshot")) return false;
        throw LeaveSnapshot{};
    } catch (const LeaveSnapshot&) {
        if (!require(math_context().assumptions() == hypotheses.get() && math_context().steps_used() > before,
                     "unwinding must restore facts without refunding work")) return false;
    }
    {
        lmcas::Budget budget;
        budget.max_steps = 40;
        MathScope request(budget, {});
        auto& parent = math_context();
        while (parent.steps_used() < budget.max_steps) take(lmcas::integer(1, parent));
        MathScope nested(saved->snapshot());
        const auto limited = lmcas::integer(1, math_context());
        if (!require(parent.steps_used() == 40 && !limited && limited.error().code == lmcas::ErrorCode::ResourceLimit,
                     "snapshot must share an exhausted step budget")) return false;
        parent.cancel();
        const auto cancelled = lmcas::integer(1, math_context());
        if (!require(!cancelled && cancelled.error().code == lmcas::ErrorCode::Cancelled,
                     "cancellation must reach an active snapshot")) return false;
        MathScope reentered(hypotheses);
        const auto stopped = lmcas::integer(1, math_context());
        if (!require(!stopped && stopped.error().code == lmcas::ErrorCode::Cancelled,
                     "a later snapshot must observe prior cancellation")) return false;
        {
            MathScope independent({}, {}, hypotheses);
            const auto proof = take(lmcas::semantics::query(x, Property::Positive, math_context()));
            if (!require(proof.verdict() == Verdict::Proven && math_context().steps_used() > 0,
                         "a new request must own its budget and cancellation")) return false;
        }
        if (!require(math_context().cancelled() && math_context().steps_used() == budget.max_steps,
                     "leaving a new request must restore the exhausted parent")) return false;
    }
    if (!require(!math_context().cancelled(), "independent requests must isolate cancellation")) return false;
    if (!require(empty.equals(explicit_empty) && saved->depth() == 2 &&
                 !saved->snapshot()->facts().empty(),
                 "scope pop must preserve independent snapshot copies")) return false;
    AssumptionsObj ordered(take(explicit_empty.snapshot()->with_facts(
        {{x, Property::Real}, {y, Property::Real}}, math_context())));
    AssumptionsObj reversed(take(explicit_empty.snapshot()->with_facts(
        {{y, Property::Real}, {x, Property::Real}}, math_context())));
    if (!require(!ordered.equals(reversed),
                 "assumption structure must retain declared root order")) return false;
    ordered.push();
    ordered.replace(take(ordered.snapshot()->with_facts({{x, Property::Positive}}, math_context())));
    reversed.push();
    reversed.replace(take(reversed.snapshot()->with_facts({{x, Property::Positive}}, math_context())));
    std::unique_ptr<AssumptionsObj> ordered_copy(ordered.copy());
    return require(!ordered.equals(reversed) && ordered.equals(*ordered_copy) &&
                   ordered.hash() == ordered_copy->hash(),
                   "scope identity must include hidden roots and preserve copy hashing");
}

bool table_path_values() {
    const Value key(new lmx::runtime::StringObj(std::string("items")));
    Value source(new TableObj({{"items", make_array({Value(LmInt{1}), Value(LmInt{2})})}}),
                 ValueKind::Table);
    const Value snapshot = source;
    const Value path[] = {Value(LmInt{-1}), key};
    store_array_path(source, path + 2, 2, Value(LmInt{9}));
    const auto* changed = static_cast<const TableObj*>(source.obj)->find("items");
    const auto* retained = static_cast<const TableObj*>(snapshot.obj)->find("items");
    if (!require(changed && retained && array_value(*changed).at(1) == Value(LmInt{9}) &&
                 array_value(*retained).at(1) == Value(LmInt{2}),
                 "mixed table-array updates must preserve aliases")) return false;
    const Value before_failure = source;
    const Value missing(new lmx::runtime::StringObj(std::string("missing")));
    bool rejected = false;
    try { store_array_path(source, &missing + 1, 1, Value(LmInt{3})); }
    catch (const VmFault& error) {
        rejected = error.math_error() &&
            error.math_error()->code == lmx::runtime::MathErrorCode::IndexOutOfBounds;
    }
    return require(rejected && source == before_failure,
                   "missing table keys must preserve the complete previous value");
}

int main() {
    const std::pair<const char*, bool (*)()> cases[] = {
        {"display_values", display_values},
        {"scoped_assumption_values", scoped_assumption_values},
        {"table_path_values", table_path_values},
        {"scalar_execution_values", scalar_execution_values},
        {"conditional_bool_values", conditional_bool_values},
        {"scalar_structure_values", scalar_structure_values},
        {"symbolic_callable_values", symbolic_callable_values},
        {"scalar_boundary_values", scalar_boundary_values},
        {"array_copy_values", array_copy_values},
        {"nested_array_values", nested_array_values},
        {"array_snapshot_values", array_snapshot_values},
        {"value_assignment_aliases", value_assignment_aliases},
        {"array_path_errors", array_path_errors},
        {"unique_array_allocation_probe", unique_array_allocation_probe},
        {"array_path_allocation_probe", array_path_allocation_probe},
        {"dense_owner_values", dense_owner_values},
        {"dense_owner_lifecycle", dense_owner_lifecycle}
    };
    for (const auto& [name, run] : cases) {
        const lmx::runtime::MathScope scope({}, {});
        try {
            if (run()) continue;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
        }
        std::cerr << name << " failed\n";
        return 1;
    }
    const lmx::runtime::MathScope scope({}, {});
    const Value left_fraction(2, 4);
    const Value right_fraction(1, 2);
    if (!require(left_fraction == right_fraction,
                 "fraction equality must use normalized numeric components") ||
        !require(left_fraction.hash() == right_fraction.hash(),
                 "equal fractions must have equal structural hashes")) return 1;

    if (!require(Value(-2, -4) == Value(1, 2) && Value(0, -7) == Value(LmInt{0}) &&
                     Value(8, 4) == Value(LmInt{2}),
                 "rational construction must normalize signs and integral values") ||
        !require(lmx::runtime::condition_value(lmx::runtime::numeric_binary(
                     lmx::runtime::Opcode::ICmpGt,
                     Value(std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::max() - 1),
                     Value(std::numeric_limits<int32_t>::max() - 1, std::numeric_limits<int32_t>::max()))),
                 "rational ordering must not overflow") ||
        !require(lmx::runtime::numeric_binary(lmx::runtime::Opcode::IMod,
                     Value(5, 2), Value(3, 2)) == Value(LmInt{1}),
                 "rational remainder must remain exact") ||
        !require_throws<VmFault>([] { (void)Value(1, 0); },
                                "zero denominators must be rejected") ||
        !require(!lmcas::parse("1/2junk", math_context()),
                 "numeric parsing must consume the complete input") ||
        !require(!std::isfinite(std::numeric_limits<double>::quiet_NaN()),
                 "runtime compilation must preserve IEEE non-finite checks")) return 1;
    const auto two_mod_seven = take(lmcas::algebra::residue(
        parsed("2").math_val, parsed("7").math_val, math_context()));
    const auto half_mod_seven = take(lmcas::algebra::inverse(two_mod_seven, math_context()));
    const auto two_mod_six = take(lmcas::algebra::residue(
        parsed("2").math_val, parsed("6").math_val, math_context()));
    const auto noninvertible = lmcas::algebra::inverse(two_mod_six, math_context());
    if (!require(Value(half_mod_seven.value()) == Value(LmInt{4}) &&
                     !noninvertible && noninvertible.error().code == lmcas::ErrorCode::Domain,
                 "modular rational reduction must reject noninvertible denominators")) return 1;

    auto* left_tuple_object = new TupleObj(2);
    left_tuple_object->set(0, Value(static_cast<LmInt>(1)));
    left_tuple_object->set(1, Value(static_cast<LmInt>(2)));
    Value left_tuple(left_tuple_object, ValueKind::Tuple);

    auto* right_tuple_object = new TupleObj(2);
    right_tuple_object->set(0, Value(static_cast<LmInt>(1)));
    right_tuple_object->set(1, Value(static_cast<LmInt>(2)));
    Value right_tuple(right_tuple_object, ValueKind::Tuple);

    if (!require(left_tuple.kind == ValueKind::Tuple,
                 "tuple must retain its stable runtime kind") ||
        !require(left_tuple == right_tuple,
                 "tuple equality must be structural") ||
        !require(left_tuple.hash() == right_tuple.hash(),
                 "equal tuples must have equal hashes") ||
        !require(left_tuple_object->size() == 2 &&
                     left_tuple_object->get(0) == Value(LmInt{1}) &&
                     left_tuple_object->get(1) == Value(LmInt{2}),
                 "tuple elements must preserve order")) return 1;

    Value left_set(new LiteralObj(
        LiteralObj::Kind::Set,
        std::vector<Value>{Value(static_cast<LmInt>(1)),
                           Value(static_cast<LmInt>(2)),
                           Value(static_cast<LmInt>(1))}),
        ValueKind::Set);
    Value right_set(new LiteralObj(
        LiteralObj::Kind::Set,
        std::vector<Value>{Value(static_cast<LmInt>(2)),
                           Value(static_cast<LmInt>(1))}),
        ValueKind::Set);

    if (!require(left_set.kind == ValueKind::Set,
                 "set must retain its stable runtime kind") ||
        !require(left_set == right_set,
                 "set equality must ignore order and duplicates") ||
        !require(left_set.hash() == right_set.hash(),
                 "equal sets must have equal structural hashes")) return 1;

    Value left_interval = parsed("interval(0,1,1,0)");
    Value right_interval = parsed("interval(0,1,1,0)");
    if (!require(left_interval == right_interval &&
                     left_interval != parsed("interval(0,1,1,1)") &&
                     left_interval.hash() == right_interval.hash(),
                 "interval structure must preserve bounds and endpoint openness")) return 1;

    Value left_complex = parsed("complex(3,4)");
    Value right_complex = parsed("complex(3,4)");
    if (!require(left_complex == right_complex &&
                     left_complex != parsed("complex(3,5)") &&
                     left_complex.hash() == right_complex.hash(),
                 "complex structure must preserve both components")) return 1;

    Value left_vector = parsed("vector(1,2,3)");
    Value right_vector = parsed("vector(1,2,3)");
    if (!require(left_vector == right_vector, "vector equality must be structural") ||
        !require(left_vector.hash() == right_vector.hash(),
                 "equal vectors must have equal hashes") ||
        !require(left_vector.math_val.child_count() == 3,
                 "vector must retain every element")) return 1;
    for (std::size_t index = 0; index != 3; ++index) {
        if (!require(Value(take(left_vector.math_val.child(index))) == Value(static_cast<LmInt>(index + 1)),
                     "vector elements must preserve order")) return 1;
    }

    Value left_matrix = parsed("matrix(2,2,1,2,3,4)");
    Value right_matrix = parsed("matrix(2,2,1,2,3,4)");
    if (!require(left_matrix == right_matrix, "matrix equality must include shape and data") ||
        !require(left_matrix.hash() == right_matrix.hash(),
                 "equal matrices must have equal hashes")) return 1;

    Value left_table(new TableObj({{"b", Value(static_cast<LmInt>(2))},
                                   {"a", Value(static_cast<LmInt>(1))}}), ValueKind::Table);
    Value right_table(new TableObj({{"a", Value(static_cast<LmInt>(1))},
                                    {"b", Value(static_cast<LmInt>(2))}}), ValueKind::Table);
    if (!require(left_table == right_table, "table equality must ignore insertion order") ||
        !require(left_table.hash() == right_table.hash(),
                 "equal tables must have equal hashes") ||
        !require(static_cast<const TableObj*>(left_table.obj)->find("a") &&
                     *static_cast<const TableObj*>(left_table.obj)->find("a") == Value(LmInt{1}) &&
                     static_cast<const TableObj*>(left_table.obj)->find("b") &&
                     *static_cast<const TableObj*>(left_table.obj)->find("b") == Value(LmInt{2}),
                 "table lookups must retain their associated values")) return 1;

    Value kilometre(take(lmcas::units::quantity(parsed("1").math_val, "km", math_context())));
    Value metres(take(lmcas::units::quantity(parsed("1000").math_val, "m", math_context())));
    if (!require(kilometre != metres,
                 "structural quantity equality must preserve the display unit") ||
        !require(take(lmcas::units::strip_base(kilometre.math_val, math_context())).number_properties()->integer &&
                     Value(take(lmcas::units::strip_base(kilometre.math_val, math_context()))) ==
                     Value(take(lmcas::units::strip_base(metres.math_val, math_context()))),
                 "quantity base values must agree across display units") ||
        !require(Value(take(lmcas::units::strip_display(kilometre.math_val, math_context()))) == Value(LmInt{1}) &&
                     Value(take(lmcas::units::strip_display(metres.math_val, math_context()))) == Value(LmInt{1000}),
                 "quantities must preserve their display coefficients")) return 1;

    Value left_sparse(new SparseMatrixObj(make_sparse()), ValueKind::Sparse);
    Value right_sparse(new SparseMatrixObj(make_sparse()), ValueKind::Sparse);
    if (!require(static_cast<bool>(static_cast<SparseMatrixObj*>(left_sparse.obj)->matrix()),
                 "sparse object must own canonical CSR") ||
        !require(left_sparse == right_sparse,
                 "sparse equality must compare canonical CSR structure") ||
        !require(left_sparse.hash() == right_sparse.hash(),
                 "equal sparse matrices must have equal hashes") ||
        !require(static_cast<const SparseMatrixObj*>(left_sparse.obj)->matrix().rows() == 2 &&
                     static_cast<const SparseMatrixObj*>(left_sparse.obj)->matrix().columns() == 2 &&
                     static_cast<const SparseMatrixObj*>(left_sparse.obj)->matrix().stored_entries() == 3,
                 "sparse metadata must retain shape and stored entries")) return 1;

    Value tensor_source(take(lmcas::tensor::from_flat(
        parsed("vector(1,2,3,4,5,6,7,8)").math_val, {2, 2, 2}, math_context())));
    Value tensor_view(take(lmcas::tensor::reshape(tensor_source.math_val, {4, 2}, math_context())));
    tensor_source = Value{};
    Value tensor_equal(take(lmcas::tensor::from_flat(
        parsed("vector(1,2,3,4,5,6,7,8)").math_val, {4, 2}, math_context())));
    if (!require(Value(take(lmcas::tensor::element_at(tensor_view.math_val,
                     {3, 1}, math_context()))) == Value(LmInt{8}),
                 "tensor views must retain values after source release") ||
        !require(tensor_view == tensor_equal && tensor_view.hash() == tensor_equal.hash(),
                 "tensor structure must compare logical values and shape")) return 1;

    Value empty_assumptions(new AssumptionsObj(), ValueKind::Assumptions);
    Value copied_assumptions(
        static_cast<AssumptionsObj*>(empty_assumptions.obj)->copy(),
        ValueKind::Assumptions);
    static_cast<AssumptionsObj*>(copied_assumptions.obj)->replace(
        take(lmcas::Assumptions::create({{parsed("x").math_val,
            lmcas::semantics::Property::Real}}, math_context())));
    if (!require(empty_assumptions != copied_assumptions,
                 "assumption updates must not mutate the source context") ||
        !require(static_cast<const AssumptionsObj*>(empty_assumptions.obj)->depth() == 1,
                 "empty assumptions must retain the initial scope")) return 1;

    auto* retained = static_cast<AssumptionsObj*>(empty_assumptions.obj);
    {
        Value second_reference = empty_assumptions;
        if (!require(retained->get_rc() == 2,
                     "runtime object copy must retain assumptions")) return 1;
    }
    if (!require(retained->get_rc() == 1,
                 "runtime object destruction must release assumptions")) return 1;

    return 0;
}
