#include "include/lmx.h"
#include "bridge/value.hpp"
#include "runtime/object/array.hpp"
#include "runtime/object/tuple.hpp"
#include "runtime/object/literal.hpp"
#include "runtime/object/code_module.hpp"
#include "runtime/object/StringObj.hpp"
#include "runtime/math_context.hpp"
#include <lmcas/text.hpp>
#include <lmcas/functions.hpp>
#include <lmcas/numbers.hpp>
#include "runtime/object/table.hpp"
#include "allocation_probe.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>
#include <utility>

namespace {
using namespace lmx::runtime;
using Handle = std::unique_ptr<LmValue, decltype(&lmx_valueRelease)>;

bool require(bool value, const char* message) {
    if (value) return true;
    std::cerr << message << '\n';
    return false;
}

const LmValue* borrow(const Value& value) {
    return reinterpret_cast<const LmValue*>(&value);
}

lmcas::Expression expression(std::string_view text) {
    return lmx::bridge::kernel_take(lmcas::parse(text, math_context()), "test.parse");
}

bool stored_payload() {
    const double input = std::nextafter(1.0, 2.0);
    LmValue* raw = nullptr;
    if (!require(lmx_valueFromDouble(input, &raw) == LM_STATUS_OK, "neighbor import")) return false;
    Handle owner(raw, lmx_valueRelease);
    Value imported = lmx::bridge::borrow_value(owner.get());
    const auto rounded = numeric_approximate(imported, Value(LmInt{15}));
    const auto exact = expression("4503599627370497/4503599627370496");
    const auto record = lmx::bridge::kernel_take(lmcas::encode(imported.math_val, math_context()), "test.encode");
    Value restored(lmx::bridge::kernel_take(lmcas::decode(record, math_context()), "test.decode"));
    owner.reset();
    return require(imported.math_val.precision() == 15 &&
        lmx::bridge::kernel_take(lmcas::numeric_equal(imported.math_val, exact, math_context()), "test.equal") &&
        imported == restored && numeric_real(restored, "test") == input &&
        numeric_real(rounded, "test") == 1.0 &&
        !condition_value(numeric_binary(Opcode::ICmpEq, imported, rounded)) &&
        numeric_real(numeric_binary(Opcode::IAdd, imported, Value(LmInt{0})), "test") == 1.0,
        "p15 import and encoding must retain the full payload until an arithmetic boundary");
}

bool scalars() {
    LmValue* raw = nullptr;
    if (!require(lmx_valueFromInt64(std::numeric_limits<int64_t>::min(), &raw) == LM_STATUS_OK, "int64 import")) return false;
    Handle integer(raw, lmx_valueRelease);
    int64_t number = 7;
    if (!require(lmx_valueToInt64(integer.get(), &number) == LM_STATUS_OK && number == std::numeric_limits<int64_t>::min(), "int64 minimum")) return false;
    const double values[] = {-0.0, std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::max()};
    for (double value : values) {
        raw = nullptr;
        if (!require(lmx_valueFromDouble(value, &raw) == LM_STATUS_OK, "binary64 import")) return false;
        Handle imported(raw, lmx_valueRelease);
        double result = 3;
        if (!require(lmx_valueToDouble(imported.get(), &result) == LM_STATUS_OK &&
            std::bit_cast<uint64_t>(result) == std::bit_cast<uint64_t>(value), "binary64 bits")) return false;
    }
    raw = integer.get();
    if (!require(lmx_valueFromDouble(std::numeric_limits<double>::infinity(), &raw) == LM_STATUS_DOMAIN_ERROR && raw == integer.get(), "non-finite import preserves output")) return false;
    if (!require(lmx_valueFromDouble(std::numeric_limits<double>::quiet_NaN(), &raw) == LM_STATUS_DOMAIN_ERROR && raw == integer.get(), "NaN import preserves output")) return false;
    if (!require(lmx_valueCopy(nullptr, &raw) == LM_STATUS_INVALID_ARGUMENT && raw == integer.get(), "null import preserves output")) return false;
    raw = nullptr;
    if (!require(lmx_valueParseNum("18446744073709551617/18446744073709551616", &raw) == LM_STATUS_OK, "wide fraction import")) return false;
    Handle fraction(raw, lmx_valueRelease);
    double result = 3;
    if (!require(lmx_valueToDouble(fraction.get(), &result) == LM_STATUS_OK && result == 1.0, "wide fraction rounding")) return false;
    number = 7;
    if (!require(lmx_valueToInt64(fraction.get(), &number) == LM_STATUS_DOMAIN_ERROR && number == 7, "fraction integer domain")) return false;
    raw = nullptr;
    if (!require(lmx_valueParseNum("9223372036854775808", &raw) == LM_STATUS_OK, "wide integer import")) return false;
    Handle wide(raw, lmx_valueRelease);
    if (!require(lmx_valueToInt64(wide.get(), &number) == LM_STATUS_NUMERICAL_RANGE && number == 7, "wide integer range")) return false;
    raw = nullptr;
    if (!require(lmx_valueParseNum("x", &raw) == LM_STATUS_OK, "symbolic num import")) return false;
    Handle symbolic(raw, lmx_valueRelease);
    if (!require(lmx_valueToDouble(symbolic.get(), &result) == LM_STATUS_INCONCLUSIVE && result == 1.0, "symbolic real materialization")) return false;
    raw = integer.get();
    if (!require(lmx_valueError(LM_STATUS_OK, "test", "bad", &raw) == LM_STATUS_INVALID_ARGUMENT && raw == integer.get(), "OK is not an error")) return false;
    raw = nullptr;
    if (!require(lmx_valueError(LM_STATUS_CANCELLED, "cancel", "stop", &raw) == LM_STATUS_OK, "error value import")) return false;
    Handle error(raw, lmx_valueRelease);
    if (!require(lmx_valueToInt64(error.get(), &number) == LM_STATUS_CANCELLED && number == 7, "error category propagation")) return false;
    for (int code = LM_STATUS_INVALID_ARGUMENT; code <= LM_STATUS_NUMERICAL_RANGE; ++code) {
        raw = nullptr;
        const auto status = static_cast<LmStatus>(code);
        if (!require(lmx_valueError(status, "test", "status", &raw) == LM_STATUS_OK, "error status creation")) return false;
        Handle failure(raw, lmx_valueRelease);
        if (!require(lmx_valueToInt64(failure.get(), &number) == status && number == 7, "explicit status mapping")) return false;
    }
    lmx_valueRelease(nullptr);
    return true;
}

bool exact_expression_materialization() {
    LmValue* raw = nullptr;
    if (!require(lmx_valueParseNum("2*3", &raw) == LM_STATUS_OK, "integer expression import")) return false;
    Handle integer(raw, lmx_valueRelease);
    int64_t integer_value = -1;
    if (!require(lmx_valueToInt64(integer.get(), &integer_value) == LM_STATUS_OK &&
                 integer_value == 6, "integer expression materialization")) return false;
    raw = nullptr;
    if (!require(lmx_valueParseNum("2/3", &raw) == LM_STATUS_OK, "rational expression import")) return false;
    Handle rational(raw, lmx_valueRelease);
    double real_value = -1;
    if (!require(lmx_valueToDouble(rational.get(), &real_value) == LM_STATUS_OK &&
                 real_value == 0x1.5555555555555p-1, "rational expression rounding")) return false;
    const struct {
        const char* expression;
        LmStatus status;
        double expected;
    } compact[] = {
        {"1/(2^1074)", LM_STATUS_OK, 0x1p-1074},
        {"2^(-1074)", LM_STATUS_OK, 0x1p-1074},
        {"-1/(2^1074)", LM_STATUS_OK, -0x1p-1074},
        {"3/(2^1075)", LM_STATUS_OK, 0x1p-1073},
        {"5/(2^1075)", LM_STATUS_OK, 0x1p-1073},
        {"1/(2^1075)", LM_STATUS_NUMERICAL_RANGE, 42},
        {"2^1024", LM_STATUS_NUMERICAL_RANGE, 42},
    };
    for (const auto& item : compact) {
        const MathScope scope({}, {});
        raw = nullptr;
        if (!require(lmx_valueParseNum(item.expression, &raw) == LM_STATUS_OK,
                     "compact exact expression import")) return false;
        Handle parsed(raw, lmx_valueRelease);
        real_value = 42;
        const auto status = lmx_valueToDouble(parsed.get(), &real_value);
        if (status != item.status ||
            std::bit_cast<uint64_t>(real_value) != std::bit_cast<uint64_t>(item.expected)) {
            std::cerr << item.expression << ": status " << status << " (expected "
                      << item.status << "), value " << std::hexfloat << real_value
                      << " (expected " << item.expected << ")" << std::defaultfloat
                      << ", steps " << math_context().steps_used() << '\n';
            return false;
        }
    }
    raw = nullptr;
    if (!require(lmx_valueParseNum("2^65/4-1", &raw) == LM_STATUS_OK,
                 "compact integer boundary import")) return false;
    Handle compact_integer(raw, lmx_valueRelease);
    if (!require(lmx_valueToInt64(compact_integer.get(), &integer_value) == LM_STATUS_OK &&
                 integer_value == std::numeric_limits<int64_t>::max(),
                 "compact integer preserves boundary low bits")) return false;
    Value complex(lmx::bridge::kernel_take(lmcas::complex(
        Value(7.0).math_val, Value(-0.0).math_val, math_context()), "test.complex"));
    if (!require(lmx_valueToInt64(borrow(complex), &integer_value) == LM_STATUS_OK &&
                 integer_value == 7, "machine complex integer materialization")) return false;
    if (!require(lmx_valueToDouble(borrow(complex), &real_value) == LM_STATUS_OK &&
                 real_value == 7, "machine complex real materialization")) return false;
    Value stored(lmx::bridge::kernel_take(lmcas::complex(
        expression("9007199254740993"), Value(-0.0).math_val,
        math_context()), "test.complex"));
    if (!require(lmx_valueToInt64(borrow(stored), &integer_value) == LM_STATUS_OK &&
                 integer_value == 9007199254740993LL,
                 "stored complex integer preserves low bits")) return false;
    if (!require(lmx_valueToDouble(borrow(stored), &real_value) == LM_STATUS_OK &&
                 real_value == 0x1p53, "stored complex real rounding")) return false;
    raw = nullptr;
    if (!require(lmx_valueParseNum("abs(x)", &raw) == LM_STATUS_OK, "unknown real setup")) return false;
    Handle unknown(raw, lmx_valueRelease);
    real_value = 42;
    return require(lmx_valueToDouble(unknown.get(), &real_value) == LM_STATUS_INCONCLUSIVE &&
                   real_value == 42, "unknown real materialization preserves output");
}

bool native_scalar_contracts() {
    const auto fails = [](const auto& call, MathErrorCode code) {
        try { call(); }
        catch (const VmFault& error) {
            return error.math_error() && error.math_error()->code == code;
        }
        return false;
    };
    const auto negative_precision = expression("-18446744073709551616");
    const auto positive_precision = expression("18446744073709551616");
    if (!require(fails([&] {
        (void)numeric_approximate(Value(LmInt{1}), numeric_value(negative_precision));
    }, MathErrorCode::InvalidArgument), "wide negative precision remains invalid")) return false;
    if (!require(fails([&] {
        (void)numeric_approximate(Value(LmInt{1}), Value(-1e30));
    }, MathErrorCode::InvalidArgument), "stored negative precision remains invalid")) return false;
    if (!require(fails([&] {
        (void)numeric_approximate(Value(LmInt{1}), numeric_value(positive_precision));
    }, MathErrorCode::NumericalRange), "wide positive precision exceeds machine range")) return false;
    const uint8_t rational_contract[] = {1, 0x82};
    const uint8_t complex_contract[] = {1, 0x84};
    const uint8_t nullable_contract[] = {4, 1, 0x84};
    validate_numeric_contract(rational_contract, sizeof(rational_contract));
    validate_numeric_contract(complex_contract, sizeof(complex_contract));
    require_numeric_contract(Value{}, nullable_contract, sizeof(nullable_contract));

    Value symbolic(expression("x"));
    require_numeric_constraint(symbolic, NumericConstraint::Complex);
    if (!require(fails([&] {
        require_numeric_contract(symbolic, complex_contract, sizeof(complex_contract));
    }, MathErrorCode::Inconclusive), "native complex requires concrete components")) return false;
    if (!require(fails([&] {
        require_numeric_contract(symbolic, nullable_contract, sizeof(nullable_contract));
    }, MathErrorCode::Inconclusive), "nullable native complex requires concrete components")) return false;
    auto real = lmx::bridge::kernel_take(lmcas::apply(lmcas::Function::RealPart,
        {symbolic.math_val}, math_context()), "test.real");
    Value symbolic_rational(lmx::bridge::kernel_take(lmcas::apply(lmcas::Function::Floor,
        {real}, math_context()), "test.floor"));
    require_numeric_constraint(symbolic_rational, NumericConstraint::Rational);
    if (!require(fails([&] {
        require_numeric_contract(symbolic_rational, rational_contract, sizeof(rational_contract));
    }, MathErrorCode::Inconclusive), "native frac requires a concrete exact rational")) return false;
    Value opaque(new SymbolicFunctionObj(lmx::bridge::kernel_take(
        lmcas::symbolic_function("opaque", 1, math_context()), "test.function")));
    const Value arguments[] = {Value(LmInt{1})};
    auto unknown_function = symbolic_call(opaque, arguments + 1, 1);
    if (!require(fails([&] {
        require_native_numeric_constraint(unknown_function, NumericConstraint::Complex);
    }, MathErrorCode::Inconclusive), "closed uninterpreted function is not concrete")) return false;

    auto relation = numeric_binary(Opcode::ICmpEq, symbolic, Value(LmInt{0}));
    require_numeric_constraint(relation, NumericConstraint::Any);
    for (const auto constraint : {NumericConstraint::Integer, NumericConstraint::Rational,
                                 NumericConstraint::Real, NumericConstraint::Complex}) {
        if (!require(fails([&] { require_numeric_constraint(relation, constraint); },
                           MathErrorCode::DomainError),
                     "numeric refinements reject relations")) return false;
    }
    if (!require(fails([&] { require_numeric_constraint(Value(true), NumericConstraint::Any); },
                       MathErrorCode::DomainError),
                 "ordinary booleans are not mathematical num values")) return false;
    if (!require(fails([&] {
        require_native_numeric_constraint(relation, NumericConstraint::Complex);
    }, MathErrorCode::DomainError), "native complex rejects relations")) return false;
    if (!require(fails([&] {
        require_native_numeric_constraint(Value(0.5), NumericConstraint::Rational);
    }, MathErrorCode::DomainError), "native frac never rationalizes approximate values")) return false;
    Value machine_complex(lmx::bridge::kernel_take(lmcas::complex(
        Value(7.0).math_val, Value(-0.0).math_val, math_context()), "test.complex"));
    if (!require(fails([&] {
        require_native_numeric_constraint(machine_complex, NumericConstraint::Rational);
    }, MathErrorCode::DomainError), "stored machine complex is approximate at frac boundary")) return false;

    LmValue* raw = nullptr;
    if (!require(lmx_valueParseNum("18446744073709551617/18446744073709551616", &raw) == LM_STATUS_OK,
                 "native wide fraction setup")) return false;
    Handle fraction(raw, lmx_valueRelease);
    const auto& wide_fraction = lmx::bridge::borrow_value(fraction.get());
    require_numeric_contract(wide_fraction, rational_contract, sizeof(rational_contract));
    raw = nullptr;
    if (!require(lmx_valueCopy(fraction.get(), &raw) == LM_STATUS_OK, "native wide fraction echo")) return false;
    Handle echoed_fraction(raw, lmx_valueRelease);
    require_numeric_contract(lmx::bridge::borrow_value(echoed_fraction.get()),
                             rational_contract, sizeof(rational_contract));
    if (!require(wide_fraction == lmx::bridge::borrow_value(echoed_fraction.get()),
                 "native wide fraction echo preserves structure")) return false;

    auto wide = expression("1" + std::string(400, '0'));
    auto approximate = Value(-0.1).math_val;
    auto irrational = expression("sqrt(2)");
    for (const auto& component : {approximate, irrational}) {
        auto value = numeric_value(lmx::bridge::kernel_take(
            lmcas::complex(wide, component, math_context()), "test.complex"));
        require_numeric_contract(value, complex_contract, sizeof(complex_contract));
        raw = nullptr;
        if (!require(lmx_valueCopy(borrow(value), &raw) == LM_STATUS_OK, "native complex echo")) return false;
        Handle echoed(raw, lmx_valueRelease);
        require_numeric_contract(lmx::bridge::borrow_value(echoed.get()), complex_contract, sizeof(complex_contract));
        if (!require(value == lmx::bridge::borrow_value(echoed.get()),
                     "native complex echo preserves exact and approximate components")) return false;
    }
    const uint8_t array_contract[] = {2, 1, 4};
    Value array(new ArrayObj());
    static_cast<ArrayObj*>(array.obj)->append(symbolic);
    require_numeric_contract(array, array_contract, sizeof(array_contract));
    for (const auto constraint : {0x80, 0x81, 0x83, 0x85, 0xff}) {
        const uint8_t malformed[] = {1, static_cast<uint8_t>(constraint)};
        if (!require(fails([&] { validate_numeric_contract(malformed, sizeof(malformed)); },
                           MathErrorCode::InvalidArgument), "native materialization flag legality")) return false;
    }
    const uint8_t malformed_array[] = {2, 1, 0x84};
    if (!require(fails([&] {
        validate_numeric_contract(malformed_array, sizeof(malformed_array));
    }, MathErrorCode::InvalidArgument), "container elements cannot request native scalar materialization")) return false;

    lmcas::Context cancelled;
    cancelled.cancel();
    auto result = lmcas::numbers::is_concrete_scalar(wide, cancelled);
    if (!require(!result && result.error().code == lmcas::ErrorCode::Cancelled,
                 "concrete scalar query preserves cancellation")) return false;
    lmcas::Budget limits;
    limits.max_steps = 0;
    lmcas::Context limited(limits);
    result = lmcas::numbers::is_concrete_scalar(wide, limited);
    return require(!result && result.error().code == lmcas::ErrorCode::ResourceLimit,
                   "concrete scalar query preserves resource errors");
}

bool containers() {
    auto* array = new ArrayObj();
    array->append(Value(LmInt{3}));
    array->append(Value(LmInt{5}));
    Value value(array);
    LmValue* raw = nullptr;
    {
        lmx::test::AllocationProbeScope probe;
        const auto& borrowed = lmx::bridge::borrow_value(borrow(value));
        if (!require(&borrowed == &value && probe.count() == 0, "borrowing aliases slot without allocation")) return false;
    }
    if (!require(lmx_valueCopy(borrow(value), &raw) == LM_STATUS_OK, "container copy")) return false;
    Handle copy(raw, lmx_valueRelease);
    const Value index(LmInt{0});
    store_array_path(value, &index + 1, 1, Value(LmInt{9}));
    size_t size = 99;
    if (!require(lmx_valueSize(copy.get(), &size) == LM_STATUS_OK && size == 2, "snapshot size")) return false;
    raw = nullptr;
    if (!require(lmx_valueAt(copy.get(), 0, &raw) == LM_STATUS_OK, "snapshot access")) return false;
    Handle element(raw, lmx_valueRelease);
    copy.reset();
    int64_t number = 0;
    if (!require(lmx_valueToInt64(element.get(), &number) == LM_STATUS_OK && number == 3, "element survives owner release")) return false;
    raw = element.get();
    if (!require(lmx_valueAt(borrow(value), 2, &raw) == LM_STATUS_INDEX_OUT_OF_BOUNDS && raw == element.get(), "sequence bounds preserve output")) return false;
    Value tuple(new TupleObj(1), ValueKind::Tuple);
    static_cast<TupleObj*>(tuple.obj)->set(0, Value(LmInt{4}));
    Value literal(new LiteralObj(LiteralObj::Kind::Tuple, {Value(LmInt{6})}), ValueKind::Tuple);
    Value set(new LiteralObj(LiteralObj::Kind::Set, {Value(LmInt{8})}), ValueKind::Set);
    Value vector(expression("vector(1/2)"));
    for (const auto* sequence : {&tuple, &literal, &set, &vector}) {
        if (!require(lmx_valueSize(borrow(*sequence), &size) == LM_STATUS_OK && size == 1, "sequence representation size")) return false;
        raw = nullptr;
        if (!require(lmx_valueAt(borrow(*sequence), 0, &raw) == LM_STATUS_OK, "sequence representation access")) return false;
        lmx_valueRelease(raw);
    }
    Value matrix(expression("matrix(1,2,1,2)"));
    size_t rows = 9, cols = 9;
    if (!require(lmx_valueMatrixShape(borrow(matrix), &rows, &cols) == LM_STATUS_OK && rows == 1 && cols == 2, "matrix shape")) return false;
    raw = nullptr;
    if (!require(lmx_valueMatrixAt(borrow(matrix), 0, 1, &raw) == LM_STATUS_OK, "matrix element")) return false;
    Handle matrix_element(raw, lmx_valueRelease);
    double real = 0;
    if (!require(lmx_valueToDouble(matrix_element.get(), &real) == LM_STATUS_OK && real == 2.0, "matrix element value")) return false;
    raw = matrix_element.get();
    if (!require(lmx_valueMatrixAt(borrow(matrix), 1, 0, &raw) == LM_STATUS_INDEX_OUT_OF_BOUNDS && raw == matrix_element.get(), "matrix bounds atomic output")) return false;
    Value table(new TableObj({{"item", Value(LmInt{11})}}), ValueKind::Table);
    raw = nullptr;
    if (!require(lmx_valueTableGet(borrow(table), "item", &raw) == LM_STATUS_OK, "table lookup")) return false;
    Handle field(raw, lmx_valueRelease);
    raw = field.get();
    if (!require(lmx_valueTableGet(borrow(table), "missing", &raw) == LM_STATUS_INDEX_OUT_OF_BOUNDS && raw == field.get(), "missing table key atomic output")) return false;
    return true;
}

bool allocation_failure() {
    LmValue* source = nullptr;
    if (!require(lmx_valueFromInt64(1, &source) == LM_STATUS_OK, "allocation probe setup")) return false;
    Handle owned(source, lmx_valueRelease);
    auto* output = source;
    LmStatus status;
    {
        lmx::test::AllocationProbeScope probe(1);
        status = lmx_valueCopy(source, &output);
    }
    return require(status == LM_STATUS_ALLOCATION_FAILURE && output == source, "copy allocation failure preserves output");
}
}

int main() {
    const std::pair<const char*, bool (*)()> cases[] = {
        {"scalars", scalars},
        {"stored_payload", stored_payload},
        {"exact_expression_materialization", exact_expression_materialization},
        {"native_scalar_contracts", native_scalar_contracts},
        {"containers", containers},
        {"allocation_failure", allocation_failure}
    };
    for (const auto& [name, run] : cases) {
        const MathScope scope({}, {});
        try {
            if (run()) continue;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
        }
        std::cerr << name << " failed\n";
        return 1;
    }
    return 0;
}
