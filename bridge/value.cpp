#include "bridge/value.hpp"
#include "runtime/object/array.hpp"
#include "runtime/object/literal.hpp"
#include "runtime/object/tuple.hpp"
#include <lmcas/text.hpp>
#include "runtime/object/table.hpp"

#include <cmath>
#include <memory>

namespace lmx::bridge {

const runtime::Value& borrow_value(const LmValue* value) {
    if (!value) throw runtime::VmFault(runtime::MathError{
        MathErrorCode::InvalidArgument, "value", "null value"});
    return *reinterpret_cast<const runtime::Value*>(value);
}

LmValue* owned_value(runtime::Value value) {
    return reinterpret_cast<LmValue*>(new runtime::Value(std::move(value)));
}

runtime::Value take_value(LmValue* value) {
    if (!value) throw runtime::VmFault(runtime::MathError{
        MathErrorCode::AllocationFailure, "native result", "value allocation failed"});
    std::unique_ptr<runtime::Value> owned(reinterpret_cast<runtime::Value*>(value));
    runtime::Value result(std::move(*owned));
    if (result.kind == runtime::ValueKind::MathError)
        throw runtime::VmFault(static_cast<const runtime::MathErrorObj*>(result.obj)->error());
    return result;
}

runtime::Value object_value(runtime::Object* value) {
    if (!value) throw runtime::VmFault(runtime::MathError{
        MathErrorCode::AllocationFailure, "native result", "object allocation failed"});
    using runtime::ValueKind;
    ValueKind kind = ValueKind::Obj;
    switch (value->get_kind()) {
    case runtime::ObjectKind::MathError: kind = ValueKind::MathError; break;
    case runtime::ObjectKind::Tuple: kind = ValueKind::Tuple; break;
    case runtime::ObjectKind::Table: kind = ValueKind::Table; break;
    case runtime::ObjectKind::Random: kind = ValueKind::Random; break;
    case runtime::ObjectKind::Sparse: kind = ValueKind::Sparse; break;
    case runtime::ObjectKind::Assumptions: kind = ValueKind::Assumptions; break;
    case runtime::ObjectKind::Rule: kind = ValueKind::Rule; break;
    case runtime::ObjectKind::Literal: {
        const auto* literal = static_cast<const runtime::LiteralObj*>(value);
        switch (literal->literal_kind()) {
        case runtime::LiteralObj::Kind::Tuple: kind = ValueKind::Tuple; break;
        case runtime::LiteralObj::Kind::Set: kind = ValueKind::Set; break;
        }
        break;
    }
    default: break;
    }
    return runtime::Value(value, kind);
}

LmValue* owned_object(runtime::Object* value) {
    return owned_value(object_value(value));
}

LmValue* value_error(runtime::MathError error) noexcept {
    try { return owned_object(new runtime::MathErrorObj(std::move(error))); }
    catch (...) { return nullptr; }
}

LmStatus value_status(MathErrorCode code) noexcept {
    switch (code) {
    case MathErrorCode::InvalidArgument: return LM_STATUS_INVALID_ARGUMENT;
    case MathErrorCode::DomainError: return LM_STATUS_DOMAIN_ERROR;
    case MathErrorCode::Inconclusive: return LM_STATUS_INCONCLUSIVE;
    case MathErrorCode::NumericalFailure: return LM_STATUS_NUMERICAL_FAILURE;
    case MathErrorCode::ResourceLimit: return LM_STATUS_RESOURCE_LIMIT;
    case MathErrorCode::InternalError: return LM_STATUS_INTERNAL_ERROR;
    case MathErrorCode::ParseError: return LM_STATUS_PARSE_ERROR;
    case MathErrorCode::UnboundSymbol: return LM_STATUS_UNBOUND_SYMBOL;
    case MathErrorCode::DimensionMismatch: return LM_STATUS_DIMENSION_MISMATCH;
    case MathErrorCode::UnitInvalid: return LM_STATUS_UNIT_INVALID;
    case MathErrorCode::UnitStripTypeMismatch: return LM_STATUS_UNIT_STRIP_TYPE_MISMATCH;
    case MathErrorCode::SetElementTypeMismatch: return LM_STATUS_SET_ELEMENT_TYPE_MISMATCH;
    case MathErrorCode::SetOperandTypeMismatch: return LM_STATUS_SET_OPERAND_TYPE_MISMATCH;
    case MathErrorCode::SetElementNotHashable: return LM_STATUS_SET_ELEMENT_NOT_HASHABLE;
    case MathErrorCode::UnsupportedExpression: return LM_STATUS_UNSUPPORTED_EXPRESSION;
    case MathErrorCode::Cancelled: return LM_STATUS_CANCELLED;
    case MathErrorCode::SingularMatrix: return LM_STATUS_SINGULAR_MATRIX;
    case MathErrorCode::NotPositiveDefinite: return LM_STATUS_NOT_POSITIVE_DEFINITE;
    case MathErrorCode::ConvergenceFailure: return LM_STATUS_CONVERGENCE_FAILURE;
    case MathErrorCode::IndexOutOfBounds: return LM_STATUS_INDEX_OUT_OF_BOUNDS;
    case MathErrorCode::EmptyInput: return LM_STATUS_EMPTY_INPUT;
    case MathErrorCode::CallbackFailure: return LM_STATUS_CALLBACK_FAILURE;
    case MathErrorCode::ConflictingRules: return LM_STATUS_CONFLICTING_RULES;
    case MathErrorCode::InvalidPatternVariables: return LM_STATUS_INVALID_PATTERN_VARIABLES;
    case MathErrorCode::AllocationFailure: return LM_STATUS_ALLOCATION_FAILURE;
    case MathErrorCode::NumericalRange: return LM_STATUS_NUMERICAL_RANGE;
    }
    return LM_STATUS_INTERNAL_ERROR;
}

MathErrorCode value_error_code(LmStatus status) {
    switch (status) {
    case LM_STATUS_INVALID_ARGUMENT: return MathErrorCode::InvalidArgument;
    case LM_STATUS_DOMAIN_ERROR: return MathErrorCode::DomainError;
    case LM_STATUS_INCONCLUSIVE: return MathErrorCode::Inconclusive;
    case LM_STATUS_NUMERICAL_FAILURE: return MathErrorCode::NumericalFailure;
    case LM_STATUS_RESOURCE_LIMIT: return MathErrorCode::ResourceLimit;
    case LM_STATUS_INTERNAL_ERROR: return MathErrorCode::InternalError;
    case LM_STATUS_PARSE_ERROR: return MathErrorCode::ParseError;
    case LM_STATUS_UNBOUND_SYMBOL: return MathErrorCode::UnboundSymbol;
    case LM_STATUS_DIMENSION_MISMATCH: return MathErrorCode::DimensionMismatch;
    case LM_STATUS_UNIT_INVALID: return MathErrorCode::UnitInvalid;
    case LM_STATUS_UNIT_STRIP_TYPE_MISMATCH: return MathErrorCode::UnitStripTypeMismatch;
    case LM_STATUS_SET_ELEMENT_TYPE_MISMATCH: return MathErrorCode::SetElementTypeMismatch;
    case LM_STATUS_SET_OPERAND_TYPE_MISMATCH: return MathErrorCode::SetOperandTypeMismatch;
    case LM_STATUS_SET_ELEMENT_NOT_HASHABLE: return MathErrorCode::SetElementNotHashable;
    case LM_STATUS_UNSUPPORTED_EXPRESSION: return MathErrorCode::UnsupportedExpression;
    case LM_STATUS_CANCELLED: return MathErrorCode::Cancelled;
    case LM_STATUS_SINGULAR_MATRIX: return MathErrorCode::SingularMatrix;
    case LM_STATUS_NOT_POSITIVE_DEFINITE: return MathErrorCode::NotPositiveDefinite;
    case LM_STATUS_CONVERGENCE_FAILURE: return MathErrorCode::ConvergenceFailure;
    case LM_STATUS_INDEX_OUT_OF_BOUNDS: return MathErrorCode::IndexOutOfBounds;
    case LM_STATUS_EMPTY_INPUT: return MathErrorCode::EmptyInput;
    case LM_STATUS_CALLBACK_FAILURE: return MathErrorCode::CallbackFailure;
    case LM_STATUS_CONFLICTING_RULES: return MathErrorCode::ConflictingRules;
    case LM_STATUS_INVALID_PATTERN_VARIABLES: return MathErrorCode::InvalidPatternVariables;
    case LM_STATUS_ALLOCATION_FAILURE: return MathErrorCode::AllocationFailure;
    case LM_STATUS_NUMERICAL_RANGE: return MathErrorCode::NumericalRange;
    default: throw runtime::VmFault(runtime::MathError{
        MathErrorCode::InvalidArgument, "valueError", "invalid error status"});
    }
}

LmValue* value_current_exception(const char* operation) noexcept {
    try {
        try { throw; }
        catch (const runtime::VmFault& error) {
            if (error.math_error()) return value_error(*error.math_error());
            return value_error({MathErrorCode::InternalError, operation, error.what()});
        } catch (const lmcas::Failure& error) {
            return value_error(runtime::math_error(error, operation));
        } catch (const std::bad_alloc&) { return nullptr; }
        catch (const std::exception& error) {
            return value_error({MathErrorCode::InternalError, operation, error.what()});
        } catch (...) {
            return value_error({MathErrorCode::InternalError, operation, "unknown bridge exception"});
        }
    } catch (...) {
        return nullptr;
    }
}

namespace {
template <typename F>
LmStatus public_call(F&& call) noexcept {
    try { runtime::MathScope scope; call(); return LM_STATUS_OK; }
    catch (const runtime::VmFault& error) {
        return error.math_error() ? value_status(error.math_error()->code) : LM_STATUS_INTERNAL_ERROR;
    } catch (const lmcas::Failure& error) {
        return value_status(runtime::math_error_code(error));
    } catch (const std::bad_alloc&) { return LM_STATUS_ALLOCATION_FAILURE; }
    catch (...) { return LM_STATUS_INTERNAL_ERROR; }
}

void require_out(const void* out) {
    if (!out) throw runtime::VmFault(runtime::MathError{
        MathErrorCode::InvalidArgument, "value", "null output"});
}

[[noreturn]] void bad_sequence() {
    throw runtime::VmFault(runtime::MathError{
        MathErrorCode::InvalidArgument, "value", "expected sequence"});
}

size_t sequence_size(const runtime::Value& value) {
    if (value.kind == runtime::ValueKind::Math) {
        if (value.math_val.kind() != lmcas::ExpressionKind::Vector &&
            value.math_val.kind() != lmcas::ExpressionKind::FiniteSet)
            bad_sequence();
        return value.math_val.child_count();
    }
    if (!runtime::is_object_value_kind(value.kind) || !value.obj) bad_sequence();
    switch (value.obj->get_kind()) {
    case runtime::ObjectKind::Array: return static_cast<const runtime::ArrayObj*>(value.obj)->values().size();
    case runtime::ObjectKind::Tuple: return static_cast<const runtime::TupleObj*>(value.obj)->size();
    case runtime::ObjectKind::Literal: {
        const auto* literal = static_cast<const runtime::LiteralObj*>(value.obj);
        return literal->elements().size();
    }
    default: bad_sequence();
    }
}

runtime::Value sequence_at(const runtime::Value& value, size_t index) {
    if (index >= sequence_size(value)) throw runtime::VmFault(runtime::MathError{
        MathErrorCode::IndexOutOfBounds, "valueAt", "index out of bounds"});
    if (value.kind == runtime::ValueKind::Math)
        return runtime::Value(kernel_take(value.math_val.child(index), "valueAt"));
    switch (value.obj->get_kind()) {
    case runtime::ObjectKind::Array: return static_cast<const runtime::ArrayObj*>(value.obj)->values()[index];
    case runtime::ObjectKind::Tuple: return static_cast<const runtime::TupleObj*>(value.obj)->get(index);
    default: return static_cast<const runtime::LiteralObj*>(value.obj)->elements()[index];
    }
}

const lmcas::Expression& matrix_value(const LmValue* handle, const char* operation) {
    const auto& value = borrow_value(handle);
    if (value.kind != runtime::ValueKind::Math)
        throw runtime::VmFault(runtime::MathError{
            MathErrorCode::InvalidArgument, operation, "expected mathematical matrix"});
    const auto shape = value.math_val.shape();
    if (!shape)
        throw runtime::VmFault(runtime::MathError{
            MathErrorCode::Inconclusive, operation, "matrix shape is unresolved"});
    if (shape->kind != lmcas::ShapeKind::Matrix)
        throw runtime::VmFault(runtime::MathError{
            MathErrorCode::InvalidArgument, operation, "expected mathematical matrix"});
    return value.math_val;
}
}

}
using namespace lmx::bridge;

extern "C" LM_API LmStatus LM_CALL lmx_valueCopy(const LmValue* value, LmValue** out) {
    return public_call([&] { require_out(out); auto* result = owned_value(borrow_value(value)); *out = result; });
}
extern "C" LM_API LmStatus LM_CALL lmx_valueFromInt64(int64_t value, LmValue** out) {
    return public_call([&] { require_out(out); auto* result = owned_value(lmx::runtime::Value(value)); *out = result; });
}
extern "C" LM_API LmStatus LM_CALL lmx_valueFromDouble(double value, LmValue** out) {
    return public_call([&] {
        require_out(out);
        if (!std::isfinite(value)) throw lmx::runtime::VmFault(lmx::runtime::MathError{
            MathErrorCode::DomainError, "valueFromDouble", "non-finite value"});
        auto* result = owned_value(lmx::runtime::Value(value)); *out = result;
    });
}
extern "C" LM_API LmStatus LM_CALL lmx_valueParseNum(const char* text, LmValue** out) {
    return public_call([&] {
        require_out(out); require_out(text);
        auto result = lmcas::parse(text, lmx::runtime::math_context());
        if (!result) {
            auto error = lmx::runtime::math_error(result.error(), "valueParseNum");
            if (result.error().code == lmcas::ErrorCode::InvalidArgument)
                error.code = MathErrorCode::ParseError;
            throw lmx::runtime::VmFault(std::move(error));
        }
        auto value = lmx::runtime::numeric_value(std::move(result).value());
        lmx::runtime::require_numeric_constraint(value, lmx::runtime::NumericConstraint::Any);
        auto* handle = owned_value(std::move(value)); *out = handle;
    });
}
extern "C" LM_API LmStatus LM_CALL lmx_valueToInt64(const LmValue* value, int64_t* out) {
    return public_call([&] { require_out(out); auto result = lmx::runtime::concrete_integer(borrow_value(value), "valueToInt64"); *out = result; });
}
extern "C" LM_API LmStatus LM_CALL lmx_valueToDouble(const LmValue* value, double* out) {
    return public_call([&] { require_out(out); auto result = lmx::runtime::numeric_real(borrow_value(value), "valueToDouble"); *out = result; });
}
extern "C" LM_API void LM_CALL lmx_valueRelease(LmValue* value) {
    delete reinterpret_cast<lmx::runtime::Value*>(value);
}
extern "C" LM_API LmStatus LM_CALL lmx_valueError(LmStatus status, const char* operation, const char* message, LmValue** out) {
    return public_call([&] {
        require_out(out);
        auto code = value_error_code(status);
        auto* result = owned_object(new lmx::runtime::MathErrorObj(lmx::runtime::MathError{
            code, operation ? operation : "", message ? message : ""}));
        *out = result;
    });
}
extern "C" LM_API LmStatus LM_CALL lmx_valueSize(const LmValue* value, size_t* out) {
    return public_call([&] { require_out(out); auto result = sequence_size(borrow_value(value)); *out = result; });
}
extern "C" LM_API LmStatus LM_CALL lmx_valueAt(const LmValue* value, size_t index, LmValue** out) {
    return public_call([&] { require_out(out); auto* result = owned_value(sequence_at(borrow_value(value), index)); *out = result; });
}
extern "C" LM_API LmStatus LM_CALL lmx_valueMatrixShape(const LmValue* value, size_t* rows, size_t* cols) {
    return public_call([&] {
        require_out(rows); require_out(cols);
        const auto shape = *matrix_value(value, "valueMatrixShape").shape();
        *rows = shape.rows; *cols = shape.cols;
    });
}
extern "C" LM_API LmStatus LM_CALL lmx_valueMatrixAt(const LmValue* value, size_t row, size_t col, LmValue** out) {
    return public_call([&] {
        require_out(out);
        const auto& matrix = matrix_value(value, "valueMatrixAt");
        const auto shape = *matrix.shape();
        if (row >= shape.rows || col >= shape.cols) throw lmx::runtime::VmFault(lmx::runtime::MathError{
            MathErrorCode::IndexOutOfBounds, "valueMatrixAt", "index out of bounds"});
        if (matrix.kind() != lmcas::ExpressionKind::Matrix)
            throw lmx::runtime::VmFault(lmx::runtime::MathError{
                MathErrorCode::Inconclusive, "valueMatrixAt", "matrix entries are unresolved"});
        auto element = kernel_take(matrix.child(row * shape.cols + col), "valueMatrixAt");
        auto* result = owned_value(lmx::runtime::Value(std::move(element))); *out = result;
    });
}
extern "C" LM_API LmStatus LM_CALL lmx_valueTableGet(const LmValue* value, const char* key, LmValue** out) {
    return public_call([&] {
        require_out(out); require_out(key); const auto* table = checked_object<lmx::runtime::TableObj>(value);
        const auto* field = table->find(key);
        if (!field) throw lmx::runtime::VmFault(lmx::runtime::MathError{
            MathErrorCode::IndexOutOfBounds, "valueTableGet", "key not found"});
        auto* result = owned_value(*field); *out = result;
    });
}
