#pragma once

#include "runtime/numeric.hpp"
#include "runtime/object/code_module.hpp"
#include "runtime/object/math_error.hpp"
#include "runtime/math_context.hpp"
#include "bridge/adt_types.hpp"
#include "runtime/object/adt.hpp"

#include <memory>

#include <type_traits>
#include <utility>

namespace lmx::runtime {
class ArrayObj;
class TupleObj;
class TableObj;
class RandomObj;
class SparseMatrixObj;
class AssumptionsObj;
class LiteralObj;
class StringObj;
class RuleObj;
}

namespace lmx::bridge {


using runtime::MathErrorCode;
template <typename T>
struct ObjectRelease {
    void operator()(T* value) const noexcept {
        if (value) value->release();
    }
};

template <typename T>
using OwnedObject = std::unique_ptr<T, ObjectRelease<T>>;

template <typename T, typename... Args>
OwnedObject<T> make_owned_object(Args&&... args) {
    return OwnedObject<T>(new T(std::forward<Args>(args)...));
}

template <typename T>
runtime::Value take_object_value(
    OwnedObject<T> value, runtime::ValueKind kind = runtime::ValueKind::Obj) noexcept {
    runtime::Value result(value.get(), kind);
    value.release();
    return result;
}

template <typename T>
OwnedObject<T> adopt_object(T* value) noexcept {
    return OwnedObject<T>(value);
}

using runtime::MathError;

const runtime::Value& borrow_value(const LmValue* value);
LmValue* owned_value(runtime::Value value);
runtime::Value take_value(LmValue* value);
runtime::Value object_value(runtime::Object* value);
LmValue* owned_object(runtime::Object* value);
LmValue* value_error(runtime::MathError error) noexcept;
LmValue* value_current_exception(const char* operation) noexcept;
LmStatus value_status(runtime::MathErrorCode code) noexcept;
runtime::MathErrorCode value_error_code(LmStatus status);

inline const runtime::Value* checked_function(const runtime::Value* handle) {
    const auto& value = *handle;
    const bool pointer = (value.kind == runtime::ValueKind::Function ||
                          value.kind == runtime::ValueKind::NativeFunction) && value.c_ptr;
    const bool symbolic = value.kind == runtime::ValueKind::Obj && value.obj &&
                          value.obj->get_kind() == runtime::ObjectKind::SymbolicFunction;
    if (!pointer && !symbolic)
        throw runtime::VmFault(runtime::MathError{
            runtime::MathErrorCode::DomainError, "native argument", "expected function"});
    return &value;
}

template <typename T>
T* checked_object(const runtime::Value* handle) {
    using U = std::remove_const_t<T>;
    const auto& value = *handle;
    uint32_t kind;
    if constexpr (std::is_same_v<U, runtime::ArrayObj>) kind = runtime::ObjectKind::Array;
    else if constexpr (std::is_same_v<U, runtime::TupleObj>) kind = runtime::ObjectKind::Tuple;
    else if constexpr (std::is_same_v<U, runtime::TableObj>) kind = runtime::ObjectKind::Table;
    else if constexpr (std::is_same_v<U, runtime::MathErrorObj>) kind = runtime::ObjectKind::MathError;
    else if constexpr (std::is_same_v<U, runtime::RandomObj>) kind = runtime::ObjectKind::Random;
    else if constexpr (std::is_same_v<U, runtime::AssumptionsObj>) kind = runtime::ObjectKind::Assumptions;
    else if constexpr (std::is_same_v<U, runtime::LiteralObj>) kind = runtime::ObjectKind::Literal;
    else if constexpr (std::is_same_v<U, runtime::StringObj>) kind = runtime::ObjectKind::String;
    else if constexpr (std::is_same_v<U, runtime::AdtObj>) kind = runtime::ObjectKind::Adt;
    else if constexpr (std::is_same_v<U, runtime::SparseMatrixObj>) kind = runtime::ObjectKind::Sparse;
    else if constexpr (std::is_same_v<U, runtime::RuleObj>) kind = runtime::ObjectKind::Rule;
    else static_assert(std::is_same_v<U, void>, "unsupported native object");
    if (!runtime::is_object_value_kind(value.kind) || !value.obj || value.obj->get_kind() != kind)
        throw runtime::VmFault(runtime::MathError{
            runtime::MathErrorCode::DomainError, "native argument", "unexpected object type"});
    return static_cast<T*>(value.obj);
}

template<class T>
T* checked_object(const LmValue* handle) {
    return checked_object<T>(&borrow_value(handle));
}

inline lmcas::Expression math_argument(const runtime::Value* value) {
    return runtime::numeric_expression(*value);
}

inline lmcas::Expression math_argument(const LmValue* value) {
    return math_argument(&borrow_value(value));
}

template<class T>
T kernel_take(lmcas::Outcome<T> result, const char* operation) {
    if (!result) throw runtime::VmFault(runtime::math_error(result.error(), operation));
    return std::move(result).value();
}

inline void kernel_take(lmcas::Outcome<void> result, const char* operation) {
    if (!result) throw runtime::VmFault(runtime::math_error(result.error(), operation));
}

template <typename F>
LmValue* abi_value_call(const char* operation, F&& call) noexcept {
    try {
        runtime::MathScope scope;
        return owned_value(std::forward<F>(call)());
    } catch (...) {
        return value_current_exception(operation);
    }
}

}
