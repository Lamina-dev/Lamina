#include "bridge/mathematics_error.hpp"

#include "runtime/object/StringObj.hpp"

#include <utility>
#include <exception>
#include <new>
#include <string_view>
#include <vector>

namespace lmx::bridge {
namespace {


runtime::AdtObj* make_result_ok(std::vector<runtime::Value> fields) {
    return new runtime::AdtObj("Result", "Ok", std::move(fields));
}

}


runtime::AdtObj* make_mathematics_error(const MathErrorCode code,
                                        std::string operation,
                                        std::string message) {
    std::vector<runtime::Value> code_fields;
    auto code_value = make_owned_object<runtime::AdtObj>(
        adt_type::MathErrorCode, std::string(runtime::math_error_name(code)), std::move(code_fields));
    std::vector<runtime::Value> error_fields;
    error_fields.emplace_back(take_object_value(std::move(code_value)));
    error_fields.emplace_back(take_object_value(
        make_owned_object<runtime::StringObj>(std::move(operation))));
    error_fields.emplace_back(take_object_value(
        make_owned_object<runtime::StringObj>(std::move(message))));
    return new runtime::AdtObj(
        adt_type::MathError, "MathError", std::move(error_fields));
}

runtime::AdtObj* result_error(const MathErrorCode code, std::string operation,
                              std::string message) {
    auto error = adopt_object(make_mathematics_error(
        code, std::move(operation), std::move(message)));
    std::vector<runtime::Value> fields;
    fields.emplace_back(take_object_value(std::move(error)));
    return new runtime::AdtObj("Result", "Err", std::move(fields));
}

runtime::AdtObj* result_error(runtime::MathError error) {
    return result_error(error.code, std::move(error.operation), std::move(error.message));
}

runtime::AdtObj* result_error(const lmcas::Failure& error, const char* operation) {
    return result_error(runtime::math_error(error, operation));
}
runtime::AdtObj* c_abi_error(const MathErrorCode code,
                             const char* operation,
                             const char* message) noexcept {
    try {
        return result_error(
            code, operation ? operation : "bridge",
            message ? message : "unknown bridge failure");
    } catch (...) {
        return nullptr;
    }
}


runtime::AdtObj* c_abi_current_exception(
    const char* operation) noexcept {
    try {
        throw;
    } catch (const lmcas::Failure& error) {
        try { return result_error(error, operation); }
        catch (...) { return nullptr; }
    } catch (const runtime::VmFault& error) {
        if (error.math_error()) {
            const auto& failure = *error.math_error();
            return c_abi_error(failure.code, failure.operation.c_str(),
                               failure.message.c_str());
        }
        return c_abi_error(MathErrorCode::InternalError, operation, error.what());
    } catch (const std::bad_alloc&) {
        return c_abi_error(MathErrorCode::AllocationFailure, operation,
                           "bridge allocation failed");
    } catch (const std::exception& error) {
        return c_abi_error(
            MathErrorCode::InternalError, operation, error.what());
    } catch (...) {
        return c_abi_error(MathErrorCode::InternalError, operation,
                           "unknown bridge exception");
    }
}

runtime::AdtObj* result_ok(runtime::Value value) {
    std::vector<runtime::Value> fields;
    fields.push_back(std::move(value));
    return make_result_ok(std::move(fields));
}

runtime::AdtObj* result_ok(const LmInt value) {
    std::vector<runtime::Value> fields;
    fields.emplace_back(value);
    return make_result_ok(std::move(fields));
}

runtime::AdtObj* result_ok(const bool value) {
    std::vector<runtime::Value> fields;
    fields.emplace_back(value);
    return make_result_ok(std::move(fields));
}

runtime::AdtObj* result_ok(runtime::Object* value,
                           const runtime::ValueKind kind) {
    auto owned = adopt_object(value);
    std::vector<runtime::Value> fields;
    fields.emplace_back(take_object_value(std::move(owned), kind));
    return make_result_ok(std::move(fields));
}

}
