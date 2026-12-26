#pragma once
#include <stdexcept>
#include <string>
#include "lmx.h"
#include <optional>
#include <lmcas/outcome.hpp>

namespace lmx::runtime {

enum class MathErrorCode {
    InvalidArgument, ParseError, UnboundSymbol, DomainError,
    DimensionMismatch, UnitInvalid, UnitStripTypeMismatch,
    SetElementTypeMismatch, SetOperandTypeMismatch, SetElementNotHashable,
    UnsupportedExpression, Inconclusive, ResourceLimit, Cancelled,
    NumericalFailure, SingularMatrix, NotPositiveDefinite, ConvergenceFailure,
    IndexOutOfBounds, EmptyInput, CallbackFailure, InternalError,
    ConflictingRules, InvalidPatternVariables, AllocationFailure, NumericalRange
};

struct SourceLocation {
    std::string file;
    uint32_t line;
    uint32_t column;
};

enum class RuntimeErrorType {
    ModuleLoad,
    CanNotCalling,
    IndexOutOfRange,
    Construct,
    Runtime,
};
constexpr const char* error_str[] = {
    "ModuleLoaderError", "CanNotCalling", "IndexOutOfRange", "Construct",
    "Runtime"
};

struct MathError {
    MathErrorCode code;
    std::string operation;
    std::string message;
    std::optional<SourceLocation> location{};
    std::optional<RuntimeErrorType> cause{};
    std::size_t offset{};
    std::uint32_t numeric_status{};

    [[nodiscard]] std::string to_string() const;
};

const char* math_error_name(MathErrorCode code) noexcept;
MathErrorCode math_error_code(const lmcas::Failure& error) noexcept;
MathError math_error(const lmcas::Failure& error, const char* operation);

class VmFault final : public std::runtime_error {
    friend class LaminaVM;
    RuntimeErrorType type_;
    std::string text_;
    std::optional<MathError> math_error_;

public:
    VmFault(const RuntimeErrorType type, std::string text)
        : std::runtime_error(std::string(error_str[static_cast<std::size_t>(type)]) +
                             "Error: " + text),
          type_(type),
          text_(std::move(text)) {}

    explicit VmFault(MathError error)
        : std::runtime_error(error.to_string()),
          type_(RuntimeErrorType::Runtime), math_error_(std::move(error)) {}

    [[nodiscard]] const std::optional<MathError>& math_error() const noexcept {
        return math_error_;
    }

    [[nodiscard]] RuntimeErrorType type() const noexcept { return type_; }
    [[nodiscard]] const std::string& text() const noexcept {
        return math_error_ ? math_error_->message : text_;
    }

    [[nodiscard]] MathError take_callback_error() {
        if (math_error_) return std::move(*math_error_);
        return {MathErrorCode::CallbackFailure, "callback", std::move(text_), {}, type_};
    }

    void add_numeric_status(std::uint32_t status) noexcept {
        if (math_error_) math_error_->numeric_status |= status;
    }
};

[[noreturn]] LMX_INLINE void VM_ERROR(const RuntimeErrorType type,
                                      const std::string& message) {
    throw VmFault(type, message);
}

}
