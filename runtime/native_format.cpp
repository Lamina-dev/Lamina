#include "native_format.hpp"
#include "error.hpp"
#include "math_context.hpp"
#include "numeric.hpp"
#include "object/StringObj.hpp"
#include <lmcas/numbers.hpp>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cwchar>
#include <limits>
#include <span>
#include <type_traits>

namespace lmx::runtime {
namespace {

enum class FormatArg : uint8_t {
    None, Int, UInt, Long, ULong, LongLong, ULongLong, Double, Text, Pointer, NonnullPointer
};
enum class Length { None, HH, H, L, LL, J, Z, T, BigL };

[[noreturn]] void invalid(const char* message) {
    throw VmFault(MathError{MathErrorCode::InvalidArgument, "native printf", message});
}

[[noreturn]] void range_error() {
    throw VmFault(MathError{MathErrorCode::NumericalRange, "native printf", "integer is outside format argument range"});
}

template<class T>
constexpr FormatArg integer_kind() {
    using Promoted = decltype(+T{});
    if constexpr (std::is_same_v<Promoted, int>) return FormatArg::Int;
    else if constexpr (std::is_same_v<Promoted, unsigned int>) return FormatArg::UInt;
    else if constexpr (std::is_same_v<Promoted, long>) return FormatArg::Long;
    else if constexpr (std::is_same_v<Promoted, unsigned long>) return FormatArg::ULong;
    else if constexpr (std::is_same_v<Promoted, long long>) return FormatArg::LongLong;
    else {
        static_assert(std::is_same_v<Promoted, unsigned long long>);
        return FormatArg::ULongLong;
    }
}

FormatArg integer_kind(Length length, bool is_unsigned) {
    switch (length) {
    case Length::None: return is_unsigned ? integer_kind<unsigned int>() : integer_kind<int>();
    case Length::HH: return is_unsigned ? integer_kind<unsigned char>() : integer_kind<signed char>();
    case Length::H: return is_unsigned ? integer_kind<unsigned short>() : integer_kind<short>();
    case Length::L: return is_unsigned ? integer_kind<unsigned long>() : integer_kind<long>();
    case Length::LL: return is_unsigned ? integer_kind<unsigned long long>() : integer_kind<long long>();
    case Length::J: return is_unsigned ? integer_kind<uintmax_t>() : integer_kind<intmax_t>();
    case Length::Z: return is_unsigned ? integer_kind<size_t>() : integer_kind<std::make_signed_t<size_t>>();
    case Length::T: return is_unsigned ? integer_kind<std::make_unsigned_t<ptrdiff_t>>() : integer_kind<ptrdiff_t>();
    case Length::BigL: invalid("invalid integer length modifier");
    }
    invalid("invalid integer length modifier");
}

bool digit(char c) noexcept { return c >= '0' && c <= '9'; }

// Zero denotes an unnumbered argument. Width digits are left for the caller.
size_t position(const char*& format) {
    const auto* p = format;
    size_t index = 0;
    while (digit(*p)) {
        if (index <= UINT8_MAX) index = index * 10 + static_cast<unsigned>(*p - '0');
        ++p;
    }
    if (*p != '$') return 0;
    if (p == format || index == 0 || index > UINT8_MAX) invalid("invalid argument position");
    format = p + 1;
    return index;
}

size_t parse_format(const char* format, std::span<FormatArg> kinds) {
    size_t next = 0;
    size_t used = 0;
    bool numbered = false;
    bool sequential = false;
    const auto argument = [&](size_t index, FormatArg kind) {
        if (index) {
            numbered = true;
            --index;
        } else {
            sequential = true;
            index = next++;
        }
        if (numbered && sequential) invalid("mixed numbered and unnumbered arguments");
        if (index >= kinds.size()) invalid("not enough format arguments");
        if (kinds[index] != FormatArg::None && kinds[index] != kind)
            invalid("conflicting format argument types");
        kinds[index] = kind;
        if (used <= index) used = index + 1;
    };
    while (*format) {
        if (*format++ != '%') continue;
        if (*format == '%') { ++format; continue; }
        const auto index = position(format);
        bool decorated = false;
        while (*format == '-' || *format == '+' || *format == ' ' ||
               *format == '#' || *format == '0' || *format == '\'') {
            decorated = true;
            ++format;
        }
        if (*format == '*') {
            decorated = true;
            ++format;
            argument(position(format), FormatArg::Int);
        } else {
            while (digit(*format)) { decorated = true; ++format; }
        }
        if (*format == '.') {
            decorated = true;
            ++format;
            if (*format == '*') {
                ++format;
                argument(position(format), FormatArg::Int);
            } else {
                while (digit(*format)) ++format;
            }
        }
        auto length = Length::None;
        switch (*format) {
        case 'h': length = *++format == 'h' ? (++format, Length::HH) : Length::H; break;
        case 'l': length = *++format == 'l' ? (++format, Length::LL) : Length::L; break;
        case 'j': length = Length::J; ++format; break;
        case 'z': length = Length::Z; ++format; break;
        case 't': length = Length::T; ++format; break;
        case 'L': length = Length::BigL; ++format; break;
        default: break;
        }
        FormatArg kind;
        switch (*format) {
        case 'd': case 'i': kind = integer_kind(length, false); break;
        case 'u': case 'o': case 'x': case 'X': kind = integer_kind(length, true); break;
        case 'f': case 'F': case 'e': case 'E': case 'g': case 'G': case 'a': case 'A':
            if (length == Length::BigL) {
                if constexpr (sizeof(long double) != sizeof(double) ||
                              std::numeric_limits<long double>::digits != std::numeric_limits<double>::digits)
                    throw VmFault(MathError{MathErrorCode::UnsupportedExpression, "native printf",
                                            "dyncall does not support long double arguments"});
            } else if (length != Length::None && length != Length::L) {
                invalid("invalid floating-point length modifier");
            }
            kind = FormatArg::Double;
            break;
        case 'c':
            if (length == Length::L) kind = integer_kind<wint_t>();
            else if (length == Length::None) kind = FormatArg::Int;
            else invalid("invalid character length modifier");
            break;
        case 's':
            if (length == Length::L) kind = FormatArg::NonnullPointer;
            else if (length == Length::None) kind = FormatArg::Text;
            else invalid("invalid string length modifier");
            break;
        case 'p':
            if (length != Length::None) invalid("invalid pointer length modifier");
            kind = FormatArg::Pointer;
            break;
        case 'n':
            if (decorated) invalid("flags, width and precision are invalid for %n");
            (void)integer_kind(length, false);
            kind = FormatArg::NonnullPointer;
            break;
        default: invalid("invalid format conversion");
        }
        ++format;
        argument(index, kind);
    }
    for (size_t i = 0; i < used; ++i)
        if (kinds[i] == FormatArg::None) invalid("missing numbered argument type");
    return used;
}

const StringObj* text_value(const Value& value) noexcept {
    if (value.kind == ValueKind::Obj && value.obj && value.obj->get_kind() == ObjectKind::String)
        return static_cast<const StringObj*>(value.obj);
    return nullptr;
}

bool is_condition(const Value& value) noexcept {
    if (value.kind == ValueKind::Bool) return true;
    if (value.kind != ValueKind::Math) return false;
    const auto shape = value.math_val.shape();
    return shape && shape->kind == lmcas::ShapeKind::Proposition;
}

template<class T>
T signed_integer(const Value& value) {
    const auto number = is_condition(value) ? static_cast<int64_t>(condition_value(value))
        : concrete_integer(value, "native printf");
    if (number < std::numeric_limits<T>::min() || number > std::numeric_limits<T>::max()) range_error();
    return static_cast<T>(number);
}

template<class T>
T unsigned_integer(const Value& value) {
    uint64_t number;
    if (is_condition(value)) number = condition_value(value);
    else {
        MathScope scope;
        auto expression = numeric_expression(value);
        const auto shape = expression.shape();
        if (!shape) throw VmFault(MathError{MathErrorCode::Inconclusive,
            "native printf", "numeric shape is unknown"});
        if (shape->kind != lmcas::ShapeKind::Scalar || expression.kind() == lmcas::ExpressionKind::Quantity)
            throw VmFault(MathError{MathErrorCode::DomainError,
                "native printf", "expected a numeric scalar"});
        auto result = lmcas::numbers::to_uint64(std::move(expression), scope.context());
        if (!result) throw VmFault(math_error(result.error(), "native printf"));
        if (!result.value()) throw VmFault(MathError{MathErrorCode::Inconclusive,
            "native printf", "integer value is not concrete"});
        number = *result.value();
    }
    if (number > std::numeric_limits<T>::max()) range_error();
    return static_cast<T>(number);
}

}

void native_format_args(DCCallVM* call_vm, const Value* arguments_end, uint8_t argc,
                        std::vector<std::string>& temporary_text) {
    if (!argc) invalid("missing format string");
    const auto* format = text_value(arguments_end[-1]);
    if (!format) invalid("expected a text format string");
    std::array<FormatArg, UINT8_MAX> kinds{};
    const auto count = parse_format(format->c_str(), std::span(kinds.data(), argc - 1));
    size_t text_count = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto& value = arguments_end[-2 - static_cast<ptrdiff_t>(i)];
        if (kinds[i] == FormatArg::Text && !text_value(value) && value.kind != ValueKind::C_Ptr)
            ++text_count;
    }
    // Reserve once so subsequent display strings cannot invalidate SSO pointers.
    temporary_text.reserve(text_count);
    for (size_t i = 0; i < count; ++i) {
        const auto& value = arguments_end[-2 - static_cast<ptrdiff_t>(i)];
        switch (kinds[i]) {
        case FormatArg::Int: dcArgInt(call_vm, signed_integer<DCint>(value)); break;
        case FormatArg::UInt:
            dcArgInt(call_vm, std::bit_cast<DCint>(unsigned_integer<DCuint>(value))); break;
        case FormatArg::Long: dcArgLong(call_vm, signed_integer<DClong>(value)); break;
        case FormatArg::ULong:
            dcArgLong(call_vm, std::bit_cast<DClong>(unsigned_integer<DCulong>(value))); break;
        case FormatArg::LongLong: dcArgLongLong(call_vm, signed_integer<DClonglong>(value)); break;
        case FormatArg::ULongLong:
            dcArgLongLong(call_vm, std::bit_cast<DClonglong>(unsigned_integer<DCulonglong>(value))); break;
        case FormatArg::Double: dcArgDouble(call_vm, numeric_real(value, "native printf")); break;
        case FormatArg::Text:
            if (const auto* text = text_value(value)) {
                dcArgPointer(call_vm, const_cast<char*>(text->c_str()));
                break;
            }
            if (value.kind != ValueKind::C_Ptr) {
                temporary_text.push_back(value.to_string());
                dcArgPointer(call_vm, temporary_text.back().data());
                break;
            }
            [[fallthrough]];
        case FormatArg::NonnullPointer:
            if (value.kind != ValueKind::C_Ptr || !value.c_ptr) invalid("expected a non-null pointer");
            dcArgPointer(call_vm, value.c_ptr);
            break;
        case FormatArg::Pointer:
            if (value.kind != ValueKind::C_Ptr) invalid("expected a pointer");
            dcArgPointer(call_vm, value.c_ptr);
            break;
        case FormatArg::None: invalid("missing format argument type");
        }
    }
}

}
