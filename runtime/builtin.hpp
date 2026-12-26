#pragma once

#include "error.hpp"
#include "numeric.hpp"
#include <span>

namespace lmx::runtime {

struct BuiltinArgs {
    const Value* end;
    const Value& operator[](size_t i) const {
        const auto& value = end[-1 - static_cast<ptrdiff_t>(i)];
        if (is_object_value_kind(value.kind) && !value.obj)
            throw VmFault(MathError{MathErrorCode::InvalidArgument, "native argument", "null argument"});
        return value;
    }
};

struct Builtin {
    std::string_view module;
    std::string_view name;
    std::string_view key;
    std::string_view signature;
    ConditionPolicy policy;
    Value (*invoke)(BuiltinArgs);
};

const Builtin* find_builtin(std::string_view key) noexcept;
bool builtin_signature_matches(std::span<const NativeContract> contracts, std::string_view signature);
Value call_builtin(const Builtin& builtin, const Value* end, size_t count);

}
