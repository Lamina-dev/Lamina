#include "runtime/builtin.hpp"
#include "runtime/math_context.hpp"
#include <algorithm>

namespace lmx::runtime {
namespace builtins {
#define LMX_BUILTIN(module, implementation, name, key, signature, policy) Value implementation(BuiltinArgs);
#include "builtins.inc"
#undef LMX_BUILTIN
}

const Builtin* find_builtin(std::string_view key) noexcept {
    static constexpr Builtin bindings[] = {
#define LMX_BUILTIN(module, implementation, name, key, signature, policy) \
        {"std." #module, #name, "@" #module "." #key, signature, ConditionPolicy::policy, builtins::implementation},
#include "builtins.inc"
#undef LMX_BUILTIN
    };
    const auto it = std::ranges::find(bindings, key, &Builtin::key);
    return it == std::end(bindings) ? nullptr : it;
}

Value call_builtin(const Builtin& builtin, const Value* end, size_t count) {
    MathScope scope;
    return inherit_math_info(builtin.invoke({end}), end, count, builtin.policy);
}

}
