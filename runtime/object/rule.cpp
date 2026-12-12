#include "rule.hpp"
#include "../error.hpp"
#include "../math_context.hpp"
#include <lmcas/text.hpp>

namespace lmx::runtime {

std::string RuleObj::to_string() const {
    MathScope scope;
    auto left = lmcas::display(rule_.left(), scope.context());
    if (!left) throw VmFault(math_error(left.error(), "rule.display"));
    auto right = lmcas::display(rule_.right(), scope.context());
    if (!right) throw VmFault(math_error(right.error(), "rule.display"));
    auto result = std::move(left).value();
    result += " => ";
    result += right.value();
    return result;
}

} // namespace lmx::runtime
