#pragma once

#include <lmcas/units.hpp>
#include "../../runtime/math_context.hpp"
#include "../../runtime/error.hpp"
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace lmx {

struct UnitFactor {
    std::string name;
    int exponent{1};
};

struct UnitSpec {
    std::vector<UnitFactor> factors;

    [[nodiscard]] std::string to_string() const;
    [[nodiscard]] bool empty() const noexcept { return factors.empty(); }
};

template<class T>
T compiler_math(lmcas::Outcome<T> result) {
    if (!result) throw runtime::VmFault(runtime::math_error(result.error(), "compiler"));
    return std::move(result).value();
}

[[nodiscard]] lmcas::Expression exact_literal_value(const std::string& text);

struct UnitDefinition {
    lmcas::units::UnitDefinition value;
    std::string display_unit{"1"};

    UnitDefinition();
    UnitDefinition(lmcas::units::UnitDefinition value, std::string display_unit)
        : value(std::move(value)), display_unit(std::move(display_unit)) {}
    [[nodiscard]] std::string encode() const;
    bool operator==(const UnitDefinition& other) const noexcept {
        return display_unit == other.display_unit &&
            lmcas::units::same_structure(value.dimension(), other.value.dimension()) &&
            lmcas::same_structure(value.scale_to_base(), other.value.scale_to_base());
    }
};

class UnitSystem {
    std::unordered_map<std::string, UnitDefinition> units_;
    std::unordered_set<std::string> explicit_declarations_;

public:
    UnitSystem();

    [[nodiscard]] bool contains(const std::string& name) const noexcept;
    [[nodiscard]] bool declare_base(const std::string& name,
                                    const std::string& dimension_name);
    [[nodiscard]] bool declare_derived(const std::string& name,
                                       UnitDefinition definition);
    [[nodiscard]] std::optional<UnitDefinition> resolve(const UnitSpec& spec) const;
    [[nodiscard]] std::optional<UnitDefinition> resolve(const std::string& name) const noexcept;
    void import_unit(const std::string& qualified_name, UnitDefinition definition);
};

} // namespace lmx
