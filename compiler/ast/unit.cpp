#include "unit.hpp"

#include <algorithm>
#include <lmcas/text.hpp>
#include <sstream>

namespace lmx {
namespace {

const lmcas::units::UnitDefinition& dimensionless_unit() {
    static const auto unit = [] {
        runtime::MathScope scope;
        auto& context = scope.context();
        return compiler_math(lmcas::units::definition({},
            compiler_math(lmcas::integer(1, context)), context));
    }();
    return unit;
}

} // namespace

std::string UnitSpec::to_string() const {
    if (factors.empty()) return "1";
    std::ostringstream output;
    bool first = true;
    for (const auto& factor : factors) {
        if (!first) output << '*';
        output << factor.name;
        if (factor.exponent != 1) output << '^' << factor.exponent;
        first = false;
    }
    return output.str();
}

lmcas::Expression exact_literal_value(const std::string& text) {
    runtime::MathScope scope;
    if (text.find('_') == std::string::npos)
        return compiler_math(lmcas::exact(text, scope.context()));
    auto normalized = text;
    std::erase(normalized, '_');
    return compiler_math(lmcas::exact(normalized, scope.context()));
}

UnitDefinition::UnitDefinition() : value(dimensionless_unit()) {}

std::string UnitDefinition::encode() const {
    runtime::MathScope scope;
    auto& context = scope.context();
    std::string record;
    const auto append_size = [&](const size_t size) {
        if (size > UINT32_MAX)
            throw runtime::VmFault({runtime::MathErrorCode::ResourceLimit, "compiler", "unit record too large"});
        for (unsigned shift = 0; shift < 32; shift += 8)
            record.push_back(static_cast<char>(static_cast<uint32_t>(size) >> shift));
    };
    const auto append = [&](const std::string_view bytes) {
        append_size(bytes.size());
        record.append(bytes);
    };
    append(compiler_math(lmcas::encode(value.scale_to_base(), context)));
    append_size(value.dimension().powers().size());
    for (const auto& power : value.dimension().powers()) {
        append(power.name);
        append(compiler_math(lmcas::encode(power.exponent, context)));
    }
    return record;
}

UnitSystem::UnitSystem() {
    runtime::MathScope scope;
    for (const auto* name : {"1", "m", "km", "cm", "mm", "s", "min", "h",
                             "kg", "g", "A", "K", "mol", "cd", "N", "Pa",
                             "J", "C", "F", "H"}) {
        units_.emplace(name, UnitDefinition{
            compiler_math(lmcas::units::resolve(name, scope.context())), name});
    }
}

bool UnitSystem::contains(const std::string& name) const noexcept {
    return units_.contains(name);
}

bool UnitSystem::declare_base(const std::string& name,
                              const std::string& dimension_name) {
    if (name.empty() || contains(name)) return false;
    runtime::MathScope scope;
    auto& context = scope.context();
    auto definition = compiler_math(lmcas::units::definition(
        compiler_math(lmcas::units::base_dimension(dimension_name, context)),
        compiler_math(lmcas::integer(1, context)), context));
    const auto inserted = units_.emplace(name, UnitDefinition{std::move(definition), name}).second;
    if (inserted) explicit_declarations_.insert(name);
    return inserted;
}

bool UnitSystem::declare_derived(const std::string& name,
                                 UnitDefinition definition) {
    if (name.empty() || explicit_declarations_.contains(name)) return false;
    definition.display_unit = name;
    if (const auto existing = units_.find(name); existing != units_.end()) {
        if (!lmcas::units::same_structure(existing->second.value.dimension(), definition.value.dimension()) ||
            !lmcas::same_structure(existing->second.value.scale_to_base(), definition.value.scale_to_base()))
            return false;
        explicit_declarations_.insert(name);
        return true;
    }
    const auto inserted = units_.emplace(name, std::move(definition)).second;
    if (inserted) explicit_declarations_.insert(name);
    return inserted;
}

std::optional<UnitDefinition> UnitSystem::resolve(const std::string& name) const noexcept {
    const auto found = units_.find(name);
    if (found == units_.end()) return std::nullopt;
    return found->second;
}

std::optional<UnitDefinition> UnitSystem::resolve(const UnitSpec& spec) const {
    if (spec.factors.empty()) return UnitDefinition{};
    UnitDefinition result;
    result.display_unit = spec.to_string();
    runtime::MathScope scope;
    auto& context = scope.context();
    for (const auto& factor : spec.factors) {
        const auto definition = resolve(factor.name);
        if (!definition) return std::nullopt;
        auto power = compiler_math(lmcas::units::power(definition->value,
            compiler_math(lmcas::integer(factor.exponent, context)), context));
        result.value = compiler_math(lmcas::units::multiply(result.value, power, context));
    }
    return result;
}

void UnitSystem::import_unit(const std::string& qualified_name,
                             UnitDefinition definition) {
    definition.display_unit = qualified_name;
    units_.emplace(qualified_name, std::move(definition));
}

} // namespace lmx
