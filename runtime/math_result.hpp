#pragma once

#include "math_set.hpp"
#include "object/adt.hpp"
#include <lmcas/ode_solution.hpp>
#include <lmcas/series.hpp>

namespace lmx::runtime {

struct UnsolvedOde {};
struct SeriesSource { lmcas::Expression value, remainder; };

struct MathSource {
    std::variant<SeriesSource, lmcas::ode::SymbolicSolution, UnsolvedOde> data;

    explicit MathSource(SeriesSource series) : data(std::move(series)) {}
    explicit MathSource(lmcas::ode::SymbolicSolution solution) : data(std::move(solution)) {}
    explicit MathSource(UnsolvedOde held) : data(held) {}
};

inline const SeriesSource* series_source(const Value& value) {
    const auto& info = value.math_info;
    return info && info->source ? std::get_if<SeriesSource>(&info->source->data) : nullptr;
}

inline const lmcas::ode::SymbolicSolution* ode_source(const Value& value) {
    const auto& info = value.math_info;
    return info && info->source ? std::get_if<lmcas::ode::SymbolicSolution>(&info->source->data) : nullptr;
}

inline bool is_unsolved_ode(const Value& value) {
    const auto& info = value.math_info;
    return info && info->source && std::holds_alternative<UnsolvedOde>(info->source->data);
}

Value series_value(lmcas::analysis::SeriesExpansion series);
Value unsolved_ode(Value value);
bool is_parameter_condition(const lmcas::semantics::Condition& condition,
                            std::span<const lmcas::Expression> parameters);
Value ode_solution_value(lmcas::ode::SymbolicSolution solution);
Value held_call(std::string_view operation, const Value* end, size_t count);
std::string display_math_source(const Value& value);
std::string display_math_record(const AdtObj& record);

} // namespace lmx::runtime
