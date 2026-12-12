#include "bridge/calculus_internal.hpp"
#include "bridge/cas/conditions.hpp"
#include "runtime/object/table.hpp"
#include <lmcas/affine_geometry.hpp>
#include <lmcas/surface_geometry.hpp>
#include <lmcas/differential_geometry.hpp>
#include <lmcas/extrema.hpp>
#include <lmcas/vector_integrals.hpp>

using namespace lmx::bridge;
using namespace lmx::bridge::calculus_internal;
using lmx::runtime::math_context;
using lmx::runtime::TableObj;

namespace {
AdtObj* geometry_result(lmcas::semantics::Result result, bool array, const char* operation) {
    auto value = array ? vector_value(result.expression(), operation) : Value(result.expression());
    return result_ok(geometry_result_value(std::move(value), result.conditions(), result.kind()));
}

AdtObj* plane_result(lmcas::geometry::Plane plane, const char* operation) {
    return result_ok(new AdtObj(adt_type::Plane, "Plane", {
        vector_value(plane.normal, operation), Value(std::move(plane.constant)),
        conditions_value(plane.conditions)}), ValueKind::Obj);
}

lmcas::IntegrationDomain bounds(lmcas::Expression variable, const LmValue* values, const char* operation) {
    auto endpoints = array_expressions(checked_object<ArrayObj>(values), operation);
    if (endpoints.size() != 2)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "bounds must contain two endpoints"});
    return {std::move(variable), std::move(endpoints[0]), std::move(endpoints[1])};
}

const LmValue* argument(const Value& value) {
    return reinterpret_cast<const LmValue*>(&value);
}

const std::vector<Value>& affine_fields(const LmValue* value, const char* type, const char* constructor,
    const char* operation) {
    const auto* object = checked_object<AdtObj>(value);
    if (object->type_name() != type || object->constructor() != constructor || object->fields().size() != 3)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "invalid affine geometry object"});
    return object->fields();
}

std::vector<lmcas::semantics::Condition> affine_conditions(const Value& value, const char* operation) {
    const auto& entries = checked_object<ArrayObj>(argument(value))->values();
    std::vector<lmcas::semantics::Condition> conditions;
    conditions.reserve(entries.size());
    for (const auto& entry : entries)
        conditions.push_back(cas::condition_argument(argument(entry), operation));
    return conditions;
}

lmcas::geometry::Line line_argument(const LmValue* value, const char* operation) {
    const auto& fields = affine_fields(value, adt_type::Line, "Line", operation);
    return {vector_argument(argument(fields[0]), operation), vector_argument(argument(fields[1]), operation),
        affine_conditions(fields[2], operation)};
}

lmcas::geometry::Plane plane_argument(const LmValue* value, const char* operation) {
    const auto& fields = affine_fields(value, adt_type::Plane, "Plane", operation);
    return {vector_argument(argument(fields[0]), operation), math_argument(argument(fields[1])),
        affine_conditions(fields[2], operation)};
}

const char* classification_name(lmcas::calculus::ExtremumClassification classification) {
    using Kind = lmcas::calculus::ExtremumClassification;
    switch (classification) {
    case Kind::LocalMinimum: return "minimum";
    case Kind::LocalMaximum: return "maximum";
    case Kind::Saddle: return "saddle";
    case Kind::Degenerate: return "degenerate";
    case Kind::Inconclusive: return "inconclusive";
    }
    return "inconclusive";
}
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_vector_angle(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::geometry::angle(vector_argument(lhs, operation), vector_argument(rhs, operation), math_context()), operation), operation);
        return geometry_result(std::move(result), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_vector_dot(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::geometry::dot(vector_argument(lhs, operation), vector_argument(rhs, operation), math_context()), operation), operation);
        return geometry_result(std::move(result), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_vector_cross(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::geometry::cross(vector_argument(lhs, operation), vector_argument(rhs, operation), math_context()), operation), operation);
        return geometry_result(std::move(result), true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_vector_project(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::geometry::project(
            vector_argument(lhs, operation), vector_argument(rhs, operation), math_context()), operation), operation);
        return geometry_result(std::move(result), true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_scalar_project(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::geometry::scalar_project(
            vector_argument(lhs, operation), vector_argument(rhs, operation), math_context()), operation), operation);
        return geometry_result(std::move(result), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_vector_mixed(const LmValue* a, const LmValue* b, const LmValue* c) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::geometry::mixed(vector_argument(a, operation),
            vector_argument(b, operation), vector_argument(c, operation), math_context()), operation), operation);
        return geometry_result(std::move(result), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_point_plane_distance(const LmValue* point, const LmValue* plane) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::geometry::point_plane_distance(
            vector_argument(point, operation), plane_argument(plane, operation), math_context()), operation), operation);
        return geometry_result(std::move(result), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_line_from_two_points(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto line = require_value(kernel_take(lmcas::geometry::line_from_points(
            vector_argument(lhs, operation), vector_argument(rhs, operation), math_context()), operation), operation);
        return result_ok(new AdtObj(adt_type::Line, "Line", {vector_value(line.point, operation),
            vector_value(line.direction, operation), conditions_value(line.conditions)}), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_plane_from_three_points(const LmValue* a, const LmValue* b, const LmValue* c) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return plane_result(require_value(kernel_take(lmcas::geometry::plane_from_points(
            vector_argument(a, operation), vector_argument(b, operation), vector_argument(c, operation), math_context()), operation), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_line_plane_intersection(const LmValue* line, const LmValue* plane) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::geometry::line_plane_intersection(
            line_argument(line, operation), plane_argument(plane, operation), math_context()), operation), operation);
        return geometry_result(std::move(result), true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_skew_lines_distance(const LmValue* first, const LmValue* second) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::geometry::skew_lines_distance(
            line_argument(first, operation), line_argument(second, operation), math_context()), operation), operation);
        return geometry_result(std::move(result), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_dihedral_angle(const LmValue* first, const LmValue* second) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::geometry::dihedral_angle(
            plane_argument(first, operation), plane_argument(second, operation), math_context()), operation), operation);
        return geometry_result(std::move(result), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_surface_normal(const LmValue* surface, const LmValue* variables, const LmValue* point) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::geometry::surface_normal({math_argument(surface), symbols(variables, false, operation)}, vector_argument(point, operation), math_context()), operation), operation);
        return geometry_result(std::move(result), true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_tangent_plane(const LmValue* surface, const LmValue* variables, const LmValue* point) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return plane_result(require_value(kernel_take(lmcas::geometry::tangent_plane(
            {math_argument(surface), symbols(variables, false, operation)}, vector_argument(point, operation), math_context()), operation), operation), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_directional_derivative(const LmValue* value, const LmValue* variables, const LmValue* direction, LmInt order) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = kernel_take(lmcas::calculus::directional_derivative(math_argument(value), symbols(variables, false, operation), vector_argument(direction, operation), index(order, operation, true), math_context()), operation);
        return geometry_result(std::move(result), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_curve_integral_scalar(const LmValue* value, const LmValue* variables, const LmValue* path, const LmValue* parameter, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        lmcas::IntegrationDomain domain{checked_symbol(math_argument(parameter), operation), math_argument(lower), math_argument(upper)};
        auto result = require_value(kernel_take(lmcas::calculus::curve_integral_scalar(math_argument(value),
            symbols(variables, false, operation), vector_argument(path, operation), std::move(domain), math_context()), operation), operation);
        return geometry_result(std::move(result), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_surface_integral_scalar(const LmValue* value, const LmValue* variables, const LmValue* path, const LmValue* u, const LmValue* v, const LmValue* ub, const LmValue* vb) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::surface_integral_scalar(math_argument(value),
            symbols(variables, false, operation), vector_argument(path, operation),
            bounds(checked_symbol(math_argument(u), operation), ub, operation),
            bounds(checked_symbol(math_argument(v), operation), vb, operation), math_context()), operation), operation);
        return geometry_result(std::move(result), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_curve_integral_vector(const LmValue* value, const LmValue* variables, const LmValue* path, const LmValue* parameter, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        lmcas::IntegrationDomain domain{checked_symbol(math_argument(parameter), operation), math_argument(lower), math_argument(upper)};
        auto result = require_value(kernel_take(lmcas::calculus::curve_integral_vector(vector_argument(value, operation),
            symbols(variables, false, operation), vector_argument(path, operation), std::move(domain), math_context()), operation), operation);
        return geometry_result(std::move(result), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_surface_integral_vector(const LmValue* value, const LmValue* variables, const LmValue* path, const LmValue* u, const LmValue* v, const LmValue* ub, const LmValue* vb) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::surface_integral_vector(vector_argument(value, operation),
            symbols(variables, false, operation), vector_argument(path, operation),
            bounds(checked_symbol(math_argument(u), operation), ub, operation),
            bounds(checked_symbol(math_argument(v), operation), vb, operation), math_context()), operation), operation);
        return geometry_result(std::move(result), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_greens_theorem(const LmValue* field, const LmValue* variables, const LmValue* xb, const LmValue* yb) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto coordinates = symbols(variables, false, operation);
        if (coordinates.size() != 2)
            return result_error(MathErrorCode::InvalidArgument, operation, "Green's theorem requires two coordinates");
        auto result = require_value(kernel_take(lmcas::calculus::greens_theorem(vector_argument(field, operation),
            coordinates, bounds(coordinates[0], xb, operation), bounds(coordinates[1], yb, operation), math_context()), operation), operation);
        return geometry_result(std::move(result), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_greens_theorem_area(const LmValue* path, const LmValue* parameter, const LmValue* lower, const LmValue* upper) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        lmcas::IntegrationDomain domain{checked_symbol(math_argument(parameter), operation), math_argument(lower), math_argument(upper)};
        auto result = require_value(kernel_take(lmcas::calculus::greens_theorem_area(
            vector_argument(path, operation), std::move(domain), math_context()), operation), operation);
        return geometry_result(std::move(result), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_divergence_theorem(const LmValue* field, const LmValue* variables, const LmValue* xb, const LmValue* yb, const LmValue* zb) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto coordinates = symbols(variables, false, operation);
        if (coordinates.size() != 3)
            return result_error(MathErrorCode::InvalidArgument, operation, "divergence theorem requires three coordinates");
        std::vector<lmcas::IntegrationDomain> domains{bounds(coordinates[0], xb, operation), bounds(coordinates[1], yb, operation), bounds(coordinates[2], zb, operation)};
        auto result = require_value(kernel_take(lmcas::calculus::divergence_theorem(vector_argument(field, operation), coordinates, domains, math_context()), operation), operation);
        return geometry_result(std::move(result), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_stokes_theorem(const LmValue* field, const LmValue* variables, const LmValue* path, const LmValue* u, const LmValue* v, const LmValue* ub, const LmValue* vb) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::calculus::stokes_theorem(vector_argument(field, operation), symbols(variables, false, operation), vector_argument(path, operation), bounds(checked_symbol(math_argument(u), operation), ub, operation), bounds(checked_symbol(math_argument(v), operation), vb, operation), math_context()), operation), operation);
        return geometry_result(std::move(result), false, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_find_extrema(const LmValue* value, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto coordinates = symbols(variables, false, operation);
        auto result = require_value(kernel_take(lmcas::calculus::find_extrema(math_argument(value), coordinates, math_context()), operation), operation);
        auto output = make_owned_object<ArrayObj>();
        auto parameters = make_owned_object<ArrayObj>();
        for (const auto& point : result.points) {
            std::vector<TableObj::Entry> entries;
            for (std::size_t i = 0; i < coordinates.size(); ++i)
                entries.emplace_back(std::string(coordinates[i].symbol_name()), Value(point.coordinates[i]));
            entries.emplace_back("classification", take_object_value(make_owned_object<StringObj>(classification_name(point.classification)), ValueKind::Obj));
            parameters->append(expressions_value(point.parameters));
            output->append(take_object_value(make_owned_object<TableObj>(std::move(entries)), ValueKind::Table));
        }
        return result_ok(new AdtObj(adt_type::ExtremaResult, "ExtremaResult", {
            take_object_value(std::move(output), ValueKind::Obj),
            take_object_value(std::move(parameters), ValueKind::Obj), conditions_value(result.conditions)}), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_lagrange_multipliers(const LmValue* value, const LmValue* constraints, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto coordinates = symbols(variables, false, operation);
        auto result = require_value(kernel_take(lmcas::calculus::lagrange_candidates(
            math_argument(value), array_expressions(checked_object<ArrayObj>(constraints), operation), coordinates, math_context()), operation), operation);
        auto output = make_owned_object<ArrayObj>();
        for (const auto& point : result.values) {
            std::vector<TableObj::Entry> entries;
            for (std::size_t i = 0; i < coordinates.size(); ++i)
                entries.emplace_back(std::string(coordinates[i].symbol_name()), Value(point[i]));
            output->append(take_object_value(make_owned_object<TableObj>(std::move(entries)), ValueKind::Table));
        }
        return result_ok(new AdtObj(adt_type::GeometryResult, "GeometryResult", {
            take_object_value(std::move(output), ValueKind::Obj), conditions_value(result.conditions)}), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_exterior_derivative(const LmValue* coefficients, LmInt degree, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::geometry::exterior_derivative(array_expressions(checked_object<ArrayObj>(coefficients), operation), index(degree, operation), symbols(variables, false, operation), math_context()), operation), operation);
        return geometry_result(std::move(result), true, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_geometry_lie_derivative(const LmValue* value, const LmValue* field, const LmValue* variables, LmInt order) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(lmcas::geometry::lie_derivative(math_argument(value),
            array_expressions(checked_object<ArrayObj>(field), operation), symbols(variables, false, operation),
            index(order, operation), math_context()), operation), operation);
        return geometry_result(std::move(result), false, operation);
    });
}
