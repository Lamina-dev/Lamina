#include "runtime/builtin.hpp"
#include "bridge/calculus_internal.hpp"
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
Value geometry_result(lmcas::semantics::Result result, bool array, const char* operation) {
    auto value = array ? vector_value(result.expression(), operation) : Value(result.expression());
    return geometry_result_value(std::move(value), result.conditions(), result.kind());
}

Value plane_result(lmcas::geometry::Plane plane, const char* operation) {
    return lmx::runtime::with_conditions(lmx::runtime::tuple_value({
        vector_value(plane.normal, operation), Value(std::move(plane.constant))}), plane.conditions);
}

lmcas::IntegrationDomain bounds(lmcas::Expression variable, const Value* values, const char* operation) {
    auto endpoints = array_expressions(checked_object<ArrayObj>(values), operation);
    if (endpoints.size() != 2)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "bounds must contain two endpoints"});
    return {std::move(variable), std::move(endpoints[0]), std::move(endpoints[1])};
}


const TupleObj& affine_fields(const Value* value, const char* operation) {
    const auto* fields = checked_object<TupleObj>(value);
    if (fields->size() != 2)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "expected two affine coordinates"});
    return *fields;
}

lmcas::geometry::Line line_argument(const Value* value, const char* operation) {
    const auto& fields = affine_fields(value, operation);
    lmcas::geometry::Line line{vector_argument(&fields[0], operation),
        vector_argument(&fields[1], operation), {}};
    if (const auto& info = value->math_info) line.conditions = info->conditions;
    return line;
}

lmcas::geometry::Plane plane_argument(const Value* value, const char* operation) {
    const auto& fields = affine_fields(value, operation);
    lmcas::geometry::Plane plane{vector_argument(&fields[0], operation), math_argument(&fields[1]), {}};
    if (const auto& info = value->math_info) plane.conditions = info->conditions;
    return plane;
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

namespace lmx::runtime::builtins {
Value cas_geometry_computer_algebra_geometry_vector_angle(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "vector_angle";
    auto result = require_value(kernel_take(lmcas::geometry::angle(vector_argument(lhs, operation), vector_argument(rhs, operation), math_context()), operation), operation);
    return geometry_result(std::move(result), false, operation);
}

Value cas_geometry_computer_algebra_geometry_vector_dot(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "dot";
    auto result = require_value(kernel_take(lmcas::geometry::dot(vector_argument(lhs, operation), vector_argument(rhs, operation), math_context()), operation), operation);
    return geometry_result(std::move(result), false, operation);
}

Value cas_geometry_computer_algebra_geometry_vector_cross(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "cross";
    auto result = require_value(kernel_take(lmcas::geometry::cross(vector_argument(lhs, operation), vector_argument(rhs, operation), math_context()), operation), operation);
    return geometry_result(std::move(result), true, operation);
}

Value cas_geometry_computer_algebra_geometry_vector_project(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "vector_project";
    auto result = require_value(kernel_take(lmcas::geometry::project(
        vector_argument(lhs, operation), vector_argument(rhs, operation), math_context()), operation), operation);
    return geometry_result(std::move(result), true, operation);
}

Value cas_geometry_computer_algebra_geometry_scalar_project(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "scalar_project";
    auto result = require_value(kernel_take(lmcas::geometry::scalar_project(
        vector_argument(lhs, operation), vector_argument(rhs, operation), math_context()), operation), operation);
    return geometry_result(std::move(result), false, operation);
}

Value cas_geometry_computer_algebra_geometry_vector_mixed(BuiltinArgs args) {
    const auto* a = &args[0];
    const auto* b = &args[1];
    const auto* c = &args[2];
    const char* operation = "vector_mixed";
    auto result = require_value(kernel_take(lmcas::geometry::mixed(vector_argument(a, operation),
        vector_argument(b, operation), vector_argument(c, operation), math_context()), operation), operation);
    return geometry_result(std::move(result), false, operation);
}

Value cas_geometry_computer_algebra_geometry_point_plane_distance(BuiltinArgs args) {
    const auto* point = &args[0];
    const auto* plane = &args[1];
    const char* operation = "point_plane_distance";
    auto result = require_value(kernel_take(lmcas::geometry::point_plane_distance(
        vector_argument(point, operation), plane_argument(plane, operation), math_context()), operation), operation);
    return geometry_result(std::move(result), false, operation);
}

Value cas_geometry_computer_algebra_geometry_line_from_two_points(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "line_from_two_points";
    auto line = require_value(kernel_take(lmcas::geometry::line_from_points(
        vector_argument(lhs, operation), vector_argument(rhs, operation), math_context()), operation), operation);
    return with_conditions(tuple_value({vector_value(line.point, operation),
        vector_value(line.direction, operation)}), line.conditions);
}

Value cas_geometry_computer_algebra_geometry_plane_from_three_points(BuiltinArgs args) {
    const auto* a = &args[0];
    const auto* b = &args[1];
    const auto* c = &args[2];
    const char* operation = "plane_from_three_points";
    return plane_result(require_value(kernel_take(lmcas::geometry::plane_from_points(
        vector_argument(a, operation), vector_argument(b, operation), vector_argument(c, operation), math_context()), operation), operation), operation);
}

Value cas_geometry_computer_algebra_geometry_line_plane_intersection(BuiltinArgs args) {
    const auto* line = &args[0];
    const auto* plane = &args[1];
    const char* operation = "line_plane_intersection";
    auto result = require_value(kernel_take(lmcas::geometry::line_plane_intersection(
        line_argument(line, operation), plane_argument(plane, operation), math_context()), operation), operation);
    return geometry_result(std::move(result), true, operation);
}

Value cas_geometry_computer_algebra_geometry_circle_line_intersection(BuiltinArgs args) {
    const char* operation = "circle_line_intersection";
    auto result = require_value(kernel_take(lmcas::geometry::circle_line_intersection(
        math_argument(&args[0]), math_argument(&args[1]), checked_symbol(math_argument(&args[2]), operation),
        checked_symbol(math_argument(&args[3]), operation), math_context()), operation), operation);
    auto points = make_owned_object<ArrayObj>(result.points.size());
    const auto multiplicity = static_cast<LmInt>(result.multiplicity());
    LmInt index = 0;
    for (const auto& point : result.points)
        points->store(index++, tuple_value({vector_value(point, operation), Value(multiplicity)}));
    return with_conditions(tuple_value({take_object_value(make_owned_object<StringObj>(result.classification())),
        take_object_value(std::move(points))}), result.conditions);
}

Value cas_geometry_computer_algebra_geometry_parabola(BuiltinArgs args) {
    const char* operation = "parabola";
    auto result = require_value(kernel_take(lmcas::geometry::parabola(math_argument(&args[0]),
        checked_symbol(math_argument(&args[1]), operation), checked_symbol(math_argument(&args[2]), operation),
        math_context()), operation), operation);
    return with_conditions(tuple_value({vector_value(result.focus, operation),
        Value(std::move(result.directrix))}), result.conditions);
}

Value cas_geometry_computer_algebra_geometry_closest_on_segment(BuiltinArgs args) {
    const char* operation = "closest_on_segment";
    auto result = require_value(kernel_take(lmcas::geometry::closest_on_segment(vector_argument(&args[0], operation),
        vector_argument(&args[1], operation), vector_argument(&args[2], operation), math_context()), operation), operation);
    return with_conditions(tuple_value({vector_value(result.point, operation),
        Value(std::move(result.distance))}), result.conditions);
}

Value cas_geometry_computer_algebra_geometry_skew_lines_distance(BuiltinArgs args) {
    const auto* first = &args[0];
    const auto* second = &args[1];
    const char* operation = "skew_lines_distance";
    auto result = require_value(kernel_take(lmcas::geometry::skew_lines_distance(
        line_argument(first, operation), line_argument(second, operation), math_context()), operation), operation);
    return geometry_result(std::move(result), false, operation);
}

Value cas_geometry_computer_algebra_geometry_dihedral_angle(BuiltinArgs args) {
    const auto* first = &args[0];
    const auto* second = &args[1];
    const char* operation = "dihedral_angle";
    auto result = require_value(kernel_take(lmcas::geometry::dihedral_angle(
        plane_argument(first, operation), plane_argument(second, operation), math_context()), operation), operation);
    return geometry_result(std::move(result), false, operation);
}

Value cas_geometry_computer_algebra_geometry_surface_normal(BuiltinArgs args) {
    const auto* surface = &args[0];
    const auto* variables = &args[1];
    const auto* point = &args[2];
    const char* operation = "surface_normal";
    auto result = require_value(kernel_take(lmcas::geometry::surface_normal({math_argument(surface), symbols(variables, false, operation)}, vector_argument(point, operation), math_context()), operation), operation);
    return geometry_result(std::move(result), true, operation);
}

Value cas_geometry_computer_algebra_geometry_tangent_plane(BuiltinArgs args) {
    const auto* surface = &args[0];
    const auto* variables = &args[1];
    const auto* point = &args[2];
    const char* operation = "tangent_plane";
    return plane_result(require_value(kernel_take(lmcas::geometry::tangent_plane(
        {math_argument(surface), symbols(variables, false, operation)}, vector_argument(point, operation), math_context()), operation), operation), operation);
}

Value cas_geometry_computer_algebra_geometry_directional_derivative(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const auto* direction = &args[2];
    const auto order = concrete_integer(args[3], "directional_derivative");
    const char* operation = "directional_derivative";
    auto result = kernel_take(lmcas::calculus::directional_derivative(math_argument(value), symbols(variables, false, operation), vector_argument(direction, operation), index(order, operation, true), math_context()), operation);
    return geometry_result(std::move(result), false, operation);
}

Value cas_geometry_computer_algebra_geometry_curve_integral_scalar(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const auto* path = &args[2];
    const auto* parameter = &args[3];
    const auto* lower = &args[4];
    const auto* upper = &args[5];
    const char* operation = "curve_integral_scalar";
    lmcas::IntegrationDomain domain{checked_symbol(math_argument(parameter), operation), math_argument(lower), math_argument(upper)};
    auto result = require_value(kernel_take(lmcas::calculus::curve_integral_scalar(math_argument(value),
        symbols(variables, false, operation), vector_argument(path, operation), std::move(domain), math_context()), operation), operation);
    return geometry_result(std::move(result), false, operation);
}

Value cas_geometry_computer_algebra_geometry_surface_integral_scalar(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const auto* path = &args[2];
    const auto* u = &args[3];
    const auto* v = &args[4];
    const auto* ub = &args[5];
    const auto* vb = &args[6];
    const char* operation = "surface_integral_scalar";
    auto result = require_value(kernel_take(lmcas::calculus::surface_integral_scalar(math_argument(value),
        symbols(variables, false, operation), vector_argument(path, operation),
        bounds(checked_symbol(math_argument(u), operation), ub, operation),
        bounds(checked_symbol(math_argument(v), operation), vb, operation), math_context()), operation), operation);
    return geometry_result(std::move(result), false, operation);
}

Value cas_geometry_computer_algebra_geometry_curve_integral_vector(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const auto* path = &args[2];
    const auto* parameter = &args[3];
    const auto* lower = &args[4];
    const auto* upper = &args[5];
    const char* operation = "curve_integral_vector";
    lmcas::IntegrationDomain domain{checked_symbol(math_argument(parameter), operation), math_argument(lower), math_argument(upper)};
    auto result = require_value(kernel_take(lmcas::calculus::curve_integral_vector(vector_argument(value, operation),
        symbols(variables, false, operation), vector_argument(path, operation), std::move(domain), math_context()), operation), operation);
    return geometry_result(std::move(result), false, operation);
}

Value cas_geometry_computer_algebra_geometry_surface_integral_vector(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const auto* path = &args[2];
    const auto* u = &args[3];
    const auto* v = &args[4];
    const auto* ub = &args[5];
    const auto* vb = &args[6];
    const char* operation = "surface_integral_vector";
    auto result = require_value(kernel_take(lmcas::calculus::surface_integral_vector(vector_argument(value, operation),
        symbols(variables, false, operation), vector_argument(path, operation),
        bounds(checked_symbol(math_argument(u), operation), ub, operation),
        bounds(checked_symbol(math_argument(v), operation), vb, operation), math_context()), operation), operation);
    return geometry_result(std::move(result), false, operation);
}

Value cas_geometry_computer_algebra_geometry_greens_theorem(BuiltinArgs args) {
    const auto* field = &args[0];
    const auto* variables = &args[1];
    const auto* xb = &args[2];
    const auto* yb = &args[3];
    const char* operation = "greens_theorem";
    auto coordinates = symbols(variables, false, operation);
    if (coordinates.size() != 2)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "Green's theorem requires two coordinates"});
    auto result = require_value(kernel_take(lmcas::calculus::greens_theorem(vector_argument(field, operation),
        coordinates, bounds(coordinates[0], xb, operation), bounds(coordinates[1], yb, operation), math_context()), operation), operation);
    return geometry_result(std::move(result), false, operation);
}

Value cas_geometry_computer_algebra_geometry_greens_theorem_area(BuiltinArgs args) {
    const auto* path = &args[0];
    const auto* parameter = &args[1];
    const auto* lower = &args[2];
    const auto* upper = &args[3];
    const char* operation = "greens_theorem_area";
    lmcas::IntegrationDomain domain{checked_symbol(math_argument(parameter), operation), math_argument(lower), math_argument(upper)};
    auto result = require_value(kernel_take(lmcas::calculus::greens_theorem_area(
        vector_argument(path, operation), std::move(domain), math_context()), operation), operation);
    return geometry_result(std::move(result), false, operation);
}

Value cas_geometry_computer_algebra_geometry_divergence_theorem(BuiltinArgs args) {
    const auto* field = &args[0];
    const auto* variables = &args[1];
    const auto* xb = &args[2];
    const auto* yb = &args[3];
    const auto* zb = &args[4];
    const char* operation = "divergence_theorem";
    auto coordinates = symbols(variables, false, operation);
    if (coordinates.size() != 3)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "divergence theorem requires three coordinates"});
    std::vector<lmcas::IntegrationDomain> domains{bounds(coordinates[0], xb, operation), bounds(coordinates[1], yb, operation), bounds(coordinates[2], zb, operation)};
    auto result = require_value(kernel_take(lmcas::calculus::divergence_theorem(vector_argument(field, operation), coordinates, domains, math_context()), operation), operation);
    return geometry_result(std::move(result), false, operation);
}

Value cas_geometry_computer_algebra_geometry_stokes_theorem(BuiltinArgs args) {
    const auto* field = &args[0];
    const auto* variables = &args[1];
    const auto* path = &args[2];
    const auto* u = &args[3];
    const auto* v = &args[4];
    const auto* ub = &args[5];
    const auto* vb = &args[6];
    const char* operation = "stokes_theorem";
    auto result = require_value(kernel_take(lmcas::calculus::stokes_theorem(vector_argument(field, operation), symbols(variables, false, operation), vector_argument(path, operation), bounds(checked_symbol(math_argument(u), operation), ub, operation), bounds(checked_symbol(math_argument(v), operation), vb, operation), math_context()), operation), operation);
    return geometry_result(std::move(result), false, operation);
}

Value cas_geometry_computer_algebra_geometry_find_extrema(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const char* operation = "find_extrema";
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
    return with_conditions(tuple_value({take_object_value(std::move(output), ValueKind::Obj),
        take_object_value(std::move(parameters), ValueKind::Obj)}), result.conditions);
}

Value cas_geometry_computer_algebra_geometry_lagrange_multipliers(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* constraints = &args[1];
    const auto* variables = &args[2];
    const char* operation = "lagrange_multipliers";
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
    return with_conditions(take_object_value(std::move(output), ValueKind::Obj), result.conditions);
}

Value cas_geometry_computer_algebra_geometry_exterior_derivative(BuiltinArgs args) {
    const auto* coefficients = &args[0];
    const auto degree = concrete_integer(args[1], "exterior_derivative");
    const auto* variables = &args[2];
    const char* operation = "exterior_derivative";
    auto result = require_value(kernel_take(lmcas::geometry::exterior_derivative(array_expressions(checked_object<ArrayObj>(coefficients), operation), index(degree, operation), symbols(variables, false, operation), math_context()), operation), operation);
    return geometry_result(std::move(result), true, operation);
}

Value cas_geometry_computer_algebra_geometry_lie_derivative(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* field = &args[1];
    const auto* variables = &args[2];
    const auto order = concrete_integer(args[3], "lie_derivative");
    const char* operation = "lie_derivative";
    auto result = require_value(kernel_take(lmcas::geometry::lie_derivative(math_argument(value),
        array_expressions(checked_object<ArrayObj>(field), operation), symbols(variables, false, operation),
        index(order, operation), math_context()), operation), operation);
    return geometry_result(std::move(result), false, operation);
}
} // namespace lmx::runtime::builtins
