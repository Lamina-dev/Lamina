#include "runtime/builtin.hpp"
#include "runtime/numeric.hpp"
#include "bridge/calculus_internal.hpp"
#include "bridge/linear_algebra_internal.hpp"

using namespace lmx::bridge;
using lmx::runtime::math_context;
namespace la = lmcas::linear_algebra;
namespace transport = lmx::bridge::linear_algebra;

namespace {
void append_columns(ArrayObj& output, const lmcas::Expression& matrix, const char* operation) {
    const auto shape = matrix.shape();
    if (!shape || matrix.kind() != lmcas::ExpressionKind::Matrix)
        throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "matrix components are unresolved"});
    for (std::size_t column = 0; column < shape->cols; ++column) {
        auto values = make_owned_object<ArrayObj>();
        for (std::size_t row = 0; row < shape->rows; ++row)
            values->append(Value(kernel_take(matrix.child(row * shape->cols + column), operation)));
        output.append(take_object_value(std::move(values), ValueKind::Obj));
    }
}
}

namespace lmx::runtime::builtins {
Value cas_symbolic_matrix_computer_algebra_symbolic_matrix_eigenvalues(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "eigenvalues";
    auto scope = operand_scope(operation, *value);
    return transport::result(la::eigenvalues(math_argument(value), math_context()), operation);
}

Value cas_symbolic_matrix_computer_algebra_symbolic_matrix_eigenspaces(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "eigenspaces";
    auto scope = operand_scope(operation, *value);
    auto spaces = require_value(kernel_take(la::eigenspaces(math_argument(value), math_context()), operation), operation);
    auto output = make_owned_object<ArrayObj>(spaces.size());
    LmInt index = 0;
    for (auto& space : spaces) {
        output->store(index++, with_conditions(tuple_value({Value(std::move(space.eigenvalue)),
            Value(transport::count(space.algebraic_multiplicity, operation)), Value(std::move(space.basis))}),
            space.conditions));
    }
    return Value(output.release(), ValueKind::Obj);
}

Value cas_symbolic_matrix_computer_algebra_symbolic_matrix_rotation(BuiltinArgs args) {
    const auto* theta = &args[0];
    const auto dimension = concrete_integer(args[1], "rotation");
    const char* operation = "rotation";
    if (dimension <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "invalid dimension"});
    if (dimension != 2)
        throw lmx::runtime::VmFault({MathErrorCode::DimensionMismatch, operation, "only two-dimensional transformation matrices are supported"});
    return transport::result(la::rotation(math_argument(theta), math_context()), operation);
}

Value cas_symbolic_matrix_computer_algebra_symbolic_matrix_reflection(BuiltinArgs args) {
    const auto* angle = &args[0];
    const auto dimension = concrete_integer(args[1], "reflection");
    const char* operation = "reflection";
    if (dimension <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "invalid dimension"});
    if (dimension != 2)
        throw lmx::runtime::VmFault({MathErrorCode::UnsupportedExpression, operation, "only two-dimensional transformation matrices are supported"});
    return transport::result(la::reflection(math_argument(angle), math_context()), operation);
}

Value cas_symbolic_matrix_computer_algebra_symbolic_matrix_scaling(BuiltinArgs args) {
    const auto* sx = &args[0];
    const auto* sy = &args[1];
    const auto dimension = concrete_integer(args[2], "scaling");
    const char* operation = "scaling";
    if (dimension <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "invalid dimension"});
    if (dimension != 2)
        throw lmx::runtime::VmFault({MathErrorCode::DimensionMismatch, operation, "only two-dimensional transformation matrices are supported"});
    return transport::result(la::scaling(math_argument(sx), math_argument(sy), math_context()), operation);
}

Value cas_symbolic_matrix_computer_algebra_symbolic_matrix_characteristic_polynomial(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variable = &args[1];
    const char* operation = "characteristic_polynomial";
    auto scope = operand_scope(operation, *value);
    return transport::result(la::characteristic_polynomial(
        math_argument(value), math_argument(variable), math_context()), operation);
}

Value cas_symbolic_matrix_minimal_polynomial(BuiltinArgs args) {
    const char* operation = "minimal_polynomial";
    auto scope = operand_scope(operation, args[0], &args[1]);
    return transport::result(la::minimal_polynomial(
        math_argument(&args[0]), math_argument(&args[1]), math_context()), operation);
}

Value cas_symbolic_matrix_diagonalizable(BuiltinArgs args) {
    const char* operation = "diagonalizable";
    auto scope = operand_scope(operation, args[0]);
    auto result = require_value(kernel_take(la::diagonalizable(
        math_argument(&args[0]), math_context()), operation), operation);
    return inherit_math_info(Value(result), args[0]);
}

Value cas_symbolic_matrix_rref_with_pivots(BuiltinArgs args) {
    const char* operation = "rref_with_pivots";
    auto scope = operand_scope(operation, args[0]);
    auto result = require_value(kernel_take(la::rref_with_pivots(
        math_argument(&args[0]), math_context()), operation), operation);
    auto columns = make_owned_object<ArrayObj>(result.pivot_columns.size());
    LmInt index = 0;
    for (auto col : result.pivot_columns)
        columns->store(index++, Value(transport::count(col + 1, operation)));
    return tuple_value({Value(std::move(result.matrix)), take_object_value(std::move(columns))});
}

Value cas_symbolic_matrix_computer_algebra_symbolic_matrix_rank_cases(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "rank_cases";
    auto scope = operand_scope(operation, *value);
    auto cases = require_value(kernel_take(la::rank_cases(math_argument(value), math_context()), operation), operation);
    auto output = make_owned_object<ArrayObj>(cases.size());
    LmInt index = 0;
    for (const auto& item : cases) {
        output->store(index++, tuple_value({Value(transport::count(item.rank, operation)),
            conditions_value(item.conditions)}));
    }
    return Value(output.release(), ValueKind::Obj);
}

Value cas_symbolic_matrix_computer_algebra_symbolic_matrix_kronecker(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "kronecker";
    auto scope = operand_scope(operation, *lhs, &*rhs);
    return transport::result(la::kronecker(math_argument(lhs), math_argument(rhs), math_context()), operation);
}

Value cas_symbolic_matrix_computer_algebra_symbolic_matrix_gram_schmidt(BuiltinArgs args) {
    const auto* vectors = &args[0];
    const auto normalize = lmx::runtime::condition_value(args[1]);
    const char* operation = "gram_schmidt";
    auto scope = operand_scope(operation, *vectors);
    auto rows = matrix_argument(vectors, operation);
    auto columns = kernel_take(lmcas::linear_algebra::transpose(std::move(rows), math_context()), operation);
    auto result = kernel_take(lmcas::linear_algebra::gram_schmidt(std::move(columns), normalize, math_context()), operation);
    if (!result) throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "orthogonalization is unresolved"});
    auto output = make_owned_object<ArrayObj>();
    append_columns(*output, result->expression(), operation);
    return with_conditions(take_object_value(std::move(output)), result->conditions(),
        result->kind() == lmcas::semantics::ResultKind::Unevaluated);
}

Value cas_symbolic_matrix_cas_check_product(BuiltinArgs args) {
    const auto* left = &args[0];
    const auto* right = &args[1];
    const auto* expected = &args[2];
    const char* operation = "check_product";
    auto scope = operand_scope(operation, *left, &*right);
    auto check = kernel_take(la::check_product(math_argument(left), math_argument(right),
        math_argument(expected), math_context()), operation);
    if (!check) return Value{};
    return with_conditions(tuple_value({Value(std::move(check->exact_residual)),
        Value(check->zero_residual.verdict())}), check->zero_residual.conditions());
}

Value cas_symbolic_matrix_cas_quadratic_form_matrix(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* variables = &args[1];
    const char* operation = "quadratic_form_matrix";
    auto scope = operand_scope(operation, *value);
    auto result = require_value(kernel_take(la::quadratic_form_matrix(math_argument(value),
        calculus_internal::symbols(variables, false, operation), math_context()), operation), operation);
    return project_result(result);
}

Value cas_symbolic_matrix_positive_definiteness_regions(BuiltinArgs args) {
    const char* operation = "positive_definiteness_regions";
    auto scope = operand_scope(operation, args[0], &args[1]);
    auto regions = require_value(kernel_take(la::positive_definiteness_regions(
        math_argument(&args[0]), math_argument(&args[1]), math_context()), operation), operation);
    return with_conditions(tuple_value({Value(std::move(regions.definite)),
        Value(std::move(regions.singular_semidefinite))}), regions.conditions);
}

Value cas_symbolic_matrix_computer_algebra_symbolic_matrix_classify_quadratic_form(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "classify_quadratic_form";
    auto scope = operand_scope(operation, *value);
    auto classification = kernel_take(lmcas::linear_algebra::classify_quadratic_form(math_argument(value), math_context()), operation);
    if (!classification) throw lmx::runtime::VmFault({MathErrorCode::Inconclusive, operation, "quadratic form classification is unresolved"});
    using Kind = lmcas::linear_algebra::QuadraticClassification;
    const char* name = nullptr;
    switch (*classification) {
    case Kind::PositiveDefinite: name = "positive_definite"; break;
    case Kind::NegativeDefinite: name = "negative_definite"; break;
    case Kind::PositiveSemidefinite: name = "positive_semidefinite"; break;
    case Kind::NegativeSemidefinite: name = "negative_semidefinite"; break;
    case Kind::Indefinite: name = "indefinite"; break;
    }
    return Value(new StringObj(name), ValueKind::Obj);
}
} // namespace lmx::runtime::builtins
