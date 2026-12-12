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

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_symbolic_matrix_eigenvalues(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::eigenvalues(math_argument(value), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_symbolic_matrix_eigenspaces(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto spaces = require_value(kernel_take(la::eigenspaces(math_argument(value), math_context()), operation), operation);
        auto output = make_owned_object<ArrayObj>(spaces.size());
        LmInt index = 0;
        for (auto& space : spaces) {
            std::vector<Value> fields;
            fields.reserve(4);
            fields.emplace_back(std::move(space.eigenvalue));
            fields.emplace_back(transport::count(space.algebraic_multiplicity, operation));
            fields.emplace_back(std::move(space.basis));
            fields.push_back(conditions_value(space.conditions));
            output->store(index++, take_object_value(make_owned_object<AdtObj>(
                adt_type::Eigenspace, "Eigenspace", std::move(fields))));
        }
        return result_ok(output.release(), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_symbolic_matrix_rotation(const LmValue* theta, LmInt dimension) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        if (dimension <= 0)
            return result_error(MathErrorCode::InvalidArgument, operation, "invalid dimension");
        if (dimension != 2)
            return result_error(MathErrorCode::DimensionMismatch, operation, "only two-dimensional transformation matrices are supported");
        return transport::result(la::rotation(math_argument(theta), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_symbolic_matrix_reflection(const LmValue* angle, LmInt dimension) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        if (dimension <= 0)
            return result_error(MathErrorCode::InvalidArgument, operation, "invalid dimension");
        if (dimension != 2)
            return result_error(MathErrorCode::UnsupportedExpression, operation, "only two-dimensional transformation matrices are supported");
        return transport::result(la::reflection(math_argument(angle), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_symbolic_matrix_scaling(const LmValue* sx, const LmValue* sy, LmInt dimension) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        if (dimension <= 0)
            return result_error(MathErrorCode::InvalidArgument, operation, "invalid dimension");
        if (dimension != 2)
            return result_error(MathErrorCode::DimensionMismatch, operation, "only two-dimensional transformation matrices are supported");
        return transport::result(la::scaling(math_argument(sx), math_argument(sy), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_symbolic_matrix_characteristic_polynomial(
    const LmValue* value, const LmValue* variable) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::characteristic_polynomial(
            math_argument(value), math_argument(variable), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_symbolic_matrix_rank_cases(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto cases = require_value(kernel_take(la::rank_cases(math_argument(value), math_context()), operation), operation);
        auto output = make_owned_object<ArrayObj>(cases.size());
        LmInt index = 0;
        for (const auto& item : cases) {
            std::vector<Value> fields;
            fields.reserve(2);
            fields.emplace_back(transport::count(item.rank, operation));
            fields.push_back(conditions_value(item.conditions));
            output->store(index++, take_object_value(make_owned_object<AdtObj>(
                adt_type::RankCase, "RankCase", std::move(fields))));
        }
        return result_ok(output.release(), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_symbolic_matrix_kronecker(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(la::kronecker(math_argument(lhs), math_argument(rhs), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_symbolic_matrix_gram_schmidt(const LmValue* vectors, bool normalize) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto rows = matrix_argument(vectors, operation);
        auto columns = kernel_take(lmcas::linear_algebra::transpose(std::move(rows), math_context()), operation);
        auto result = kernel_take(lmcas::linear_algebra::gram_schmidt(std::move(columns), normalize, math_context()), operation);
        if (!result) return result_error(MathErrorCode::Inconclusive, operation, "orthogonalization is unresolved");
        auto output = make_owned_object<ArrayObj>();
        append_columns(*output, result->expression(), operation);
        return result_ok(geometry_result_value(
            take_object_value(std::move(output), ValueKind::Obj), result->conditions(), result->kind()));
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_check_product(
    const LmValue* left, const LmValue* right, const LmValue* expected) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto check = kernel_take(la::check_product(math_argument(left), math_argument(right),
            math_argument(expected), math_context()), operation);
        if (!check)
            return result_ok(new AdtObj(adt_type::ProductCheck, "ProductUnresolved", {}), ValueKind::Obj);
        return result_ok(new AdtObj(adt_type::ProductCheck, "ProductCheck", {
            Value(std::move(check->exact_residual)), truth_value(check->zero_residual.verdict()),
            conditions_value(check->zero_residual.conditions())}), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_cas_quadratic_form_matrix(
    const LmValue* value, const LmValue* variables) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto result = require_value(kernel_take(la::quadratic_form_matrix(math_argument(value),
            calculus_internal::symbols(variables, false, operation), math_context()), operation), operation);
        return result_ok(geometry_result_value(Value(result.expression()), result.conditions(), result.kind()));
    });
}

extern "C" LM_API LmValue* lmx_kernel_computer_algebra_symbolic_matrix_classify_quadratic_form(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        auto classification = kernel_take(lmcas::linear_algebra::classify_quadratic_form(math_argument(value), math_context()), operation);
        if (!classification) return result_error(MathErrorCode::Inconclusive, operation, "quadratic form classification is unresolved");
        using Kind = lmcas::linear_algebra::QuadraticClassification;
        const char* name = nullptr;
        switch (*classification) {
        case Kind::PositiveDefinite: name = "positive_definite"; break;
        case Kind::NegativeDefinite: name = "negative_definite"; break;
        case Kind::PositiveSemidefinite: name = "positive_semidefinite"; break;
        case Kind::NegativeSemidefinite: name = "negative_semidefinite"; break;
        case Kind::Indefinite: name = "indefinite"; break;
        }
        return result_ok(new StringObj(name), ValueKind::Obj);
    });
}
