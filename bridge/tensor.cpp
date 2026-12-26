#include "runtime/builtin.hpp"
#include "runtime/numeric.hpp"
#include "bridge/linear_algebra_internal.hpp"
#include <lmcas/tensor.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;
namespace transport = lmx::bridge::linear_algebra;
namespace tensor = lmcas::tensor;

namespace lmx::runtime::builtins {
Value tensor_tensor_from_flat(BuiltinArgs args) {
    const auto* values = &args[0];
    const auto* shape = &args[1];
    const char* operation = "from_flat";
    return Value(kernel_take(tensor::from_flat(math_argument(values),
        transport::indices(shape, operation), math_context()), operation));
}

Value tensor_tensor_shape(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "shape";
    const auto shape = require_value(math_argument(value).shape(), operation);
    auto result = make_owned_object<ArrayObj>();
    if (shape.kind == lmcas::ShapeKind::Matrix) {
        result->append(Value(transport::count(shape.rows, operation)));
        result->append(Value(transport::count(shape.cols, operation)));
    } else if (shape.kind == lmcas::ShapeKind::Tensor && shape.dimensions) {
        for (const auto dimension : *shape.dimensions)
            result->append(Value(transport::count(dimension, operation)));
    } else if (shape.kind != lmcas::ShapeKind::Scalar) {
        throw lmx::runtime::VmFault(MathError{
            MathErrorCode::InvalidArgument, operation, "unexpected mathematical shape"});
    }
    return Value(result.release(), ValueKind::Obj);
}

Value tensor_tensor_element_at(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* indices = &args[1];
    const char* operation = "element_at";
    return Value(kernel_take(tensor::element_at(math_argument(value),
        transport::indices(indices, operation), math_context()), operation));
}

Value tensor_tensor_reshape(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* shape = &args[1];
    const char* operation = "reshape";
    return Value(kernel_take(tensor::reshape(math_argument(value),
        transport::indices(shape, operation), math_context()), operation));
}

Value tensor_tensor_permute(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* permutation = &args[1];
    const char* operation = "permute";
    return Value(kernel_take(tensor::permute(math_argument(value),
        transport::indices(permutation, operation), math_context()), operation));
}

Value tensor_tensor_contract(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const auto* lhs_axes = &args[2];
    const auto* rhs_axes = &args[3];
    const char* operation = "contract";
    return transport::result(tensor::contract(math_argument(lhs), math_argument(rhs),
        transport::indices(lhs_axes, operation), transport::indices(rhs_axes, operation),
        math_context()), operation);
}

Value tensor_tensor_mode_n_product(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* matrix = &args[1];
    const auto mode = concrete_integer(args[2], "mode_n_product");
    const char* operation = "mode_n_product";
    return transport::result(tensor::mode_product(math_argument(value), math_argument(matrix),
        transport::index(mode, operation), math_context()), operation);
}

Value tensor_tensor_add(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "add";
    return transport::result(tensor::elementwise(math_argument(lhs), math_argument(rhs),
        tensor::Elementwise::Add, math_context()), operation);
}

Value tensor_tensor_subtract(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "subtract";
    return transport::result(tensor::elementwise(math_argument(lhs), math_argument(rhs),
        tensor::Elementwise::Subtract, math_context()), operation);
}

Value tensor_tensor_multiply(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "multiply";
    return transport::result(tensor::elementwise(math_argument(lhs), math_argument(rhs),
        tensor::Elementwise::Multiply, math_context()), operation);
}

Value tensor_tensor_divide(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    const char* operation = "divide";
    return transport::result(tensor::elementwise(math_argument(lhs), math_argument(rhs),
        tensor::Elementwise::Divide, math_context()), operation);
}

Value tensor_tensor_scale(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* scalar = &args[1];
    const char* operation = "scale";
    return transport::result(tensor::scale(math_argument(value), math_argument(scalar), math_context()), operation);
}

Value tensor_tensor_norm(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "norm";
    return transport::result(tensor::norm(math_argument(value), math_context()), operation);
}

Value tensor_tensor_sum(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "sum";
    return transport::result(tensor::sum(math_argument(value), math_context()), operation);
}

Value tensor_tensor_minimum(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "minimum";
    return transport::result(tensor::minimum(math_argument(value), math_context()), operation);
}

Value tensor_tensor_maximum(BuiltinArgs args) {
    const auto* value = &args[0];
    const char* operation = "maximum";
    return transport::result(tensor::maximum(math_argument(value), math_context()), operation);
}

Value tensor_tensor_sum_axis(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto axis = concrete_integer(args[1], "sum_axis");
    const char* operation = "sum_axis";
    return transport::result(tensor::sum_axis(math_argument(value),
        transport::index(axis, operation), math_context()), operation);
}

Value tensor_tensor_sum_axis_keepdims(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto axis = concrete_integer(args[1], "sum_axis");
    const auto keepdims = lmx::runtime::condition_value(args[2]);
    const char* operation = "sum_axis";
    return transport::result(tensor::sum_axis(math_argument(value),
        {transport::index(axis, operation)}, keepdims, math_context()), operation);
}
} // namespace lmx::runtime::builtins

namespace {
Value reduce(const Value* value, const Value* axes, bool keepdims,
                tensor::Reduction reduction, const char* operation) {
    return transport::result(tensor::reduce(math_argument(value), reduction,
        transport::indices(axes, operation), keepdims, math_context()), operation);
}
}

namespace lmx::runtime::builtins {
Value tensor_tensor_sum_axes(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* axes = &args[1];
    return reduce(value, axes, false, tensor::Reduction::Sum, "sum_axis");
}

Value tensor_tensor_sum_axes_keepdims(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* axes = &args[1];
    const auto keepdims = lmx::runtime::condition_value(args[2]);
    return reduce(value, axes, keepdims, tensor::Reduction::Sum, "sum_axis");
}

Value tensor_tensor_minimum_axes(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* axes = &args[1];
    const auto keepdims = lmx::runtime::condition_value(args[2]);
    return reduce(value, axes, keepdims, tensor::Reduction::Minimum, "minimum");
}

Value tensor_tensor_maximum_axes(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* axes = &args[1];
    const auto keepdims = lmx::runtime::condition_value(args[2]);
    return reduce(value, axes, keepdims, tensor::Reduction::Maximum, "maximum");
}

Value tensor_tensor_norm_axes(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* axes = &args[1];
    const auto keepdims = lmx::runtime::condition_value(args[2]);
    return reduce(value, axes, keepdims, tensor::Reduction::Norm, "norm");
}

Value tensor_tensor_slice(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto begin0 = concrete_integer(args[1], "slice");
    const auto end0 = concrete_integer(args[2], "slice");
    const auto begin1 = concrete_integer(args[3], "slice");
    const auto end1 = concrete_integer(args[4], "slice");
    const auto begin2 = concrete_integer(args[5], "slice");
    const auto end2 = concrete_integer(args[6], "slice");
    const char* operation = "slice";
    return Value(kernel_take(tensor::slice(math_argument(value),
        {transport::index(begin0, operation), transport::index(begin1, operation), transport::index(begin2, operation)},
        {transport::index(end0, operation), transport::index(end1, operation), transport::index(end2, operation)},
        math_context()), operation));
}
} // namespace lmx::runtime::builtins
