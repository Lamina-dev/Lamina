#include "bridge/linear_algebra_internal.hpp"
#include <lmcas/tensor.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;
namespace transport = lmx::bridge::linear_algebra;
namespace tensor = lmcas::tensor;

extern "C" LM_API LmValue* lmx_kernel_tensor_from_flat(const LmValue* values, const LmValue* shape) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(kernel_take(tensor::from_flat(math_argument(values),
            transport::indices(shape, operation, true), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_tensor_shape(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto dimensions = transport::shape(math_argument(value), lmcas::ShapeKind::Tensor, operation);
        if (!dimensions.dimensions)
            throw lmx::runtime::VmFault(MathError{
                MathErrorCode::Inconclusive, operation, "tensor dimensions are unresolved"});
        auto result = make_owned_object<ArrayObj>();
        for (const auto dimension : *dimensions.dimensions)
            result->append(Value(transport::count(dimension, operation)));
        return result_ok(result.release(), ValueKind::Obj);
    });
}

extern "C" LM_API LmValue* lmx_kernel_tensor_element_at(const LmValue* value, const LmValue* indices) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(kernel_take(tensor::element_at(math_argument(value),
            transport::indices(indices, operation), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_tensor_reshape(const LmValue* value, const LmValue* shape) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(kernel_take(tensor::reshape(math_argument(value),
            transport::indices(shape, operation, true), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_tensor_permute(const LmValue* value, const LmValue* permutation) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(kernel_take(tensor::permute(math_argument(value),
            transport::indices(permutation, operation), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_tensor_contract(const LmValue* lhs, const LmValue* rhs,
                                                  const LmValue* lhs_axes, const LmValue* rhs_axes) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(tensor::contract(math_argument(lhs), math_argument(rhs),
            transport::indices(lhs_axes, operation), transport::indices(rhs_axes, operation),
            math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_tensor_mode_n_product(const LmValue* value, const LmValue* matrix, LmInt mode) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(tensor::mode_product(math_argument(value), math_argument(matrix),
            transport::index(mode, operation), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_tensor_add(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(tensor::elementwise(math_argument(lhs), math_argument(rhs),
            tensor::Elementwise::Add, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_tensor_subtract(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(tensor::elementwise(math_argument(lhs), math_argument(rhs),
            tensor::Elementwise::Subtract, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_tensor_multiply(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(tensor::elementwise(math_argument(lhs), math_argument(rhs),
            tensor::Elementwise::Multiply, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_tensor_divide(const LmValue* lhs, const LmValue* rhs) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(tensor::elementwise(math_argument(lhs), math_argument(rhs),
            tensor::Elementwise::Divide, math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_tensor_scale(const LmValue* value, const LmValue* scalar) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(tensor::scale(math_argument(value), math_argument(scalar), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_tensor_norm(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(tensor::norm(math_argument(value), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_tensor_sum(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(tensor::sum(math_argument(value), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_tensor_minimum(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(tensor::minimum(math_argument(value), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_tensor_maximum(const LmValue* value) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return transport::result(tensor::maximum(math_argument(value), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_tensor_sum_axis(const LmValue* value, LmInt axis) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        const auto input = math_argument(value);
        const auto dimensions = transport::shape(input, lmcas::ShapeKind::Tensor, operation);
        if (!dimensions.dimensions || dimensions.dimensions->size() != 3)
            return result_error(MathErrorCode::InvalidArgument, operation, "sum_axis requires a rank-three tensor");
        return transport::result(tensor::sum_axis(input, transport::index(axis, operation), math_context()), operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_tensor_slice(const LmValue* value, LmInt begin0, LmInt end0,
                                               LmInt begin1, LmInt end1, LmInt begin2, LmInt end2) noexcept {
    const char* operation = __func__;
    return abi_result_call(operation, [&] {
        return result_ok(Value(kernel_take(tensor::slice(math_argument(value),
            {transport::index(begin0, operation), transport::index(begin1, operation), transport::index(begin2, operation)},
            {transport::index(end0, operation), transport::index(end1, operation), transport::index(end2, operation)},
            math_context()), operation)));
    });
}
