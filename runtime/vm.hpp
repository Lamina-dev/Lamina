
#pragma once
#include <cstdint>
#include <vector>
#include <span>
#include <expected>
#include <iosfwd>
#include <optional>
#include <string>
#include <cmath>

#include "error.hpp"
#include "numeric.hpp"
#include "builtin.hpp"
#include "math_context.hpp"
#include "math_result.hpp"
#include "native_format.hpp"
#include "object/math_error.hpp"
#include "dyncall/dyncall.h"
#include "gc.hpp"
#include "lmx.h"
#include "../utils/utils.hpp"
#include "object/code_module.hpp"
#include "object/StringObj.hpp"
#include "object/value.hpp"

namespace lmx::runtime {

#define LMX_LOCAL_VAR_COUNT 256
#define LMX_CALLSTACK_MAX_COUNT 100
#define LMX_VM_REG_COUNT 256

struct Frame {
    Frame* last;
    CodeModuleObj* mod;
    const uint8_t* ret_addr;
    std::vector<Value> local_vars;
    explicit Frame(Frame* last, CodeModuleObj* mod, const uint8_t* ret_addr, size_t local_count);
    ~Frame() noexcept;
};
class LaminaVM {
    std::vector<Frame*> free_frames;
    Value* stack;
    Value* regs;
    Frame* cur_frame{};
    LmGCAllocator allocator{};

    std::span<char*> args;
    DCCallVM* call_vm;
    std::optional<MathError> last_error_;

    Value execute(const uint8_t* start, Frame* stop_frame);



    LMX_INLINE static void native_arg(DCCallVM* call_vm, NativeAbiKind kind, const Value* value) {
        switch (kind) {
        case NativeAbiKind::Void: break;
        case NativeAbiKind::Int64:
            dcArgLongLong(call_vm, concrete_integer(*value, "native argument")); break;
        case NativeAbiKind::Bool:
            if (value->kind != ValueKind::Bool)
                throw VmFault(MathError{MathErrorCode::DomainError, "native argument", "expected bool"});
            dcArgBool(call_vm, condition_value(*value)); break;
        case NativeAbiKind::Double:
            dcArgDouble(call_vm, numeric_real(*value, "native argument")); break;
        case NativeAbiKind::Text:
        case NativeAbiKind::TextObject:
            if (value->kind != ValueKind::Obj || !value->obj ||
                value->obj->get_kind() != ObjectKind::String)
                throw VmFault(MathError{MathErrorCode::DomainError, "native argument", "expected text"});
            dcArgPointer(call_vm, kind == NativeAbiKind::Text
                ? const_cast<char*>(static_cast<const StringObj*>(value->obj)->c_str())
                : static_cast<void*>(value->obj));
            break;
        case NativeAbiKind::Value:
            dcArgPointer(call_vm, const_cast<Value*>(value)); break;
        case NativeAbiKind::Pointer:
            if (value->kind != ValueKind::C_Ptr)
                throw VmFault(MathError{MathErrorCode::DomainError, "native argument", "expected pointer"});
            dcArgPointer(call_vm, value->c_ptr); break;
        case NativeAbiKind::VarArgs: break;
        }
    }


    LMX_INLINE static int native_call_mode() noexcept {
#if (defined(_WIN32) || defined(_WIN64)) && defined(_M_X64)
        return DC_CALL_C_X64_WIN64;
#elif (defined(_WIN32) || defined(_WIN64)) && defined(__x86_64__)
        return DC_CALL_C_X64_WIN64;
#else
        return DC_CALL_C_DEFAULT;
#endif
    }
public:
    explicit LaminaVM() noexcept = delete;
    explicit LaminaVM(int argc, char** argv);
    ~LaminaVM() noexcept;

    int run(CodeModuleObj* prog, std::ostream* diagnostics = nullptr) noexcept;
    [[nodiscard]] const std::optional<MathError>& last_error() const noexcept { return last_error_; }
    std::expected<Value, MathError> invoke(
        const FuncObj& function, std::span<const Value> arguments) noexcept;
    std::expected<Value, MathError> invoke(
        const Value& function, std::span<const Value> arguments) noexcept;
    [[nodiscard]] static LaminaVM* current() noexcept;
    Value& get_reg(uint8_t reg) const noexcept;

    friend LMX_INLINE void new_frame(LaminaVM* vm, CodeModuleObj* mod, const uint8_t *ret_addr, size_t local_count) {
        if (vm->free_frames.empty()) {
            vm->cur_frame = new Frame(vm->cur_frame, mod, ret_addr, local_count);
        } else {
            const auto frame = vm->free_frames[vm->free_frames.size() - 1];
            frame->local_vars.resize(local_count);
            vm->free_frames.pop_back();
            frame->last = vm->cur_frame;
            frame->mod = mod;
            frame->ret_addr = ret_addr;
            vm->cur_frame = frame;
        }
    }
    friend LMX_INLINE const uint8_t *pop_frame(LaminaVM* vm) noexcept {
        auto* cur_frame = vm->cur_frame;
        const auto* ret_addr = cur_frame->ret_addr;
        vm->cur_frame = cur_frame->last;
        cur_frame->local_vars.clear();
        if (vm->free_frames.size() < vm->free_frames.capacity())
            vm->free_frames.push_back(cur_frame);
        else
            delete cur_frame;
        return ret_addr;
    }

    LMX_INLINE void native_call(const uint16_t idx, const uint8_t argc,
                                std::span<const NativeAbiKind> variadic_hints = {}) {
        const auto* mod = cur_frame->mod;
        if (idx >= mod->native_funcs.size())
            VM_ERROR(RuntimeErrorType::CanNotCalling, "native function not loaded");
        native_call(mod->native_funcs[idx], argc, variadic_hints);
    }

    LMX_INLINE void native_call(const NativeFuncObj& meta, const uint8_t argc,
                                std::span<const NativeAbiKind> variadic_hints = {}) {
        const bool variadic = meta.args_ty_len &&
            meta.args_ty[meta.args_ty_len - 1] == NativeAbiKind::VarArgs;
        const size_t fixed = meta.args_ty_len - (variadic ? 1 : 0);
        if ((!variadic && argc != fixed) || argc < fixed)
            throw VmFault(MathError{MathErrorCode::InvalidArgument, meta.name, "argument count mismatch"});
        if (meta.contracts.size() != static_cast<size_t>(meta.args_ty_len) + 1)
            throw VmFault(MathError{MathErrorCode::InvalidArgument, meta.name, "native contract count mismatch"});
        if (meta.binding == NativeBinding::Builtin) {
            const auto* end = regs + LMX_VM_REG_COUNT;
            for (size_t i = 0; i < fixed; ++i)
                apply_native_contract(*(end - 1 - i), meta.contracts[i], NativeAbiKind::Value);
            auto result = call_builtin(*static_cast<const Builtin*>(meta.addr), end, argc);
            declare_value_type(result, meta.contracts.back());
            regs[0] = std::move(result);
            return;
        }
        if (!call_vm) throw VmFault(MathError{
            MathErrorCode::AllocationFailure, "native call", "cannot allocate native call state"});
        auto* address = const_cast<void*>(meta.addr);
        if (meta.binding == NativeBinding::Print) {
            const auto text = format_print_args(regs + LMX_VM_REG_COUNT, argc);
            using Print = bool (*)(const char*, size_t) noexcept;
            if (!reinterpret_cast<Print>(address)(text.data(), text.size()))
                throw VmFault(MathError{MathErrorCode::InternalError, "print", "stdout write failed"});
            regs[0] = nullptr;
            return;
        }
        const bool printf_format = meta.binding == NativeBinding::Printf;
        if (printf_format && (!variadic || fixed != 1 || meta.args_ty[0] != NativeAbiKind::Text))
            throw VmFault(MathError{MathErrorCode::InvalidArgument, meta.name, "invalid format function metadata"});
        if (variadic && !printf_format && variadic_hints.size() != argc - fixed)
            throw VmFault(MathError{MathErrorCode::InvalidArgument, meta.name, "missing native variadic ABI metadata"});
        std::vector<std::string> temporary_text;
        dcReset(call_vm);
        dcMode(call_vm, native_call_mode());
        if (variadic) dcMode(call_vm, DC_CALL_C_ELLIPSIS);
        for (size_t i = 0; i < fixed; ++i) {
            auto& argument = regs[LMX_VM_REG_COUNT - 1 - i];
            apply_native_contract(argument, meta.contracts[i], meta.args_ty[i]);
            native_arg(call_vm, meta.args_ty[i], &argument);
        }
        if (variadic) {
            dcMode(call_vm, DC_CALL_C_ELLIPSIS_VARARGS);
            if (printf_format) {
                native_format_args(call_vm, regs + LMX_VM_REG_COUNT, argc, temporary_text);
            } else {
                for (size_t i = fixed; i < argc; ++i) {
                    const auto kind = variadic_hints[i - fixed];
                    if (kind == NativeAbiKind::Void || kind == NativeAbiKind::VarArgs ||
                        kind > NativeAbiKind::TextObject)
                        throw VmFault(MathError{MathErrorCode::InvalidArgument, meta.name, "invalid native variadic ABI kind"});
                    native_arg(call_vm, kind, &regs[LMX_VM_REG_COUNT - 1 - i]);
                }
            }
        }
        Value result;
        switch (meta.ret_ty) {
        case NativeAbiKind::Void:
            dcCallVoid(call_vm, address);
            result = Value{};
            break;
        case NativeAbiKind::Int64:
            result = static_cast<LmInt>(dcCallLongLong(call_vm, address)); break;
        case NativeAbiKind::Bool:
            result = static_cast<bool>(dcCallChar(call_vm, address)); break;
        case NativeAbiKind::Double: {
            const double number = dcCallDouble(call_vm, address);
            if (!std::isfinite(number)) throw VmFault(MathError{
                MathErrorCode::NumericalFailure, meta.name, "non-finite native result"});
            result = number;
            break;
        }
        case NativeAbiKind::Text: {
            const auto* text = static_cast<const char*>(dcCallPointer(call_vm, address));
            if (!text) throw VmFault(MathError{MathErrorCode::AllocationFailure, meta.name, "null text result"});
            result = Value(new StringObj(text));
            break;
        }
        case NativeAbiKind::TextObject: {
            auto* text = static_cast<StringObj*>(dcCallPointer(call_vm, address));
            if (!text) throw VmFault(MathError{MathErrorCode::AllocationFailure, meta.name, "null text result"});
            result = Value(text);
            break;
        }
        case NativeAbiKind::Value: {
            std::unique_ptr<Value> owned(static_cast<Value*>(dcCallPointer(call_vm, address)));
            if (!owned) throw VmFault(MathError{MathErrorCode::AllocationFailure, meta.name, "null value result"});
            result = std::move(*owned);
            owned.reset();
            if (result.kind == ValueKind::MathError)
                throw VmFault(static_cast<const MathErrorObj*>(result.obj)->error());
            break;
        }
        case NativeAbiKind::Pointer:
            result = dcCallPointer(call_vm, address); break;
        case NativeAbiKind::VarArgs:
            VM_ERROR(RuntimeErrorType::CanNotCalling, "invalid native result type");
        }
        if (meta.ret_ty == NativeAbiKind::Value)
            declare_value_type(result, meta.contracts.back());
        else
            apply_native_contract(result, meta.contracts.back(), meta.ret_ty);
        regs[0] = std::move(result);
    }
};


}
