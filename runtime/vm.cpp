
#include "vm.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <stdexcept>

#include "object/adt.hpp"
#include "object/literal.hpp"
#include <cmath>
#include <iostream>
#include <ostream>
#include <ranges>

#include "object/array.hpp"
#include "object/tuple.hpp"
#include "object/rule.hpp"
#include "object/table.hpp"
#include "numeric.hpp"
#include "math_context.hpp"
#include <lmcas/collections.hpp>
#include <lmcas/relations.hpp>
#include <lmcas/sets.hpp>

namespace lmx::runtime {
namespace {
thread_local LaminaVM* active_vm = nullptr;
}
LaminaVM::LaminaVM(const int argc, char **argv) :
    free_frames(LMX_CALLSTACK_MAX_COUNT),
    stack(new Value[LMX_VM_REG_COUNT * LMX_CALLSTACK_MAX_COUNT]),
    regs(stack),
    args(argv, argc),
    call_vm(dcNewCallVM(4096)) {
    free_frames.clear();
}

LaminaVM::~LaminaVM() noexcept {
    delete[] stack;
    for (const auto frames : free_frames) delete frames;
    delete cur_frame;
    dcFree(call_vm);
}

Value &LaminaVM::get_reg(const uint8_t reg) const noexcept {
    return regs[reg];
}

Frame::Frame(Frame* last, CodeModuleObj* mod, const uint8_t *ret_addr, const size_t local_count)
    : last(last), mod(mod), ret_addr(ret_addr), local_vars(local_count)
{}

Frame::~Frame() noexcept = default;

namespace {
template<class T>
T vm_math(lmcas::Outcome<T> result, const char* operation) {
    if (!result) throw VmFault(math_error(result.error(), operation));
    return std::move(result).value();
}

void build_constant(LmGCAllocator &allocator, const CodeModuleObj& module,
                    const ConstantPoolInfo &c, Value &dest);

// Map lookups bind references, so copy packed pool keys to aligned locals.
void make_elem(LmGCAllocator &allocator, const CodeModuleObj& module, ArrayObj *arr, const uint32_t idx, const ConstantPoolInfo &e) {
    switch (e.id) {
    case ConstantId::ExactNumber: {
        const auto* text = e.exact_number;
        arr->store(idx, module.exact_constants.at(text));
        break;
    }
    case ConstantId::MathConstant: {
        const auto* text = e.math_constant;
        arr->store(idx, module.math_constants.at(text));
        break;
    }
    case ConstantId::Str: {
        Value v(allocator.alloc_string(e.str->data(), e.str->length));
        arr->store(idx, std::move(v)); // store 内部已把 v 置空
        break;
    }
    case ConstantId::Arr: {
        Value v;
        build_constant(allocator, module, e, v);
        arr->store(idx, std::move(v));
        break;
    }
    default:
        VM_ERROR(RuntimeErrorType::ModuleLoad, "invalid array constant");
    }
}

void build_constant(LmGCAllocator &allocator, const CodeModuleObj& module,
                    const ConstantPoolInfo &c, Value &dest) {
    switch (c.id) {
    case ConstantId::ExactNumber: {
        const auto* text = c.exact_number;
        dest = module.exact_constants.at(text);
        break;
    }
    case ConstantId::MathConstant: {
        const auto* text = c.math_constant;
        dest = module.math_constants.at(text);
        break;
    }
    case ConstantId::Str:
        dest = allocator.alloc_string(c.str->data(), c.str->length);
        break;
    case ConstantId::Arr: {
        const auto *ai = c.arr;
        Value value(allocator.alloc_array(ai->len));
        auto *arr = static_cast<ArrayObj*>(value.obj);
        for (uint32_t i = 0; i < ai->len; i++) {
            make_elem(allocator, module, arr, i, ai->data()[i]);
        }
        dest = std::move(value);
        break;
    }
    default:
        VM_ERROR(RuntimeErrorType::ModuleLoad, "constant is not a value");
    }
}
} // namespace

#if defined(__GNUC__) || defined(__clang__)
#define VM_DISPATCH \
static const void* dispatch[] = {\
    &&opNop, &&opNew,\
    &&opGetTrue, &&opGetFalse, &&opGetNull,\
    &&opNewTuple, &&opNewArray, &&opArrLoad, &&opHalt,\
    &&opIAdd, &&opISub, &&opIMul, &&opIDiv, &&opIMod, &&opIPow, &&opINeg,\
    &&opFuncCreate,\
    &&opArrStore, &&opPathStore, &&opCCall, &&opCallFast, &&opRet,\
    &&opGoto,\
    &&opICmpEq, &&opICmpNe, &&opICmpLt, &&opICmpLe, &&opICmpGt, &&opICmpGe,\
    &&opIfTrue, &&opIfFalse,\
    &&opLGet, &&opLSet,\
    &&opGGet, &&opGSet,\
    &&opFAdd, &&opFSub, &&opFMul, &&opFDiv, &&opFMod, &&opFNeg,\
    &&opMovRR,&&opCall, &&opAnd, &&opOr,\
    &&opFCmpEq, &&opFCmpNe, &&opFCmpLt, &&opFCmpLe, &&opFCmpGt, &&opFCmpGe, \
    &&opGetModule, &&opGetModuleAttr, &&opGetFunc,\
    &&opTupleGet, &&opTupleSet,\
    &&opAdtNew, &&opAdtIs, &&opAdtGet,\
    &&opLiteralNew, &&opContains, &&opNotContains,\
    &&opRaise,\
    &&opSetUnion, &&opSetIntersection, &&opSetDifference,\
    &&opSetSymmetricDifference, &&opSetSubset,\
    &&opEqvConst, &&opEquivalent, &&opCheckNumeric, &&opCheckInt64, &&opCheckCondition,\
    &&opApproximate, &&opCountInit, &&opCountNext, &&opNot,\
    &&opSymbol, &&opImaginaryUnit, &&opGetNativeFunc, &&opCheckContract, &&opGetModuleNativeAttr,\
    &&opConvertNumericContract, &&opRuleNew, &&opCallVariadic, &&opArrayLength, &&opDeclareType\
};\
goto *dispatch[*ip];

#define VM_LABEL(name) op##name:
#define VM_END
#define VM_NEXT ip += 4; goto *dispatch[*ip];
#define VM_NEXT_RAW goto *dispatch[*ip];
#else
#define VM_DISPATCH for (;;) { switch (*ip) {
#define VM_END } }
#define VM_LABEL(name) case Opcode::name:
#define VM_NEXT ip += 4; break;
#define VM_NEXT_RAW break;
#endif
LMX_INLINE static constexpr int16_t read_i16(const uint8_t* p) {
    return static_cast<int16_t>(p[0] | p[1] << 8);
};
LMX_INLINE static constexpr uint16_t read_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (p[1] << 8));
};

static AdtObj* make_adt_value(const CodeModuleObj* module, Value* regs, const uint16_t constant_index) {
    const auto* info = module->cp[constant_index].adt_constructor;
    const std::string type_name(info->data(), info->type_name_length);
    const std::string constructor(info->data() + info->type_name_length, info->constructor_length);
    std::vector<Value> fields;
    fields.reserve(info->field_count);
    for (uint8_t i = 0; i < info->field_count; ++i) {
        fields.push_back(regs[LMX_VM_REG_COUNT - 1 - i]);
    }
    return new AdtObj(type_name, constructor, std::move(fields));
}

static bool adt_matches(
    const AdtObj& value, const std::string& expected) noexcept {
    const auto separator = expected.find('\x1f');
    if (separator == std::string::npos ||
        expected.compare(separator + 1, std::string::npos,
                         value.constructor()) != 0)
        return false;
    const std::string_view expected_type(expected.data(), separator);
    return expected_type == value.type_name();
}
static Value make_literal_value(Value* regs, const uint8_t count,
                                const uint8_t flags) {
    if ((flags & 16U) != 0) {
        if ((count & 1U) != 0)
            throw VmFault(MathError{MathErrorCode::InvalidArgument, "table", "table requires key-value pairs"});
        std::vector<TableObj::Entry> entries;
        entries.reserve(count / 2);
        for (uint16_t i = 0; i < count; i += 2) {
            const auto& key = regs[LMX_VM_REG_COUNT - 1 - i];
            if (key.kind != ValueKind::Obj || !key.obj ||
                key.obj->get_kind() != ObjectKind::String)
                throw VmFault(MathError{MathErrorCode::DomainError, "table", "table key requires text"});
            entries.emplace_back(static_cast<const StringObj*>(key.obj)->value(),
                                 regs[LMX_VM_REG_COUNT - 2 - i]);
        }
        return Value(new TableObj(std::move(entries)), ValueKind::Table);
    }
    if ((flags & 1U) != 0) {
        if (count != 2)
            throw VmFault(MathError{MathErrorCode::InvalidArgument, "interval", "interval requires two endpoints"});
        return Value(vm_math(lmcas::sets::interval(
            numeric_expression(regs[LMX_VM_REG_COUNT - 1]),
            numeric_expression(regs[LMX_VM_REG_COUNT - 2]),
            (flags & 2U) != 0, (flags & 4U) != 0, math_context()), "interval"));
    }
    if ((flags & 8U) != 0) {
        std::vector<Value> elements;
        elements.reserve(count);
        for (uint8_t i = 0; i < count; ++i)
            elements.push_back(regs[LMX_VM_REG_COUNT - 1 - i]);
        return Value(new LiteralObj(LiteralObj::Kind::Set, std::move(elements)), ValueKind::Set);
    }
    std::vector<lmcas::Expression> elements;
    elements.reserve(count);
    for (uint8_t i = 0; i < count; ++i)
        elements.push_back(numeric_expression(regs[LMX_VM_REG_COUNT - 1 - i]));
    return Value(vm_math(lmcas::collections::finite_set(std::move(elements), math_context()), "set"));
}
static const LiteralObj* set_literal(const Value& value) noexcept {
    if (value.kind != ValueKind::Set || !value.obj ||
        value.obj->get_kind() != ObjectKind::Literal)
        return nullptr;
    const auto* literal = reinterpret_cast<const LiteralObj*>(value.obj);
    return literal->literal_kind() == LiteralObj::Kind::Set ? literal : nullptr;
}

static Value make_set_value(std::vector<Value> elements) {
    return Value(new LiteralObj(LiteralObj::Kind::Set, std::move(elements)),
                 ValueKind::Set);
}

static Value set_operation(Opcode::Opcode operation, const Value& left, const Value& right) {
    if (left.kind == ValueKind::Math && right.kind == ValueKind::Math) {
        const auto& a = left.math_val;
        const auto& b = right.math_val;
        const bool finite = a.kind() == lmcas::ExpressionKind::FiniteSet &&
                            b.kind() == lmcas::ExpressionKind::FiniteSet;
        if (operation == Opcode::SetSubset) {
            if (finite)
                return Value(vm_math(lmcas::collections::subset(a, b, math_context()), "subset"));
            const auto proof = vm_math(lmcas::sets::subset(a, b, math_context()), "subset");
            const auto verdict = numeric_verdict(proof, "subset");
            if (verdict == lmcas::semantics::Verdict::Undetermined)
                throw VmFault(MathError{MathErrorCode::Inconclusive, "subset", "set inclusion is unresolved"});
            return Value(verdict == lmcas::semantics::Verdict::Proven);
        }
        if (finite) {
            auto call = operation == Opcode::SetUnion ? lmcas::collections::unite :
                operation == Opcode::SetIntersection ? lmcas::collections::intersect :
                operation == Opcode::SetDifference ? lmcas::collections::difference :
                lmcas::collections::symmetric_difference;
            return Value(vm_math(call(a, b, math_context()), "set operation"));
        }
        auto call = operation == Opcode::SetUnion ? lmcas::sets::unite :
            operation == Opcode::SetIntersection ? lmcas::sets::intersect :
            operation == Opcode::SetDifference ? lmcas::sets::difference :
            lmcas::sets::symmetric_difference;
        auto result = vm_math(call(a, b, math_context()), "set operation");
        if (!result)
            throw VmFault(MathError{MathErrorCode::Inconclusive, "set operation", "set boundaries are unresolved"});
        return Value(std::move(*result));
    }
    const auto* a = set_literal(left);
    const auto* b = set_literal(right);
    if (!a || !b)
        throw VmFault(MathError{MathErrorCode::SetOperandTypeMismatch, "set operation", "operands must be compatible sets"});
    switch (operation) {
    case Opcode::SetUnion: return make_set_value(a->union_elements(*b));
    case Opcode::SetIntersection: return make_set_value(a->intersection_elements(*b));
    case Opcode::SetDifference: return make_set_value(a->difference_elements(*b));
    case Opcode::SetSymmetricDifference: return make_set_value(a->symmetric_difference_elements(*b));
    case Opcode::SetSubset: return Value(a->subset_of(*b));
    default: throw VmFault(MathError{MathErrorCode::InternalError, "set operation", "invalid set opcode"});
    }
}

LaminaVM* LaminaVM::current() noexcept {
    return active_vm;
}

int LaminaVM::run(CodeModuleObj* prog) noexcept {
    if (!prog) return 1;
    const auto* previous_vm = active_vm;
    active_vm = this;
    regs = stack;
    if (const char* debug = std::getenv("LMX_DEBUG_DUMP");
        debug && debug[0] != '\0' && debug[0] != '0') {
        std::cout << prog->disassemble() << std::endl;
    }
    try {
        MathScope math_scope;
        new_frame(this, prog, nullptr, prog->local_count);
        (void)execute(prog->code, nullptr);
        while (cur_frame) (void)pop_frame(this);
        std::fill(stack, regs + LMX_VM_REG_COUNT, Value{});
        regs = stack;
        active_vm = const_cast<LaminaVM*>(previous_vm);
        return 0;
    } catch (const std::exception& error) {
        if (dynamic_cast<const std::bad_alloc*>(&error))
            std::cerr << "AllocationFailure: runtime: allocation failed" << std::endl;
        else std::cerr << error.what() << std::endl;
        while (cur_frame) (void)pop_frame(this);
        std::fill(stack, regs + LMX_VM_REG_COUNT, Value{});
        regs = stack;
        active_vm = const_cast<LaminaVM*>(previous_vm);
        return 1;
    } catch (...) {
        std::cerr << "unknown VM failure" << std::endl;
        while (cur_frame) (void)pop_frame(this);
        std::fill(stack, regs + LMX_VM_REG_COUNT, Value{});
        regs = stack;
        active_vm = const_cast<LaminaVM*>(previous_vm);
        return 1;
    }
}

std::expected<Value, MathError> LaminaVM::invoke(
    const FuncObj& function, const std::span<const Value> arguments) noexcept try {
    MathScope math_scope;
    if (!cur_frame || active_vm != this) {
        return std::unexpected(MathError{MathErrorCode::CallbackFailure, "callback", "Lamina callback invoked outside an active VM"});
    }
    if (arguments.size() != function.arity) {
        return std::unexpected(MathError{MathErrorCode::InvalidArgument, "callback", "argument count mismatch"});
    }
    const auto register_offset = static_cast<std::size_t>(regs - stack);
    if (register_offset + LMX_VM_REG_COUNT >=
        LMX_VM_REG_COUNT * LMX_CALLSTACK_MAX_COUNT) {
        return std::unexpected(MathError{MathErrorCode::ResourceLimit, "callback", "Lamina callback nesting limit exceeded"});
    }

    Frame* const outer_frame = cur_frame;
    Value* const outer_regs = regs;
    Value* const callback_regs = regs + LMX_VM_REG_COUNT;
    try {
        new_frame(this, function.mod, nullptr, std::max<size_t>(function.local_count, arguments.size()));
        for (std::size_t i = 0; i < arguments.size(); ++i) {
            cur_frame->local_vars[i] = arguments[i];
        }
        regs = callback_regs;
        auto result = execute(function.addr, outer_frame);
        while (cur_frame != outer_frame) (void)pop_frame(this);
        regs = outer_regs;
        for (std::size_t i = 0; i < LMX_VM_REG_COUNT; ++i) {
            callback_regs[i] = Value{};
        }
        return result;
    } catch (const std::exception& error) {
        if (regs >= callback_regs)
            std::fill(callback_regs, regs + LMX_VM_REG_COUNT, Value{});
        while (cur_frame != outer_frame) (void)pop_frame(this);
        regs = outer_regs;
        for (std::size_t i = 0; i < LMX_VM_REG_COUNT; ++i) {
            callback_regs[i] = Value{};
        }
        const auto* fault = dynamic_cast<const VmFault*>(&error);
        if (fault && fault->math_error()) return std::unexpected(*fault->math_error());
        return std::unexpected(MathError{
            dynamic_cast<const std::bad_alloc*>(&error) ? MathErrorCode::AllocationFailure : MathErrorCode::CallbackFailure,
            "callback", error.what()});
    } catch (...) {
        if (regs >= callback_regs)
            std::fill(callback_regs, regs + LMX_VM_REG_COUNT, Value{});
        while (cur_frame != outer_frame) (void)pop_frame(this);
        regs = outer_regs;
        for (std::size_t i = 0; i < LMX_VM_REG_COUNT; ++i) {
            callback_regs[i] = Value{};
        }
        return std::unexpected(MathError{MathErrorCode::CallbackFailure, "callback", "unknown callback failure"});
    }
} catch (const std::bad_alloc&) {
    return std::unexpected(MathError{MathErrorCode::AllocationFailure, {}, {}});
}

std::expected<Value, MathError> LaminaVM::invoke(
    const Value& target, const std::span<const Value> arguments) noexcept try {
    MathScope math_scope;
    if (target.kind == ValueKind::Function && target.c_ptr)
        return invoke(*static_cast<const FuncObj*>(target.c_ptr), arguments);
    if (!cur_frame || active_vm != this)
        return std::unexpected(MathError{MathErrorCode::CallbackFailure, "callback", "Lamina callback invoked outside an active VM"});
    const bool symbolic = is_object_value_kind(target.kind) && target.obj &&
        target.obj->get_kind() == ObjectKind::SymbolicFunction;
    if (!symbolic && target.kind != ValueKind::NativeFunction)
        return std::unexpected(MathError{MathErrorCode::DomainError, "callback", "value is not callable"});
    if (arguments.size() > 255 ||
        regs + LMX_VM_REG_COUNT >= stack + LMX_VM_REG_COUNT * LMX_CALLSTACK_MAX_COUNT)
        return std::unexpected(MathError{MathErrorCode::ResourceLimit, "callback", "callback register limit exceeded"});
    auto* const outer_regs = regs;
    auto* const callback_regs = regs + LMX_VM_REG_COUNT;
    regs = callback_regs;
    try {
        for (size_t i = 0; i < arguments.size(); ++i)
            regs[LMX_VM_REG_COUNT - 1 - i] = arguments[i];
        Value result;
        if (symbolic) result = symbolic_call(target, regs + LMX_VM_REG_COUNT, arguments.size());
        else {
            native_call(*static_cast<const NativeFuncObj*>(target.c_ptr), static_cast<uint8_t>(arguments.size()));
            result = std::move(regs[0]);
        }
        std::fill(callback_regs, callback_regs + LMX_VM_REG_COUNT, Value{});
        regs = outer_regs;
        return result;
    } catch (const std::exception& error) {
        std::fill(callback_regs, callback_regs + LMX_VM_REG_COUNT, Value{});
        regs = outer_regs;
        const auto* fault = dynamic_cast<const VmFault*>(&error);
        if (fault && fault->math_error()) return std::unexpected(*fault->math_error());
        return std::unexpected(MathError{
            dynamic_cast<const std::bad_alloc*>(&error) ? MathErrorCode::AllocationFailure : MathErrorCode::CallbackFailure,
            "callback", error.what()});
    } catch (...) {
        std::fill(callback_regs, callback_regs + LMX_VM_REG_COUNT, Value{});
        regs = outer_regs;
        return std::unexpected(MathError{MathErrorCode::CallbackFailure, "callback", "unknown callback failure"});
    }
} catch (const std::bad_alloc&) {
    return std::unexpected(MathError{MathErrorCode::AllocationFailure, {}, {}});
}

Value LaminaVM::execute(const uint8_t* ip, Frame* stop_frame) {
    VM_DISPATCH


    VM_LABEL(Nop) {
        ip++;
        VM_NEXT_RAW
    }

    VM_LABEL(New) {
        const auto &c = cur_frame->mod->cp[read_u16(ip + 2)];
        build_constant(allocator, *cur_frame->mod, c, regs[ip[1]]);
        VM_NEXT
    }

    VM_LABEL(GetTrue) {
        regs[ip[1]] = true;
        VM_NEXT
    }

    VM_LABEL(GetFalse) {
        regs[ip[1]] = false;
        VM_NEXT
    }

    VM_LABEL(GetNull) {
        regs[ip[1]] = nullptr;
        VM_NEXT
    }

    VM_LABEL(NewTuple) {
        regs[ip[1]] = Value(allocator.alloc_tuple(ip[2]), ValueKind::Tuple);
        VM_NEXT
    }

    VM_LABEL(NewArray) {
        regs[ip[1]] = allocator.alloc_array(read_u16(ip + 2));
        VM_NEXT
    }

    VM_LABEL(ArrLoad) {
        const auto& container = regs[ip[2]];
        const auto& index = regs[ip[3]];
        if (container.kind == ValueKind::Table && container.obj &&
            container.obj->get_kind() == ObjectKind::Table) {
            if (index.kind != ValueKind::Obj || !index.obj ||
                index.obj->get_kind() != ObjectKind::String)
                throw VmFault(MathError{MathErrorCode::DomainError, "index", "table key requires text"});
            const auto* value = static_cast<const TableObj*>(container.obj)->find(
                static_cast<const StringObj*>(index.obj)->value());
            if (!value)
                throw VmFault(MathError{MathErrorCode::IndexOutOfBounds, "index", "table key is absent"});
            regs[ip[1]] = *value;
        } else {
            if (container.kind != ValueKind::Obj || !container.obj ||
                container.obj->get_kind() != ObjectKind::Array)
                throw VmFault(MathError{MathErrorCode::DomainError, "index", "expected array or table"});
            regs[ip[1]] = static_cast<const ArrayObj*>(container.obj)->at(concrete_integer(index, "index"));
        }
        VM_NEXT
    }
    VM_LABEL(ArrayLength) {
        const auto& source = regs[ip[2]];
        if (source.kind != ValueKind::Obj || !source.obj ||
            source.obj->get_kind() != ObjectKind::Array)
            throw VmFault(MathError{MathErrorCode::DomainError, "length", "expected array"});
        regs[ip[1]] = static_cast<const ArrayObj*>(source.obj)->len();
        VM_NEXT
    }

    VM_LABEL(Halt) {
        return Value{};
    }

    VM_LABEL(IAdd) {
        regs[ip[1]] = numeric_binary(Opcode::IAdd, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }

    VM_LABEL(ISub) {
        regs[ip[1]] = numeric_binary(Opcode::ISub, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }

    VM_LABEL(IMul) {
        regs[ip[1]] = numeric_binary(Opcode::IMul, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }

    VM_LABEL(IDiv) {
        regs[ip[1]] = numeric_binary(Opcode::IDiv, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }

    VM_LABEL(IMod) {
        regs[ip[1]] = numeric_binary(Opcode::IMod, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }

    VM_LABEL(IPow) {
        regs[ip[1]] = numeric_binary(Opcode::IPow, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }

    VM_LABEL(INeg) {
        regs[ip[1]] = numeric_unary(Opcode::INeg, regs[ip[2]]);
        VM_NEXT
    }

    VM_LABEL(FuncCreate) {
        VM_NEXT
    }

    VM_LABEL(ArrStore) {
        store_array_path(regs[ip[1]], &regs[ip[2]] + 1, 1, std::move(regs[ip[3]]));
        VM_NEXT
    }

    VM_LABEL(PathStore) {
        store_array_path(cur_frame->local_vars[ip[1]], regs + LMX_VM_REG_COUNT,
                         ip[2], std::move(regs[ip[3]]));
        VM_NEXT
    }

    VM_LABEL(CCall) {
        native_call(read_u16(ip + 1), ip[3]);
        VM_NEXT
    }

    VM_LABEL(CallFast) {
        const auto* func = &cur_frame->mod->funcs[read_u16(ip + 1)];
        if (ip[3] != func->arity)
            throw VmFault(MathError{MathErrorCode::InvalidArgument, "call", "argument count mismatch"});
        if (regs + LMX_VM_REG_COUNT >= stack + LMX_VM_REG_COUNT * LMX_CALLSTACK_MAX_COUNT)
            throw VmFault(MathError{MathErrorCode::ResourceLimit, "call", "call stack limit exceeded"});
        new_frame(this, func->mod, ip + 4, std::max<size_t>(func->local_count, ip[3]));
        for (uint8_t i = 0; i < ip[3]; ++i) {
            cur_frame->local_vars[i] = std::move(regs[LMX_VM_REG_COUNT - 1 - i]);
        }

        regs += LMX_VM_REG_COUNT;

        ip = func->addr;
        VM_NEXT_RAW
    }

    VM_LABEL(Ret) {
        {
            auto result = std::move(regs[0]);
            std::fill(regs, regs + LMX_VM_REG_COUNT, Value{});
            const auto* return_address = pop_frame(this);
            if (regs > stack) regs -= LMX_VM_REG_COUNT;
            if (cur_frame == stop_frame) return result;
            regs[0] = std::move(result);
            ip = return_address;
        }
        VM_NEXT_RAW
    }

    VM_LABEL(Goto) {
        ip += read_i16(ip + 1);
        VM_NEXT_RAW
    }

    VM_LABEL(ICmpEq) {
        regs[ip[1]] = numeric_binary(Opcode::ICmpEq, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }

    VM_LABEL(ICmpNe) {
        regs[ip[1]] = numeric_binary(Opcode::ICmpNe, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }

    VM_LABEL(ICmpLt) {
        regs[ip[1]] = numeric_binary(Opcode::ICmpLt, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }

    VM_LABEL(ICmpLe) {
        regs[ip[1]] = numeric_binary(Opcode::ICmpLe, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }

    VM_LABEL(ICmpGt) {
        regs[ip[1]] = numeric_binary(Opcode::ICmpGt, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }

    VM_LABEL(ICmpGe) {
        regs[ip[1]] = numeric_binary(Opcode::ICmpGe, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }

    VM_LABEL(IfTrue) {
        if (condition_value(regs[ip[1]])) {
            ip += read_i16(ip + 2);
            VM_NEXT_RAW
        } else {
            VM_NEXT
        }
    }

    VM_LABEL(IfFalse) {
        if (!condition_value(regs[ip[1]])) {
            ip += read_i16(ip + 2);
            VM_NEXT_RAW
        } else {
            VM_NEXT
        }
    }

    VM_LABEL(LGet) {
        regs[ip[1]] = cur_frame->local_vars[ip[2]];
        VM_NEXT
    }

    VM_LABEL(LSet) {
        cur_frame->local_vars[ip[2]] = regs[ip[1]];
        VM_NEXT
    }

    VM_LABEL(GGet) {
        VM_NEXT
    }

    VM_LABEL(GSet) {
        VM_NEXT
    }

    VM_LABEL(FAdd) {
        regs[ip[1]] = numeric_binary(Opcode::FAdd, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }

    VM_LABEL(FSub) {
        regs[ip[1]] = numeric_binary(Opcode::FSub, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }

    VM_LABEL(FMul) {
        regs[ip[1]] = numeric_binary(Opcode::FMul, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }

    VM_LABEL(FDiv) {
        regs[ip[1]] = numeric_binary(Opcode::FDiv, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }

    VM_LABEL(FMod) {
        regs[ip[1]] = numeric_binary(Opcode::FMod, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }

    VM_LABEL(FNeg) {
        regs[ip[1]] = numeric_unary(Opcode::FNeg, regs[ip[2]]);
        VM_NEXT
    }
    VM_LABEL(MovRR) {
        regs[ip[1]] = regs[ip[2]];
        VM_NEXT
    }
    VM_LABEL(Call)
    VM_LABEL(CallVariadic) {
        const size_t instruction_size = *ip == Opcode::CallVariadic ? 8 : 4;
        std::span<const NativeAbiKind> hints;
        if (*ip == Opcode::CallVariadic) {
            const auto* descriptor = cur_frame->mod->cp[read_u16(ip + 4)].native_argument_kinds;
            hints = cur_frame->mod->native_argument_kinds.at(descriptor);
        }
        const auto& target = regs[ip[1]];
        if (target.kind == ValueKind::NativeFunction && target.c_ptr) {
            const auto& native = *static_cast<const NativeFuncObj*>(target.c_ptr);
            const bool variadic = native.args_ty_len &&
                native.args_ty[native.args_ty_len - 1] == NativeAbiKind::VarArgs;
            const size_t fixed = native.args_ty_len - (variadic ? 1 : 0);
            native_call(native, ip[2], variadic && hints.size() >= fixed
                ? hints.subspan(fixed) : std::span<const NativeAbiKind>{});
            ip += instruction_size;
            VM_NEXT_RAW
        }
        if (is_object_value_kind(target.kind) && target.obj &&
            target.obj->get_kind() == ObjectKind::SymbolicFunction) {
            {
                auto result = symbolic_call(target, regs + LMX_VM_REG_COUNT, ip[2]);
                for (uint8_t i = 0; i < ip[2]; ++i) regs[LMX_VM_REG_COUNT - 1 - i] = Value{};
                regs[0] = std::move(result);
            }
            ip += instruction_size;
            VM_NEXT_RAW
        }
        if (target.kind != ValueKind::Function || !target.c_ptr)
            VM_ERROR(RuntimeErrorType::CanNotCalling, "value is not callable");
        const auto* func = static_cast<const FuncObj*>(target.c_ptr);
        if (ip[2] != func->arity)
            throw VmFault(MathError{MathErrorCode::InvalidArgument, "call", "argument count mismatch"});
        if (regs + LMX_VM_REG_COUNT >= stack + LMX_VM_REG_COUNT * LMX_CALLSTACK_MAX_COUNT)
            throw VmFault(MathError{MathErrorCode::ResourceLimit, "call", "call stack limit exceeded"});
        new_frame(this, func->mod, ip + instruction_size, std::max<size_t>(func->local_count, ip[2]));

        for (uint8_t i = 0; i < ip[2]; ++i) {
            cur_frame->local_vars[i] = std::move(regs[LMX_VM_REG_COUNT - 1 - i]);
        }

        regs += LMX_VM_REG_COUNT;

        ip = func->addr;
        VM_NEXT_RAW
    }
    VM_LABEL(And) {
        regs[ip[1]] = numeric_binary(Opcode::And, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }
    VM_LABEL(Or) {
        regs[ip[1]] = numeric_binary(Opcode::Or, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }
    VM_LABEL(FCmpEq) {
        regs[ip[1]] = numeric_binary(Opcode::FCmpEq, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }
    VM_LABEL(FCmpNe) {
        regs[ip[1]] = numeric_binary(Opcode::FCmpNe, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }
    VM_LABEL(FCmpLt) {
        regs[ip[1]] = numeric_binary(Opcode::FCmpLt, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }
    VM_LABEL(FCmpLe) {
        regs[ip[1]] = numeric_binary(Opcode::FCmpLe, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }
    VM_LABEL(FCmpGt) {
        regs[ip[1]] = numeric_binary(Opcode::FCmpGt, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }
    VM_LABEL(FCmpGe) {
        regs[ip[1]] = numeric_binary(Opcode::FCmpGe, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }
    VM_LABEL(GetModule) {
        const auto index = read_u16(ip + 2);
        if (index >= cur_frame->mod->imports.size() ||
            !cur_frame->mod->imports[index]) {
            VM_ERROR(RuntimeErrorType::ModuleLoad,
                     "imported module " + std::to_string(index) + " is unavailable");
        }
        regs[ip[1]] = cur_frame->mod->imports[index]->get();
        VM_NEXT
    }
    VM_LABEL(GetModuleAttr) {
        regs[ip[1]] = &reinterpret_cast<CodeModuleObj*>(regs[0].obj)->funcs[read_u16(ip + 2)];
        VM_NEXT
    }
    VM_LABEL(GetFunc) {
        regs[ip[1]] = &cur_frame->mod->funcs[read_u16(ip + 2)];
        VM_NEXT
    }
    VM_LABEL(TupleGet) {
        regs[ip[1]] = reinterpret_cast<TupleObj*>(regs[ip[2]].obj)->get(ip[3]);
        VM_NEXT
    }
    VM_LABEL(TupleSet) {
        reinterpret_cast<TupleObj*>(regs[ip[1]].obj)->set(ip[2], regs[ip[3]]);
        VM_NEXT
    }
    VM_LABEL(AdtNew) {
        regs[ip[1]] = make_adt_value(cur_frame->mod, regs, read_u16(ip + 2));
        VM_NEXT
    }
    VM_LABEL(AdtIs) {
        bool result = false;
        const auto& value = regs[ip[2]];
        const auto& constructor_value = regs[ip[3]];
        if (value.kind == ValueKind::Obj && value.obj && value.obj->get_kind() == ObjectKind::Adt &&
            constructor_value.kind == ValueKind::Obj && constructor_value.obj &&
            constructor_value.obj->get_kind() == ObjectKind::String) {
            const auto* adt = reinterpret_cast<const AdtObj*>(value.obj);
            const auto expected = reinterpret_cast<const StringObj*>(constructor_value.obj)->to_string();
            result = adt_matches(*adt, expected);
        }
        regs[ip[1]] = result;
        VM_NEXT
    }
    VM_LABEL(AdtGet) {
        const auto& value = regs[ip[2]];
        if (value.kind != ValueKind::Obj || !value.obj || value.obj->get_kind() != ObjectKind::Adt) {
            regs[ip[1]] = nullptr;
            VM_NEXT
        }
        const auto* field = reinterpret_cast<const AdtObj*>(value.obj)->field(ip[3]);
        regs[ip[1]] = field ? *field : Value{};
        VM_NEXT
    }
    VM_LABEL(LiteralNew) {
        regs[ip[1]] = make_literal_value(regs, ip[2], ip[3]);
        VM_NEXT
    }
    VM_LABEL(Contains) {
        const auto& container = regs[ip[3]];
        if (container.kind == ValueKind::Math) {
            regs[ip[1]] = Value(vm_math(lmcas::relations::membership(
                numeric_expression(regs[ip[2]]), container.math_val, math_context()), "membership"));
        } else {
            regs[ip[1]] = container.kind == ValueKind::Set && container.obj &&
                container.obj->get_kind() == ObjectKind::Literal &&
                static_cast<const LiteralObj*>(container.obj)->contains(regs[ip[2]]);
        }
        VM_NEXT
    }
    VM_LABEL(NotContains) {
        const auto& container = regs[ip[3]];
        if (container.kind == ValueKind::Math) {
            auto result = vm_math(lmcas::relations::membership(
                numeric_expression(regs[ip[2]]), container.math_val, math_context()), "membership");
            regs[ip[1]] = Value(vm_math(lmcas::relations::logical_not(
                std::move(result), math_context()), "membership"));
        } else {
            regs[ip[1]] = !(container.kind == ValueKind::Set && container.obj &&
                container.obj->get_kind() == ObjectKind::Literal &&
                static_cast<const LiteralObj*>(container.obj)->contains(regs[ip[2]]));
        }
        VM_NEXT
    }
    VM_LABEL(Raise) {
        const auto text = regs[ip[1]].to_string();
        VM_ERROR(RuntimeErrorType::Runtime, text);
    }
    VM_LABEL(SetUnion) {
        regs[ip[1]] = set_operation(Opcode::SetUnion, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }
    VM_LABEL(SetIntersection) {
        regs[ip[1]] = set_operation(Opcode::SetIntersection, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }
    VM_LABEL(SetDifference) {
        regs[ip[1]] = set_operation(Opcode::SetDifference, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }
    VM_LABEL(SetSymmetricDifference) {
        regs[ip[1]] = set_operation(Opcode::SetSymmetricDifference, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }
    VM_LABEL(SetSubset) {
        regs[ip[1]] = set_operation(Opcode::SetSubset, regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }

    VM_LABEL(EqvConst) {
        regs[ip[1]] = Value(static_cast<lmcas::semantics::Verdict>(ip[2]));
        VM_NEXT
    }
    VM_LABEL(Equivalent) {
        {
            const auto proof = vm_math(lmcas::semantics::equivalent(
                numeric_expression(regs[ip[2]]), numeric_expression(regs[ip[3]]), math_context()), "equivalent");
            regs[ip[1]] = Value(numeric_verdict(proof, "equivalent"));
        }
        VM_NEXT
    }
    VM_LABEL(CheckNumeric) {
        const auto constraint = static_cast<NumericConstraint>(ip[3]);
        require_numeric_constraint(regs[ip[2]], constraint);
        regs[ip[1]] = regs[ip[2]];
        VM_NEXT
    }
    VM_LABEL(CheckInt64) {
        (void)concrete_integer(regs[ip[2]], "integer");
        regs[ip[1]] = regs[ip[2]];
        VM_NEXT
    }
    VM_LABEL(CheckCondition) {
        regs[ip[1]] = condition_value(regs[ip[2]]);
        VM_NEXT
    }
    VM_LABEL(Approximate) {
        regs[ip[1]] = numeric_approximate(regs[ip[2]], regs[ip[3]]);
        VM_NEXT
    }
    VM_LABEL(CountInit) {
        const auto count = concrete_integer(regs[ip[2]], "count");
        if (count < 0)
            throw VmFault(MathError{MathErrorCode::InvalidArgument, "count", "count must be nonnegative"});
        regs[ip[1]] = Value::loop_counter(count);
        VM_NEXT
    }
    VM_LABEL(CountNext) {
        auto& count = cur_frame->local_vars[ip[1]];
        if (count.kind != ValueKind::LoopCounter)
            throw VmFault(MathError{MathErrorCode::InternalError, "count", "invalid loop counter"});
        if (count.remaining_iterations == 0) {
            ip += read_i16(ip + 2);
            VM_NEXT_RAW
        }
        --count.remaining_iterations;
        VM_NEXT
    }
    VM_LABEL(Not) {
        if (regs[ip[2]].kind == ValueKind::Bool) regs[ip[1]] = !regs[ip[2]].bool_val;
        else {
            regs[ip[1]] = Value(vm_math(lmcas::relations::logical_not(
                numeric_expression(regs[ip[2]]), math_context()), "not"));
        }
        VM_NEXT
    }
    VM_LABEL(Symbol) {
        const auto& name = regs[ip[2]];
        if (name.kind != ValueKind::Obj || !name.obj || name.obj->get_kind() != ObjectKind::String)
            throw VmFault(MathError{MathErrorCode::DomainError, "symbol", "name must be text"});
        {
            regs[ip[1]] = Value(vm_math(lmcas::symbol(
                static_cast<const StringObj*>(name.obj)->to_string(), math_context()), "symbol"));
        }
        VM_NEXT
    }
    VM_LABEL(ImaginaryUnit) {
        {
            auto zero = vm_math(lmcas::integer(0, math_context()), "imaginary unit");
            auto one = vm_math(lmcas::integer(1, math_context()), "imaginary unit");
            regs[ip[1]] = Value(vm_math(lmcas::complex(
                std::move(zero), std::move(one), math_context()), "imaginary unit"));
        }
        VM_NEXT
    }
    VM_LABEL(GetNativeFunc) {
        regs[ip[1]] = Value(static_cast<void*>(&cur_frame->mod->native_funcs[read_u16(ip + 2)]));
        regs[ip[1]].kind = ValueKind::NativeFunction;
        VM_NEXT
    }
    VM_LABEL(CheckContract) {
        const auto& constant = cur_frame->mod->cp[read_u16(ip + 2)];
        const auto* descriptor = constant.numeric_contract;
        require_numeric_contract(regs[ip[1]], cur_frame->mod->numeric_contracts.at(descriptor));
        VM_NEXT
    }
    VM_LABEL(DeclareType) {
        const auto* descriptor = cur_frame->mod->cp[read_u16(ip + 2)].numeric_contract;
        declare_value_type(regs[ip[1]], cur_frame->mod->numeric_contracts.at(descriptor));
        VM_NEXT
    }
    VM_LABEL(GetModuleNativeAttr) {
        regs[ip[1]] = Value(static_cast<void*>(
            &reinterpret_cast<CodeModuleObj*>(regs[0].obj)->native_funcs[read_u16(ip + 2)]));
        regs[ip[1]].kind = ValueKind::NativeFunction;
        VM_NEXT
    }
    VM_LABEL(ConvertNumericContract) {
        const auto* descriptor = cur_frame->mod->cp[read_u16(ip + 2)].numeric_conversion;
        regs[ip[1]] = convert_numeric_contract(regs[ip[1]],
            cur_frame->mod->numeric_conversions.at(descriptor));
        VM_NEXT
    }
    VM_LABEL(RuleNew) {
        {
            auto rule = vm_math(lmcas::rule(
                numeric_expression(regs[ip[2]]), numeric_expression(regs[ip[3]]),
                math_context()), "rule");
            regs[ip[1]] = Value(new RuleObj(std::move(rule)), ValueKind::Rule);
        }
        VM_NEXT
    }

    VM_END
}
}
#undef VM_DISPATCH
#undef VM_END
#undef VM_LABEL
#undef VM_NEXT
