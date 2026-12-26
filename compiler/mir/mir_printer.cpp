
#include "mir_printer.hpp"
#include "../../runtime/opcode.hpp"

#include <memory>
#include <string>
#include <sstream>

namespace lmx::mir {

std::string MirPrinter::opcode_name(const runtime::Opcode::Opcode op) {
    switch (op) {
    case runtime::Opcode::Nop:        return "nop";
    case runtime::Opcode::New:        return "new";
    case runtime::Opcode::GetTrue:    return "get_true";
    case runtime::Opcode::GetFalse:   return "get_false";
    case runtime::Opcode::GetNull:    return "get_null";
    case runtime::Opcode::NewTuple:     return "new_tuple";
    case runtime::Opcode::NewArray:        return "new_array";
    case runtime::Opcode::Halt:       return "halt";
    case runtime::Opcode::IAdd:       return "iadd";
    case runtime::Opcode::ISub:       return "isub";
    case runtime::Opcode::IMul:       return "imul";
    case runtime::Opcode::IDiv:       return "idiv";
    case runtime::Opcode::IMod:       return "imod";
    case runtime::Opcode::IPow:       return "ipow";
    case runtime::Opcode::INeg:       return "ineg";
    case runtime::Opcode::ArrayLength: return "array_length";
    case runtime::Opcode::FuncCreate: return "func_create";
    case runtime::Opcode::ArrStore: return "arr_store";
    case runtime::Opcode::PathStore: return "path_store";
    case runtime::Opcode::CCall:       return "ccall";
    case runtime::Opcode::CallFast:    return "call_fast";
    case runtime::Opcode::Ret:         return "ret";
    case runtime::Opcode::Raise:       return "raise";
    case runtime::Opcode::SetUnion: return "set_union";
    case runtime::Opcode::SetIntersection: return "set_intersection";
    case runtime::Opcode::SetDifference: return "set_difference";
    case runtime::Opcode::SetSymmetricDifference: return "set_symmetric_difference";
    case runtime::Opcode::SetSubset: return "set_subset";

    case runtime::Opcode::Goto:        return "goto";
    case runtime::Opcode::ICmpEq:      return "icmp_eq";
    case runtime::Opcode::ICmpNe:      return "icmp_ne";
    case runtime::Opcode::ICmpLt:      return "icmp_lt";
    case runtime::Opcode::ICmpLe:      return "icmp_le";
    case runtime::Opcode::ICmpGt:      return "icmp_gt";
    case runtime::Opcode::ICmpGe:      return "icmp_ge";
    case runtime::Opcode::IfTrue:      return "if_true";
    case runtime::Opcode::IfFalse:     return "if_false";
    case runtime::Opcode::LGet:        return "lget";
    case runtime::Opcode::LSet:        return "lset";
    case runtime::Opcode::GGet:        return "gget";
    case runtime::Opcode::GSet:        return "gset";
    case runtime::Opcode::FAdd:        return "fadd";
    case runtime::Opcode::FSub:        return "fsub";
    case runtime::Opcode::FMul:        return "fmul";
    case runtime::Opcode::FDiv:        return "fdiv";
    case runtime::Opcode::FMod:       return "fmodi";
    case runtime::Opcode::FNeg:        return "fneg";
    case runtime::Opcode::ArrLoad:        return "arr_load";
    case runtime::Opcode::TupleGet:       return "tuple_get";
    case runtime::Opcode::TupleSet:       return "tuple_set";
    case runtime::Opcode::MovRR:       return "movrr";
    case runtime::Opcode::Call:        return "call";
    case runtime::Opcode::CallVariadic: return "call_variadic";
    case runtime::Opcode::And:         return "and";
    case runtime::Opcode::Or:          return "or";
    case runtime::Opcode::FCmpEq:      return "fcmp_eq";
    case runtime::Opcode::FCmpNe:      return "fcmp_ne";
    case runtime::Opcode::FCmpLt:      return "fcmp_lt";
    case runtime::Opcode::FCmpLe:      return "fcmp_le";
    case runtime::Opcode::FCmpGt:      return "fcmp_gt";
    case runtime::Opcode::FCmpGe:      return "fcmp_ge";
    case runtime::Opcode::GetModule:        return "get_module";
    case runtime::Opcode::GetModuleAttr:    return "get_module_attr";
    case runtime::Opcode::GetModuleNativeAttr: return "get_module_native_attr";
    case runtime::Opcode::EqvConst: return "eqv_const";
    case runtime::Opcode::Equivalent: return "equivalent";
    case runtime::Opcode::RuleNew: return "rule_new";
    case runtime::Opcode::CheckNumeric: return "check_numeric";
    case runtime::Opcode::CheckInt64: return "check_int64";
    case runtime::Opcode::CheckCondition: return "check_condition";
    case runtime::Opcode::Approximate: return "approximate";
    case runtime::Opcode::CountInit: return "count_init";
    case runtime::Opcode::CountNext: return "count_next";
    case runtime::Opcode::Not: return "not";
    case runtime::Opcode::Symbol: return "symbol";
    case runtime::Opcode::ImaginaryUnit: return "imaginary_unit";
    case runtime::Opcode::GetNativeFunc: return "get_native_func";
    case runtime::Opcode::CheckContract: return "check_contract";
    case runtime::Opcode::DeclareType: return "declare_type";
    case runtime::Opcode::ConvertNumericContract: return "convert_numeric_contract";
    default:                           return "unknown";
    }
}

void MirPrinter::format_expr(std::ostringstream &ss, const MirExpr &expr) {
    switch (expr.kind) {
    case MirExprKind::Block: {
        const auto& block = static_cast<const MirBlockExpr&>(expr);
        ss << "{ ";
        for (const auto& step : block.nodes) {
            format_node(ss, *step);
            ss << "; ";
        }
        format_expr(ss, *block.value);
        ss << " }";
        break;
    }
    case MirExprKind::Literal: {
        auto &lit = static_cast<const MirLiteralExpr &>(expr);
        ss << "literal ";
        switch (lit.literal_kind) {
        case MirLiteralKind::Integer: ss << "int";   break;
        case MirLiteralKind::Float:   ss << "float"; break;
        case MirLiteralKind::ExactRecord: ss << "exact-record"; break;
        case MirLiteralKind::MathRecord: ss << "math-record"; break;
        case MirLiteralKind::String:  ss << "str";   break;
        case MirLiteralKind::Boolean: ss << "bool";  break;
        case MirLiteralKind::Null:    ss << "null";  break;
        case MirLiteralKind::Equivalence: ss << "equivalence"; break;
        }
        ss << " \"" << lit.data << "\"";
        break;
    }
    case MirExprKind::Ref: {
        auto &ref = static_cast<const MirRefExpr &>(expr);
        if (ref.is_temp) {
            ss << "%" << ref.name;
        } else {
            ss << "$" << ref.name;
        }
        break;
    }
    case MirExprKind::Operate: {
        format_operate(ss, static_cast<const MirOperateExpr &>(expr));
        break;
    }
    case MirExprKind::Array: {
        auto &a = static_cast<const MirArrayExpr &>(expr);
        ss << (a.is_constant ? "array_const" : "array") << " [";
        for (size_t i = 0; i < a.elements.size(); ++i) {
            if (i > 0) ss << ", ";
            format_expr(ss, *a.elements[i]);
        }
        ss << "]";
        break;
    }
    case MirExprKind::Tuple: {
        auto &t = static_cast<const MirTupleExpr &>(expr);
        ss << (t.is_constant ? "tuple_const" : "tuple") << " (";
        for (size_t i = 0; i < t.elements.size(); ++i) {
            if (i > 0) ss << ", ";
            format_expr(ss, *t.elements[i]);
        }
        ss << ")";
        break;
    }
    }
}

void MirPrinter::format_binary(std::ostringstream &ss, const std::string &op_name,
                                const std::shared_ptr<MirExpr> &lhs,
                                const std::shared_ptr<MirExpr> &rhs) {
    ss << op_name << " ";
    if (lhs) format_expr(ss, *lhs);
    ss << ", ";
    if (rhs) format_expr(ss, *rhs);
}

void MirPrinter::format_unary(std::ostringstream &ss, const std::string &op_name,
                               const std::shared_ptr<MirExpr> &e) {
    ss << op_name << " ";
    if (e) format_expr(ss, *e);
}

void MirPrinter::format_operate(std::ostringstream &ss, const MirOperateExpr &op) {
    if (op.operate_kind == MirOperateKind::RetVoid) {
        ss << "ret_void";
        return;
    }
    auto name = opcode_name(op.opcode);


#define DISPATCH(Type, field_dispatch) \
    { \
        auto &d = static_cast<const Type &>(op); \
        field_dispatch; \
        return; \
    }

    switch (op.opcode) {
    case runtime::Opcode::Nop:
        ss << name;
        break;
    case runtime::Opcode::Halt:
        ss << name;
        break;
    case runtime::Opcode::Ret:
        DISPATCH(MirRetExpr, format_unary(ss, name, d.value));
    case runtime::Opcode::Raise:
        DISPATCH(MirRaiseExpr, format_unary(ss, name, d.value));

    case runtime::Opcode::New:
        DISPATCH(MirNewExpr, format_unary(ss, name, d.expr));
    case runtime::Opcode::IAdd:
    case runtime::Opcode::ISub:
    case runtime::Opcode::IMul:
    case runtime::Opcode::IDiv:
    case runtime::Opcode::IMod:
    case runtime::Opcode::IPow:
    case runtime::Opcode::ICmpEq:
    case runtime::Opcode::ICmpNe:
    case runtime::Opcode::ICmpLt:
    case runtime::Opcode::ICmpLe:
    case runtime::Opcode::ICmpGt:
    case runtime::Opcode::ICmpGe:
    case runtime::Opcode::Equivalent:
    case runtime::Opcode::RuleNew:
    case runtime::Opcode::Approximate:
    case runtime::Opcode::And:
    case runtime::Opcode::Or:
    case runtime::Opcode::SetUnion:
    case runtime::Opcode::SetIntersection:
    case runtime::Opcode::SetDifference:
    case runtime::Opcode::SetSymmetricDifference:
    case runtime::Opcode::SetSubset:
        DISPATCH(MirBinaryExpr, format_binary(ss, name, d.lhs, d.rhs));
    case runtime::Opcode::INeg:
    case runtime::Opcode::ArrayLength:
    case runtime::Opcode::Not:
    case runtime::Opcode::CheckNumeric:
    case runtime::Opcode::CheckInt64:
    case runtime::Opcode::CheckCondition:
    case runtime::Opcode::CountInit:
    case runtime::Opcode::Symbol:
    case runtime::Opcode::ImaginaryUnit: {
        const auto& d = static_cast<const MirUnaryExpr&>(op);
        format_unary(ss, name, d.expr);
        ss << " " << static_cast<unsigned>(d.parameter);
        break;
    }
    case runtime::Opcode::DeclareType:
    case runtime::Opcode::CheckContract: {
        const auto& d = static_cast<const MirCheckContractExpr&>(op);
        format_unary(ss, name, d.expr);
        ss << " " << Type::to_string(d.type.get());
        break;
    }
    case runtime::Opcode::ConvertNumericContract: {
        const auto& d = static_cast<const MirConvertNumericExpr&>(op);
        format_unary(ss, name, d.expr);
        ss << " " << Type::to_string(d.source.get()) << " -> " << Type::to_string(d.target.get());
        break;
    }
    case runtime::Opcode::CountNext: {
        const auto& d = static_cast<const MirCountNextExpr&>(op);
        ss << name << " $" << d.counter << " -> " << d.label;
        break;
    }
    case runtime::Opcode::Goto: {
        auto &g = static_cast<const MirGotoExpr &>(op);
        ss << name << " " << g.label;
        break;
    }
    case runtime::Opcode::IfTrue: {
        auto &i = static_cast<const MirIfTrueExpr &>(op);
        ss << name << " ";
        if (i.cond) format_expr(ss, *i.cond);
        ss << " -> " << i.label;
        break;
    }
    case runtime::Opcode::IfFalse: {
        auto &i = static_cast<const MirIfFalseExpr &>(op);
        ss << name << " ";
        if (i.cond) format_expr(ss, *i.cond);
        ss << " -> " << i.label;
        break;
    }
    case runtime::Opcode::CallFast: {
        auto &c = static_cast<const MirCallFastExpr &>(op);
        ss << name << " " << c.name << "(";
        for (size_t i = 0; i < c.args.size(); ++i) {
            if (i > 0) ss << ", ";
            format_expr(ss, *c.args[i]);
        }
        ss << ")";
        break;
    }
    case runtime::Opcode::CallVariadic:
    case runtime::Opcode::Call: {
        auto &c = static_cast<const MirCallExpr &>(op);
        ss << name << " ";
        if (c.func) format_expr(ss, *c.func);
        ss << "(";
        for (size_t i = 0; i < c.args.size(); ++i) {
            if (i > 0) ss << ", ";
            format_expr(ss, *c.args[i]);
        }
        ss << ")";
        break;
    }
    case runtime::Opcode::GetModule: {
        auto &m = static_cast<const MirGetModuleExpr &>(op);
        ss << name << " \"" << m.name << "\"";
        break;
    }
    case runtime::Opcode::GetModuleAttr:
    case runtime::Opcode::GetModuleNativeAttr: {
        auto &m = static_cast<const MirGetModuleAttrExpr &>(op);
        ss << name << " \"" << m.mod_name << "\".\"" << m.name << "\"";
        break;
    }
    case runtime::Opcode::ArrLoad: {
        DISPATCH(MirArrLoadExpr, format_binary(ss, name, d.target, d.index));
    }
    case runtime::Opcode::TupleGet: {
        const auto& d = static_cast<const MirTupleGetExpr&>(op);
        ss << name << " " << static_cast<int>(d.index) << ", ";
        format_expr(ss, *d.target);
        break;
    }
    case runtime::Opcode::CCall: {
        auto &c = static_cast<const MirCCallExpr &>(op);
        ss << name << " " << c.name << "(";
        for (size_t i = 0; i < c.args.size(); ++i) {
            if (i > 0) ss << ", ";
            format_expr(ss, *c.args[i]);
        }
        ss << ")";
        break;
    }
    default:
        ss << name;
        break;
    }
}

void MirPrinter::format_node(std::ostringstream &ss, const MirNode &node) {
    switch (node.kind) {
    case MirNodeKind::Label: {
        auto &l = static_cast<const MirLabel &>(node);
        ss << l.name << ":";
        break;
    }
    case MirNodeKind::TempAssign: {
        auto &ta = static_cast<const MirTempAssign &>(node);
        ss << "%" << ta.name << " = ";
        if (ta.expr) format_expr(ss, *ta.expr);
        break;
    }
    case MirNodeKind::Assign: {
        auto &a = static_cast<const MirAssign &>(node);
        ss << "$" << a.name << " = ";
        if (a.expr) format_expr(ss, *a.expr);
        break;
    }
    case MirNodeKind::PathStore: {
        auto &a = static_cast<const MirPathStore &>(node);
        ss << "path_store $" << a.root;
        for (const auto& index : a.indices) {
            ss << "[";
            format_expr(ss, *index);
            ss << "]";
        }
        ss << " = ";
        if (a.value) format_expr(ss, *a.value);
        break;
    }
    case MirNodeKind::Expr: {
        auto &en = static_cast<const MirExprNode &>(node);
        if (en.expr) format_expr(ss, *en.expr);
        break;
    }
    case MirNodeKind::Func: {
        auto &f = static_cast<const MirFuncDefine &>(node);
        ss << "func " << f.name << "(";
        for (size_t i = 0; i < f.params.size(); ++i) {
            if (i > 0) ss << ", ";
            ss << "$" << f.params[i];
        }
        ss << ") {\n";
        for (auto &n : f.body) {
            ss << "    ";
            format_node(ss, *n);
            ss << "\n";
        }
        ss << "}";
        break;
    }
    case MirNodeKind::NativeFunc: {
        auto &n = static_cast<const MirNativeFuncDefine &>(node);
        ss << "native " << n.name << " = " << n.symbol << "(";
        for (size_t i = 0; i < n.params.size(); ++i) {
            if (i > 0) ss << ", ";
            ss << static_cast<int>(n.params[i]);
            if (i < n.param_contracts.size())
                ss << ":" << Type::to_string(n.param_contracts[i].get());
        }
        ss << ") -> " << static_cast<int>(n.ret_ty);
        if (n.return_contract) ss << ":" << Type::to_string(n.return_contract.get());
        break;
    }
    }
}

std::string MirPrinter::print(const MirNode &node) {
    std::ostringstream ss;
    format_node(ss, node);
    return ss.str();
}

std::string MirPrinter::print(const MirExpr &expr) {
    std::ostringstream ss;
    format_expr(ss, expr);
    return ss.str();
}

std::string MirPrinter::print(const MirModule &module) {
    std::ostringstream ss;
    ss << "Module";
    if (!module.lib_name.empty()) {
        ss << " [lib: " << module.lib_name << "]";
    }
    ss << "\n";
    for (auto &node : module.nodes) {
        if (node->kind != MirNodeKind::Func
            && node->kind != MirNodeKind::NativeFunc) {
            ss << "  ";
        }
        format_node(ss, *node);
        ss << "\n";
    }
    return ss.str();
}

} // namespace lmx::mir
