
#include "mir.hpp"
#include <utility>

#include "../../runtime/opcode.hpp"

namespace lmx::mir {

MirNode::MirNode(const MirNodeKind kind) noexcept : kind(kind) {}
MirExpr::MirExpr(const MirExprKind kind) noexcept : kind(kind) {}
MirLiteralExpr::MirLiteralExpr(MirLiteralKind kind, std::string data) noexcept
    : MirExpr(MirExprKind::Literal), literal_kind(kind), data(std::move(data)) {}

MirRefExpr::MirRefExpr(std::string name, bool is_temp) noexcept
    : MirExpr(MirExprKind::Ref), is_temp(is_temp), name(std::move(name)) {}
MirTempAssign::MirTempAssign(std::string name, std::shared_ptr<MirExpr> expr) noexcept
    : MirNode(MirNodeKind::TempAssign), name(std::move(name)), expr(std::move(expr)) {}
MirExprNode::MirExprNode(std::shared_ptr<MirExpr> expr) noexcept : MirNode(MirNodeKind::Expr), expr(std::move(expr)) {}
MirAssign::MirAssign(std::string name, std::shared_ptr<MirExpr> expr) noexcept
    : MirNode(MirNodeKind::Assign), name(std::move(name)), expr(std::move(expr)) {}

MirArrLoadExpr::MirArrLoadExpr(std::shared_ptr<MirExpr> target, std::shared_ptr<MirExpr> index) noexcept
    : MirOperateExpr(runtime::Opcode::ArrLoad), target(std::move(target)), index(std::move(index)) {}

MirTupleGetExpr::MirTupleGetExpr(std::shared_ptr<MirExpr> target, const uint8_t index) noexcept
    : MirOperateExpr(runtime::Opcode::TupleGet), target(std::move(target)), index(index) {}

MirPathStore::MirPathStore(std::string root, std::vector<std::shared_ptr<MirExpr>> indices,
                           std::shared_ptr<MirExpr> value) noexcept
    : MirNode(MirNodeKind::PathStore), root(std::move(root)),
      indices(std::move(indices)), value(std::move(value)) {}

MirFuncDefine::MirFuncDefine(std::string name, std::vector<std::string> params,
    std::vector<std::shared_ptr<MirNode>> body, std::shared_ptr<Type> signature) noexcept
    : MirNode(MirNodeKind::Func), name(std::move(name)), params(std::move(params)),
      body(std::move(body)), signature(std::move(signature)) {}

MirNativeFuncDefine::MirNativeFuncDefine(std::string name, std::string symbol,
    std::vector<runtime::NativeAbiKind> params, const runtime::NativeAbiKind ret_ty,
    std::vector<std::shared_ptr<Type>> param_contracts,
    std::shared_ptr<Type> return_contract) noexcept
    : MirNode(MirNodeKind::NativeFunc), name(std::move(name)), symbol(std::move(symbol)),
      params(std::move(params)), ret_ty(ret_ty), param_contracts(std::move(param_contracts)),
      return_contract(std::move(return_contract)) {}

MirOperateExpr::MirOperateExpr(const runtime::Opcode::Opcode opcode, MirOperateKind kind) noexcept
    : MirExpr(MirExprKind::Operate), opcode(opcode), operate_kind(kind) {}

MirNopExpr::MirNopExpr() noexcept : MirOperateExpr(runtime::Opcode::Opcode::Nop) {}

MirNewExpr::MirNewExpr(std::shared_ptr<MirExpr> expr) noexcept
    : MirOperateExpr(runtime::Opcode::Opcode::New), expr(std::move(expr)) {}

MirHaltExpr::MirHaltExpr() noexcept : MirOperateExpr(runtime::Opcode::Opcode::Halt) {}

MirBinaryExpr::MirBinaryExpr(const runtime::Opcode::Opcode opcode,
                             std::shared_ptr<MirExpr> lhs,
                             std::shared_ptr<MirExpr> rhs) noexcept
    : MirOperateExpr(opcode), lhs(std::move(lhs)), rhs(std::move(rhs)) {}

MirUnaryExpr::MirUnaryExpr(const runtime::Opcode::Opcode opcode,
                           std::shared_ptr<MirExpr> expr, const uint8_t parameter) noexcept
    : MirOperateExpr(opcode), expr(std::move(expr)), parameter(parameter) {}
MirCheckContractExpr::MirCheckContractExpr(std::shared_ptr<MirExpr> expr,
                                           std::shared_ptr<Type> type) noexcept
    : MirOperateExpr(runtime::Opcode::CheckContract), expr(std::move(expr)),
      type(std::move(type)) {}

MirDeclareTypeExpr::MirDeclareTypeExpr(std::shared_ptr<MirExpr> expr,
                                     std::shared_ptr<Type> type) noexcept
    : MirCheckContractExpr(std::move(expr), std::move(type)) {
    opcode = runtime::Opcode::DeclareType;
}

MirConvertNumericExpr::MirConvertNumericExpr(std::shared_ptr<MirExpr> expr,
    std::shared_ptr<Type> source, std::shared_ptr<Type> target) noexcept
    : MirOperateExpr(runtime::Opcode::ConvertNumericContract), expr(std::move(expr)),
      source(std::move(source)), target(std::move(target)) {}

MirCountNextExpr::MirCountNextExpr(std::string counter, std::string label) noexcept
    : MirOperateExpr(runtime::Opcode::CountNext), counter(std::move(counter)),
      label(std::move(label)) {}

MirCallExpr::MirCallExpr(std::shared_ptr<MirRefExpr> func,
    std::vector<std::shared_ptr<MirRefExpr>> args, const bool variadic,
    std::vector<runtime::NativeAbiKind> argument_kinds) noexcept
    : MirOperateExpr(variadic ? runtime::Opcode::CallVariadic : runtime::Opcode::Call),
      func(std::move(func)), args(std::move(args)), argument_kinds(std::move(argument_kinds)) {}

MirCallFastExpr::MirCallFastExpr(std::string name, std::vector<std::shared_ptr<MirRefExpr>> args) noexcept
    : MirOperateExpr(runtime::Opcode::Opcode::CallFast), name(std::move(name)), args(std::move(args)) {}

MirCCallExpr::MirCCallExpr(std::string name, std::vector<std::shared_ptr<MirRefExpr> > args) noexcept
    : MirOperateExpr(runtime::Opcode::Opcode::CCall), name(std::move(name)), args(std::move(args)) {}

MirRetExpr::MirRetExpr(std::shared_ptr<MirExpr> value) noexcept
    : MirOperateExpr(runtime::Opcode::Opcode::Ret), value(std::move(value)) {}
MirRetVoidExpr::MirRetVoidExpr() noexcept
    : MirOperateExpr(runtime::Opcode::Opcode::Nop, MirOperateKind::RetVoid) {}
MirRaiseExpr::MirRaiseExpr(std::shared_ptr<MirExpr> value) noexcept
    : MirOperateExpr(runtime::Opcode::Opcode::Raise), value(std::move(value)) {}

MirGotoExpr::MirGotoExpr(std::string label) noexcept
    : MirOperateExpr(runtime::Opcode::Opcode::Goto), label(std::move(label)) {}


MirLabel::MirLabel(std::string name) noexcept
    : MirNode(MirNodeKind::Label), name(std::move(name)) {}

MirIfTrueExpr::MirIfTrueExpr(std::shared_ptr<MirExpr> cond, std::string label) noexcept
    : MirOperateExpr(runtime::Opcode::Opcode::IfTrue), cond(std::move(cond)), label(std::move(label)) {}

MirIfFalseExpr::MirIfFalseExpr(std::shared_ptr<MirExpr> cond, std::string label) noexcept
    : MirOperateExpr(runtime::Opcode::Opcode::IfFalse), cond(std::move(cond)), label(std::move(label)) {}


MirGetModuleExpr::MirGetModuleExpr(std::string name) noexcept : MirOperateExpr(runtime::Opcode::GetModule), name(std::move(name)) {}

MirArrayExpr::MirArrayExpr(const bool is_constant,
                           std::vector<std::shared_ptr<MirExpr>> elements) noexcept
    : MirExpr(MirExprKind::Array), is_constant(is_constant), elements(std::move(elements)) {}

MirAdtNewExpr::MirAdtNewExpr(std::string type_name, std::string constructor,
                             std::vector<std::shared_ptr<MirRefExpr>> fields,
                             std::vector<std::shared_ptr<Type>> argument_contracts) noexcept
    : MirOperateExpr(runtime::Opcode::AdtNew), type_name(std::move(type_name)),
      constructor(std::move(constructor)), fields(std::move(fields)),
      argument_contracts(std::move(argument_contracts)) {}

MirAdtIsExpr::MirAdtIsExpr(std::shared_ptr<MirExpr> value,
                           std::string type_name,
                           std::string constructor) noexcept
    : MirOperateExpr(runtime::Opcode::AdtIs), value(std::move(value)),
      type_name(std::move(type_name)), constructor(std::move(constructor)) {}

MirAdtGetExpr::MirAdtGetExpr(std::shared_ptr<MirExpr> value, const uint8_t index) noexcept
    : MirOperateExpr(runtime::Opcode::AdtGet), value(std::move(value)), index(index) {}

MirLiteralNewExpr::MirLiteralNewExpr(const LiteralPayloadNode::Kind literal_kind,
                                     std::vector<std::shared_ptr<MirRefExpr>> elements,
                                     const bool lower_closed,
                                     const bool upper_closed,
                                     const bool generic_set) noexcept
    : MirOperateExpr(runtime::Opcode::LiteralNew), literal_kind(literal_kind),
      elements(std::move(elements)), lower_closed(lower_closed), upper_closed(upper_closed),
      generic_set(generic_set) {}

MirContainsExpr::MirContainsExpr(std::shared_ptr<MirExpr> element,
                                 std::shared_ptr<MirExpr> container,
                                 const bool negate) noexcept
    : MirOperateExpr(negate ? runtime::Opcode::NotContains : runtime::Opcode::Contains),
      element(std::move(element)), container(std::move(container)) {}
}
