#include "lmx.h"
#include "../compiler/assembler.hpp"
#include "../compiler/compiler.hpp"
#include "../runtime/math_context.hpp"
#include "../runtime/numeric.hpp"
#include "../runtime/object/adt.hpp"
#include "../runtime/object/array.hpp"
#include "../runtime/object/literal.hpp"
#include "../runtime/vm.hpp"
#include "../utils/utils.hpp"
#include <lmcas/collections.hpp>
#include <lmcas/functions.hpp>
#include <lmcas/quantity.hpp>
#include <lmcas/relations.hpp>
#include <lmcas/sets.hpp>
#include <lmcas/tensor.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <span>
#include <string>
#include <stdexcept>
#include <vector>

namespace {
using namespace lmx::runtime;
using lmx::runtime::LaminaVM;
namespace fs = std::filesystem;

int failures = 0;
int body_calls = 0;
std::vector<Value>* captured = nullptr;
const Value* native_result = nullptr;
std::function<void()>* active_test = nullptr;

#define CHECK(condition) do { \
    if (!(condition)) { \
        std::cerr << "check failed at line " << __LINE__ << ": " #condition "\n"; \
        ++failures; \
    } \
} while (false)

LmInt capture(const LmValue* value) {
    captured->push_back(*reinterpret_cast<const Value*>(value));
    return 0;
}

LmInt entered() {
    ++body_calls;
    return 17;
}

LmValue* produce() {
    return reinterpret_cast<LmValue*>(new Value(*native_result));
}

LmInt run_checks() {
    try {
        (*active_test)();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        ++failures;
    }
    return 0;
}

struct Fixture {
    fs::path root;

    Fixture() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        root = fs::temp_directory_path() / ("lamina_retained_contracts_" + std::to_string(stamp));
        if (!fs::create_directory(root)) throw std::runtime_error("fixture already exists");
    }

    ~Fixture() {
        std::error_code error;
        fs::remove_all(root, error);
        CHECK(!error);
    }
};

const char* declarations = R"lm(
static "liblamina"
func capture(value func) -> int = "lmx_printf"
func entered() -> int = "lmx_printf"
func run_checks() -> int = "lmx_printf"
)lm";

template<class Test>
void with_program(const fs::path& root, const std::string& source, Test test,
                  const Value* returned = nullptr) {
    std::vector<uint8_t> binary;
    {
        lmx::Compiler compiler;
        lmx::CompileResult result;
        const bool compiled = compiler.compile_source(declarations + source + "\nrun_checks()\n",
            (root / "main.lm").string(), result);
        CHECK(compiled);
        if (!compiled) return;
        binary = std::move(result.binary);
    }
    // Load only the emitted bytes, after the compiler and its type arena are gone.
    CodeModuleObj module(std::move(binary));
    CHECK(module.native_funcs.size() == (returned ? 4 : 3));
    if (module.native_funcs.size() != (returned ? 4 : 3)) return;
    module.native_funcs[0].addr = reinterpret_cast<const void*>(&capture);
    module.native_funcs[1].addr = reinterpret_cast<const void*>(&entered);
    module.native_funcs[2].addr = reinterpret_cast<const void*>(&run_checks);
    if (returned) module.native_funcs[3].addr = reinterpret_cast<const void*>(&produce);
    std::vector<Value> functions;
    functions.reserve(16);
    struct Reset {
        ~Reset() { captured = nullptr; native_result = nullptr; active_test = nullptr; }
    } reset;
    captured = &functions;
    native_result = returned;
    body_calls = 0;
    LaminaVM vm(0, nullptr);
    std::function<void()> checks = [&] { test(vm, module, functions); };
    active_test = &checks;
    const auto status = vm.run(&module);
    CHECK(status == 0);
}

void expect_call(LaminaVM& vm, const Value& function, std::span<const Value> arguments,
                 bool accepted) {
    const auto before = body_calls;
    const auto result = vm.invoke(function, arguments);
    CHECK(result.has_value() == accepted);
    CHECK(body_calls == before + (accepted ? 1 : 0));
    if (result) CHECK(concrete_integer(*result, "retained test") == 17);
    else CHECK(result.error().code == MathErrorCode::DomainError);
}

void erased_arguments(const fs::path& root) {
    struct Case {
        const char* expected;
        const char* actual;
        const char* expression;
        bool accepted;
    };
    const Case cases[] = {
        {"set<int>", "set<int>", "{}", true},
        {"set<int>", "set<num>", "{}", false},
        {"set<int>", "set<int>", "{1}", true},
        {"set<int>", "set<num>", "{1 as num}", false},
        {"set<num>", "set<int>", "{1}", false},
        {"set<array<int>>", "set<array<int>>", "{[1]}", true},
        {"set<array<int>>", "set<array<num>>", "{[1 as num]}", false},
        {"set<set<int>>", "set<set<int>>", "{{1}}", true},
        {"set<set<int>>", "set<set<num>>", "{{1 as num}}", false},
        {"set<(int, int)>", "set<(int, int)>", "{(1, 2)}", true},
        {"set<(int, int)>", "set<(num, num)>", "{(1 as num, 2 as num)}", false},
        {"array<(set<int>, set<int>?)>", "array<(set<int>, set<int>?)>",
         "[({1}, null)]", true},
        {"array<(set<int>, set<int>?)>", "array<(set<num>, set<num>?)>",
         "[({1 as num}, null)]", false},
        {"array<set<int>>", "array<set<num>>", "[]", false}
    };
    for (const auto& item : cases) {
        std::string source = "func make() -> " + std::string(item.actual) +
            " { " + item.expression + " }\nfunc consume(ignored " + item.expected +
            ") -> int { entered() }\n"
            "func indirect() -> int { let erased func = consume\nerased(make()) }\n"
            "capture(make)\ncapture(consume)\ncapture(indirect)\n";
        with_program(root, source, [&](LaminaVM& vm, CodeModuleObj&, const auto& functions) {
            CHECK(functions.size() == 3);
            if (functions.size() != 3) return;
            auto value = vm.invoke(functions[0], {});
            CHECK(value.has_value());
            if (!value) return;
            const Value alias = *value;
            const auto identity = value->declared_type;
            expect_call(vm, functions[1], std::span(&*value, 1), item.accepted);
            expect_call(vm, functions[2], {}, item.accepted);
            CHECK(value->declared_type == identity);
            CHECK(*value == alias);
        });
    }
}

void nullable_widening(const fs::path& root) {
    with_program(root, R"lm(
func make() -> set<int> { {3} }
func widen(value set<int>) -> set<int?> { value }
func narrow(ignored set<int>) -> int { entered() }
func nullable(ignored set<int?>) -> int { entered() }
func numeric(ignored set<num>) -> int { entered() }
func make_nullable() -> set<int?> { let item int? = null
{item} }
capture(make)
capture(widen)
capture(narrow)
capture(nullable)
capture(numeric)
capture(make_nullable)
)lm", [](LaminaVM& vm, CodeModuleObj&, const auto& functions) {
        CHECK(functions.size() == 6);
        if (functions.size() != 6) return;
        auto value = vm.invoke(functions[0], {});
        CHECK(value.has_value());
        if (!value) return;
        const auto identity = value->declared_type;
        CHECK(identity != nullptr);
        auto widened = vm.invoke(functions[1], std::span(&*value, 1));
        CHECK(widened.has_value());
        if (!widened) return;
        CHECK(same_declared_type(widened->declared_type, identity));
        expect_call(vm, functions[2], std::span(&*widened, 1), true);
        expect_call(vm, functions[3], std::span(&*widened, 1), true);
        expect_call(vm, functions[4], std::span(&*widened, 1), false);
        auto nullable = vm.invoke(functions[5], {});
        CHECK(nullable.has_value());
        if (!nullable) return;
        expect_call(vm, functions[2], std::span(&*nullable, 1), false);
        expect_call(vm, functions[3], std::span(&*nullable, 1), true);
    });
    const char* invalid[] = {
        "let value set<int> = {1 as num}\n",
        "let original set<int> = {1}\nlet value set<num> = original\n",
        "let original set<int?> = {}\nlet value set<int> = original\n",
        "let original set<array<num>> = {}\nlet value set<array<int>> = original\n"
    };
    for (const auto* source : invalid) {
        lmx::Compiler compiler;
        lmx::CompileResult result;
        CHECK(!compiler.compile_source(declarations + std::string(source),
            (root / "invalid.lm").string(), result, lmx::CompileStage::Semantic));
    }
}

Value singleton(Value field) {
    return Value(new LiteralObj(LiteralObj::Kind::Set, {std::move(field)}), ValueKind::Set);
}

void report_native_result(const char* test, const Value& candidate,
                          const std::expected<Value, MathError>& result,
                          bool accepted, int before) {
    if (result.has_value() == accepted && body_calls == before + (accepted ? 1 : 0) &&
        (result || result.error().code == MathErrorCode::DomainError)) return;
    std::cerr << test << ": payload=" << candidate.to_string()
              << " expected=" << (accepted ? "accepted" : "rejected")
              << " body_calls=" << body_calls - before;
    if (result) std::cerr << " actual=accepted\n";
    else std::cerr << " actual=" << math_error_name(result.error().code)
                   << ": " << result.error().operation << ": " << result.error().message << '\n';
}

// Recursive and phantom record schemas are still part of the native ABI.
// Emit their descriptors without introducing a source-level type declaration.
NativeContract record_contract(lmx::TypeDeclNode schema, std::shared_ptr<lmx::Type> type) {
    lmx::Compiler compiler;
    lmx::CompileResult result;
    if (!compiler.compile_source("static \"liblamina\"\n", "record_contract.lm", result,
                                 lmx::CompileStage::Mir))
        throw std::runtime_error("cannot compile record fixture");
    result.mir->contract_declarations.push_back(std::make_shared<lmx::TypeDeclNode>(std::move(schema)));
    result.mir->nodes.push_back(std::make_shared<lmx::mir::MirNativeFuncDefine>(
        "foreign", "lmx_printf", std::vector<NativeAbiKind>{}, NativeAbiKind::Value,
        std::vector<std::shared_ptr<lmx::Type>>{}, std::move(type)));
    CodeModuleObj module(lmx::Assembler().asm_module(&*result.mir));
    NativeContract owned;
    owned.parsed = module.native_funcs.at(0).contracts.back().parsed;
    return owned;
}

void native_schema(const fs::path& root) {
    const MathScope scope;
    auto& types = lmx::type_pool;
    const auto integer = types.numeric(NumericConstraint::Integer);
    const lmx::TypeDeclNode schema{"Box", "Box", {"T"},
        {{"Box", {types.named("T")}}, {"Phantom", {integer}}}};
    const auto contract = record_contract(schema, types.named("Box", {integer}));
    const auto numeric = record_contract(schema, types.named("Box", {types.numeric()}));
    with_program(root, "", [&](LaminaVM& vm, CodeModuleObj&, const auto&) {
        NativeFuncObj foreign(reinterpret_cast<const void*>(&produce), 0, nullptr,
                              NativeAbiKind::Value, "foreign", {contract});
        Value publish(&foreign);
        publish.kind = ValueKind::NativeFunction;
        Value candidate;
        native_result = &candidate;
        Value phantom(new AdtObj("Box", "Phantom", {Value(LmInt{1})}));
        declare_value_type(phantom, numeric);
        const std::vector<Value> candidates = {
            Value(new AdtObj("Box", "Forged", {Value(LmInt{1})})),
            Value(new AdtObj("Box", "Box", {})),
            Value(new AdtObj("Box", "Box", {Value(LmInt{1}), Value(LmInt{2})})),
            Value(new AdtObj("Box", "Box", {Value(true)})),
            Value(new AdtObj("Box", "Box", {Value(1, 2)})),
            Value(new AdtObj("Other", "Box", {Value(LmInt{1})})),
            phantom,
            Value(new AdtObj("Box", "Box", {Value(LmInt{7})}))
        };
        const char* names[] = {
            "native_schema/constructor", "native_schema/missing_field", "native_schema/extra_field",
            "native_schema/bool", "native_schema/fraction", "native_schema/type",
            "native_schema/phantom", "native_schema/int"
        };
        for (size_t i = 0; i < candidates.size(); ++i) {
            candidate = candidates[i];
            const bool accepted = i + 1 == candidates.size();
            const auto identity = candidate.declared_type;
            const auto result = vm.invoke(publish, {});
            if (result.has_value() != accepted) std::cerr << names[i] << '\n';
            CHECK(result.has_value() == accepted);
            CHECK(candidate.declared_type == identity);
            CHECK(static_cast<const AdtObj*>(candidate.obj)->declared_type() == identity);
            if (!result) CHECK(result.error().code == MathErrorCode::DomainError);
            else {
                CHECK(result->declared_type != nullptr);
                const auto* adt = static_cast<const AdtObj*>(result->obj);
                CHECK(adt->declared_type() != nullptr);
                CHECK(concrete_integer(*adt->field(0), "retained test") == 7);
            }
        }
    });
}

void native_identity(const fs::path& root) {
    for (const auto* type : {"set<int>", "set<int?>"}) {
        Value candidate;
        const std::string source =
            "func foreign() -> " + std::string(type) + " = \"lmx_printf\"\n"
            "func make_num() -> set<num> { {1 as num} }\n"
            "func make_int() -> set<int> { {1} }\n"
            "func publish() -> " + type + " { let value = foreign()\nentered()\nvalue }\n"
            "capture(make_num)\ncapture(make_int)\ncapture(publish)\n";
        with_program(root, source, [&](LaminaVM& vm, CodeModuleObj&, const auto& functions) {
            CHECK(functions.size() == 3);
            if (functions.size() != 3) return;
            for (size_t i = 0; i < 2; ++i) {
                auto value = vm.invoke(functions[i], {});
                CHECK(value.has_value());
                if (!value) return;
                candidate = std::move(*value);
                const Value alias = candidate;
                const auto identity = candidate.declared_type;
                const auto before = body_calls;
                auto result = vm.invoke(functions[2], {});
                CHECK(result.has_value() == (i == 1));
                CHECK(body_calls == before + (i == 1 ? 1 : 0));
                CHECK(candidate.declared_type == identity);
                CHECK(candidate == alias);
                if (!result) {
                    CHECK(result.error().code == MathErrorCode::DomainError);
                } else {
                    CHECK(same_declared_type(result->declared_type, identity));
                    CHECK(*result == candidate);
                }
            }
        }, &candidate);
    }
}

void native_array_atomicity(const fs::path& root) {
    for (const bool accepted : {false, true}) {
        Value candidate;
        with_program(root, R"lm(
func foreign() -> array<set<int>> = "lmx_printf"
func publish() -> array<set<int>> { let value = foreign()
entered()
value }
func consume(ignored array<set<int>>) -> int { entered() }
capture(publish)
capture(consume)
)lm", [&](LaminaVM& vm, CodeModuleObj&, const auto& functions) {
            CHECK(functions.size() == 2);
            if (functions.size() != 2) return;
            candidate = Value(new ArrayObj());
            auto* array = static_cast<ArrayObj*>(candidate.obj);
            array->append(singleton(Value(LmInt{4})));
            array->append(singleton(accepted ? Value(LmInt{5}) : Value(true)));
            const Value alias = candidate;
            auto result = vm.invoke(functions[0], {});
            report_native_result("native_array_atomicity", candidate, result, accepted, 0);
            CHECK(result.has_value() == accepted);
            CHECK(body_calls == (accepted ? 1 : 0));
            CHECK(candidate.obj == alias.obj);
            CHECK(!candidate.declared_type);
            for (const auto& item : array->values()) {
                CHECK(!item.declared_type);
            }
            if (!result) {
                CHECK(result.error().code == MathErrorCode::DomainError);
                return;
            }
            expect_call(vm, functions[1], std::span(&*result, 1), true);
            const Value snapshot = *result;
            Value replacement = static_cast<const ArrayObj*>(result->obj)->at(1);
            const Value index(LmInt{0});
            store_array_path(*result, &index + 1, 1, std::move(replacement));
            const auto* changed = static_cast<const ArrayObj*>(result->obj);
            const auto* unchanged = static_cast<const ArrayObj*>(snapshot.obj);
            CHECK(changed->at(0) == changed->at(1));
            CHECK(changed->at(0) != unchanged->at(0));
            CHECK(unchanged->at(0) == array->at(0));
            expect_call(vm, functions[1], std::span(&*result, 1), true);
            expect_call(vm, functions[1], std::span(&snapshot, 1), true);
        }, &candidate);
    }
}

void native_sets(const fs::path& root) {
    lmcas::Context context;
    const auto one = lmcas::integer(1, context).value();
    const auto fraction = lmcas::rational(one, lmcas::integer(2, context).value(), context).value();
    const auto proposition = lmcas::relations::relation(
        lmcas::RelationOp::Equal, one, one, context).value();
    const auto matrix = lmcas::matrix(1, 1, {one}, context).value();
    const auto quantity = lmcas::units::display_quantity(one, "m", context).value();
    struct Case {
        lmcas::Expression expression;
        bool accepted;
    };
    const Case cases[] = {
        {lmcas::collections::finite_set({one, fraction}, context).value(), true},
        {lmcas::collections::finite_set({one, proposition}, context).value(), true},
        {lmcas::collections::finite_set({one, matrix}, context).value(), false},
        {lmcas::collections::finite_set({one, quantity}, context).value(), false},
        {lmcas::sets::number_domain(lmcas::NumberDomain::NumericExpressions, context).value(), true},
        {lmcas::sets::number_domain(lmcas::NumberDomain::Expressions, context).value(), false}
    };
    for (const auto& item : cases) {
        const Value candidate(item.expression);
        with_program(root, R"lm(
func foreign() -> set<num> = "lmx_printf"
func publish() -> set<num> { let value = foreign()
entered()
value }
func consume(ignored set<num>) -> int { entered() }
capture(publish)
capture(consume)
)lm", [&](LaminaVM& vm, CodeModuleObj&, const auto& functions) {
            CHECK(functions.size() == 2);
            if (functions.size() != 2) return;
            auto result = vm.invoke(functions[0], {});
            report_native_result("native_sets", candidate, result, item.accepted, 0);
            CHECK(result.has_value() == item.accepted);
            CHECK(body_calls == (item.accepted ? 1 : 0));
            CHECK(!candidate.declared_type);
            CHECK(lmcas::same_structure(candidate.math_val, item.expression));
            if (!result) {
                CHECK(result.error().code == MathErrorCode::DomainError);
                return;
            }
            CHECK(result->declared_type != nullptr);
            CHECK(lmcas::same_structure(result->math_val, item.expression));
            expect_call(vm, functions[1], std::span(&*result, 1), true);
        }, &candidate);
    }
}

void native_aggregates(const fs::path& root) {
    lmcas::Context context;
    const auto one = lmcas::integer(1, context).value();
    const auto fraction = lmcas::rational(one, lmcas::integer(2, context).value(), context).value();
    const auto proposition = lmcas::relations::relation(
        lmcas::RelationOp::Equal, one, one, context).value();
    const auto quantity = lmcas::units::display_quantity(one, "m", context).value();
    const auto matrix = lmcas::matrix(1, 1, {one}, context).value();
    const auto e = lmcas::apply(lmcas::Function::Exp, one, context).value();
    const auto held = lmcas::matrix(2, 2, {e, e, lmcas::integer(0, context).value(), e}, context).value();
    struct Case {
        const char* type;
        lmcas::Expression expression;
        bool accepted;
    };
    const Case cases[] = {
        {"vector<int>", lmcas::vector({one}, context).value(), true},
        {"vector<int>", lmcas::vector({fraction}, context).value(), false},
        {"matrix<int>", matrix, true},
        {"matrix<int>", lmcas::matrix(1, 1, {fraction}, context).value(), false},
        {"tensor<int>", lmcas::tensor::from_flat(std::vector<lmcas::Expression>{one}, {1}, context).value(), true},
        {"tensor<int>", lmcas::tensor::from_flat(std::vector<lmcas::Expression>{fraction}, {1}, context).value(), false},
        {"quantity<int>", quantity, true},
        {"quantity<int>", lmcas::units::display_quantity(fraction, "m", context).value(), false},
        {"quantity<matrix<num>>", lmcas::units::display_quantity(matrix, "m", context).value(), true},
        {"vector<num>", lmcas::vector({proposition}, context).value(), true},
        {"vector<num>", lmcas::vector({quantity}, context).value(), false},
        {"matrix<num>", lmcas::matrix(1, 1, {quantity}, context).value(), false},
        {"matrix<num>", held, true},
        {"matrix<real>", held, true},
        {"tensor<num>", lmcas::tensor::from_flat(std::vector<lmcas::Expression>{quantity}, {1}, context).value(), false}
    };
    for (const auto& item : cases) {
        const Value candidate(item.expression);
        const std::string type = item.type;
        const auto numeric_type = type.substr(0, type.find('<')) + "<num>";
        const auto source =
            "func foreign() -> " + type + " = \"lmx_printf\"\n"
            "func publish() -> " + type + " { let value = foreign()\nentered()\nvalue }\n"
            "func equal(a " + type + ", b " + type + ") -> num { a == b }\n"
            "func numeric(ignored " + numeric_type + ") -> int { entered() }\n"
            "capture(publish)\ncapture(equal)\ncapture(numeric)\n";
        with_program(root, source, [&](LaminaVM& vm, CodeModuleObj&, const auto& functions) {
            CHECK(functions.size() == 3);
            if (functions.size() != 3) return;
            auto result = vm.invoke(functions[0], {});
            report_native_result(item.type, candidate, result, item.accepted, 0);
            CHECK(result.has_value() == item.accepted);
            CHECK(body_calls == (item.accepted ? 1 : 0));
            CHECK(!candidate.declared_type);
            if (!result) {
                CHECK(result.error().code == MathErrorCode::DomainError);
                return;
            }
            CHECK(result->declared_type != nullptr);
            CHECK(lmcas::same_structure(result->math_val, item.expression));
            const Value arguments[] = {*result, *result};
            auto equal = vm.invoke(functions[1], arguments);
            CHECK(equal.has_value());
            if (equal) {
                CHECK(equal->kind == ValueKind::Math);
                CHECK(condition_value(*equal));
            }
            expect_call(vm, functions[2], std::span(&*result, 1), type == numeric_type);
        }, &candidate);
    }
}

void publication_atomicity() {
    const MathScope scope;
    auto& types = lmx::type_pool;
    const auto integer = types.numeric(NumericConstraint::Integer);
    const auto contract = record_contract({"Empty", "Empty", {"T"}, {{"Empty", {}}}},
                                          types.array(types.named("Empty", {integer})));
    Value candidate(new ArrayObj());
    auto* array = static_cast<ArrayObj*>(candidate.obj);
    array->append(Value(new AdtObj("Empty", "Empty", {})));
    array->append(Value(new AdtObj("Empty", "Empty", {})));
    lmcas::Budget budget;
    // Validation and the first child stamp fit; the second stamp does not.
    budget.max_steps = 7;
    try {
        MathScope limited(budget, {});
        declare_value_type(candidate, contract);
        CHECK(false);
    } catch (const VmFault& error) {
        CHECK(error.math_error() && error.math_error()->code == MathErrorCode::ResourceLimit);
    }
    CHECK(candidate.obj == array);
    CHECK(!candidate.declared_type);
    for (const auto& child : array->values()) {
        CHECK(!child.declared_type);
        CHECK(!static_cast<const AdtObj*>(child.obj)->declared_type());
    }
}

void recursive_contract() {
    const MathScope scope;
    auto& types = lmx::type_pool;
    const auto parameter = types.named("T");
    const auto integer = types.numeric(NumericConstraint::Integer);
    const std::string name = "schema::Chain";
    const lmx::TypeDeclNode schema{"Chain", name, {"T"},
        {{"End", {}}, {"Link", {parameter, types.named(name, {parameter})}}}};
    const auto owned = record_contract(schema, types.named(name, {integer}));
    const auto numeric = record_contract(schema, types.named(name, {types.numeric()}));
    Value retained;
    for (const bool accepted : {false, true}) {
        Value leaf(new AdtObj(name, "End", {}));
        Value child(new AdtObj(name, "Link", {accepted ? Value(LmInt{9}) : Value(true), leaf}));
        Value candidate(new AdtObj(name, "Link", {Value(LmInt{3}), child}));
        Value result = candidate;
        try {
            declare_value_type(result, owned);
            CHECK(accepted);
            require_numeric_contract(result, owned);
            retained = std::move(result);
        } catch (const VmFault& error) {
            CHECK(!accepted);
            CHECK(error.math_error() && error.math_error()->code == MathErrorCode::DomainError);
            CHECK(result.obj == candidate.obj);
        }
        for (const auto* item : {&candidate, &child, &leaf}) {
            CHECK(!item->declared_type);
            CHECK(!static_cast<const AdtObj*>(item->obj)->declared_type());
        }
    }
    CHECK(owned.parsed != nullptr);
    CHECK(retained.declared_type != nullptr);
    if (!owned.parsed || !retained.declared_type) return;
    try {
        require_numeric_contract(retained, numeric);
        CHECK(false);
    } catch (const VmFault& error) {
        CHECK(error.math_error() && error.math_error()->code == MathErrorCode::DomainError);
    }
    // Parsed descriptors and recursive schemas outlive the bytecode/module buffer.
    require_numeric_contract(retained, owned);
    Value copy = retained;
    retained = Value{};
    require_numeric_contract(copy, owned);
    const auto* outer = static_cast<const AdtObj*>(copy.obj);
    const auto* inner = static_cast<const AdtObj*>(outer->field(1)->obj);
    CHECK(concrete_integer(*outer->field(0), "retained test") == 3);
    CHECK(concrete_integer(*inner->field(0), "retained test") == 9);
    Value invalid(new AdtObj(outer->type_name(), outer->constructor(), {
        Value(true), *outer->field(1)}));
    try {
        declare_value_type(invalid, owned);
        CHECK(false);
    } catch (const VmFault& error) {
        CHECK(error.math_error() && error.math_error()->code == MathErrorCode::DomainError);
    }
    CHECK(!invalid.declared_type);
    CHECK(!static_cast<const AdtObj*>(invalid.obj)->declared_type());
    require_numeric_contract(copy, owned);
}

void standard_module_identity(const fs::path& root) {
    struct RestorePath {
        fs::path original = lmx::toolchain_module_path;
        ~RestorePath() { lmx::toolchain_module_path = std::move(original); }
    } restore;
    const auto write_schema = [](const fs::path& path, const char* type) {
        fs::create_directories(path.parent_path());
        std::ofstream output(path, std::ios::binary);
        output << "func parcel() -> set<" << type << "> { {3 as " << type << "} }\n";
        output.close();
        CHECK(output.good());
    };
    {
        std::ofstream output(root / "forwarder.lm", std::ios::binary);
        output << "import std.retained_schema\n";
        output.close();
        CHECK(output.good());
    }
    const char* source = R"lm(
import std.retained_schema
import forwarder
func make() { retained_schema.parcel() }
func alias() { forwarder.retained_schema.parcel() }
func integers(ignored set<int>) -> int { entered() }
func numbers(ignored set<num>) -> int { entered() }
capture(make)
capture(alias)
capture(integers)
capture(numbers)
)lm";
    Value retained;
    for (const auto* installation : {"sdk_a", "sdk_b"}) {
        lmx::toolchain_module_path = root / installation / "modules";
        const auto schema_path = lmx::toolchain_module_path / "std/retained_schema/module.lm";
        write_schema(schema_path, "int");
        with_program(root, source, [&](LaminaVM& vm, CodeModuleObj&, const auto& functions) {
            CHECK(functions.size() == 4);
            if (functions.size() != 4) return;
            auto value = vm.invoke(functions[0], {});
            auto alias = vm.invoke(functions[1], {});
            CHECK(value && alias);
            if (!value || !alias) return;
            CHECK(same_declared_type(value->declared_type, alias->declared_type));
            if (retained.kind == ValueKind::Null) retained = *value;
            CHECK(same_declared_type(retained.declared_type, value->declared_type));
            expect_call(vm, functions[3], std::span(&retained, 1), false);
            expect_call(vm, functions[2], std::span(&retained, 1), true);
        });
        // A virtual source name alone cannot claim an installed module's identity.
        lmx::Compiler compiler;
        lmx::CompileResult result;
        CHECK(compiler.compile_file(schema_path, result, lmx::CompileStage::Semantic));
        CHECK(result.module && result.module->nominal_namespace == "std.retained_schema");
        CHECK(compiler.compile_source("func parcel() -> set<int> { {3} }\n", schema_path.string(),
                                      result, lmx::CompileStage::Semantic));
        CHECK(result.module && result.module->nominal_namespace.empty());
    }
    const auto shadow = root / "std/retained_schema/module.lm";
    write_schema(shadow, "num");
    with_program(root, source, [&](LaminaVM& vm, CodeModuleObj&, const auto& functions) {
        CHECK(functions.size() == 4);
        if (functions.size() != 4) return;
        auto value = vm.invoke(functions[0], {});
        auto alias = vm.invoke(functions[1], {});
        CHECK(value && alias);
        if (!value || !alias) return;
        CHECK(same_declared_type(retained.declared_type, value->declared_type));
        CHECK(same_declared_type(retained.declared_type, alias->declared_type));
    });
    // A different schema takes effect only when its installation is selected.
    lmx::toolchain_module_path = root;
    with_program(root, source, [&](LaminaVM& vm, CodeModuleObj&, const auto& functions) {
        CHECK(functions.size() == 4);
        if (functions.size() != 4) return;
        auto value = vm.invoke(functions[0], {});
        auto alias = vm.invoke(functions[1], {});
        CHECK(value && alias);
        if (!value || !alias) return;
        CHECK(same_declared_type(value->declared_type, alias->declared_type));
        CHECK(!same_declared_type(retained.declared_type, value->declared_type));
        expect_call(vm, functions[2], std::span(&retained, 1), true);
        expect_call(vm, functions[3], std::span(&retained, 1), false);
        expect_call(vm, functions[2], std::span(&*value, 1), false);
        expect_call(vm, functions[3], std::span(&*value, 1), true);
    });
}

} // namespace

int main() {
    try {
        Fixture fixture;
        erased_arguments(fixture.root);
        nullable_widening(fixture.root);
        native_schema(fixture.root);
        native_identity(fixture.root);
        native_array_atomicity(fixture.root);
        native_sets(fixture.root);
        native_aggregates(fixture.root);
        publication_atomicity();
        recursive_contract();
        standard_module_identity(fixture.root);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        ++failures;
    }
    return failures == 0 ? 0 : 1;
}
