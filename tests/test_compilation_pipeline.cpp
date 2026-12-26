#include "lmx.h"
#include "../compiler/compiler.hpp"
#include "../runtime/error.hpp"
#include "../runtime/math_context.hpp"
#include "../runtime/object/code_module.hpp"
#include "../runtime/vm.hpp"
#include "allocation_probe.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>
#include <limits>
#include <new>
#include <sstream>

namespace {

int failures = 0;

#define CHECK(condition) do { \
    if (!(condition)) { \
        std::cerr << "check failed at line " << __LINE__ << ": " #condition "\n"; \
        ++failures; \
    } \
} while (false)

std::size_t write_allocations = 0;

void begin_write_probe() {
    lmx::test::allocation_probe_start(std::numeric_limits<std::size_t>::max());
}

void end_write_probe() {
    write_allocations = lmx::test::allocation_probe_count();
    lmx::test::allocation_probe_stop();
}

bool unique_array_write() {
    lmx::Compiler compiler;
    lmx::CompileResult result;
    if (!compiler.compile_source(
            "static \"liblamina\"\n"
            "func begin_probe() -> null = \"lmx_printf\"\n"
            "func end_probe() -> null = \"lmx_printf\"\n"
            "var values = [[1, 2], [3, 4]]\n"
            "begin_probe()\n"
            "values[-1][-1] = 9\n"
            "end_probe()\n"
            "if values[1][1] != 9 { raise(\"array path write failed\") }\n",
            "array_write_probe.lm", result))
        return false;
    lmx::runtime::CodeModuleObj module(std::move(result.binary));
    if (module.native_funcs[0].ret_ty != lmx::runtime::NativeAbiKind::Void ||
        module.native_funcs[1].ret_ty != lmx::runtime::NativeAbiKind::Void)
        return false;
    module.native_funcs[0].addr = reinterpret_cast<const void*>(&begin_write_probe);
    module.native_funcs[1].addr = reinterpret_cast<const void*>(&end_write_probe);
    lmx::runtime::LaminaVM vm(0, nullptr);
    const auto status = vm.run(&module);
    lmx::test::allocation_probe_stop();
    return status == 0 && write_allocations == 0;
}

bool old_bytecode_rejected() {
    lmx::Compiler compiler;
    lmx::CompileResult result;
    if (!compiler.compile_source("var values = [1]\nvalues[0] = 2\n",
                                 "bytecode_version.lm", result))
        return false;
    if (result.binary.size() < 8) return false;
    for (const char version : {1, 2, 3, 4, 5, 6, 7}) {
        auto old_binary = result.binary;
        old_binary[4] = version;
        try {
            lmx::runtime::CodeModuleObj module(std::move(old_binary));
            return false;
        } catch (const lmx::runtime::VmFault& error) {
            if (error.type() != lmx::runtime::RuntimeErrorType::ModuleLoad)
                return false;
        }
    }
    return true;
}

bool mismatched_builtin_rejected() {
    lmx::Compiler compiler;
    lmx::CompileResult result;
    if (!compiler.compile_source(
            "static \"liblamina\"\nfunc sample(input array<num>) -> num = \"fake_simplify\"\n",
            "bad_signature.lm", result)) return false;
    constexpr std::string_view symbol = "fake_simplify";
    constexpr std::string_view key = "@cas.simplify";
    static_assert(symbol.size() == key.size());
    const auto found = std::ranges::search(result.binary, symbol);
    if (found.empty()) return false;
    std::ranges::copy(key, found.begin());
    try {
        lmx::runtime::CodeModuleObj module(std::move(result.binary));
    } catch (const lmx::runtime::VmFault& error) {
        return error.type() == lmx::runtime::RuntimeErrorType::ModuleLoad &&
            std::string_view(error.what()).find("invalid builtin signature") != std::string_view::npos;
    }
    return false;
}

bool exact_number_constants() {
    lmx::Compiler compiler;
    lmx::CompileResult result;
    if (!compiler.compile_source(
            "let tiny = 1e-30\n"
            "if tiny * 1e30 != 1 { raise(\"tiny exact constant changed\") }\n"
            "let decimal = 1602176634e-28\n"
            "if decimal * 1e28 != 1602176634 { raise(\"wide fraction constant changed\") }\n"
            "let wide = 123456789012345678901234567890\n"
            "if wide + 1 != 123456789012345678901234567891 { raise(\"wide integer constant changed\") }\n"
            "let integers = [0, 32768, 9223372036854775807, 123456789012345678901234567890]\n"
            "if integers[0] != 0 or integers[1] != 32768 or integers[2] != 9223372036854775807 or integers[3] != wide {\n"
            "    raise(\"integer array constant changed\")\n"
            "}\n"
            "let decimals = [1.0, 1.25]\n"
            "if decimals[0] != 1 or decimals[1] * 4 != 5 { raise(\"decimal array constant changed\") }\n"
            "let generated = [wide, tiny]\n"
            "if generated[0] != wide or generated[1] != tiny { raise(\"generated array index changed\") }\n",
            "exact_number_constants.lm", result))
        return false;
    lmx::runtime::CodeModuleObj module(std::vector<uint8_t>(result.binary));
    lmx::runtime::LaminaVM vm(0, nullptr);
    if (vm.run(&module) != 0) return false;
    size_t number_arrays = 0;
    for (const auto& constant : module.cp) {
        if (constant.id != lmx::runtime::ConstantId::Arr) continue;
        ++number_arrays;
        for (uint32_t i = 0; i < constant.arr->len; ++i) {
            const auto& element = constant.arr->data()[i];
            if (element.id != lmx::runtime::ConstantId::ExactNumber) return false;
            const auto* text = element.exact_number;
            if (!module.exact_constants.contains(text)) return false;
        }
    }
    if (number_arrays < 2) return false;
    const lmx::runtime::StringInfo* text = nullptr;
    for (const auto& constant : module.cp) {
        if (constant.id == lmx::runtime::ConstantId::ExactNumber) {
            text = constant.exact_number;
            break;
        }
    }
    if (!text) return false;
    const auto offset = reinterpret_cast<const uint8_t*>(text->data()) - module.raw_data.data();
    for (const std::string invalid : {"(", "unbound", "1/0", "approx(0.5)"}) {
        if (invalid.size() > text->length) return false;
        auto binary = result.binary;
        std::fill(binary.begin() + offset, binary.begin() + offset + text->length, ' ');
        std::copy(invalid.begin(), invalid.end(), binary.begin() + offset);
        try {
            lmx::runtime::CodeModuleObj malformed(std::move(binary));
            return false;
        } catch (const lmx::runtime::VmFault& error) {
            if (error.type() != lmx::runtime::RuntimeErrorType::ModuleLoad) return false;
        } catch (const std::exception&) {
            return false;
        }
    }
    lmcas::Budget budget;
    budget.max_integer_bits = 64;
    lmx::runtime::MathScope limited(budget, {});
    for (const std::string literal : {"1e1000001", "1e-1000001"}) {
        for (const std::string& source : {
                 "let value = " + literal + "\n",
                 "let values = [" + literal + "]\n",
                 "func value() -> num { " + literal + " }\n"}) {
            if (compiler.compile_source(source, "invalid_exact_constant.lm", result))
                return false;
            if (!compiler.compile_source("let value = 42\n", "valid_exact_constant.lm", result))
                return false;
        }
    }
    return true;
}

bool symbol_bindings() {
    lmx::Compiler compiler;
    lmx::CompileResult result;
    if (!compiler.compile_source(
            "sym x, y, z\n"
            "func difference() -> num { y - x }\n"
            "func shadow(x num) -> num { x - y }\n"
            "func local_binding() -> num { let x = 7\nx - y }\n"
            "func local_symbol() -> num { sym z\nz - x }\n"
            "func symbols() -> array<num> { [x, y] }\n"
            "if difference() - (y - x) != 0 { raise(\"module symbol binding lost\") }\n"
            "if difference() - (y - x) != 0 { raise(\"repeated symbol binding lost\") }\n"
            "if shadow(3) - (3 - y) != 0 { raise(\"symbol parameter shadowing lost\") }\n"
            "if local_binding() - (7 - y) != 0 { raise(\"symbol local shadowing lost\") }\n"
            "if local_symbol() - (z - x) != 0 { raise(\"local symbol binding lost\") }\n"
            "if symbols()[0] - x != 0 or symbols()[1] - y != 0 { raise(\"symbol array binding lost\") }\n",
            "symbol_bindings.lm", result))
        return false;
    lmx::runtime::CodeModuleObj module(std::move(result.binary));
    lmx::runtime::LaminaVM vm(0, nullptr);
    return vm.run(&module) == 0;
}

bool branch_statement_values() {
    lmx::Compiler compiler;
    lmx::CompileResult result;
    if (!compiler.compile_source(
            "var visits = 0\n"
            "let value = if true {\n"
            "    loop 2 { visits = visits + 1 }\n"
            "    null\n"
            "} else { null }\n"
            "if value != null { raise(\"statement arm lost null\") }\n"
            "if visits != 2 { raise(\"statement arm lost side effects\") }\n"
            "func void_body() -> null {\n"
            "    var count = 0\n"
            "    loop 2 { count = count + 1 }\n"
            "    if count != 2 { raise(\"void body lost side effects\") }\n"
            "    loop 0 {}\n"
            "}\n"
            "func discard(value int) -> null {}\n"
            "func discard_pair(first text, last int) -> null {}\n"
            "if discard(7) != null or discard_pair(\"kept\", 9) != null {\n"
            "    raise(\"empty function returned a parameter\")\n"
            "}\n"
            "let discard_ref = discard\n"
            "if discard_ref(11) != null { raise(\"empty callable returned a parameter\") }\n"
            "func mixed(value bool) -> int? {\n"
            "    if value { loop 0 {}\nnull } else { 7 }\n"
            "}\n"
            "func statement_or_call(value bool) -> null {\n"
            "    if value { loop 0 {}\nnull } else { void_body() }\n"
            "}\n"
            "if mixed(true) != null { raise(\"mixed statement arm value changed\") }\n"
            "if mixed(false) != 7 { raise(\"mixed numeric arm value changed\") }\n"
            "if void_body() != null { raise(\"void function result changed\") }\n"
            "if statement_or_call(true) != null or statement_or_call(false) != null {\n"
            "    raise(\"statement or void call arm result changed\")\n"
            "}\n"
            "func preserve(value num) -> num {\n"
            "    {\n"
            "        let (value, length) = (\"bound\", 5)\n"
            "        if value != \"bound\" { raise(\"tuple text binding\") }\n"
            "        if length != 5 { raise(\"tuple integer binding\") }\n"
            "    }\n"
            "    value\n"
            "}\n"
            "if preserve(42) != 42 { raise(\"tuple overwrote parameter\") }\n"
            "func guarded(value num) -> num {\n"
            "    let candidate int? = null\n"
            "    if candidate != null {\n"
            "        let (value, limit) = (candidate, 8)\n"
            "        if value == limit { raise(\"guard accepted\") }\n"
            "    } else if value != 42 { raise(\"failed guard leaked binding\") }\n"
            "    value\n"
            "}\n"
            "if guarded(42) != 42 { raise(\"guard overwrote parameter\") }\n"
            "func nested(value num) -> num {\n"
            "    {\n"
            "        let (value, key) = (7, \"inner\")\n"
            "        {\n"
            "            let (value, copy) = (key, 7)\n"
            "            if value != \"inner\" { raise(\"nested tuple text\") }\n"
            "            if copy != 7 { raise(\"nested tuple integer\") }\n"
            "        }\n"
            "        { var value = 9\nvalue = value + 1\n"
            "          if value != 10 { raise(\"local shadow assignment\") } }\n"
            "        if value != 7 { raise(\"nested scope overwrote tuple binding\") }\n"
            "    }\n"
            "    value\n"
            "}\n"
            "if nested(42) != 42 { raise(\"nested scope overwrote parameter\") }\n"
            "var arrays = [[1]]\n"
            "{ var arrays = [[2]]\narrays[0][0] = 3\n"
            "  if arrays[0][0] != 3 { raise(\"shadowed array store\") } }\n"
            "if arrays[0][0] != 1 { raise(\"shadowed array store changed outer binding\") }\n"
            "func early(value num) -> num {\n"
            "    { let (value, target) = (value-35, 7)\n"
            "      if value == target { return value } }\n"
            "    value\n"
            "}\n"
            "if early(42) != 7 or early(43) != 43 { raise(\"tuple early return changed\") }\n",
            "branch_statement_values.lm", result))
        return false;
    lmx::runtime::CodeModuleObj module(std::move(result.binary));
    lmx::runtime::LaminaVM vm(0, nullptr);
    if (vm.run(&module) != 0) return false;

    return compiler.compile_source(
        "import std\n"
        "import std.linalg\n"
        "import std.cas.assumptions as asm\n"
        "sym x\n"
        "let f = std.cas.symbolic_function(\"f\", 1)\n"
        "let value = std.cas.calculus.jacobian([std.cas.parse(\"x/x\"), f(x)], [x])\n"
        "if not std.cas.is_unevaluated(value) { raise(\"expected a held Jacobian\") }\n"
        "print(linalg.element_at(value, 0, 0), linalg.element_at(value, 1, 0))\n"
        "let premises = std.cas.conditions_of(value)\n"
        "var index = 0\n"
        "loop premises.length {\n"
        "    let fact = asm.scalar_fact(premises[index])\n"
        "    if fact != null {\n"
        "        let (subject, property, truth) = fact\n"
        "        print(subject, property, truth)\n"
        "    } else { raise(\"unexpected scoped premise\") }\n"
        "    index = index + 1\n"
        "}\n",
        "jacobian_payload_probe.lm", result);
}

lmx::runtime::Value native_result;
int native_body_calls = 0;
int native_later_calls = 0;

LmInt native_later();
LmInt native_probe(const LmValue* callable, const LmValue* value, LmInt expected);

LmInt numeric_body() {
    ++native_body_calls;
    return 0;
}

bool numeric_binding_contracts() {
    const char* invalid_sources[] = {
        "func invalid() -> array<int> { [true] }\n",
        "func invalid() -> array<int> { return [true] }\n",
        "func invalid() -> (int, int) { (1, true) }\n",
        "func invalid() -> (int, int) { (1, 2, 3) }\n",
        "let value int = 1<mm> as num\n",
        "let value int = (1<m> + 1<mm>) as scalar\n",
        "let value int = 1<mm> * 1<m^-1>\n",
        "let value int<m> = 1<mm>\n",
        "let values array<int<m>> = [1<mm>]\n",
        "let values (int<m>, int) = (1<mm>, 1)\n",
        "let value int<m>? = 1<mm>\n",
        "func invalid(value int<m>) -> num { 0 }\ninvalid(1<mm>)\n",
        "func invalid() -> int<m> { return 1<mm> }\n",
        "func invalid() -> int<m> { 1<mm> }\n",
        "let scalar int = 1.5<cm> as scalar\n",
        "let values = [10, 20]\nlet value = values[1<m>]\n",
        "let values = [10, 20]\nlet index int<s> = 1<s>\nlet value = values[index]\n",
        "var values = [10, 20]\nvalues[1<m>] = 30\n",
        "loop 2<s> {}\n",
        "let count int<m> = 2<m>\nloop count {}\n",
        "use std.math.{evalf}\nevalf(1/3)\n",
        "use std.math.{evalf}\nevalf(1/3, 5, mode=1)\n",
        "let values set<int> = {1/2}\n",
        "let narrow set<int> = {1}\nlet wide set<num> = narrow\n",
        "let wide set<num> = {1 as num}\nlet narrow set<int> = wide\n",
        "let value set<array<int>> = {[1/2]}\n",
        "let value set<(int, int)> = {(1, 1/2)}\n",
        "let value set<int?> = {1/2}\n",
        "let value set<int<m>> = {1<cm>}\n",
        "let value set<num> = {1<m>}\n",
        "let value rule = (1, 2)\n",
        "let value basis = {1 as num}\n",
        "import std.cas.equation_solving\nsym x\n"
        "let b = equation_solving.groebner_basis([x], [x])\n"
        "equation_solving.fglm(equation_solving.polynomials(b), [x], \"Lex\")\n",
        "import std.cas.equation_solving\nsym x\n"
        "let value set<num> = equation_solving.groebner_basis([x], [x])\n",
        "static \"liblamina\"\nfunc native(value frac) -> num = \"lmx_printf\"\nlet f func(real) -> num = native\n",
        "static \"liblamina\"\nfunc native(value frac) -> num = \"lmx_printf\"\nlet f func(frac, int) -> num = native\n",
        "static \"liblamina\"\nfunc native(value num) -> frac = \"lmx_printf\"\nlet f func(num) -> num = native\n",
        "static \"liblamina\"\nfunc native(value int<km>) -> int = \"lmx_printf\"\nlet f func(int<m>) -> int = native\n"
    };
    for (const auto* source : invalid_sources) {
        lmx::Compiler compiler;
        lmx::CompileResult result;
        if (compiler.compile_source(source, "invalid_numeric_binding.lm", result))
            return false;
    }
    for (const std::string name : {"interval", "vector", "matrix", "tensor", "quantity"}) {
        const auto valid = name + "<num>";
        for (const std::string suffix : {"", "<num, num>"}) {
            const auto invalid = name + suffix;
            for (const auto& source : {
                     "func invalid(value " + invalid + ") -> num { 0 }\n",
                     "func invalid(value " + valid + ") -> " + invalid + " { value }\n",
                     "func invalid(value " + valid + ") -> num { let local " + invalid + " = value\n0 }\n"}) {
                lmx::Compiler compiler;
                lmx::CompileResult result;
                if (compiler.compile_source(source, "invalid_container_annotation.lm",
                                            result, lmx::CompileStage::Semantic))
                    return false;
            }
        }
        lmx::Compiler compiler;
        lmx::CompileResult result;
        if (!compiler.compile_source(
                "func identity(value " + valid + ") -> " + valid +
                " { let local " + valid + " = value\nlocal }\n",
                "valid_container_annotation.lm", result, lmx::CompileStage::Semantic))
            return false;
    }
    for (const bool numeric : {true, false}) {
        lmx::Compiler callback_compiler;
        lmx::CompileResult callback_result;
        const std::string source = std::string("import std\nfunc callback(x num) -> ") +
            (numeric ? "num { x }\n" : "text { \"not a number\" }\n") +
            "std.integrate.adaptive(callback, 0.0, 1.0, 0.000001, 0.000001, 10, 30)\n";
        if (callback_compiler.compile_source(source, "callback_signature.lm",
                callback_result, lmx::CompileStage::Semantic) != numeric)
            return false;
    }
    lmx::Compiler compiler;
    lmx::CompileResult result;
    if (!compiler.compile_source(
            "static \"liblamina\"\n"
            "func later() -> int = \"lmx_printf\"\n"
            "func entered() -> int = \"lmx_printf\"\n"
            "func probe(f func(num) -> num, value num, expected int) -> int = \"lmx_printf\"\n"
            "unit meter = 1<m>\n"
            "let nested set<array<int>> = {}\n"
            "let empty_nested set<set<int>> = {}\n"
            "let alias_set set<int<meter>> = {1<m>}\n"
            "let numbers set<int> = {1, 2}\n"
            "let empty set<int> = {}\n"
            "let element num = 1\n"
            "let number_pair (num, int) = (element, 2)\n"
            "let number_set set<num> = {element}\n"
            "let integer_binding rule = 1 => 2\n"
            "let numeric_binding rule = (1 as num) => (2 as num)\n"
            "let meters int<m> = 1000<mm>\n"
            "if (meters as scalar) != 1 { raise(\"binding did not normalize unit\") }\n"
            "let millimeters int<mm> = 1.5<cm>\n"
            "if (millimeters as scalar) != 15 { raise(\"binding did not normalize coefficient\") }\n"
            "if (millimeters as num) != 3/200 { raise(\"binding changed base value\") }\n"
            "if ((millimeters as <mm>) as scalar) != 15 { raise(\"conversion changed coefficient\") }\n"
            "let scaled array<int<m>> = [1000<mm>]\n"
            "let pair (int<m>, int) = (1000<mm>, 1)\n"
            "let maybe int<m>? = 1000<mm>\n"
            "let missing int<m>? = null\n"
            "if (scaled[0] as scalar) != 1 { raise(\"array binding did not normalize unit\") }\n"
            "if (pair.1 as scalar) != 1 { raise(\"tuple binding did not normalize unit\") }\n"
            "let nested_units array<array<int<mm>>> = [[1.5<cm>]]\n"
            "if (nested_units[0][0] as scalar) != 15 { raise(\"nested unit binding\") }\n"
            "func unit_pair(value (int<mm>, array<int<mm>>)) -> (int<cm>, array<int<cm>>) { value }\n"
            "let returned_units = unit_pair((2<cm>, [3<cm>]))\n"
            "if (returned_units.1 as scalar) != 2 { raise(\"tuple argument and return conversion\") }\n"
            "if (returned_units.2[0] as scalar) != 3 { raise(\"nested argument and return conversion\") }\n"
            "var stored_units array<array<int<mm>>> = [[0<mm>]]\n"
            "stored_units[0][0] = 1.5<cm>\n"
            "if (stored_units[0][0] as scalar) != 15 { raise(\"nested unit store\") }\n"
            "var stored_length int<mm> = 0<mm>\n"
            "stored_length = 1.5<cm>\n"
            "if (stored_length as scalar) != 15 { raise(\"unit assignment\") }\n"
            "func explicit_unit() -> int<m> { return 1000<mm> }\n"
            "func tail_unit() -> int<m> { 1000<mm> }\n"
            "if (explicit_unit() as scalar) != 1 { raise(\"return did not normalize unit\") }\n"
            "if (tail_unit() as scalar) != 1 { raise(\"tail did not normalize unit\") }\n"
            "func inferred_units() { [1<cm> as <m>] }\n"
            "func inferred_integer_unit() { 100<cm> as <m> }\n"
            "if (inferred_integer_unit() as scalar) != 1 { raise(\"constant integer unit changed\") }\n"
            "if (inferred_units()[0] as scalar) != 1/100 { raise(\"array unit inference changed\") }\n"
            "let converted = [1<cm> as <m>]\n"
            "if (converted[0] as scalar) != 1/100 { raise(\"unit inference changed\") }\n"
            "func needs(value int<m>, ignored int) -> num { entered()\nvalue as num }\n"
            "func dynamic(value num) -> num { needs(value * 1<mm>, later()) }\n"
            "func dynamic_tail(value num) -> int<m> { value * 1<mm> }\n"
            "func dynamic_return(value num) -> int<m> { return value * 1<mm> }\n"
            "func tail_case(value num) -> num { dynamic_tail(value) as num }\n"
            "func return_case(value num) -> num { dynamic_return(value) as num }\n"
            "func scalar_case(value num) -> num { let measured int<mm> = value * 1<cm>\nlet coefficient int = measured as scalar\ncoefficient }\n"
            "func dynamic_array(value num) -> num { let items array<int<m>> = [value * 1<mm>]\n0 }\n"
            "func dynamic_tuple(value num) -> num { let items (int<m>, int) = (value * 1<mm>, 0)\n0 }\n"
            "func dynamic_nullable(value num) -> num { let item int<m>? = value * 1<mm>\n0 }\n"
            "func needs_array(value array<int<m>>, ignored int) -> num { entered()\n0 }\n"
            "func needs_tuple(value (int<m>, int), ignored int) -> num { entered()\n0 }\n"
            "func needs_nullable(value int<m>?, ignored int) -> num { entered()\n0 }\n"
            "func array_entry(value num) -> num { needs_array([value * 1<mm>], later()) }\n"
            "func tuple_entry(value num) -> num { needs_tuple((value * 1<mm>, 0), later()) }\n"
            "func nullable_entry(value num) -> num { needs_nullable(value * 1<mm>, later()) }\n"
            "if probe(dynamic, 1, 1) != 1 { raise(\"unit parameter accepted fraction\") }\n"
            "if probe(tail_case, 1, 1) != 1 { raise(\"unit tail accepted fraction\") }\n"
            "if probe(return_case, 1, 1) != 1 { raise(\"unit return accepted fraction\") }\n"
            "if probe(dynamic_array, 1, 1) != 1 { raise(\"unit array accepted fraction\") }\n"
            "if probe(dynamic_tuple, 1, 1) != 1 { raise(\"unit tuple accepted fraction\") }\n"
            "if probe(dynamic_nullable, 1, 1) != 1 { raise(\"nullable unit accepted fraction\") }\n"
            "if probe(array_entry, 1, 1) != 1 { raise(\"unit array parameter accepted fraction\") }\n"
            "if probe(tuple_entry, 1, 1) != 1 { raise(\"unit tuple parameter accepted fraction\") }\n"
            "if probe(nullable_entry, 1, 1) != 1 { raise(\"nullable unit parameter accepted fraction\") }\n"
            "if probe(dynamic, 1000, 0) != 1 { raise(\"unit parameter rejected integer\") }\n"
            "if probe(tail_case, 1000, 0) != 1 { raise(\"unit tail rejected integer\") }\n"
            "if probe(return_case, 1000, 0) != 1 { raise(\"unit return rejected integer\") }\n"
            "if probe(dynamic_array, 1000, 0) != 1 { raise(\"unit array rejected integer\") }\n"
            "if probe(dynamic_tuple, 1000, 0) != 1 { raise(\"unit tuple rejected integer\") }\n"
            "if probe(dynamic_nullable, 1000, 0) != 1 { raise(\"nullable unit rejected integer\") }\n"
            "if probe(scalar_case, 3/2, 0) != 1 { raise(\"scalar rejected normalized coefficient\") }\n"
            "func absent(value num?) -> bool { value == null }\n"
            "if not absent(null) { raise(\"nullable null changed\") }\n"
            "if absent(1) { raise(\"nullable number changed\") }\n"
            "func identity(value int<mm>) -> int<mm> { value }\n"
            "if identity(1<mm>) != 1<mm> { raise(\"integer unit changed\") }\n"
            "let sum = (1<m> + 1<mm>) as scalar\n"
            "if sum != 1001/1000 { raise(\"unit sum changed\") }\n"
            "let ratio = 1<mm> * 1<m^-1>\n"
            "if ratio != 1/1000 { raise(\"dimensionless ratio changed\") }\n"
            "let indexed = [10, 20]\n"
            "if indexed[2/2] != 20 or indexed[1<m>/1<m>] != 20 {\n"
            "    raise(\"dimensionless integer index changed\")\n"
            "}\n"
            "var iterations = 0\n"
            "loop (4/2) { iterations = iterations + 1 }\n"
            "loop (2<s>/1<s>) { iterations = iterations + 1 }\n"
            "if iterations != 4 { raise(\"dimensionless integer count changed\") }\n",
            "numeric_binding_contracts.lm", result))
        return false;
    bool rational_array = false;
    bool integer_unit = false;
    for (const auto& value : result.exports) {
        if (value.name != "inferred_units" && value.name != "inferred_integer_unit") continue;
        if (value.type->kind != lmx::TypeKind::Function) return false;
        auto type = std::static_pointer_cast<lmx::FunctionType>(value.type)->ret_ty;
        if (value.name == "inferred_units") {
            if (type->kind != lmx::TypeKind::Array) return false;
            type = std::static_pointer_cast<lmx::ArrayType>(type)->type;
        }
        if (type->kind != lmx::TypeKind::Numeric) return false;
        const auto numeric = std::static_pointer_cast<lmx::NumericType>(type);
        if (!numeric->has_unit) return false;
        if (value.name == "inferred_units")
            rational_array = numeric->constraint == lmx::runtime::NumericConstraint::Rational;
        else integer_unit = numeric->constraint == lmx::runtime::NumericConstraint::Integer;
    }
    if (!rational_array || !integer_unit) return false;
    lmx::runtime::CodeModuleObj module(std::move(result.binary));
    module.native_funcs[0].addr = reinterpret_cast<const void*>(&native_later);
    module.native_funcs[1].addr = reinterpret_cast<const void*>(&numeric_body);
    module.native_funcs[2].addr = reinterpret_cast<const void*>(&native_probe);
    native_body_calls = 0;
    native_later_calls = 0;
    lmx::runtime::LaminaVM vm(0, nullptr);
    return vm.run(&module) == 0 && native_body_calls == 1 && native_later_calls == 5;
}

LmValue* native_echo(const LmValue* value, LmInt) {
    ++native_body_calls;
    return reinterpret_cast<LmValue*>(new lmx::runtime::Value(
        *reinterpret_cast<const lmx::runtime::Value*>(value)));
}

LmValue* native_produce(const LmValue* value) {
    using namespace lmx::runtime;
    ++native_body_calls;
    native_result = *reinterpret_cast<const Value*>(value);
    return reinterpret_cast<LmValue*>(new (std::nothrow) Value(native_result));
}

LmInt native_later() {
    ++native_later_calls;
    return 0;
}

LmInt native_probe_result(const std::expected<lmx::runtime::Value,
                         lmx::runtime::MathError>& result, LmInt expected) {
    using namespace lmx::runtime;
    if (expected == 0) return result.has_value();
    const auto code = expected == 1 ? MathErrorCode::DomainError :
        expected == 2 ? MathErrorCode::Inconclusive : MathErrorCode::UnsupportedExpression;
    return !result && result.error().code == code;
}

LmInt native_probe(const LmValue* callable, const LmValue* value, LmInt expected) {
    using namespace lmx::runtime;
    return native_probe_result(lmx::runtime::LaminaVM::current()->invoke(
        *reinterpret_cast<const Value*>(callable),
        std::span(reinterpret_cast<const Value*>(value), 1)), expected);
}

LmInt native_probe_pair(const LmValue* callable, const LmValue* value, LmInt expected) {
    using namespace lmx::runtime;
    const Value arguments[] = {*reinterpret_cast<const Value*>(value), Value(LmInt{0})};
    return native_probe_result(lmx::runtime::LaminaVM::current()->invoke(
        *reinterpret_cast<const Value*>(callable), arguments), expected);
}

bool native_callable_contracts() {
    using namespace lmx::runtime;
    lmx::Compiler compiler;
    lmx::CompileResult result;
    if (!compiler.compile_source(
            "import std\n"
            "static \"liblamina\"\n"
            "func fraction(value frac, later int) -> num = \"lmx_printf\"\n"
            "func complex_value(value complex, later int) -> num = \"lmx_printf\"\n"
            "func fraction_result(value num) -> frac = \"lmx_printf\"\n"
            "func complex_result(value num) -> complex = \"lmx_printf\"\n"
            "func later() -> int = \"lmx_printf\"\n"
            "func probe(f func(num) -> num, value num, expected int) -> int = \"lmx_printf\"\n"
            "func probe_fraction(f func(frac, int) -> num, value num, expected int) -> int = \"lmx_printf\"\n"
            "func probe_complex(f func(complex, int) -> num, value num, expected int) -> int = \"lmx_printf\"\n"
            "func probe_fraction_result(f func(num) -> frac, value num, expected int) -> int = \"lmx_printf\"\n"
            "func probe_complex_result(f func(num) -> complex, value num, expected int) -> int = \"lmx_printf\"\n"
            "func fraction_case(value num) -> num {\n"
            "let callable func(frac, int) -> num = fraction\n"
            "callable(value, later())\n"
            "}\n"
            "func complex_case(value num) -> num {\n"
            "let callable func(complex, int) -> num = complex_value\n"
            "callable(value, later())\n"
            "}\n"
            "func fraction_return_case(value num) -> num {\n"
            "let callable func(num) -> frac = fraction_result\n"
            "callable(value)\n"
            "}\n"
            "func complex_return_case(value num) -> num {\n"
            "let callable func(num) -> complex = complex_result\n"
            "callable(value)\n"
            "}\n"
            "func fraction_direct_case(value num) -> num { fraction(value, later()) }\n"
            "func complex_direct_case(value num) -> num { complex_value(value, later()) }\n"
            "sym x\n"
            "if probe(fraction_case, std.math.evalf(1/2, 5, mode=\"step\"), 1) != 1 { raise(\"frac boundary lost\") }\n"
            "if probe(complex_case, x, 2) != 1 { raise(\"complex boundary lost\") }\n"
            "if probe(fraction_direct_case, std.math.evalf(1/2, 5, mode=\"step\"), 1) != 1 { raise(\"direct frac boundary lost\") }\n"
            "if probe(complex_direct_case, x, 2) != 1 { raise(\"direct complex boundary lost\") }\n"
            "if probe(fraction_case, 1/2, 0) != 1 { raise(\"exact frac rejected\") }\n"
            "if probe(complex_case, (-1)^(1/2), 0) != 1 { raise(\"closed complex rejected\") }\n"
            "if probe(fraction_direct_case, 1/2, 0) != 1 { raise(\"direct exact frac rejected\") }\n"
            "if probe(complex_direct_case, (-1)^(1/2), 0) != 1 { raise(\"direct closed complex rejected\") }\n"
            "if probe_fraction(fraction, std.math.evalf(1/2, 5, mode=\"step\"), 1) != 1 { raise(\"invoke frac boundary lost\") }\n"
            "if probe_complex(complex_value, x, 2) != 1 { raise(\"invoke complex boundary lost\") }\n"
            "if probe_fraction(fraction, 1/2, 0) != 1 { raise(\"invoke exact frac rejected\") }\n"
            "if probe_complex(complex_value, (-1)^(1/2), 0) != 1 { raise(\"invoke closed complex rejected\") }\n"
            "if probe(fraction_return_case, std.math.evalf(1/2, 5, mode=\"step\"), 1) != 1 { raise(\"frac return boundary lost\") }\n"
            "if probe(complex_return_case, x, 2) != 1 { raise(\"complex return boundary lost\") }\n"
            "if probe(fraction_return_case, 1/2, 0) != 1 { raise(\"exact frac return rejected\") }\n"
            "if probe(complex_return_case, (-1)^(1/2), 0) != 1 { raise(\"closed complex return rejected\") }\n"
            "if probe_fraction_result(fraction_result, std.math.evalf(1/2, 5, mode=\"step\"), 1) != 1 { raise(\"invoke frac return boundary lost\") }\n"
            "if probe_complex_result(complex_result, x, 2) != 1 { raise(\"invoke complex return boundary lost\") }\n"
            "if probe_fraction_result(fraction_result, 1/2, 0) != 1 { raise(\"invoke exact frac return rejected\") }\n"
            "if probe_complex_result(complex_result, (-1)^(1/2), 0) != 1 { raise(\"invoke closed complex return rejected\") }\n",
            "native_callable_contracts.lm", result))
        return false;
    CodeModuleObj module(std::vector<uint8_t>(result.binary));
    const auto contract_offset = static_cast<size_t>(
        reinterpret_cast<const uint8_t*>(module.native_funcs[0].args_ty) - module.raw_data.data())
        + module.native_funcs[0].args_ty_len + 1;
    for (const auto offset : {contract_offset, contract_offset + 4}) {
        auto malformed = result.binary;
        malformed[offset] = 0xff;
        malformed[offset + 1] = 0xff;
        try {
            CodeModuleObj invalid(std::move(malformed));
            return false;
        } catch (const VmFault& error) {
            if (error.type() != RuntimeErrorType::ModuleLoad) return false;
        }
    }
    module.native_funcs[0].addr = reinterpret_cast<const void*>(&native_echo);
    module.native_funcs[1].addr = reinterpret_cast<const void*>(&native_echo);
    module.native_funcs[2].addr = reinterpret_cast<const void*>(&native_produce);
    module.native_funcs[3].addr = reinterpret_cast<const void*>(&native_produce);
    module.native_funcs[4].addr = reinterpret_cast<const void*>(&native_later);
    module.native_funcs[5].addr = reinterpret_cast<const void*>(&native_probe);
    module.native_funcs[6].addr = reinterpret_cast<const void*>(&native_probe_pair);
    module.native_funcs[7].addr = reinterpret_cast<const void*>(&native_probe_pair);
    module.native_funcs[8].addr = reinterpret_cast<const void*>(&native_probe);
    module.native_funcs[9].addr = reinterpret_cast<const void*>(&native_probe);
    lmx::runtime::LaminaVM vm(0, nullptr);
    native_body_calls = 0;
    native_later_calls = 0;
    const auto status = vm.run(&module);
    native_result = Value{};
    return status == 0 && native_body_calls == 14 && native_later_calls == 8;
}

bool native_allocation_probe(const LmValue* callable, const LmValue* value) {
    using namespace lmx::runtime;
    auto* vm = lmx::runtime::LaminaVM::current();
    const auto& target = *reinterpret_cast<const Value*>(callable);
    const auto arguments = std::span(reinterpret_cast<const Value*>(value), 1);
    {
        const lmx::test::AllocationProbeScope probe(1);
        const auto result = vm->invoke(target, arguments);
        if (!probe.failed() || result || result.error().code != MathErrorCode::AllocationFailure)
            return false;
    }
    const auto recovered = vm->invoke(target, arguments);
    return recovered && *recovered == arguments.front();
}

bool numeric_callback_errors() {
    using lmx::runtime::MathErrorCode;
    lmx::runtime::LaminaVM vm(0, nullptr);
    const auto run = [&](const std::string& source, std::ostringstream& diagnostics) {
        lmx::Compiler compiler;
        lmx::CompileResult result;
        if (!compiler.compile_source(source, "callback_error.lm", result)) return false;
        lmx::runtime::CodeModuleObj module(std::move(result.binary));
        return vm.run(&module, &diagnostics) != 0;
    };
    const std::string source = R"lm(import std.integrate

func sample(value num) -> num {
    let values array<num> = [value]
    values[4]
}
)lm";
    const auto& error = vm.last_error();
    std::ostringstream direct;
    if (!run(source + "sample(0)\n", direct) || !error ||
        error->code != MathErrorCode::IndexOutOfBounds ||
        !direct.str().contains("callback_error.lm:5:5: IndexOutOfRangeError: ")) return false;
    const auto message = error->message;
    std::ostringstream callback;
    if (!run(source + "integrate.adaptive(sample, 0, 1, 0.001, 0.001, 20, 30)\n", callback) ||
        !error || error->code != MathErrorCode::CallbackFailure ||
        error->cause != lmx::runtime::RuntimeErrorType::IndexOutOfRange ||
        error->message != message || !error->location || error->location->line != 5 ||
        error->location->column != 5 || !callback.str().contains(
            "callback_error.lm:5:5: CallbackFailure: callback: IndexOutOfRangeError: " + message))
        return false;

    // A three-panel step rounds 1/3 before the integrand rejects its second sample.
    std::ostringstream parse;
    return run(R"lm(import std.cas
import std.integrate
func sample(value num) -> num {
    if value == 0 { return 1 }
    cas.parse("1+")
}
integrate.trapezoid(sample, 0, 1, 3, 15)
)lm", parse) && error && error->code == MathErrorCode::ParseError &&
        error->location && error->location->line == 5 &&
        error->offset == 2 && error->numeric_status != 0;
}

bool native_allocation_failures() {
    lmx::Compiler compiler;
    lmx::CompileResult result;
    if (!compiler.compile_source(
            "static \"liblamina\"\n"
            "func produce(value num) -> num = \"lmx_printf\"\n"
            "func probe(f func(num) -> num, value num) -> bool = \"lmx_printf\"\n"
            "if not probe(produce, 1/2) { raise(\"native allocation failure contract changed\") }\n",
            "native_allocation_failures.lm", result))
        return false;
    lmx::runtime::CodeModuleObj module(std::move(result.binary));
    module.native_funcs[0].addr = reinterpret_cast<const void*>(&native_produce);
    module.native_funcs[1].addr = reinterpret_cast<const void*>(&native_allocation_probe);
    lmx::runtime::LaminaVM vm(0, nullptr);
    const auto status = vm.run(&module);
    native_result = lmx::runtime::Value{};
    return status == 0;
}

bool native_unit_arguments_ok = true;
int native_unit_calls = 0;

LmInt native_unit_integer(LmInt value) {
    ++native_unit_calls;
    native_unit_arguments_ok = native_unit_arguments_ok && value == 2;
    return value + 1;
}

double native_unit_real(double value) {
    ++native_unit_calls;
    native_unit_arguments_ok = native_unit_arguments_ok && value == 1.5;
    return value + 1.0;
}

LmValue* native_unit_fraction(const LmValue* value) {
    using namespace lmx::runtime;
    ++native_unit_calls;
    const auto& argument = *reinterpret_cast<const Value*>(value);
    native_unit_arguments_ok = native_unit_arguments_ok &&
        condition_value(numeric_binary(Opcode::ICmpEq, argument, Value(1, 2)));
    return reinterpret_cast<LmValue*>(new Value(argument));
}

LmInt native_unit_invoke(const LmValue* callable, const LmValue* value, const LmValue* expected) {
    using namespace lmx::runtime;
    const auto result = lmx::runtime::LaminaVM::current()->invoke(
        *reinterpret_cast<const Value*>(callable),
        std::span(reinterpret_cast<const Value*>(value), 1));
    return result && condition_value(numeric_binary(Opcode::ICmpEq,
        *result, *reinterpret_cast<const Value*>(expected)));
}

bool native_callable_units() {
    using namespace lmx::runtime;
    lmx::Compiler compiler;
    lmx::CompileResult result;
    if (!compiler.compile_source(
            "static \"liblamina\"\n"
            "func integer_unit(value int<km>) -> int<cm> = \"lmx_printf\"\n"
            "func real_unit(value real<km>) -> real<cm> = \"lmx_printf\"\n"
            "func fraction_unit(value frac<km>) -> frac<cm> = \"lmx_printf\"\n"
            "func invoke_unit(f func(frac<km>) -> frac<cm>, value frac<km>, expected frac<cm>) -> int = \"lmx_printf\"\n"
            "let integer_callable func(int<km>) -> int<cm> = integer_unit\n"
            "let real_callable func(real<km>) -> real<cm> = real_unit\n"
            "let fraction_callable func(frac<km>) -> frac<cm> = fraction_unit\n"
            "if integer_unit(2000<m>) != 3<cm> { raise(\"direct integer unit changed\") }\n"
            "if integer_callable(2000<m>) != 3<cm> { raise(\"integer callable unit changed\") }\n"
            "if real_unit(1500<m>) != 2.5<cm> { raise(\"direct real unit changed\") }\n"
            "if real_callable(1500<m>) != 2.5<cm> { raise(\"real callable unit changed\") }\n"
            "if fraction_unit(500<m>) != (1<cm>/2) { raise(\"direct frac unit changed\") }\n"
            "if fraction_callable(500<m>) != (1<cm>/2) { raise(\"frac callable unit changed\") }\n"
            "if invoke_unit(fraction_callable, 500<m>, (1<cm>/2)) != 1 { raise(\"invoke unit changed\") }\n",
            "native_callable_units.lm", result))
        return false;
    CodeModuleObj module(std::move(result.binary));
    module.native_funcs[0].addr = reinterpret_cast<const void*>(&native_unit_integer);
    module.native_funcs[1].addr = reinterpret_cast<const void*>(&native_unit_real);
    module.native_funcs[2].addr = reinterpret_cast<const void*>(&native_unit_fraction);
    module.native_funcs[3].addr = reinterpret_cast<const void*>(&native_unit_invoke);
    native_unit_arguments_ok = true;
    native_unit_calls = 0;
    lmx::runtime::LaminaVM vm(0, nullptr);
    return vm.run(&module) == 0 && native_unit_arguments_ok && native_unit_calls == 7;
}

bool native_printf_contracts() {
    if constexpr (sizeof(long double) == sizeof(double) &&
                  std::numeric_limits<long double>::digits == std::numeric_limits<double>::digits)
        return true;
    lmx::Compiler compiler;
    lmx::CompileResult result;
    if (!compiler.compile_source(
            "import std\n"
            "static \"liblamina\"\n"
            "func probe(f func(num) -> num, value num, expected int) -> int = \"lmx_printf\"\n"
            "func formatted(value num) -> num { std.printf(\"%Lf\", value) }\n"
            "if probe(formatted, 1, 3) != 1 { raise(\"unsupported long double format\") }\n",
            "native_printf_contracts.lm", result))
        return false;
    lmx::runtime::CodeModuleObj module(std::move(result.binary));
    module.native_funcs[0].addr = reinterpret_cast<const void*>(&native_probe);
    lmx::runtime::LaminaVM vm(0, nullptr);
    return vm.run(&module) == 0;
}

void write_text(const std::filesystem::path& path, const std::string& text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output << text;
}

std::vector<char> read_binary(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

bool compile_and_run_file(const std::filesystem::path& path, bool is_main) {
    auto* state = lmx_newState();
    const auto path_text = path.string();
    auto* module = lmx_doFile(state, path_text.c_str(), is_main);
    char program[] = "pipeline-test";
    char* argv[] = {program};
    auto* vm = module ? lmx_newLaminaVM(state, 1, argv) : nullptr;
    const bool ok = module && vm && lmx_vmRunModule(state, vm, module) == 0;
    lmx_deleteState(state);
    return ok;
}

bool compilation_fails(const std::filesystem::path& path) {
    auto* state = lmx_newState();
    const auto path_text = path.string();
    const bool failed = lmx_doFile(state, path_text.c_str(), false) == nullptr;
    lmx_deleteState(state);
    return failed;
}

} // namespace

int main() {
    namespace fs = std::filesystem;

    // The standalone source entry point must use the same complete pipeline.
    {
        auto* state = lmx_newState();
        auto* module = lmx_doString(state, "let value = 1 + 2\n", "pipeline_source.lm");
        char program[] = "pipeline-test";
        char* argv[] = {program};
        auto* vm = module ? lmx_newLaminaVM(state, 1, argv) : nullptr;
        CHECK(module != nullptr);
        CHECK(vm != nullptr);
        CHECK(module && vm && lmx_vmRunModule(state, vm, module) == 0);
        lmx_deleteState(state);
    }

    const auto root = fs::current_path() / "compilation_pipeline_fixture";
    std::error_code error;
    fs::remove_all(root, error);
    fs::create_directories(root);
    CHECK(unique_array_write());
    CHECK(old_bytecode_rejected());
    CHECK(mismatched_builtin_rejected());
    CHECK(exact_number_constants());
    CHECK(symbol_bindings());
    CHECK(branch_statement_values());
    CHECK(numeric_binding_contracts());
    CHECK(native_callable_contracts());
    CHECK(numeric_callback_errors());
    CHECK(native_allocation_failures());
    CHECK(native_callable_units());
    CHECK(native_printf_contracts());

    for (const auto* source : {
             "type Legacy<T> = Legacy(T)\n",
             "let x = match true { true => 1, false => 2 }\n",
             "let x = Option.Some(1)\n", "let x = Result.Ok(1)\n",
             "func identity(x Option<int>) -> int { 1 }\n",
             "func identity(x Result<int, text>) -> int { 1 }\n",
             "let (a, b) = 1\n", "let (a, b) = (1, 2, 3)\n",
             "let (a, b, c) = (1, 2)\n", "let (a, a) = (1, 2)\n",
             "let (x, I) = (1, 2)\n", "func I() -> num { 0 }\n",
             "func f(I num) -> num { I^2 }\n", "unit I\n",
             "static \"liblamina\"\nfunc I(x num) -> num = \"lmx_printf\"\n",
             "static \"liblamina\"\nfunc f(I num) -> num = \"lmx_printf\"\n",
             "import std.math as I\n", "use std.math.{pi as I}\n",
             "use std.math.{I, pi as I}\n", "use std.math.{I}\nlet I = 0\n",
             "func f(x int, x text) -> int { 1 }\n",
             "static \"liblamina\"\nfunc f(x int, x int) -> int = \"lmx_printf\"\n",
             "use std.math.{pi as raise}\n", "let tick = 3\nunit tick\n",
             "import std.math as m\nimport std.math as m\n",
             "import std.math as m\nfunc m() -> num { 2 }\n",
             "use std.math.{pi as p}\nstatic \"liblamina\"\nfunc p() -> num = \"lmx_printf\"\n",
             "func f(x num) -> num { sym x\nx^2 }\n",
             "func f(x num) -> num { let (x, _) = (2, 3)\nx }\n",
             "func f(x num) -> num { use std.math.{pi as x}\nx }\n",
             "let x = 3\nsym x\n", "sym x\nlet x = 3\n", "sym x, x\n", "sym x\nsym x\n",
             "var x = 1\nlet x = 2\n", "const x = 1\nvar x = 2\n",
             "let f = 1\nfunc f() -> num { 2 }\n", "func f() -> num { 2 }\nlet f = 1\n",
             "use std.math.{pi}\nsym pi\n", "sym pi\nuse std.math.{pi}\n",
             "use std.math.{pi as p}\nlet p = 17\n", "let p = 17\nuse std.math.{pi as p}\n",
             "use std.math.{pi as p}\nlet (_, p) = (1, 2)\n",
             "use std.math.{sin as f}\nfunc f(x num) -> num { x + 1 }\n",
             "use std.math.{pi as p, e as p}\n", "import std.math as m\nsym m\n",
             "let m = 3\nimport std.math as m\n", "import std.math as m\nuse std.math.{e as m}\n",
             "func f() -> num { use std.math.{pi as p}\np }\nlet outside = p\n",
             "{ use std.math.{pi as p}\nlet inside = p }\nlet outside = p\n",
             "loop 1 { import std.math as m }\nlet outside = m.pi\n",
             "while true { use std.math.{pi as p}\nbreak }\nlet outside = p\n",
             "while\n", "while \"not a condition\" { break }\n",
             "while 1 { break }\n", "while true { break }\ncontinue\n", "while {}\n",
             "let invalid = +true\n", "let invalid = +(1 < 2)\n",
             "let invalid = 2 \\ 3\n", "let invalid = 2 .+ 3\n",
             "func bad(m matrix<num>, v vector<num>) -> vector<num> { m .* v }\n",
             "func bad(m matrix<num>) -> matrix<num> { m / 2 }\n",
             "func bad(m matrix<num>) -> matrix<num> { m \\ 2 }\n",
             "func bad(m matrix<num>) -> matrix<num> { m .+ 1<m> }\n",
             "let (a, b) = (1, true)\nlet bad text = b\n",
             "let (a, b) = (1, 2)\na = 3\n",
             "let x text = null\n", "let x text? = 1\n",
             "func wrong(x int?) -> int { if x == null { x + 1 } else { x } }\n",
             "func leaked(x int?) -> int { if x != null { x + 1 }\nx + 1 }\n",
             "func bad(x (int, int)?) -> int { let (a, b) = x\na + b }\n",
             "print(1, sep=42)\n", "print(1, end=null)\n",
             "print(1, sep=\",\", sep=\";\")\n", "print(1, unknown=\"!\")\n",
             "print(1, end=\"\", 2)\n", "sin(0)\n",
             "func f(x int) -> int { x }\nf(x=1, x=2)\n",
             "func f(x int) -> int { x }\nf(y=1)\n",
             "func f(x int) -> int { x }\nf(1, x=2)\n"}) {
        lmx::Compiler compiler;
        lmx::CompileResult result;
        if (compiler.compile_source(source, "invalid_binding.lm", result)) {
            std::cerr << "unexpectedly accepted: " << source;
            ++failures;
        }
    }

    const std::vector<std::string> readonly_writes = {
        "let values = [1]\nvalues[0] = 2\n",
        "func change(values array<int>) { values[0] = 2 }\n",
        "func change(value int) { value = 2 }\n",
        "var pair = ([1], 2)\npair.1[0] = 2\n",
        "func values() -> array<int> { [1] }\nvalues()[0] = 2\n",
        "[1][0] = 2\n",
        "import std\nstd.math.pi = 3\n",
        "import std\nstd.math.e = 2\n",
        "import std\nstd.math.phi = 1\n"
    };
    for (std::size_t i = 0; i < readonly_writes.size(); ++i) {
        const auto path = root / ("readonly_" + std::to_string(i) + ".lm");
        write_text(path, readonly_writes[i]);
        CHECK(compilation_fails(path));
    }
    std::string too_many_locals;
    for (std::size_t i = 0; i < 257; ++i)
        too_many_locals += "let value" + std::to_string(i) + " = 0\n";
    write_text(root / "local_overflow.lm", too_many_locals);
    CHECK(compilation_fails(root / "local_overflow.lm"));

    std::string too_deep = "var values = " + std::string(256, '[') +
                           "1" + std::string(256, ']') + "\nvalues";
    for (std::size_t i = 0; i < 256; ++i) too_deep += "[0]";
    too_deep += " = 2\n";
    write_text(root / "path_overflow.lm", too_deep);
    CHECK(compilation_fails(root / "path_overflow.lm"));

    const auto c_source = root / "c.lm";
    const auto b_source = root / "b.lm";
    const auto main_source = root / "main.lm";
    const auto single_source = root / "single.lm";
    write_text(c_source, "func value() -> int { return 3 }\n");
    write_text(b_source,
               "import c\n"
               "func value() -> int { return c.value() + 1 }\n");
    write_text(main_source,
               "import b\n"
               "import b\n"
               "b.value()\n");
    write_text(single_source, "import c\nc.value()\n");

    // A non-main file must carry its own source root into runtime import loading.
    CHECK(compile_and_run_file(single_source, false));

    // Main-file compilation, nested imports, duplicate imports, and execution.
    CHECK(compile_and_run_file(main_source, true));

    std::string wide = "var _0 = 2\nlet entries = [";
    for (size_t i = 0; i < 260; ++i) wide += "_0, ";
    wide += "if true { _0 = 9\n_0 } else { 0 }]\n"
            "if entries[0] != 2 or entries[259] != 2 or entries[260] != 9 or _0 != 9 {\n"
            "    raise(\"wide array snapshot\")\n}\n";
    write_text(root / "wide.lm", wide);
    CHECK(compile_and_run_file(root / "wide.lm", false));

    write_text(root / "local_names.lm", R"lm(
import std.math as m
use std.math.{pi as p, I as imaginary}
func inner(p num) -> num {
    import c as m
    p + m.value()
}
if inner(4) != 7 or I^2 != -1 or 2I != 2*imaginary { raise("parameter or module shadow") }
{
    use std.math.{e as p}
    if p != m.e { raise("local import") }
    {
        let p = 42
        if p != 42 { raise("local variable") }
    }
    if p != m.e { raise("local import not restored") }
}
if p != m.pi { raise("outer import not restored") }
let outer = 9
{
    use c.{value as outer}
    if outer() != 3 { raise("local function alias") }
}
if outer != 9 { raise("outer value not restored") }
)lm");
    CHECK(compile_and_run_file(root / "local_names.lm", false));

    write_text(root / "units.lm", "unit tick\n");
    write_text(root / "unit_shadow.lm",
               "import c as u\n{ import units as u\nlet local = 1<u.tick>\n"
               "if (local as scalar) != 1 { raise(\"local unit\") } }\n"
               "if u.value() != 3 { raise(\"global module\") }\n");
    CHECK(compile_and_run_file(root / "unit_shadow.lm", false));
    write_text(root / "local_unit.lm",
               "{ import units as u\nlet local = 1<u.tick> }\nlet outside = 2<u.tick>\n");
    CHECK(compilation_fails(root / "local_unit.lm"));

    write_text(root / "unknown.lm", "sym x\nwhile x == 1 { raise(\"unexpected branch\") }\n");
    write_text(root / "snapshot.lm", R"lm(
use std.cas.{simplify, conditions_of, subs}
sym a
var x = simplify(a/a)
let (old, _) = (x, if true { x = 8
    x } else { 0 })
if conditions_of(old).length == 0 or x != 8 { raise("snapshot lost its domain") }
subs(old, a => 0)
)lm");
    write_text(root / "valid.lm", R"lm(
import c
var i = 0
var total = 0
while i < c.value() {
    i = i + 1
    if i == 2 { continue }
    loop 2 {
        total = total + i
        break
    }
    if i > 3 { raise("condition not reevaluated") }
}
while false { raise("entered a false loop") }
while true {
    total = total + 1
    break
}
if i != 3 or total != 5 { raise("loop control") }
var pending int? = 12
while pending != null {
    if pending + 1 != 13 { raise("while narrowing") }
    pending = null
}
)lm");
    {
        auto* state = lmx_newState();
        auto* vm = lmx_newLaminaVM(state, 0, nullptr);
        const auto& last_error = reinterpret_cast<lmx::runtime::LaminaVM*>(vm)->last_error();
        const auto run = [&](const char* file, int status) {
            auto* module = lmx_doFile(state, (root / file).string().c_str(), true);
            CHECK(module && lmx_vmRunModule(state, vm, module) == status);
        };
        run("unknown.lm", 1);
        CHECK(last_error && last_error->code == lmx::runtime::MathErrorCode::Inconclusive);
        CHECK(compile_and_run_file(single_source, true));
        CHECK(last_error && last_error->code == lmx::runtime::MathErrorCode::Inconclusive);
        run("valid.lm", 0);
        CHECK(!last_error);
        run("snapshot.lm", 1);
        CHECK(last_error && last_error->code == lmx::runtime::MathErrorCode::DomainError);
        CHECK(!lmx_doFile(state, (root / "local_unit.lm").string().c_str(), true));
        run("valid.lm", 0);
        CHECK(!last_error);
        lmx_deleteState(state);
    }
    CHECK(compile_and_run_file(root / "valid.lm", true));

    const auto project = root / "project";
    write_text(project / "modules/std/math/module.lm", "const pi num = 3\n");
    write_text(project / "modules/std/local.lm", "const wrong = 5\n");
    write_text(project / "std/math/module.lm", "const pi num = 4\n");
    write_text(project / "local.lm", "const answer = 42\n");
    write_text(project / "which.lm",
               "use std.math.{pi}\nuse std.cas.{same_structure}\nimport local\n"
               "if same_structure(pi, 3) or same_structure(pi, 4) or local.answer != 42 {\n"
               "    raise(\"wrong module root\")\n}\n");
    write_text(project / "untrusted.lm", "import std.local\n");
    const auto cwd = fs::current_path();
    for (const auto& dir : {project, project / "modules"}) {
        fs::current_path(dir);
        CHECK(compile_and_run_file(project / "which.lm", true));
        CHECK(compilation_fails(project / "untrusted.lm"));
    }
    fs::current_path(cwd);

    write_text(root / "native_runtime.lm",
               "import std.cas\n"
               "static \"liblamina\"\n"
               "func output(fmt text, ...) -> int = \"lmx_printf\"\n"
               "func exact(value frac) -> text { cas.to_text(value) }\n"
               "func broad(value num) -> text { cas.to_text(value) }\n");
    write_text(root / "native_package.lm",
               "import std.math\n"
               "import native_runtime\n");
    write_text(root / "native_routing.lm",
               "import native_package\n"
               "use std.math.{abs, evalf}\n"
               "func invoke(f func(num) -> num, value num) -> num { f(value) }\n"
               "func render(f func(num) -> text, value num) -> text { f(value) }\n"
               "let expected = 17\n"
               "let expected_power = 256\n"
               "let expected_unit_size = 1000\n"
               "let absolute = native_package.math.abs\n"
               "if absolute(-17) != expected { raise(\"native value failed\") }\n"
               "sym alias_symbol\n"
               "let rendered = native_package.native_runtime.broad(alias_symbol)\n"
               "if rendered != \"alias_symbol\" { raise(\"native alias contract changed\") }\n"
               "let exact = native_package.native_runtime.broad\n"
               "let alias = exact\n"
               "if render(alias, alias_symbol) != rendered { raise(\"native first-class contract changed\") }\n"
               "let broad = native_package.native_runtime.exact\n"
               "if broad(1/2) != exact(1/2) { raise(\"native exact alias failed\") }\n"
               "if abs(-17) != expected { raise(\"native library changed\") }\n"
               "if native_package.math.log(1) != 0 or evalf(native_package.math.log(8, 2), 30) != 3 { raise(\"native overload failed\") }\n"
               "if native_package.math.pow(2, 8) != expected_power { raise(\"native symbol changed\") }\n"
               "if invoke(absolute, -17) != expected { raise(\"native callback changed\") }\n"
               "var trace = 0\n"
               "let ordinary = ({\n"
               "trace = trace * 10 + 1\n"
               "absolute\n"
               "})({\n"
               "trace = trace * 10 + 2\n"
               "17\n"
               "})\n"
               "if ordinary != expected { raise(\"native call changed\") }\n"
               "if trace != 12 { raise(\"native call order failed\") }\n"
               "trace = 0\n"
               "let piped = ({\n"
               "trace = trace * 10 + 1\n"
               "17\n"
               "}) |> ({\n"
               "trace = trace * 10 + 2\n"
               "absolute\n"
               "})()\n"
               "if piped != expected { raise(\"native pipeline changed\") }\n"
               "if trace != 12 { raise(\"native pipeline order failed\") }\n"
               "let output = native_package.native_runtime.output\n"
               "if output(\"\") != 0 { raise(\"native printer changed\") }\n"
               "if abs(1<km> as num) != expected_unit_size { raise(\"native unit materialization failed\") }\n"
               "if (1<km> as num) != 1000 { raise(\"native unit binding failed\") }\n");
    CHECK(compile_and_run_file(root / "native_routing.lm", false));

    const auto b_cache = root / "_lm_cache" / "b.lmc";
    const auto c_cache = root / "_lm_cache" / "c.lmc";
    CHECK(fs::is_regular_file(b_cache));
    CHECK(fs::is_regular_file(c_cache));

    auto stale_cache = read_binary(c_cache);
    CHECK(stale_cache.size() >= 8);
    if (stale_cache.size() >= 8) {
        stale_cache[4] = 4;
        {
            std::ofstream output(c_cache, std::ios::binary | std::ios::trunc);
            output.write(stale_cache.data(), static_cast<std::streamsize>(stale_cache.size()));
        }
        CHECK(compile_and_run_file(single_source, false));
        CHECK(read_binary(c_cache) != stale_cache);
    }

    // An identical rebuild must keep the existing artifact instead of rewriting it.
    const auto old_time = fs::file_time_type::clock::now() - std::chrono::hours(24);
    fs::last_write_time(c_cache, old_time);
    const auto cached_time = fs::last_write_time(c_cache);
    const auto before_hit = read_binary(c_cache);
    CHECK(compile_and_run_file(single_source, false));
    CHECK(fs::last_write_time(c_cache) == cached_time);
    CHECK(read_binary(c_cache) == before_hit);

    // A changed source must invalidate and replace the dependency artifact.
    write_text(c_source, "func value() -> int { return 4 }\n");
    CHECK(compile_and_run_file(single_source, false));
    CHECK(read_binary(c_cache) != before_hit);

    // Imported parse/type failures and missing modules must propagate to the caller.
    write_text(root / "missing.lm", "import module_that_does_not_exist\n");
    write_text(root / "bad_syntax_dep.lm", "let value =\n");
    write_text(root / "syntax_root.lm", "import bad_syntax_dep\n");
    write_text(root / "bad_type_dep.lm", "let value int = \"text\"\n");
    write_text(root / "type_root.lm", "import bad_type_dep\n");
    CHECK(compilation_fails(root / "missing.lm"));
    CHECK(compilation_fails(root / "syntax_root.lm"));
    CHECK(compilation_fails(root / "type_root.lm"));

    write_text(root / "failed_import.lm",
               "import failed_dependency\n"
               "func value() -> num { failed_dependency.value() }\n"
               "if value() != 1 { raise(\"import recovery changed result\") }\n");
    for (const auto* source : {
             "static \"liblamina\"\nfunc value() = \"lmx_printf\"\n",
             "func target(input num) -> num { input }\nfunc value() -> num { target() }\n",
             "func invalid(x tensor) -> num { 1 }\n",
             "func value() -> num { missing() }\n",
             "func value() -> num { let (x, y) = 1\nx }\n",
             "func value() -> num { if missing() { 1 } else { 0 } }\n",
             "func value() -> num { if true { missing() } else { 0 } }\n",
             "let invalid int = \"text\"\n"}) {
        write_text(root / "failed_dependency.lm", source);
        lmx::Compiler compiler;
        lmx::CompileResult result;
        CHECK(!compiler.compile_file(root / "failed_import.lm", result));
        CHECK(result.binary.empty());
        CHECK(compiler.compile_source("let value = 1\n",
                                     (root / "recovered_source.lm").string(), result));
        write_text(root / "failed_dependency.lm",
                   "func value() -> num { 1 }\n");
        const bool recovered = compiler.compile_file(root / "failed_import.lm", result);
        CHECK(recovered);
        if (recovered) {
            lmx::runtime::CodeModuleObj module(std::move(result.binary));
            lmx::runtime::LaminaVM vm(0, nullptr);
            CHECK(vm.run(&module) == 0);
        }
    }

    // Cycles now fail deterministically in the compilation coordinator.
    write_text(root / "cycle_a.lm", "import cycle_b\n");
    write_text(root / "cycle_b.lm", "import cycle_a\n");
    CHECK(compilation_fails(root / "cycle_a.lm"));

    fs::remove_all(root, error);
    return failures == 0 ? 0 : 1;
}
