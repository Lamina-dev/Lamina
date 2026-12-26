
#include "include/lmx.h"

#include "compiler/compiler.hpp"
#include "compiler/ast/ast_printer.hpp"
#include "compiler/hir/type_checker.hpp"
#include "compiler/parser.hpp"
#include "compiler/lexer.hpp"
#include "runtime/vm.hpp"

#include <cmath>
#include <iostream>
#include <cstdlib>
#include <cstdarg>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <utility>
#include <cctype>

#include "compiler/mir/mir_printer.hpp"

LmState global_state;
#if !NDEBUG
namespace {

bool debug_dump_enabled() noexcept {
    const char* value = std::getenv("LMX_DEBUG_DUMP");
    return value && value[0] != '\0' && value[0] != '0';
}

} // namespace
#endif


extern "C" LM_API bool lmx_print(const char* data, size_t size) noexcept {
    return fwrite(data, 1, size, stdout) == size;
}

extern "C" LM_API LmInt lmx_printf(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    const int result = vprintf(fmt ? fmt : "", args);
    va_end(args);
    return result;
}


LM_API LmState* lmx_newState() {
    auto* state = global_state.n ? new (std::nothrow) LmState{} : &global_state;
    if (!state) return nullptr;
    state->n = new (std::nothrow) LmLinkedNode{};
    if (!state->n) {
        if (state != &global_state) delete state;
        return nullptr;
    }
    return state;
}
LM_API void lmx_deleteState(const LmState* state) {
    delete reinterpret_cast<lmx::runtime::LaminaVM*>(state->vm);
    auto* node = state->n;
    while (node != nullptr) {
        delete static_cast<lmx::runtime::CodeModuleObj*>(node->ptr);
        const auto last = node->last;
        delete node;
        node = last;
    }
    if (state == &global_state) global_state = {};
    else delete state;
}

static LmModule* lmx_newCodeModule(LmState* state, std::vector<uint8_t>&& binary) {
    std::unique_ptr<lmx::runtime::CodeModuleObj> module(
        new (std::nothrow) lmx::runtime::CodeModuleObj(std::move(binary)));
    if (!module) return nullptr;
    auto* node = new (std::nothrow) LmLinkedNode{module.get(), state->n};
    if (!node) return nullptr;
    state->n = node;
    return reinterpret_cast<LmModule*>(module.release());
}

void lmx_printASTFromString(LmState*, FILE *file, const char *code, const char* name) {
    lmx::Compiler compiler;
    lmx::CompileResult result;
    if (!compiler.compile_source(code, name, result, lmx::CompileStage::Semantic)) return;

    const auto ast_str = lmx::AstPrinter::print(*result.module);
    if (fwrite(ast_str.c_str(), 1, ast_str.length(), file) != ast_str.length()) {
        fprintf(stderr, "Error writing AST to file\n");
    }
}

void lmx_printASTFromFile(LmState*, FILE *file, const char *name) {
    lmx::Compiler compiler;
    lmx::CompileResult result;
    if (!compiler.compile_file(name, result, lmx::CompileStage::Semantic)) return;
    auto str = lmx::AstPrinter::print(*result.module);
    if (fwrite(str.c_str(), 1, str.length(), file) != str.length()) {
        fprintf(stderr, "Error writing AST to file\n");
    }
}

void lmx_printMIRFromString(LmState*, FILE *file, const char *code, const char *name) {
    lmx::Compiler compiler;
    lmx::CompileResult result;
    if (!compiler.compile_source(code, name, result, lmx::CompileStage::Mir)) return;
    const auto mir_str = lmx::mir::MirPrinter::print(*result.mir);

    if (fwrite(mir_str.c_str(), 1, mir_str.length(), file) != mir_str.length()) {
        fprintf(stderr, "Error writing MIR to file\n");
    }
}
void lmx_printMIRFromFile(LmState*, FILE *file, const char *name) {
    lmx::Compiler compiler;
    lmx::CompileResult result;
    if (!compiler.compile_file(name, result, lmx::CompileStage::Mir)) return;
    const auto mir_str = lmx::mir::MirPrinter::print(*result.mir);

    if (fwrite(mir_str.c_str(), 1, mir_str.length(), file) != mir_str.length()) {
        fprintf(stderr, "Error writing MIR to file\n");
    }
}

LaminaVM* lmx_newLaminaVM(LmState* state, int argc, char** argv) {
    auto* vm = new lmx::runtime::LaminaVM(argc, argv);
    if (state->vm) delete reinterpret_cast<lmx::runtime::LaminaVM*>(state->vm);
    state->vm = reinterpret_cast<LaminaVM*>(vm);
    return state->vm;
}

bool lmx_moduleToFile(LmState*, LmModule *module, const char *name) {
    const std::filesystem::path path = name;
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path.string() + lmx::file_suffix_binary, std::ios::binary | std::ios::trunc);
    const auto* mod = reinterpret_cast<lmx::runtime::CodeModuleObj*>(module);
    ofs.write(
        reinterpret_cast<const char*>(mod->raw_data.data()),
        static_cast<std::streamsize>(mod->raw_data.size())
        );
    if (!ofs) return false;
    ofs.close();
    return true;
}

LmModule *lmx_doString(LmState *state, const char *code, const char* name) {
    try {
        lmx::Compiler compiler;
        lmx::CompileResult result;
        if (!compiler.compile_source(code, name, result)) return nullptr;
        return lmx_newCodeModule(state, std::move(result.binary));
    } catch (const lmx::runtime::VmFault& fault) {
        std::cerr << fault.what() << std::endl;
        return nullptr;
    }
}
LmModule *lmx_doFile(LmState *state, const char* name, bool is_main_module) {
    try {
        lmx::Compiler compiler;
        lmx::CompileResult result;
        if (!compiler.compile_file(name, result, lmx::CompileStage::Binary,
                                   is_main_module)) return nullptr;
#if !NDEBUG
        if (debug_dump_enabled()) {
            std::cout << lmx::AstPrinter::print(*result.module) << std::endl;
        }
#endif
#if !NDEBUG
        if (debug_dump_enabled()) {
            std::cout << lmx::mir::MirPrinter::print(*result.mir) << std::endl;
        }
#endif
        return lmx_newCodeModule(state, std::move(result.binary));
    } catch (const lmx::runtime::VmFault& fault) {
        std::cerr << fault.what() << std::endl;
        return nullptr;
    }
}

int lmx_vmRunModule(LmState*, LaminaVM* vm, LmModule* module) {
    return reinterpret_cast<lmx::runtime::LaminaVM*>(vm)->run(
        reinterpret_cast<lmx::runtime::CodeModuleObj*>(module), &std::cerr);
}

void lmx_vmEval(LmState*, LaminaVM*, LmValue*, const char *code) {
    std::string c = code;
    auto tks = lmx::Lexer(c).tokenize(c);
    auto node = lmx::Parser(tks).parse_stmt();
    lmx::hir::TypeCkContext().check_stmt(node);
}
