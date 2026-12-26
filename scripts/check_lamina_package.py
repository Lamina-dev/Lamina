#!/usr/bin/env python3
"""Check Lamina's installed C ABI, relocated CLI and runtime dependencies."""

import argparse
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import sys
import tempfile



ROOT = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location(
    "sdk_package", ROOT / "external/LMCAS/LMMC/cmake/check_package.py")
sdk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sdk)

PROGRAM = r'''import std
import std.cas
import std.cas.assumptions as asm
import std.cas.ordinary_differential_equations as ode
use std.math.{abs, evalf, pi, sin, sqrt}

func check_conditions(domain assumptions, premises array<condition>) -> null {
    var index = 0
    loop premises.length {
        if asm.query(domain, premises[index]) != cas.Equivalent {
            raise("installed calculus has unresolved premises")
        }
        index = index + 1
    }
}

func check_calculus(domain assumptions, actual num, expected num) -> null {
    if cas.is_unevaluated(actual) { raise("installed calculus remains unevaluated") }
    check_conditions(domain, cas.conditions_of(actual))
    let proof = cas.equivalence_proof(domain, actual, expected)
    check_conditions(domain, cas.conditions_of(proof))
    if proof != cas.Equivalent { raise("installed calculus proof failed") }
}

sym x
let empty = asm.empty()
let domain = asm.with_sign(asm.with_domain(empty, "x", "Real"), "x", "Positive")
check_calculus(domain, cas.diff(domain, abs(x), "x"), 1)
check_calculus(domain, cas.diff(domain, abs(x), x), 1)
check_calculus(domain, cas.integrate(domain, 2*x, "x"), x^2)
check_calculus(domain, cas.integrate(domain, 2*x, x), x^2)
check_calculus(empty, cas.integrate(x^2, x, 0, 1), 1/3)
check_calculus(empty, cas.integrate(cas.simplify(x/x), "x", -1, 1), 2)
check_calculus(empty, cas.eval_real(empty,
    cas.parse("limit(\"real\",\"both\",x,0,integral(t,0,1,1+x*t))")), 1)

sym t
let ode_domain = asm.with_domain(empty, "t", "Real")
let y = ode.linear_initial_value(ode_domain, [1, 0], 3*t^2, t, 0, [2])
if cas.is_unevaluated(y) { raise("installed ODE initial value remains unresolved") }
let (basis, value, parameters) = ode.linear_parts(y)
if parameters.length != 0 or basis.length != 0 { raise("installed ODE initial value retains a parameter") }
check_conditions(ode_domain, cas.conditions_of(y))
if cas.subs(value, t => 2) != 10 { raise("installed ODE initial value is incorrect") }
if sin(pi) != 0 { raise("installed exact constant is incorrect") }
std.printf("%.1f", evalf(sqrt(9), 15, mode="step"))
'''


def check_prefix(prefix, build, cache, work, config, arch):
    manifest = ROOT / "scripts/lamina.exports"

    system = platform.system()
    suffix = {"Windows": ".dll", "Darwin": ".dylib"}.get(system, ".so")
    library = prefix / "bin" / ("liblamina" + suffix)
    executable = prefix / "bin" / ("lamina.exe" if system == "Windows" else "lamina")
    symbols = sdk.check_symbols(library, manifest, cache)
    closure = sdk.runtime_closure(prefix, cache, (ROOT, build, work / "original"),
                                  runtime=True, arch=arch)
    env = sdk.clean_environment(prefix, cache, runtime=True)
    env.pop("LMX_DEBUG_DUMP", None)
    cwd = work / "empty"
    cwd.mkdir()
    source = work / "consumer-source"
    source.mkdir()
    fixture = source / "math.lm"
    fixture.write_text(PROGRAM, encoding="utf-8")
    cli_output = sdk.run([executable, fixture], capture=True, env=env, cwd=cwd)
    if cli_output != "3.0":
        raise ValueError("Installed CLI std math output: " + repr(cli_output))

    c_program = r'''#include <lmx.h>
int main(int argc, char** argv) {
    if (argc != 2) return 1;
    LmValue* value = NULL;
    int64_t integer = 0;
    if (lmx_valueParseNum("9007199254740993", &value) != LM_STATUS_OK) return 4;
    if (lmx_valueToInt64(value, &integer) != LM_STATUS_OK || integer != INT64_C(9007199254740993)) return 5;
    LmValue* copy = NULL;
    if (lmx_valueCopy(value, &copy) != LM_STATUS_OK) return 6;
    lmx_valueRelease(value);
    if (lmx_valueToInt64(copy, &integer) != LM_STATUS_OK || integer != INT64_C(9007199254740993)) return 7;
    lmx_valueRelease(copy);
    LmState* state = lmx_newState();
    if (!state || state != &global_state) return 8;
    LmModule* module = lmx_doFile(state, argv[1], true);
    if (!module) { lmx_deleteState(state); return 9; }
    LaminaVM* vm = lmx_newLaminaVM(state, argc, argv);
    int result = vm ? lmx_vmRunModule(state, vm, module) : 10;
    lmx_deleteState(state);
    return result;
}
'''
    (source / "main.c").write_text(c_program, encoding="utf-8")
    cmake = '''cmake_minimum_required(VERSION 3.26)
project(LaminaInstalledConsumer LANGUAGES C CXX)
add_library(lamina SHARED IMPORTED)
set_target_properties(lamina PROPERTIES IMPORTED_LOCATION "${LAMINA_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${LAMINA_PREFIX}/include"
    INTERFACE_COMPILE_DEFINITIONS LMX_DLL)
if(WIN32)
    set_target_properties(lamina PROPERTIES IMPORTED_IMPLIB "${LAMINA_IMPLIB}")
endif()
add_executable(consumer main.c)
set_target_properties(consumer PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    BUILD_RPATH "${LAMINA_PREFIX}/bin")
foreach(config Debug Release RelWithDebInfo MinSizeRel)
    string(TOUPPER "${config}" config_upper)
    set_property(TARGET consumer PROPERTY RUNTIME_OUTPUT_DIRECTORY_${config_upper} "${CMAKE_BINARY_DIR}/bin")
endforeach()
target_compile_options(consumer PRIVATE -Wall -Wextra -Werror)
target_link_libraries(consumer PRIVATE lamina)
'''
    (source / "CMakeLists.txt").write_text(cmake, encoding="utf-8")
    consumer_build = work / "consumer-build"
    command = ["cmake", "-S", source, "-B", consumer_build,
               *sdk.configuration_arguments(cache, config),
               "-DLAMINA_PREFIX=" + prefix.as_posix(), "-DLAMINA_LIBRARY=" + library.as_posix()]
    if system == "Windows":
        imports = list((prefix / "lib").glob("*lamina.dll.a"))
        if len(imports) != 1:
            raise ValueError("Expected one installed Lamina import library")
        command.append("-DLAMINA_IMPLIB=" + imports[0].as_posix())
    sdk.run(command, cwd=cwd)
    sdk.run(["cmake", "--build", consumer_build, "--config", config, "--target", "consumer"], cwd=cwd)
    consumer = consumer_build / "bin" / ("consumer.exe" if system == "Windows" else "consumer")
    embedding_source = work / "embedding-source"
    embedding_source.mkdir()
    fixture = embedding_source / "math.lm"
    fixture.write_text(PROGRAM, encoding="utf-8")
    cwd = work / "empty-embedding"
    cwd.mkdir()
    output = sdk.run([consumer, fixture], capture=True, env=env, cwd=cwd)
    if output != "3.0":
        raise ValueError("Installed C embedding std math output: " + repr(output))
    return dict(exports=symbols, runtime_dependencies=closure,
                cli_output=cli_output, embedding_output=output,
                external_runtime_policy="Windows: bundled MinGW DLLs plus system/API-set; "
                "ELF: installed owned libraries plus system libraries; Mach-O: installed libraries plus Apple system libraries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--config", default="Release")
    parser.add_argument("--prefix", type=Path, help="Check a copy of an existing install instead of installing")
    parser.add_argument("--arch")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    build = args.build_dir.resolve()
    cache = sdk.cache_values(build)
    report = args.report or build / "lamina_package_report.json"
    result = dict(passed=False, config=args.config)
    try:
        with tempfile.TemporaryDirectory(prefix="lamina-package-") as temporary:
            work = Path(temporary).resolve()
            original = work / "original"
            if args.prefix:
                shutil.copytree(args.prefix.resolve(), original, symlinks=True)
            else:
                sdk.run(["cmake", "--install", build, "--config", args.config,
                         "--prefix", original, "--component", "LaminaPackage"])
            prefix = work / "relocated"
            original.rename(prefix)
            result.update(check_prefix(prefix, build, cache, work, args.config, args.arch))
            result["passed"] = True
    except Exception as error:
        result["error"] = str(error)
        raise
    finally:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Lamina package verification passed:", report, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
