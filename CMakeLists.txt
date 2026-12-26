cmake_minimum_required(VERSION 3.26)
project(Lamina LANGUAGES C CXX ASM)

option(BUILD_TESTING "Build tests" OFF)
option(LMX_BUILD_TESTS "Build Lamina tests" ${PROJECT_IS_TOP_LEVEL})
option(LMX_ENABLE_LTO "Enable link-time optimization" ON)
option(LMX_FAST_BUILD "Prefer faster compilation over maximum runtime optimization" OFF)
option(LMX_WARNINGS_AS_ERRORS "Treat warnings in Lamina-owned targets as errors" OFF)
option(LMX_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer for Lamina-owned targets" OFF)
option(LMX_ENABLE_TSAN "Enable ThreadSanitizer for Lamina-owned targets" OFF)
option(LMX_ENABLE_CLANG_TIDY "Run clang-tidy on Lamina-owned C++ targets" OFF)
if(LMX_ENABLE_SANITIZERS AND LMX_ENABLE_TSAN)
    message(FATAL_ERROR
        "LMX_ENABLE_SANITIZERS and LMX_ENABLE_TSAN are mutually exclusive")
endif()
if((LMX_ENABLE_SANITIZERS OR LMX_ENABLE_TSAN) AND
   NOT (CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$" AND NOT MSVC AND NOT WIN32))
    message(FATAL_ERROR
        "Lamina sanitizers require GCC or Clang on a non-Windows platform")
endif()
if(LMX_ENABLE_CLANG_TIDY)
    find_program(LMX_CLANG_TIDY_EXECUTABLE NAMES clang-tidy REQUIRED)
endif()

function(lmx_apply_quality_gates target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
        if(LMX_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra)
        if(LMX_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE -Werror)
        endif()
    endif()

    if(LMX_ENABLE_SANITIZERS OR LMX_ENABLE_TSAN)
        if(LMX_ENABLE_SANITIZERS)
            set(_lmx_sanitizer_flags
                -fsanitize=address,undefined -fno-omit-frame-pointer)
        else()
            set(_lmx_sanitizer_flags
                -fsanitize=thread -fno-omit-frame-pointer)
        endif()
        target_compile_options(${target} PRIVATE ${_lmx_sanitizer_flags}
            "$<$<CONFIG:Debug>:-O1>")
        get_target_property(target_type ${target} TYPE)
        if(target_type STREQUAL "EXECUTABLE")
            target_link_options(${target} PRIVATE ${_lmx_sanitizer_flags})
        elseif(target_type STREQUAL "SHARED_LIBRARY" OR
               target_type STREQUAL "STATIC_LIBRARY" OR
               target_type STREQUAL "OBJECT_LIBRARY")
            target_link_options(${target} PUBLIC ${_lmx_sanitizer_flags})
        endif()
    endif()
    if(LMX_ENABLE_CLANG_TIDY AND NOT target STREQUAL "liblmmp")
        set_property(TARGET ${target} PROPERTY C_CLANG_TIDY
            "${LMX_CLANG_TIDY_EXECUTABLE};--config-file=${CMAKE_SOURCE_DIR}/.clang-tidy")
        set_property(TARGET ${target} PROPERTY CXX_CLANG_TIDY
            "${LMX_CLANG_TIDY_EXECUTABLE};--config-file=${CMAKE_SOURCE_DIR}/.clang-tidy")
    endif()
endfunction()

if(BUILD_TESTING)
    enable_testing()
endif()
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
if(MSVC)
    message(FATAL_ERROR "MSVC ABI compilers (including clang-cl) are unsupported; use Windows MinGW or GNU-driver Clang")
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Git QUIET)

if(GIT_FOUND AND EXISTS "${CMAKE_SOURCE_DIR}/.git")
    add_custom_target(update_math_stack
        COMMAND "${CMAKE_COMMAND}"
            -DROOT=${CMAKE_SOURCE_DIR}
            -P ${CMAKE_SOURCE_DIR}/scripts/update_math_stack.cmake
        USES_TERMINAL
    )
endif()

function(lmx_ensure_submodule name path marker)
    if(EXISTS "${path}/${marker}")
        return()
    endif()

    if(GIT_FOUND AND EXISTS "${CMAKE_SOURCE_DIR}/.git")
        message(STATUS "Initializing ${name} submodule")
        file(RELATIVE_PATH submodule_path "${CMAKE_SOURCE_DIR}" "${path}")
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" submodule update --init --recursive -- "${submodule_path}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            RESULT_VARIABLE submodule_result
        )
        if(NOT submodule_result EQUAL 0)
            message(FATAL_ERROR "Failed to initialize ${name} submodule at ${path}")
        endif()
    endif()

    if(NOT EXISTS "${path}/${marker}")
        message(FATAL_ERROR "${name} dependency not found at ${path}. Run git submodule update --init --recursive.")
    endif()
endfunction()

set(LMX_DYNCALL_SOURCE_DIR "${CMAKE_SOURCE_DIR}/external/dyncall" CACHE PATH "Path to dyncall source tree")
set(LMX_LMCAS_SOURCE_DIR "${CMAKE_SOURCE_DIR}/external/LMCAS" CACHE PATH "Path to LMCAS source tree")

lmx_ensure_submodule(dyncall "${LMX_DYNCALL_SOURCE_DIR}" "CMakeLists.txt")
lmx_ensure_submodule(LMCAS "${LMX_LMCAS_SOURCE_DIR}" "CMakeLists.txt")
lmx_ensure_submodule(LMCAS "${LMX_LMCAS_SOURCE_DIR}/LMMC" "CMakeLists.txt")
lmx_ensure_submodule(LMMP "${LMX_LMCAS_SOURCE_DIR}/LMMC/LMMP" "CMakeLists.txt")

# dyncall's pinned CMake files need compatibility fixes for modern CMake and
# clang-cl. Apply them to a binary-tree staging copy so configuration never
# modifies the checked-out dependency.
set(LMX_DYNCALL_BUILD_SOURCE_DIR
    "${CMAKE_BINARY_DIR}/_deps/dyncall-src")
file(REMOVE_RECURSE "${LMX_DYNCALL_BUILD_SOURCE_DIR}")
file(MAKE_DIRECTORY "${LMX_DYNCALL_BUILD_SOURCE_DIR}")
file(COPY "${LMX_DYNCALL_SOURCE_DIR}/"
    DESTINATION "${LMX_DYNCALL_BUILD_SOURCE_DIR}"
    PATTERN ".git" EXCLUDE)
execute_process(
    COMMAND "${CMAKE_COMMAND}"
        "-DDYNCALL_SRC=${LMX_DYNCALL_BUILD_SOURCE_DIR}"
        -P "${CMAKE_SOURCE_DIR}/scripts/patch_dyncall.cmake"
    RESULT_VARIABLE lmx_dyncall_patch_result
)
if(NOT lmx_dyncall_patch_result EQUAL 0)
    message(FATAL_ERROR "Failed to prepare the staged dyncall source tree")
endif()
include_directories(include)
include_directories(${LMX_DYNCALL_BUILD_SOURCE_DIR})
add_subdirectory(runtime)
add_subdirectory(compiler)

option(LMX_BUILD_STATIC "Build laminac and lamina_runtime as standalone static libraries" OFF)

add_executable(lamina main.cpp)


if(NOT DEFINED DYNCALL_BUILD_TESTS)
    set(DYNCALL_BUILD_TESTS OFF CACHE BOOL "Build dyncall tests")
endif()
if(NOT DEFINED DYNCALL_BUILD_EXAMPLES)
    set(DYNCALL_BUILD_EXAMPLES OFF CACHE BOOL "Build dyncall examples")
endif()
add_subdirectory("${LMX_DYNCALL_BUILD_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/external/dyncall" EXCLUDE_FROM_ALL)
target_link_libraries(dynload_s INTERFACE ${CMAKE_DL_LIBS})



if(APPLE)
    set_target_properties(lamina PROPERTIES
        SKIP_BUILD_RPATH TRUE
        INSTALL_RPATH "@loader_path"
    )
    target_link_options(lamina PRIVATE "-Wl,-rpath,@loader_path")
elseif(UNIX)
    set_target_properties(lamina PROPERTIES
        SKIP_BUILD_RPATH TRUE
        INSTALL_RPATH "$ORIGIN"
    )
    target_link_options(lamina PRIVATE "-Wl,-rpath,$ORIGIN")
endif()

message(STATUS "Your System is '${CMAKE_SYSTEM_NAME}'")
include(cmake/Builtins.cmake)
add_library(lamina_bridge OBJECT
        bridge/builtins.cpp
        bridge/value.cpp
        bridge/conversions.cpp
        bridge/cas/expr.cpp
        bridge/computer_algebra_evaluation.cpp
        bridge/cas/sets.cpp
        bridge/cas/solve.cpp
        bridge/cas/systems.cpp
        bridge/cas/ideals.cpp
        bridge/cas/inequalities.cpp
        bridge/computer_algebra_calculus.cpp
        bridge/computer_algebra_integral_transforms.cpp
        bridge/cas/algebra.cpp
        bridge/computer_algebra_symbolic_matrix.cpp
        bridge/computer_algebra_matrix_analysis.cpp
        bridge/computer_algebra_series.cpp
        bridge/computer_algebra_complex_analysis.cpp
        bridge/computer_algebra_ordinary_differential_equations.cpp
        bridge/computer_algebra_geometry.cpp
        bridge/math.cpp
        bridge/complex_numbers.cpp
        bridge/special_functions.cpp
        bridge/units.cpp
        bridge/stats.cpp
        bridge/random_numbers.cpp
        bridge/linear_algebra_vector.cpp
        bridge/linear_algebra_matrix.cpp
        bridge/linear_algebra_decompositions.cpp
        bridge/nonlinear_equations.cpp
        bridge/ordinary_differential_equations.cpp
        bridge/optimization.cpp
        bridge/sparse_linear_algebra_storage.cpp
        bridge/sparse_linear_algebra_solvers.cpp
        bridge/tensor.cpp
        bridge/interpolation.cpp
        bridge/callback.cpp
        bridge/cas/assumptions.cpp
        bridge/quadrature.cpp
        bridge/fft.cpp
)
target_include_directories(lamina_bridge PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_definitions(lamina_bridge PRIVATE LMX_DLL LMX_BUILD)
add_library(lamina_shared SHARED
        lmx.cpp
    $<TARGET_OBJECTS:lamina_bridge>
    $<TARGET_OBJECTS:laminac>
    $<TARGET_OBJECTS:lamina_runtime>
        utils/utils.cpp
)
target_include_directories(lamina_shared PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}")
set_target_properties(lamina_shared PROPERTIES
    OUTPUT_NAME "lamina"
    PREFIX "lib"
)
target_link_libraries(lamina_shared PRIVATE
        dyncall_s
        dynload_s
)

add_subdirectory("${LMX_LMCAS_SOURCE_DIR}"
    "${CMAKE_BINARY_DIR}/external/LMCAS")
target_link_libraries(laminac PUBLIC LMCASKernel::kernel)
target_link_libraries(lamina_runtime PUBLIC LMCASKernel::kernel)
target_link_libraries(lamina_bridge PRIVATE LMCASKernel::kernel)
target_include_directories(lamina_bridge PRIVATE "${LMX_LMCAS_SOURCE_DIR}/src/semantics")
target_link_libraries(lamina_shared PRIVATE LMCASKernel::kernel)
if(APPLE)
    foreach(_lmx_dylib_target IN ITEMS
            lamina_shared lmcas_kernel lmmc_decimal lmmc_numeric liblmmp)
        set_target_properties(${_lmx_dylib_target} PROPERTIES
            MACOSX_RPATH ON
            INSTALL_NAME_DIR "@rpath"
            BUILD_WITH_INSTALL_NAME_DIR ON
        )
    endforeach()
endif()


target_compile_definitions(lamina_shared PRIVATE LMX_DLL)
target_compile_definitions(lamina_shared PRIVATE LMX_BUILD)

# Object libraries must use the same visibility as the final shared library.
set_target_properties(laminac lamina_runtime lamina_bridge lamina_shared PROPERTIES
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
set(_lmx_export_manifest "${CMAKE_CURRENT_SOURCE_DIR}/scripts/lamina.exports")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_lmx_export_manifest}")
file(STRINGS "${_lmx_export_manifest}" _lmx_exports)
if(WIN32)
    set(_lmx_export_file "${CMAKE_CURRENT_BINARY_DIR}/lamina.def")
    file(WRITE "${_lmx_export_file}" "EXPORTS\n")
    foreach(_lmx_export IN LISTS _lmx_exports)
        if(_lmx_export STREQUAL "global_state")
            file(APPEND "${_lmx_export_file}" "    ${_lmx_export} DATA\n")
        else()
            file(APPEND "${_lmx_export_file}" "    ${_lmx_export}\n")
        endif()
    endforeach()
    target_sources(lamina_shared PRIVATE "${_lmx_export_file}")
    target_link_options(lamina_shared PRIVATE "-Wl,--exclude-all-symbols")
elseif(APPLE)
    set(_lmx_export_file "${CMAKE_CURRENT_BINARY_DIR}/lamina.exports")
    file(WRITE "${_lmx_export_file}" "")
    foreach(_lmx_export IN LISTS _lmx_exports)
        file(APPEND "${_lmx_export_file}" "_${_lmx_export}\n")
    endforeach()
    target_link_options(lamina_shared PRIVATE "LINKER:-exported_symbols_list,${_lmx_export_file}")
elseif(UNIX)
    set(_lmx_export_file "${CMAKE_CURRENT_BINARY_DIR}/lamina.map")
    file(WRITE "${_lmx_export_file}" "{\n  global:\n")
    foreach(_lmx_export IN LISTS _lmx_exports)
        file(APPEND "${_lmx_export_file}" "    ${_lmx_export};\n")
    endforeach()
    file(APPEND "${_lmx_export_file}" "  local: *;\n};\n")
    target_link_options(lamina_shared PRIVATE "LINKER:--version-script,${_lmx_export_file}")
endif()
set_property(TARGET lamina_shared APPEND PROPERTY LINK_DEPENDS "${_lmx_export_file}")
set(_lmx_runtime_libraries lamina_shared)
foreach(_lmx_math_target IN ITEMS lmcas_kernel lmmc_decimal lmmc_numeric liblmmp)
    get_target_property(_lmx_math_type ${_lmx_math_target} TYPE)
    if(_lmx_math_type STREQUAL "SHARED_LIBRARY")
        list(APPEND _lmx_runtime_libraries ${_lmx_math_target})
    endif()
endforeach()

if(LMX_BUILD_STATIC)
    add_library(laminac_s STATIC $<TARGET_OBJECTS:laminac>)
    add_library(lamina_runtime_s STATIC $<TARGET_OBJECTS:lamina_runtime> $<TARGET_OBJECTS:lamina_bridge>)
    set_target_properties(laminac_s PROPERTIES OUTPUT_NAME laminac)
    set_target_properties(lamina_runtime_s PROPERTIES OUTPUT_NAME lamina_runtime)
    target_link_libraries(laminac_s PUBLIC LMCASKernel::kernel)
    target_link_libraries(lamina_runtime_s PUBLIC LMCASKernel::kernel)
endif()

set(_lmx_package_runtime lamina ${_lmx_runtime_libraries})
if(APPLE)
    set_target_properties(${_lmx_package_runtime} PROPERTIES INSTALL_RPATH "@loader_path")
elseif(UNIX)
    set_target_properties(${_lmx_package_runtime} PROPERTIES INSTALL_RPATH "$ORIGIN")
endif()
install(TARGETS ${_lmx_package_runtime}
    RUNTIME DESTINATION bin COMPONENT LaminaPackage EXCLUDE_FROM_ALL
    LIBRARY DESTINATION bin COMPONENT LaminaPackage EXCLUDE_FROM_ALL
    ARCHIVE DESTINATION lib COMPONENT LaminaPackage EXCLUDE_FROM_ALL)
if(LMX_BUILD_STATIC)
    install(TARGETS laminac_s lamina_runtime_s
        ARCHIVE DESTINATION lib COMPONENT LaminaPackage EXCLUDE_FROM_ALL)
endif()
install(FILES include/lmx.h DESTINATION include COMPONENT LaminaPackage EXCLUDE_FROM_ALL)
install(FILES "${_lmx_export_manifest}" DESTINATION share/lamina
    COMPONENT LaminaPackage EXCLUDE_FROM_ALL)
install(DIRECTORY modules/std DESTINATION modules
    COMPONENT LaminaPackage EXCLUDE_FROM_ALL
    FILES_MATCHING PATTERN "*.lm" PATTERN "_lm_cache" EXCLUDE)

# Bundle the compiler runtimes used by the selected MinGW environment.
if(WIN32)
    get_filename_component(_lmx_compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    foreach(_lmx_runtime IN ITEMS libstdc++-6.dll libgcc_s_seh-1.dll
            libgcc_s_dw2-1.dll libgcc_s_sjlj-1.dll libwinpthread-1.dll
            libquadmath-0.dll libssp-0.dll libc++.dll libunwind.dll)
        unset(_lmx_runtime_file)
        find_file(_lmx_runtime_file NAMES "${_lmx_runtime}"
            PATHS "${_lmx_compiler_dir}" NO_DEFAULT_PATH NO_CACHE)
        if(_lmx_runtime_file)
            install(FILES "${_lmx_runtime_file}" DESTINATION bin
                COMPONENT LaminaPackage EXCLUDE_FROM_ALL)
        endif()
    endforeach()
endif()

if(BUILD_TESTING AND LMX_BUILD_TESTS)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
else()
    find_package(Python3 COMPONENTS Interpreter QUIET)
endif()
if(Python3_Interpreter_FOUND)
    add_custom_target(check_lamina_package
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_lamina_package.py"
            --build-dir "${CMAKE_CURRENT_BINARY_DIR}" --config "$<CONFIG>"
        DEPENDS ${_lmx_package_runtime}
        USES_TERMINAL)
    if(LMX_BUILD_STATIC)
        add_dependencies(check_lamina_package laminac_s lamina_runtime_s)
    endif()
endif()

set_target_properties(laminac PROPERTIES POSITION_INDEPENDENT_CODE ON)


target_link_libraries(lamina PRIVATE lamina_shared)

add_custom_target(lamina_modules
    COMMAND ${CMAKE_COMMAND} "-DOUTPUT=$<TARGET_FILE_DIR:lamina_shared>/modules/std"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/PruneModules.cmake"
    COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/modules/std" "$<TARGET_FILE_DIR:lamina_shared>/modules/std"
    VERBATIM)
add_dependencies(lamina_shared lamina_modules)

if(WIN32)
    set(_lmx_dlls "")
    foreach(_lmx_runtime_target IN LISTS _lmx_runtime_libraries)
        if(NOT _lmx_runtime_target STREQUAL "lamina_shared")
            list(APPEND _lmx_dlls $<TARGET_FILE:${_lmx_runtime_target}>)
        endif()
    endforeach()
    if(_lmx_dlls)
        add_custom_target(lamina_dlls
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_lmx_dlls} $<TARGET_FILE_DIR:lamina_shared>
            VERBATIM)
        add_dependencies(lamina_shared lamina_dlls)
    endif()
endif()


if (CMAKE_BUILD_TYPE STREQUAL "Release")


# 性能剖析优化(PGO), 两阶段, 仅用于 Release:
#   1) cmake -DCMAKE_BUILD_TYPE=Release -DLMX_PGO=GENERATE   -> build -> 运行工作负载脚本
#   2) cmake -DCMAKE_BUILD_TYPE=Release -DLMX_PGO=USE        -> build
# 也可直接执行 scripts/pgo_build.sh 一步完成两阶段构建
set(LMX_PGO "OFF" CACHE STRING "Profile-Guided Optimization: OFF | GENERATE | USE")
set_property(CACHE LMX_PGO PROPERTY STRINGS OFF GENERATE USE)
set(LMX_PGO_WORKLOAD "${CMAKE_SOURCE_DIR}/examples/fib.lm" CACHE FILEPATH "Lamina 脚本, 用于采集 PGO 剖析数据")
set(LMX_PGO_DIR "${CMAKE_BINARY_DIR}/pgo")

set(LMX_PGO_COMPILE_FLAGS "")
set(LMX_PGO_LINK_FLAGS "")
if(LMX_PGO STREQUAL "GENERATE")
    message(STATUS "PGO: 阶段1 GENERATE, 工作负载 = ${LMX_PGO_WORKLOAD}")
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        set(LMX_PGO_COMPILE_FLAGS "-fprofile-generate" "-fprofile-dir=${LMX_PGO_DIR}")
        set(LMX_PGO_LINK_FLAGS   "-fprofile-generate" "-fprofile-dir=${LMX_PGO_DIR}")
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$")
        file(MAKE_DIRECTORY "${LMX_PGO_DIR}")
        set(LMX_PGO_COMPILE_FLAGS "-fprofile-instr-generate=${LMX_PGO_DIR}/default.profraw")
        set(LMX_PGO_LINK_FLAGS   "-fprofile-instr-generate=${LMX_PGO_DIR}/default.profraw")
    endif()
elseif(LMX_PGO STREQUAL "USE")
    message(STATUS "PGO: 阶段2 USE, 使用 ${LMX_PGO_DIR}")
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        set(LMX_PGO_COMPILE_FLAGS "-fprofile-use" "-fprofile-dir=${LMX_PGO_DIR}" "-Wno-missing-profile")
        set(LMX_PGO_LINK_FLAGS   "-fprofile-use" "-fprofile-dir=${LMX_PGO_DIR}")
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$")
        set(LMX_PGO_COMPILE_FLAGS "-fprofile-instr-use=${LMX_PGO_DIR}/default.profdata")
        set(LMX_PGO_LINK_FLAGS   "-fprofile-instr-use=${LMX_PGO_DIR}/default.profdata")
    endif()
endif()

function(apply_pgo target)
    if(LMX_PGO_COMPILE_FLAGS)
        target_compile_options(${target} PRIVATE ${LMX_PGO_COMPILE_FLAGS})
    endif()
    if(LMX_PGO_LINK_FLAGS)
        target_link_options(${target} PRIVATE ${LMX_PGO_LINK_FLAGS})
    endif()
endfunction()


# 各编译器对应的性能优化参数, 通过 target_compile_options 应用到所有目标
# (含 laminac / lamina_runtime 两个 OBJECT 库, 否则虚拟机与编译器得不到任何优化)
set(LMX_PERF_FLAGS "")
set(LMX_LINK_FLAGS "")
if(APPLE)
    message(STATUS "Use Apple Clang toolchain compiling")
    set(LMX_PERF_FLAGS
            -fvisibility=hidden
            -funroll-loops -fomit-frame-pointer
            -fno-math-errno
            -fdata-sections -ffunction-sections
    )
    set(LMX_LINK_FLAGS -Wl,-dead_strip)
elseif(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang") # clang-cl
    message(STATUS "Use Clang-Cl toolchain compiling")
    set(LMX_PERF_FLAGS /Oi)
    set(LMX_LINK_FLAGS /OPT:REF /OPT:ICF)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    message(STATUS "Use GNU toolchain compiling")
    set(LMX_PERF_FLAGS
            -fno-plt -fvisibility=hidden
            -funroll-loops -fomit-frame-pointer
            -fno-math-errno
            -fno-semantic-interposition
            -fpeel-loops -fsplit-loops -fpredictive-commoning
            -fipa-cp-clone -ftree-vectorize
            -fdata-sections -ffunction-sections
            -falign-loops=32 -falign-jumps=32 -falign-functions=32
            -frename-registers -fprefetch-loop-arrays
            -fipa-pta
    )
    set(LMX_LINK_FLAGS -s -Wl,--gc-sections -Wl,-O3 -Wl,--as-needed)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(STATUS "Use Clang toolchain compiling")
    set(LMX_PERF_FLAGS
            -fno-plt -fvisibility=hidden
            -funroll-loops -fomit-frame-pointer
            -fno-math-errno
            -fno-semantic-interposition
            -fdata-sections -ffunction-sections
    )
    set(LMX_LINK_FLAGS -s -Wl,--gc-sections -Wl,-O3 -Wl,--as-needed)
endif()

if(LMX_ENABLE_LTO)
    if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        list(APPEND LMX_PERF_FLAGS /GL)
        list(PREPEND LMX_LINK_FLAGS /LTCG)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        list(APPEND LMX_PERF_FLAGS -flto)
        list(PREPEND LMX_LINK_FLAGS -flto)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$")
        list(APPEND LMX_PERF_FLAGS -flto=thin)
        list(PREPEND LMX_LINK_FLAGS -flto=thin)
    endif()
endif()

if(NOT LMX_ENABLE_LTO AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    list(FILTER LMX_PERF_FLAGS EXCLUDE REGEX
        "^-f(ipa|peel|split|predictive|rename|prefetch)")
endif()

if(LMX_FAST_BUILD AND CMAKE_BUILD_TYPE STREQUAL "Release")
    if(MSVC)
        list(APPEND LMX_PERF_FLAGS /O1)
    else()
        list(APPEND LMX_PERF_FLAGS -O1)
    endif()
endif()

set(LMX_ALL_TARGETS laminac lamina_runtime lamina_bridge lamina_shared lamina)
if(LMX_BUILD_STATIC)
    list(APPEND LMX_ALL_TARGETS laminac_s lamina_runtime_s)
endif()
foreach(tgt IN ITEMS ${LMX_ALL_TARGETS})
    apply_pgo(${tgt})
    if(LMX_PERF_FLAGS)
        target_compile_options(${tgt} PRIVATE ${LMX_PERF_FLAGS})
    endif()
endforeach()
if(LMX_LINK_FLAGS)
    target_link_options(lamina_shared PRIVATE ${LMX_LINK_FLAGS})
    target_link_options(lamina PRIVATE ${LMX_LINK_FLAGS})
endif()

# dyncall 用于所有 FFI 原生调用, 应用安全优化子集
# (不启用 -ffast-math / -flto, 避免影响浮点调用约定与汇编例程)
if(APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$")
    set(LMX_DYNCALL_FLAGS
            -O3
            -funroll-loops -fomit-frame-pointer
            -fvisibility=hidden
    )
elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
    set(LMX_DYNCALL_FLAGS
            -O3
            -funroll-loops -fomit-frame-pointer
            -fno-semantic-interposition
            -fvisibility=hidden
    )
endif()
if(LMX_DYNCALL_FLAGS)
    foreach(dc_tgt IN ITEMS dyncall_s dynload_s)
        if(TARGET ${dc_tgt})
            target_compile_options(${dc_tgt} PRIVATE ${LMX_DYNCALL_FLAGS})
        endif()
    endforeach()
endif()

endif ()

if(BUILD_TESTING AND LMX_BUILD_TESTS)
    add_subdirectory(tests)
endif()

set(LMX_QUALITY_TARGETS laminac lamina_runtime lamina_bridge lamina_shared lamina
    lmcas_kernel lmmc_decimal lmmc_numeric liblmmp)
if(LMX_BUILD_STATIC)
    list(APPEND LMX_QUALITY_TARGETS laminac_s lamina_runtime_s)
endif()
if(BUILD_TESTING AND LMX_BUILD_TESTS)
    list(APPEND LMX_QUALITY_TARGETS
        test_bridge_error_boundary
        test_compilation_pipeline
        test_native_values
        test_retained_contracts
        test_runtime_values)
endif()
foreach(target IN LISTS LMX_QUALITY_TARGETS)
    lmx_apply_quality_gates(${target})
endforeach()
