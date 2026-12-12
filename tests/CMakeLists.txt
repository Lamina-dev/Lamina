function(add_lamina_test name source)
    add_test(NAME ${name} COMMAND lamina "${CMAKE_CURRENT_SOURCE_DIR}/language/${source}")
    set_tests_properties(${name} PROPERTIES
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
endfunction()

function(add_lamina_error_test name source diagnostic)
    add_test(NAME ${name}
        COMMAND ${CMAKE_COMMAND}
            "-DLAMINA=$<TARGET_FILE:lamina>"
            "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/language/${source}"
            "-DDIAGNOSTIC=${diagnostic}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/expect_error.cmake"
    )
    set_tests_properties(${name} PROPERTIES
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
endfunction()

function(add_lamina_output_test name source expected)
    add_test(NAME ${name}
        COMMAND ${CMAKE_COMMAND}
            "-DLAMINA=$<TARGET_FILE:lamina>"
            "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/language/${source}"
            "-DEXPECTED=${expected}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/expect_output.cmake"
    )
    set_tests_properties(${name} PROPERTIES
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
endfunction()

add_lamina_output_test(cas_normal ../../examples/cas_normal.lm
    "inflections: (m-s), (m+s)\nmass: erf(sqrt(1/2))\nprobability: 0.68")
add_lamina_test(cas_workflows ../../examples/cas_workflows.lm)
add_lamina_test(cas_conditional_results cas_conditional_results.lm)
add_lamina_test(cas_general_calculus cas_general_calculus.lm)
add_lamina_output_test(cas_symbolic_ode cas_symbolic_ode.lm "ok")
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME calculator_runner COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/test_calculator_runner.py")

add_executable(test_compilation_pipeline
    test_compilation_pipeline.cpp
    allocation_probe.cpp
    ../lmx.cpp
    ../utils/utils.cpp
    $<TARGET_OBJECTS:lamina_runtime>
    $<TARGET_OBJECTS:laminac>
)
target_link_libraries(test_compilation_pipeline PRIVATE dyncall_s dynload_s LMCASKernel::kernel)
add_dependencies(test_compilation_pipeline lamina_shared)
set_target_properties(test_compilation_pipeline PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
add_test(NAME compilation_pipeline COMMAND test_compilation_pipeline)
set_tests_properties(compilation_pipeline PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")


find_package(Threads REQUIRED)
# Keep the bridge and its runtime in the executable so allocation ownership does
# not cross liblamina. Reuse the production source list rather than a second one.
get_target_property(_lmx_boundary_sources lamina_shared SOURCES)
get_target_property(_lmx_boundary_source_dir lamina_shared SOURCE_DIR)
list(FILTER _lmx_boundary_sources INCLUDE REGEX "^bridge/.*\\.cpp$")
list(TRANSFORM _lmx_boundary_sources PREPEND "${_lmx_boundary_source_dir}/")
add_executable(test_bridge_error_boundary
    test_bridge_error_boundary.cpp
    test_bridge_error_boundary_main.cpp
    test_bridge_symbolic_ode.cpp
    allocation_probe.cpp
    ../lmx.cpp
    ../utils/utils.cpp
    ${_lmx_boundary_sources}
    $<TARGET_OBJECTS:laminac>
    $<TARGET_OBJECTS:lamina_runtime>
)
target_link_libraries(test_bridge_error_boundary PRIVATE
    dyncall_s
    dynload_s
    LMCASKernel::kernel
    Threads::Threads
)
add_dependencies(test_bridge_error_boundary lamina_shared)
target_include_directories(test_bridge_error_boundary
    PRIVATE "${CMAKE_SOURCE_DIR}"
)
set_target_properties(test_bridge_error_boundary PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
add_test(NAME bridge_error_boundary COMMAND test_bridge_error_boundary)
set_tests_properties(bridge_error_boundary PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set(_lmx_boundary_tests bridge_error_boundary)
# A shared kernel frees transferred vectors in its own module, outside the
# executable's operator-delete probe. The static CI configurations cover every
# injected allocation and require zero outstanding allocations without exemptions.
get_target_property(_lmx_boundary_kernel_type lmcas_kernel TYPE)
if(_lmx_boundary_kernel_type STREQUAL "STATIC_LIBRARY")
    target_compile_definitions(test_bridge_error_boundary PRIVATE LMX_TEST_ALLOCATION_PROBES=1)
    add_test(NAME bridge_allocation_boundary COMMAND test_bridge_error_boundary --allocations)
    list(APPEND _lmx_boundary_tests bridge_allocation_boundary)
else()
    target_compile_definitions(test_bridge_error_boundary PRIVATE LMX_TEST_ALLOCATION_PROBES=0)
    message(STATUS "bridge_allocation_boundary requires LMCAS_KERNEL_BUILD_SHARED=OFF")
endif()
# Target-only builds do not run lamina's runtime-DLL copying step. Even the
# static kernel configuration retains the shared LMMP dependency.
get_filename_component(_lmx_boundary_compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
set_tests_properties(${_lmx_boundary_tests} PROPERTIES ENVIRONMENT_MODIFICATION
    "PATH=path_list_prepend:$<TARGET_FILE_DIR:lmcas_kernel>;PATH=path_list_prepend:$<TARGET_FILE_DIR:lmmc_decimal>;PATH=path_list_prepend:$<TARGET_FILE_DIR:lmmc_numeric>;PATH=path_list_prepend:$<TARGET_FILE_DIR:liblmmp>;PATH=path_list_prepend:${_lmx_boundary_compiler_dir}")

add_executable(test_runtime_values
    test_runtime_values.cpp
    allocation_probe.cpp
    ../lmx.cpp
    ../utils/utils.cpp
    $<TARGET_OBJECTS:lamina_runtime>
    $<TARGET_OBJECTS:laminac>
)
target_link_libraries(test_runtime_values PRIVATE dyncall_s dynload_s LMCASKernel::kernel)
set_target_properties(test_runtime_values PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
add_test(NAME runtime_values COMMAND test_runtime_values)

add_executable(test_native_values
    test_native_values.cpp
    allocation_probe.cpp
    ../bridge/value.cpp
    ../bridge/mathematics_error.cpp
    ../bridge/conversions.cpp
    ../lmx.cpp
    ../utils/utils.cpp
    $<TARGET_OBJECTS:lamina_runtime>
    $<TARGET_OBJECTS:laminac>
)
target_link_libraries(test_native_values PRIVATE dyncall_s dynload_s LMCASKernel::kernel)
target_include_directories(test_native_values PRIVATE "${CMAKE_SOURCE_DIR}")
set_target_properties(test_native_values PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
add_test(NAME native_values COMMAND test_native_values)

add_executable(test_retained_contracts
    test_retained_contracts.cpp
    ../lmx.cpp
    ../utils/utils.cpp
    $<TARGET_OBJECTS:lamina_runtime>
    $<TARGET_OBJECTS:laminac>
)
target_link_libraries(test_retained_contracts PRIVATE dyncall_s dynload_s LMCASKernel::kernel)
set_target_properties(test_retained_contracts PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
add_test(NAME retained_contracts COMMAND test_retained_contracts)
set_tests_properties(retained_contracts PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_lamina_test(language_adt adt.lm)
add_lamina_test(language_adt_module adt_module.lm)
add_lamina_test(language_literal_payload literal_payload.lm)
add_lamina_output_test(adt_runtime adt_runtime.lm "7 0 9 1 1 1 3")
add_lamina_output_test(frame_locals frame_locals.lm "66|5|9|31|local")
add_lamina_output_test(array_cow array_cow.lm "ROI|2,9,2|1,7|1,8|1,1")

add_lamina_error_test(adt_uninferred adt_uninferred.lm "cannot infer ADT type arguments")
add_lamina_error_test(adt_uninferred_expr adt_uninferred_expr.lm "cannot infer ADT type arguments")
add_lamina_error_test(adt_missing_pattern adt_missing_pattern.lm "MissingWildcard")
add_lamina_error_test(adt_wrong_arity adt_wrong_arity.lm "constructor pattern field count mismatch")
add_lamina_error_test(adt_wrong_type_arity adt_wrong_type_arity.lm "expects 1 argument")
add_lamina_error_test(adt_unreachable adt_unreachable.lm "UnreachablePattern")
add_lamina_error_test(adt_ordering adt_ordering.lm "binary operation cannot applied to this type")
add_lamina_error_test(adt_nullable_wrong_value adt_nullable_wrong_value.lm "constructor field type mismatch")
add_lamina_error_test(adt_null_nonnullable adt_null_nonnullable.lm "constructor field type mismatch")
add_lamina_error_test(adt_nullable_option adt_nullable_option.lm "type mismatch")
add_lamina_error_test(adt_nominal_mismatch adt_nominal_mismatch.lm "type mismatch")
add_lamina_error_test(adt_duplicate_type_parameter adt_duplicate_type_parameter.lm "duplicate type parameter")
add_lamina_error_test(adt_duplicate_constructor adt_duplicate_constructor.lm "duplicate constructor")
add_lamina_error_test(adt_unknown_field_type adt_unknown_field_type.lm "unknown field type")
add_lamina_error_test(expr_bool_promotion expr_bool_promotion.lm "type mismatch")
add_lamina_error_test(set_mixed_elements set_mixed_elements.lm "SetElementTypeMismatch")
add_lamina_output_test(expr_direct_lowering expr_direct_lowering.lm "1|1|1|1|1|1|1|1|1|1|1")
add_lamina_output_test(expr_direct_invalid_interval expr_direct_invalid_interval.lm "0,0")
add_lamina_error_test(expr_condition expr_condition.lm "Inconclusive")
add_lamina_error_test(expr_bool_logic expr_bool_logic.lm "binary operation cannot applied")
add_lamina_error_test(implicit_multiplication_spaced implicit_multiplication_spaced.lm "ComplexLiteralSpacing")
add_lamina_error_test(unexpected_uninterpreted_function unexpected_uninterpreted_function.lm "undefined var `f`")
add_lamina_output_test(lowercase_i_symbol lowercase_i_symbol.lm "1,0")
add_lamina_output_test(lowercase_i_variable lowercase_i_variable.lm "2")
add_lamina_output_test(numeric_result numeric_result.lm "3.0|DomainError|err|err")
add_lamina_output_test(complex_runtime complex_runtime.lm "4.0,2.0|11.0,-2.0|2.0,6.0|3.0,-4.0|5.0|err|1|1")
add_lamina_output_test(vector_matrix_stats vector_matrix_stats.lm "3|2.0|1.0|3.7|2x3|3x2|34.9|1:2:2|2:5.0")
add_lamina_output_test(random_context random_context.lm "1|1|err")
add_lamina_output_test(quantity_units quantity_units.lm "1000.0|1|1.5|0.5 km*s^-1|500.0|1.0|1|1.0|4.0 s^2|err|invalid")
add_lamina_output_test(containers_linalg_extended containers_linalg_extended.lm "1.0,3.0,1|14.0|1|2x3,6.0,1|2x2,58.0,154.0|1|1|1|2,1,0,3,1")
add_lamina_output_test(stats_extended stats_extended.lm "2.500|1.667|1.250|1.291|1.118|2.500|1.750|3.333|1.000|4,3|1,1,1,1,1,1")
add_lamina_output_test(random_extended random_extended.lm "1,1,1:4,1|1|1,1,1,1,1")
add_lamina_output_test(quantity_extended quantity_extended.lm "1.500|1,1|6.0 N|3.0|1,1,1,1,1,1|2.0,1,1|7200.0")
add_lamina_output_test(stdlib_remaining stdlib_remaining.lm "x|1,1|5.0|8.0|5.0|3.0|InvalidArgument")
add_lamina_output_test(cas_integration cas_integration.lm "1|1|1|1|1.0|1.0,2.0|1|1|1")
add_lamina_output_test(cas_symbol_args cas_symbol_args.lm "1|1|1|1|1|1|1|1|1")
add_lamina_output_test(cas_algebra cas_algebra.lm "1|1|1|1|1|1|1|1|1|1|1|1|1")
add_lamina_output_test(cas_matrix cas_matrix.lm "1|1|1|1|1|2|1|1|1|1|1|positive_definite")
add_lamina_output_test(cas_calculus_series cas_calculus_series.lm "1|1|1|1|1|1|continuous|0.178885|0.178885|1|1|1|1|1|1|1|1|1|1|1|1|1|1,1|1,1,1|1,1|1|1|1|1|1|1")
add_lamina_output_test(cas_ode_geometry cas_ode_geometry.lm "1|1|1|1|1|1|separable|separable|linear2_const_coeff|linear2_const_coeff|1|1|1|1|1|1|1|1|1|1|1|1|1|1|1|1|1|1.5708|1|1,1,1|1")
add_lamina_output_test(lmmc_random_default lmmc_random_default.lm "1")
add_lamina_output_test(lmmc_sparse_remaining lmmc_sparse_remaining.lm "1,4.0,2.0:3.0,9.0")
add_lamina_output_test(math_scalar_distributions math_scalar_distributions.lm "3.142|0.0|3.0|3.0|0.500|0.375|0.368|err")
add_lamina_output_test(math_errors math_errors.lm "domain:DomainError|matrix:DimensionMismatch|parse:ParseError|callback:CallbackFailure|curvature:Inconclusive|")
add_lamina_output_test(math_linalg_advanced math_linalg_advanced.lm "6.0|9.0|9.0|10.0|10.0|2|0.6,0.4|30.0|1.0|3.0")
add_lamina_output_test(computer_algebra_sets_match_bindings computer_algebra_sets_match_bindings.lm "1|1|13.0|1|1|1|1|1|1|1,1,1|1|1")
add_lamina_output_test(cas_analysis cas_analysis.lm "0.3333,1|0.3333,1|0.3333,1|1,1|1|1|1,1|1|1|1")
add_lamina_output_test(cas_solutions cas_solutions.lm "solve-x2m1:1|1|complete=1\nroots-x2m1:1|1|complete=1\nsolve-q:residuals=1|complete=1\nroots-q:residuals=1|complete=1\nsolve-neq:!InvalidArgument\nsolve-deg5:1|1|1|1|1|complete=1\nsolve-complex:1|1|complete=1\nroots-repeated:1|complete=1\nsolve-lambert:value=1|residuals=1|complete=1\n")
add_lamina_output_test(cas_solution_sets cas_solution_sets.lm "1|1|1|1|1|1|1|1|1|1|1")
add_lamina_output_test(cas_serialization cas_serialization.lm "1|1|1|1|1|1|1|1|1|1")
add_lamina_output_test(math_constants_decompositions math_constants_decompositions.lm "9.80665|m*s^-2|EARTH_GRAVITY,ROOM_TEMPERATURE|0.0,1.0|2,2.0|2,3.0")
add_lamina_output_test(math_api math_api.lm "square_root(2) = 1.414214\ndeterminant = -14.0\nsparse cg converged=1 x[0] ~= 0.090909\nintegral x^2 = 0.333333 (ok)\nd/dx correct = 1\ndomain\n")
add_lamina_output_test(core_language core_language.lm "120,25,36|1,8,3|8,6|negative,zero,positive|ok|1,1,2,32")
add_lamina_error_test(unresolved_math_modules unresolved_math_modules.lm "no module is called")
add_lamina_error_test(reserved_imaginary_variable reserved_imaginary_variable.lm "ImaginaryUnitReserved")
add_lamina_error_test(reserved_imaginary_symbol reserved_imaginary_symbol.lm "ImaginaryUnitReserved")
add_lamina_error_test(immutable_assignment immutable_assignment.lm "cannot assign to immutable var")
add_lamina_error_test(array_index_type array_index_type.lm "DomainError")
add_lamina_error_test(if_branch_type_mismatch if_branch_type_mismatch.lm "if express then and else cannot type mismatch")
add_lamina_error_test(unsupported_double_star unsupported_double_star.lm "not supported")
add_lamina_output_test(dimension_units dimension_units.lm "1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1")
add_lamina_output_test(compact_less_than compact_less_than.lm "1,0,0")
add_lamina_output_test(dimension_expr dimension_expr.lm "1|1|1|1|1|1|1|1")
add_lamina_error_test(dimension_mismatch_add dimension_mismatch_add.lm "DimensionMismatch")
add_lamina_output_test(dimension_implicit_scale dimension_implicit_scale.lm "1")
add_lamina_error_test(dimension_bad_conversion dimension_bad_conversion.lm "DimensionMismatch")
add_lamina_error_test(dimension_nonconstant_power dimension_nonconstant_power.lm "DimensionExponentMustBeConstantInteger")
add_lamina_error_test(dimension_strip_invalid dimension_strip_invalid.lm "UnitStripTypeMismatch")
add_lamina_error_test(dimension_legacy_strip dimension_legacy_strip.lm "UnitStripLegacySyntax")
add_lamina_output_test(dimension_module dimension_module.lm "1,1,1")
add_lamina_error_test(dimension_unit_redefined dimension_unit_redefined.lm "UnitRedefined")
add_lamina_error_test(dimension_unknown_unit dimension_unknown_unit.lm "UnitInvalid")
add_lamina_error_test(dimension_invalid_scale dimension_invalid_scale.lm "derived unit scale must be a positive")
add_lamina_output_test(dimension_function_arg_scale dimension_function_arg_scale.lm "1")
add_lamina_error_test(dimension_set_mismatch dimension_set_mismatch.lm "SetElementTypeMismatch")
add_lamina_output_test(dimension_strip_overflow dimension_strip_overflow.lm "1")
add_lamina_output_test(dimension_builtin_declaration dimension_builtin_declaration.lm "1,1")
add_lamina_output_test(dimension_expr_function_only dimension_expr_function_only.lm "1|1")
add_lamina_output_test(tuple_interval tuple_interval.lm "7,ok|1|2|1,1,0,1,1,1|1|1|1")
add_lamina_error_test(tuple_assignment tuple_assignment.lm "TupleAssignment")
add_lamina_error_test(tuple_index_zero tuple_index_zero.lm "TupleIndexOutOfBounds")
add_lamina_error_test(tuple_index_out_of_bounds tuple_index_out_of_bounds.lm "TupleIndexOutOfBounds")
add_lamina_error_test(tuple_type_arity tuple_type_arity.lm "TupleArityMismatch")
add_lamina_error_test(interval_arity interval_arity.lm "IntervalArityMismatch")
add_lamina_error_test(interval_bound_type interval_bound_type.lm "IntervalBoundTypeMismatch")
add_lamina_output_test(interval_bound_order interval_bound_order.lm "unknown|complex")
add_lamina_output_test(interval_reversed interval_reversed.lm "0,0")
add_lamina_output_test(callback_quadrature callback_quadrature.lm "0.333333|ok|err|alive")
add_lamina_output_test(lmmc_special_fft lmmc_special_fft.lm "24.000|0.000|1.000,0.000|1.000,2.000,3.000,4.000")
add_lamina_output_test(lmmc_linalg_decomp lmmc_linalg_decomp.lm "0.100,0.600|0.100,0.600|4.000,3.000|2.000,3.000|2x2,0.500")
add_lamina_output_test(lmmc_sparse_itersolve lmmc_sparse_itersolve.lm "0.091,0.636|0.091,0.636|1,0.091,0.636|1,1.000,2.000|1,1,0.500,0.707")
add_lamina_output_test(lmmc_tensor_interpolate lmmc_tensor_interpolate.lm "36|4x2:8|8|6|2.200")
add_lamina_output_test(lmmc_callback_algorithms lmmc_callback_algorithms.lm "1.4141|1.4142|2.71828|1.0|3.0000|0.0")
add_lamina_output_test(lmmc_stats_random lmmc_stats_random.lm "120|120|20|1,1,1,1,1|1,1,1,1,1")
add_lamina_output_test(computer_algebra_assumptions_solve computer_algebra_assumptions_solve.lm "U|P|U|1|2,1|1")
add_lamina_output_test(computer_algebra_algebra_matrix computer_algebra_algebra_matrix.lm "1|1|1|")
add_lamina_output_test(cas_ode_complex cas_ode_complex.lm "1|1|1")
add_lamina_output_test(cas_geometry cas_geometry.lm "1,1|1|1,1,1|1|1|1")

add_lamina_output_test(function_overload function_overload.lm "1,2")
add_lamina_error_test(function_overload_ambiguous function_overload_ambiguous.lm "ambiguous overloaded function")
add_lamina_output_test(never_raise_value never_raise_value.lm "42")
add_lamina_error_test(raise_text raise_text.lm "RuntimeError: boom")
add_lamina_error_test(raise_math_error raise_math_error.lm "RuntimeError: MathError")
add_lamina_error_test(raise_redefinition raise_redefinition.lm "cannot redefine builtin `raise`")
add_lamina_output_test(cas_high_level cas_high_level.lm "1|1|1|U|LU")
add_lamina_output_test(cas_raw_checked cas_raw_checked.lm "InvalidArgument")
add_lamina_error_test(cas_high_level_raise cas_high_level_raise.lm "InvalidArgument")
add_lamina_output_test(set_operations set_operations.lm "1,1,1,1|1,1,1|1,1|1")
add_lamina_output_test(set_inference set_inference.lm "1,1,1|1,1|1")
add_lamina_output_test(set_cas_results set_cas_results.lm "1,1,1|1")
add_lamina_error_test(set_operand_type_mismatch set_operand_type_mismatch.lm "SetOperandTypeMismatch")
add_lamina_output_test(set_array_snapshots set_array_snapshots.lm "1,1,1,1")
add_lamina_error_test(set_empty_uninferred set_empty_uninferred.lm "cannot infer ADT type arguments")
add_lamina_error_test(set_missing_closing_brace set_missing_closing_brace.lm "expected `}`")
add_lamina_output_test(compiler_syntax_precedence compiler_syntax_precedence.lm "ok,ok,ok,ok,ok,ok,ok,ok,ok,ok,ok,ok,ok,ok")
add_lamina_output_test(compiler_syntax_literals compiler_syntax_literals.lm "ok,ok,ok,ok,ok,ok,ok,ok,ok,ok")
add_lamina_output_test(compiler_syntax_nullable compiler_syntax_nullable.lm "ok,ok,ok,ok,ok,ok,ok,ok,ok,ok")
add_lamina_output_test(compiler_syntax_equivalence compiler_syntax_equivalence.lm "ok,ok,ok,ok")
add_lamina_error_test(compiler_syntax_comparison_chain compiler_syntax_comparison_chain.lm "comparison chains require parentheses")
add_lamina_error_test(compiler_syntax_mixed_chain compiler_syntax_mixed_chain.lm "comparison chains require parentheses")
add_lamina_error_test(compiler_syntax_equivalence_chain compiler_syntax_equivalence_chain.lm "comparison chains require parentheses")
add_lamina_error_test(compiler_syntax_expr_type compiler_syntax_expr_type.lm "type mismatch")
add_lamina_output_test(numeric_contract_edges numeric_contract_edges.lm "1|1|E,D,U|E,D,U|1|1,1|number,text|domain")
add_lamina_output_test(scalar_num_semantics scalar_num_semantics.lm "1|1|1|1|1|1|1|1|1|error|error")
add_lamina_output_test(numeric_lowering numeric_lowering.lm "1,1,1,1,1,1,1,1|1,1,1|1,1|1,1,1,1|count>1|target>left>arg>body>1|left>target>arg>body>1|native-target>native-arg>native-body>|native-left>native-target>native-arg>native-body>|1,1,1|1,1,1|field>1|unknown|0.5")
add_lamina_output_test(native_printf native_printf.lm "2.000000,3.141593,3.000000|42,18446744073709551617|    1.25|42,42,42,42,42,42,42|0x1.0p+0|%|1,0")
add_lamina_error_test(native_printf_unknown native_printf_unknown.lm "Inconclusive")
add_lamina_output_test(scoped_conditions scoped_conditions.lm "scoped-conditions-ok")

get_property(_lamina_tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${_lamina_tests} PROPERTIES TIMEOUT 0)
