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
    "inflections: [(m-s), (m+s)] where Real(m) and s > 0\nmass: erf(sqrt(1/2)) where Real(m) and s > 0\nprobability: 0.68 where Real(m) and s > 0")
add_lamina_test(cas_workflows ../../examples/cas_workflows.lm)
add_lamina_test(cas_workflow_results cas_workflow_results.lm)
add_lamina_output_test(cas_algebraic_series cas_algebraic_series.lm "1")
add_lamina_output_test(cas_conditional_results cas_conditional_results.lm "1 where a != 0\n3 where a != 0\n3")
add_lamina_test(cas_general_calculus cas_general_calculus.lm)
add_lamina_error_test(cas_guarded_truth cas_guarded_truth.lm "Inconclusive")
add_lamina_error_test(cas_guarded_count cas_guarded_count.lm "Inconclusive")
add_lamina_error_test(cas_guarded_index cas_guarded_index.lm "Inconclusive")
add_lamina_error_test(cas_limit_outside_domain cas_limit_outside_domain.lm "DomainError")
add_lamina_error_test(cas_integral_outside_domain cas_integral_outside_domain.lm "DomainError")
add_lamina_output_test(cas_symbolic_ode cas_symbolic_ode.lm "ok")
foreach(module calculator_ode calculator_support)
    configure_file("../examples/${module}.lm" "calculator/${module}.lm" COPYONLY)
endforeach()
configure_file(language/calculator_families.lm calculator/calculator_families.lm COPYONLY)
add_test(NAME calculator_families COMMAND lamina "${CMAKE_CURRENT_BINARY_DIR}/calculator/calculator_families.lm")
set_tests_properties(calculator_families PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME calculator_runner COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/test_calculator_runner.py")
add_test(NAME calculator_suite COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/check_calculator_suite.py" --lamina "$<TARGET_FILE:lamina>")
add_test(NAME calculator_charts COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/check_calculator_suite.py" --lamina "$<TARGET_FILE:lamina>"
    --verify I01 I02 I03 I04 I05 I07 I09 I10 I11 I14 I15 I16 I17 I18 I20 I21 I22
    I25 I26 I27 I28 I29 I31 I33 I34 I35 I36 I37 I38 I39 I40 Q08
    O01 O02 O03 O04 O05 O06 O07 O08 O09 O10 O11 O12 O13)
set_tests_properties(calculator_suite calculator_charts PROPERTIES LABELS corpus)

add_executable(test_compilation_pipeline
    test_compilation_pipeline.cpp
    allocation_probe.cpp
    ../lmx.cpp
    ../utils/utils.cpp
    $<TARGET_OBJECTS:lamina_runtime>
    $<TARGET_OBJECTS:lamina_bridge>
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
add_executable(test_bridge_error_boundary
    test_bridge_error_boundary.cpp
    test_bridge_error_boundary_main.cpp
    test_bridge_symbolic_ode.cpp
    allocation_probe.cpp
    ../lmx.cpp
    ../utils/utils.cpp
    $<TARGET_OBJECTS:laminac>
    $<TARGET_OBJECTS:lamina_runtime>
    $<TARGET_OBJECTS:lamina_bridge>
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
    $<TARGET_OBJECTS:lamina_bridge>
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
    ../lmx.cpp
    ../utils/utils.cpp
    $<TARGET_OBJECTS:lamina_runtime>
    $<TARGET_OBJECTS:lamina_bridge>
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
    $<TARGET_OBJECTS:lamina_bridge>
    $<TARGET_OBJECTS:laminac>
)
target_link_libraries(test_retained_contracts PRIVATE dyncall_s dynload_s LMCASKernel::kernel)
set_target_properties(test_retained_contracts PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
add_test(NAME retained_contracts COMMAND test_retained_contracts)
set_tests_properties(retained_contracts PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_lamina_output_test(compiler_destructure compiler_destructure.lm "entry:7 lamina true 7\nentry:11 empty true 0\ntrue 3 1 2")
add_lamina_output_test(compiler_print compiler_print.lm [=[开始 %s {answer}

true null 18446744073709551617 1/3
1 1 (0.5, 0.5) 0.5
(["a\n", "x\"y", "a\\b"], false) null
ABCDleft / right!done
21one, two
no newline|null]=])
add_lamina_test(language_literal_payload literal_payload.lm)
add_lamina_output_test(frame_locals frame_locals.lm "66|5|9|31|local")
add_lamina_output_test(array_cow array_cow.lm "ROI|2,9,2|1,7|1,8|1,1")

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
add_lamina_output_test(numeric_result numeric_result.lm "3.0")
add_lamina_output_test(complex_runtime complex_runtime.lm "4.0,2.0|11.0,-2.0|2.0,6.0|3.0,-4.0|5.0|1|1")
add_lamina_output_test(vector_matrix_stats vector_matrix_stats.lm "3|2.0|1.0|3.7|2x3|3x2|34.9|1:2:2|2:5.0")
add_lamina_output_test(random_context random_context.lm "1|1")
add_lamina_output_test(quantity_units quantity_units.lm "1000.0|1|1.5|0.5 km*s^-1|500.0|1.0|1|1.0|4.0 s^2")
add_lamina_output_test(containers_linalg_extended containers_linalg_extended.lm "1.0,3.0|14.0|2x3,6.0|2x2,58.0,154.0|1|2,1,0,3")
add_lamina_output_test(stats_extended stats_extended.lm "2.500|1.667|1.250|1.291|1.118|2.500|1.750|3.333|1.000|4,3")
add_lamina_output_test(random_extended random_extended.lm "1,1,1:4,1|1")
add_lamina_output_test(quantity_extended quantity_extended.lm "1.500|1,1|6.0 N|3.0|1|2.0,1,1|7200.0")
add_lamina_output_test(stdlib_remaining stdlib_remaining.lm "x|1,1|5.0|8.0|5.0|3.0")
add_lamina_output_test(cas_integration cas_integration.lm "1|1|1|1|1.0|1.0,2.0|1|1|1")
add_lamina_output_test(cas_symbol_args cas_symbol_args.lm "1|1|1|1|1")
add_lamina_output_test(cas_algebra cas_algebra.lm "1|1|1|1|1|1|1|1|1|1|1|1|1")
add_lamina_output_test(cas_matrix cas_matrix.lm "1|1|1|1|1|2|1|1|1|1|1|positive_definite")
add_lamina_output_test(cas_calculus_series cas_calculus_series.lm "1|1|1|1|1|1|continuous|0.178885|0.178885|1|1|1|1|1|1|1|1|1|1|1|1|1|1,1|1,1,1|1,1|1|1|1|1|1|1")
add_lamina_output_test(cas_ode_geometry cas_ode_geometry.lm "1|1|1|1|1|1|separable|separable|linear2_const_coeff|linear2_const_coeff|1|1|1|1|1|1|1|1|1|1|1|1|1|1|1|1|1|1.5708|1|1,1,1|1")
add_lamina_output_test(lmmc_random_default lmmc_random_default.lm "1")
add_lamina_output_test(lmmc_sparse_remaining lmmc_sparse_remaining.lm "1,4.0,2.0:3.0,9.0")
add_lamina_output_test(math_scalar_distributions math_scalar_distributions.lm "3.142|0.0|3.0|3.0|0.500|0.375|0.368")
# Each failing call must reach a fresh request boundary.
function(add_math_error_test group name diagnostic)
    set(fixture "${CMAKE_CURRENT_SOURCE_DIR}/language/${group}_errors.lm")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${fixture}")
    file(READ "${fixture}" program)
    set(source "${CMAKE_CURRENT_BINARY_DIR}/errors/${name}.lm")
    file(GENERATE OUTPUT "${source}" CONTENT "${program}\n${name}()\n")
    add_test(NAME ${name}
        COMMAND ${CMAKE_COMMAND}
            "-DLAMINA=$<TARGET_FILE:lamina>"
            "-DSOURCE=${source}"
            "-DDIAGNOSTIC=${diagnostic}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/expect_error.cmake"
    )
    set_tests_properties(${name} PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
endfunction()

add_math_error_test(math interval_complex DomainError)
add_math_error_test(math log2_zero DomainError)
add_math_error_test(math log2_diff InvalidArgument)
add_math_error_test(math evalf_diff InvalidArgument)
add_math_error_test(math evalf_mode InvalidArgument)
add_math_error_test(math diff_empty_symbol InvalidArgument)
add_math_error_test(math integral_interior_pole DomainError)
add_math_error_test(math log_zero DomainError)
add_math_error_test(math gamma_zero DomainError)
add_math_error_test(math parse_domain DomainError)
add_math_error_test(math parse_parenthesis ParseError)
add_math_error_test(math matrix_product DimensionMismatch)
add_math_error_test(math callback_failure CallbackFailure)
add_math_error_test(math nonsymmetric_eig DomainError)
add_math_error_test(math vector_index IndexOutOfBounds)
add_math_error_test(math dot_size DimensionMismatch)
add_math_error_test(math matrix_index IndexOutOfBounds)
add_math_error_test(math matrix_vector_size DimensionMismatch)
add_math_error_test(math ragged_matrix DimensionMismatch)
add_math_error_test(math missing_vector InvalidArgument)
add_math_error_test(math complex_divide_zero DomainError)
add_math_error_test(math eval_real_diff InvalidArgument)

add_math_error_test(sparse sparse_unknown_count Inconclusive)
add_math_error_test(sparse sparse_invalid_sweeps InvalidArgument)
add_math_error_test(sparse sparse_wrong_rhs DimensionMismatch)
add_math_error_test(sparse sparse_zero_iterations InvalidArgument)
add_math_error_test(sparse sparse_negative_iterations InvalidArgument)
add_math_error_test(sparse sparse_iterations_overflow NumericalRange)
add_math_error_test(sparse sparse_min_iterations InvalidArgument)
add_math_error_test(sparse sparse_iterations_underflow NumericalRange)
add_math_error_test(sparse sparse_zero_restart InvalidArgument)
add_math_error_test(sparse sparse_negative_restart InvalidArgument)
add_math_error_test(sparse sparse_restart_overflow NumericalRange)
add_math_error_test(sparse sparse_zero_fill InvalidArgument)
add_math_error_test(sparse sparse_negative_fill InvalidArgument)
add_math_error_test(sparse sparse_fill_overflow NumericalRange)
add_math_error_test(sparse sparse_negative_row InvalidArgument)
add_math_error_test(sparse sparse_negative_column InvalidArgument)
add_math_error_test(sparse sparse_row_bounds InvalidArgument)
add_math_error_test(sparse sparse_column_bounds InvalidArgument)
add_math_error_test(sparse sparse_row_overflow NumericalRange)
add_math_error_test(sparse sparse_column_overflow NumericalRange)

add_math_error_test(tensor tensor_zero_dimension InvalidArgument)
add_math_error_test(tensor tensor_negative_dimension InvalidArgument)
add_math_error_test(tensor tensor_element_count InvalidArgument)
add_math_error_test(tensor tensor_reshape_count InvalidArgument)
add_math_error_test(tensor tensor_index_bounds InvalidArgument)
add_math_error_test(tensor tensor_index_count InvalidArgument)
add_math_error_test(tensor tensor_duplicate_permutation InvalidArgument)
add_math_error_test(tensor tensor_permutation_bounds InvalidArgument)
add_math_error_test(tensor tensor_duplicate_contraction InvalidArgument)
add_math_error_test(tensor tensor_contraction_bounds InvalidArgument)
add_math_error_test(tensor tensor_duplicate_reduction InvalidArgument)
add_math_error_test(tensor tensor_reduction_bounds InvalidArgument)
add_math_error_test(tensor tensor_negative_axis InvalidArgument)
add_math_error_test(tensor tensor_broadcast_mismatch InvalidArgument)
add_math_error_test(tensor tensor_empty_minimum DomainError)
add_math_error_test(tensor tensor_wrong_scalar_rank DomainError)
add_math_error_test(tensor tensor_wrong_matrix_rank DomainError)

add_math_error_test(quantity quantity_convert DimensionMismatch)
add_math_error_test(quantity quantity_subtract DimensionMismatch)
add_math_error_test(quantity quantity_divide_zero DomainError)
add_math_error_test(quantity quantity_zero_power DomainError)
add_math_error_test(quantity quantity_unknown UnboundSymbol)
add_math_error_test(quantity quantity_add DimensionMismatch)
add_math_error_test(quantity quantity_not_a_unit UnboundSymbol)

add_math_error_test(stats random_uniform InvalidArgument)
add_math_error_test(stats random_normal InvalidArgument)
add_math_error_test(stats random_exponential InvalidArgument)
add_math_error_test(stats random_integer InvalidArgument)
add_math_error_test(stats random_vector InvalidArgument)
add_math_error_test(stats random_clone_normal InvalidArgument)
add_math_error_test(stats stats_variance InvalidArgument)
add_math_error_test(stats stats_stddev InvalidArgument)
add_math_error_test(stats stats_cov_size DimensionMismatch)
add_math_error_test(stats stats_quantile_negative DomainError)
add_math_error_test(stats stats_quantile_high DomainError)
add_math_error_test(stats stats_histogram_bins InvalidArgument)
add_lamina_output_test(math_linalg_advanced math_linalg_advanced.lm "6.0|9.0|9.0|10.0|10.0|2|0.6,0.4|30.0|1.0|3.0")
add_lamina_output_test(computer_algebra_sets_match_bindings computer_algebra_sets_match_bindings.lm "1|1|13.0|1|1|1|1|1|1|1,1,1|1|1")
add_lamina_output_test(cas_analysis cas_analysis.lm "0.3333,1|0.3333,1|0.3333,1|1,1|1|1|1,1|1|1|1")
add_lamina_output_test(cas_solutions cas_solutions.lm "solve-x2m1:1|1|complete=1\nroots-x2m1:1|1|complete=1\nsolve-q:residuals=1|complete=1\nroots-q:residuals=1|complete=1\nsolve-deg5:1|1|1|1|1|complete=1\nsolve-complex:1|1|complete=1\nroots-repeated:1|complete=1\nsolve-lambert:value=1|residuals=1|complete=1\n")
add_lamina_output_test(cas_solution_sets cas_solution_sets.lm "1|1|1|1|1|1|1|1|1|1")
add_lamina_output_test(cas_serialization cas_serialization.lm "1|1|1|1|1|1|1|1")
add_lamina_output_test(math_constants_decompositions math_constants_decompositions.lm "9.80665|m*s^-2|EARTH_GRAVITY,ROOM_TEMPERATURE|0.0,1.0|2,2.0|2,3.0")
add_lamina_output_test(math_api math_api.lm "sqrt(2) = 1.414214\ndet = -14.0\nsparse cg converged=1 x[0] ~= 0.090909\nintegral x^2 = 0.333333 (ok)\nd/dx correct = 1\n")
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
add_lamina_output_test(interval_bound_order interval_bound_order.lm "unknown")
add_lamina_output_test(interval_reversed interval_reversed.lm "0,0")
add_lamina_output_test(callback_quadrature callback_quadrature.lm "0.333333|ok")
add_lamina_output_test(lmmc_special_fft lmmc_special_fft.lm "24.000|0.000|1.000,0.000|1.000,2.000,3.000,4.000")
add_lamina_output_test(lmmc_linalg_decomp lmmc_linalg_decomp.lm "0.100,0.600|0.100,0.600|4.000,3.000|2.000,3.000|2x2,0.500")
add_lamina_output_test(lmmc_sparse_itersolve lmmc_sparse_itersolve.lm "0.091,0.636|0.091,0.636|1,0.091,0.636|1,1.000,2.000|1,1,0.500,0.707")
add_lamina_output_test(lmmc_tensor_interpolate lmmc_tensor_interpolate.lm "36|4x2:8|8|6|2.200")
add_lamina_output_test(lmmc_callback_algorithms lmmc_callback_algorithms.lm "1.4150|1.4142|2.71828|1.0|3.0000|0.0")
add_lamina_output_test(lmmc_stats_random lmmc_stats_random.lm "120|120|20|1,1,1,1,1|1,1,1,1,1")
add_lamina_output_test(computer_algebra_assumptions_solve computer_algebra_assumptions_solve.lm "U|P|U|1|2,1|1")
add_lamina_output_test(computer_algebra_algebra_matrix computer_algebra_algebra_matrix.lm "1|1|1|")
add_lamina_output_test(cas_ode_complex cas_ode_complex.lm "1|1|1")
add_lamina_output_test(cas_geometry cas_geometry.lm "1,1|1|1,1,1|1|1")

add_lamina_output_test(function_overload function_overload.lm "1,2")
add_lamina_error_test(function_overload_ambiguous function_overload_ambiguous.lm "ambiguous overloaded function")
add_lamina_output_test(never_raise_value never_raise_value.lm "42")
add_lamina_error_test(raise_text raise_text.lm "RuntimeError: boom")
add_lamina_error_test(raise_math_error raise_math_error.lm "ParseError")
add_lamina_error_test(raise_redefinition raise_redefinition.lm "cannot redefine builtin `raise`")
add_lamina_output_test(cas_high_level cas_high_level.lm "1|1|1|U|LU")
add_lamina_error_test(cas_solve_relation cas_solve_relation.lm "InvalidArgument")
add_lamina_error_test(cas_diff_invalid_variable cas_diff_invalid_variable.lm "InvalidArgument")
add_lamina_error_test(cas_solve_invalid_variable cas_solve_invalid_variable.lm "InvalidArgument")
add_lamina_error_test(cas_solve_expression cas_solve_expression.lm "InvalidArgument")
add_lamina_error_test(cas_solve_inequality cas_solve_inequality.lm "InvalidArgument")
add_lamina_error_test(cas_serialization_version cas_serialization_version.lm "ParseError")
add_lamina_error_test(cas_serialization_nul cas_serialization_nul.lm "ParseError")
add_lamina_error_test(cas_diff_abs_complex cas_diff_abs_complex.lm "DomainError")
add_lamina_error_test(cas_derivative_domain cas_derivative_domain.lm "InvalidArgument: derivative: unknown calculus coordinate domain")
add_lamina_error_test(cas_real_eval_complex_binder cas_real_eval_complex_binder.lm "InvalidArgument")
add_lamina_error_test(cas_real_eval_nonreal cas_real_eval_nonreal.lm "DomainError")
add_lamina_error_test(cas_inflection_infinite cas_inflection_infinite.lm "Inconclusive")
add_lamina_error_test(cas_implicit_singular cas_implicit_singular.lm "DomainError")
add_lamina_error_test(cas_nonpolynomial cas_nonpolynomial.lm "Inconclusive")
add_lamina_error_test(cas_negative_series_order cas_negative_series_order.lm "InvalidArgument")
add_lamina_error_test(cas_residue_branch cas_residue_branch.lm "Inconclusive")
add_lamina_error_test(cas_geometry_cross_dimension cas_geometry_cross_dimension.lm "InvalidArgument")
add_lamina_error_test(cas_geometry_zero_projection cas_geometry_zero_projection.lm "DomainError")
add_lamina_error_test(cas_matrix_rank_unknown cas_matrix_rank_unknown.lm "Inconclusive")
add_lamina_error_test(cas_matrix_jordan_unknown cas_matrix_jordan_unknown.lm "Inconclusive")
add_lamina_error_test(cas_matrix_singular_inv cas_matrix_singular_inv.lm "SingularMatrix")
add_lamina_error_test(cas_matrix_singular_left cas_matrix_singular_left.lm "SingularMatrix")
add_lamina_error_test(cas_matrix_singular_right cas_matrix_singular_right.lm "SingularMatrix")
add_lamina_error_test(cas_matrix_unknown_rref cas_matrix_unknown_rref.lm "Inconclusive")
add_lamina_error_test(cas_matrix_unknown_nullspace cas_matrix_unknown_nullspace.lm "Inconclusive")
add_lamina_error_test(cas_ode_autonomous_data cas_ode_autonomous_data.lm "InvalidArgument")
add_lamina_error_test(cas_ode_names_domain cas_ode_names_domain.lm "InvalidArgument: solve_separable: unknown ODE coordinate domain")
add_lamina_error_test(cas_ode_symbols_domain cas_ode_symbols_domain.lm "InvalidArgument: classify_first_order: unknown ODE coordinate domain")
add_lamina_error_test(cas_condition_conflicting cas_condition_conflicting.lm "ConflictingRules")
add_lamina_error_test(cas_condition_unscoped cas_condition_unscoped.lm "InvalidArgument")
add_lamina_error_test(cas_condition_parity cas_condition_parity.lm "InvalidArgument")
add_lamina_error_test(cas_condition_coordinate cas_condition_coordinate.lm "InvalidArgument")
add_lamina_error_test(cas_limit_dne cas_limit_dne.lm "DomainError")
add_lamina_error_test(cas_condition_substitution cas_condition_substitution.lm "DomainError")
add_lamina_error_test(cas_z_resonance cas_z_resonance.lm "DomainError")
add_lamina_error_test(cas_z_initial_domain cas_z_initial_domain.lm "DomainError")
add_lamina_error_test(cas_z_finite_pole cas_z_finite_pole.lm "DomainError")
add_lamina_error_test(cas_infinite_enumeration cas_infinite_enumeration.lm "Inconclusive")
add_lamina_error_test(cas_conditional_enumeration cas_conditional_enumeration.lm "Inconclusive")
add_lamina_error_test(cas_high_level_raise cas_high_level_raise.lm "InvalidArgument")
add_lamina_output_test(set_operations set_operations.lm "1,1,1,1|1,1,1|1,1|1")
add_lamina_output_test(set_inference set_inference.lm "1,1,1|1,1|1")
add_lamina_output_test(set_cas_results set_cas_results.lm "1,1,1|1")
add_lamina_error_test(set_operand_type_mismatch set_operand_type_mismatch.lm "SetOperandTypeMismatch")
add_lamina_output_test(set_array_snapshots set_array_snapshots.lm "1,1,1,1")
add_lamina_error_test(set_empty_uninferred set_empty_uninferred.lm "cannot infer type arguments")
add_lamina_error_test(set_missing_closing_brace set_missing_closing_brace.lm "expected `}`")
add_lamina_output_test(compiler_syntax_precedence compiler_syntax_precedence.lm "ok,ok,ok,ok,ok,ok,ok,ok,ok,ok,ok,ok,ok,ok")
add_lamina_output_test(compiler_syntax_literals compiler_syntax_literals.lm "ok,ok,ok,ok,ok,ok,ok,ok,ok,ok")
add_lamina_output_test(compiler_syntax_nullable compiler_syntax_nullable.lm "ok,ok,ok,ok,ok,ok,ok,ok,ok,ok")
add_lamina_output_test(compiler_syntax_equivalence compiler_syntax_equivalence.lm "ok,ok,ok,ok")
add_lamina_error_test(compiler_syntax_comparison_chain compiler_syntax_comparison_chain.lm "comparison chains require parentheses")
add_lamina_error_test(compiler_syntax_mixed_chain compiler_syntax_mixed_chain.lm "comparison chains require parentheses")
add_lamina_error_test(compiler_syntax_equivalence_chain compiler_syntax_equivalence_chain.lm "comparison chains require parentheses")
add_lamina_error_test(compiler_syntax_expr_type compiler_syntax_expr_type.lm "unknown type `expr`")
add_lamina_output_test(numeric_contract_edges numeric_contract_edges.lm "1|1|E,D,U|E,D,U|1|1,1|number,text")
add_lamina_output_test(scalar_num_semantics scalar_num_semantics.lm "1|1|1|1|1|1|1|1|1")
add_lamina_output_test(numeric_lowering numeric_lowering.lm "1,1,1,1,1,1,1,1|1,1,1|1,1|1,1,1,1|count>1|target>left>arg>body>1|left>target>arg>body>1|native-target>native-arg>native-body>|native-left>native-target>native-arg>native-body>|1,1,1|1,1,1|field>1|unknown|0.5")
add_lamina_output_test(native_printf native_printf.lm "2.000000,3.141593,3.000000|42,18446744073709551617|    1.25|42,42,42,42,42,42,42|0x1.0p+0|%|1,0")
add_lamina_error_test(native_printf_unknown native_printf_unknown.lm "Inconclusive")
add_lamina_output_test(scoped_conditions scoped_conditions.lm "scoped-conditions-ok")

set_property(TEST
    cas_algebra
    cas_integration
    computer_algebra_assumptions_solve
    cas_serialization
    math_scalar_distributions
    APPEND PROPERTY LABELS math-quick)

get_property(_lamina_tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${_lamina_tests} PROPERTIES TIMEOUT 0)
