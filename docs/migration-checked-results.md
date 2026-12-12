# Checked results and API migration

LMCAS computation APIs use the `LMCAS` namespace and treat `LMCAS::Result<T>` and `LMCAS::CasError` as the authoritative failure contract. Callers must inspect a result before reading `value()` and must propagate `error()` without converting every failure to `InvalidArgument`.

## Replace unchecked calls

Use the checked entry points and share a context across multi-step work:

| Previous call pattern | Checked call pattern |
| --- | --- |
| `expr->simplify()` / `expr->expand()` | `simplify(expr, context)` / `expand(expr, context)` |
| `expr->differentiate(variable)` | `differentiate(expr, variable, context)` |
| `expr->substitute(variable, value)` | `substitute(expr, variable, value, context)` |
| `AssumptionContext::simplify` | Attach assumptions to the context, then call `simplify(expr, context)` |
| `Integrator::integrate(expr, variable)` | `Integrator::integrate_checked(expr, variable, context)` |
| `Integrator::integrate_def(...)` | `Integrator::integrate_def_checked(..., context)` |
| `SymbolicExpr::integrate` / `SymbolicExpr::integral` | `Integrator::integrate_checked(*expression, variable, context)` |
| `equivalent_core(...)` | `equivalent(lhs, rhs, context, options)` |
| `numerical_integrate_numeric(...)` | `quadrature_simpson_numeric(...)` |
| `IntervalUnion::from_intervals(...)` | `IntervalUnion::from_intervals_checked(..., context)` |
| `ExprSet::set_union`, `intersection`, `difference`, `symmetric_difference` | `expr_set_union`, `expr_set_intersection`, `expr_set_difference`, `expr_set_symmetric_difference` |
| assumption mutation/query helpers | the corresponding `*_checked` member |
| calculus, matrix, geometry, ODE, and complex-analysis helpers | the corresponding `*_checked(..., context)` overload |

The convenience `ExprSet` members throw the original `CasError` from a failed
operation. The checked `expr_set_*` functions return that error through
`Result<ExprSet>`. Interval and IntervalUnion convenience methods follow the
same checked/error-preserving rule.

The unchecked `Value` compatibility methods were removed. Replace
`as_number`, `as_rational`, `as_irrational`, and `as_symbolic` with their
`*_checked` forms. Replace `vector_add`, `dot_product`, and `matrix_multiply`
with the corresponding `*_checked` methods. Propagate each `Result` error;
conversion errors retain `InvalidArgument` or `UnboundSymbol`, and shape
errors retain `DimensionMismatch`.

`BigInt::is_prime()` is replaced by `is_prime_checked()`. Inspect its
`Result<bool>` before reading the value: the machine-word path is decisive,
while a large integer with no compositeness witness returns `Inconclusive`.
Callers that require a proved prime must handle that error explicitly.

`SymbolicExpr` no longer exposes the broad `Type` enum or the deprecated
`get_type`, `get_operands`, `get_number_value`, and `get_identifier`
introspection methods. Use concrete predicates or `expr_match` for matching,
public transformations for expression traversal, `is_number` plus
`get_number` (or `evaluate_numeric`) for numeric values, and
`symbol_name(expression)` for a borrowed `optional<string_view>`. Recompile
C++ consumers after migrating these source-level API changes.

`SymbolicExpr::get_number()` returns a borrowed `const NumberValue&`.
`Rational::get_numerator()` and `get_denominator()` return borrowed
`const BigInt&` values. Keep the owning expression or Rational alive while using
these references; copy explicitly when the numeric value must outlive its owner.
`NumberValue` now includes `Binary64Approx {value, working_precision}` alongside
BigInt and Rational. Visit all three cases and use exact-only extractors for
exact algebra.

`equivalent(...)` returns `Result<Equivalence>`. Handle failure through
`error()`, then inspect `Equivalent`, `Different`, or `Unknown`.
Identity consumers accept `result.value() == Equivalence::Equivalent`;
pointwise boolean consumers call `AssumptionContext::evaluate_condition`.
Local proof-budget exhaustion is a successful Unknown result, while cancellation
and operational resource failure remain errors.

The expression-transform overloads without an explicit context create one context
at the outer boundary. Multi-step work shares an explicit context so cancellation
and cumulative step accounting cover the complete computation. Binding lists use
sequential substitution under the same budget, including cancellation checks for
an empty list.

`max_ast_nodes` bounds reference-expanded AST or output-forest size for each
checked candidate. Reusing a context preserves that allowance; `max_steps`
records cumulative work. The retired cumulative node-reservation counter and
member transform entry points have been removed.
`approximate(..., context)` applies these checks to its input and each candidate
result, including retained symbolic requests. Preserve exact power exponents;
partial approximation checks their definedness with the context's assumptions.

Integration execution takes an explicit context through
`Integrator::integrate_checked` or `integrate_def_checked`.
`SymbolicExpr::make_integral` constructs the original unevaluated obligation.
Successful checked integration returns `SymbolicExpr`, carrying either a certified
closed primitive or that obligation. This replaces the unused CAS
`ClosedFormIntegral`, `UnevaluatedIntegral`, `IntegralOutcome`, and `IntegralResult`
types; the language's numerical `std.integrate.IntegralResult` remains distinct.

Custom generators derive from `IntegrationStrategy`, implement its protected
`try_integrate_raw`, and register with `add_strategy`. The integrator certifies each
candidate's derivative against the original integrand before accepting a closed
result. Rejected table entries and recursive candidates continue fallback.
`RationalDecompositionStrategy` provides the former partial-fraction capabilities.

Real-variable families such as `abs(x)` use explicit domain facts: attach an
`AssumptionContext` containing `assume_domain_checked("x", Domain::Real)` with
`context.set_assumptions(...)`. Unresolved domain facts retain the original
integral obligation.

```cpp
LMCAS::ResourceLimits limits;
limits.max_steps = 100000;
limits.max_recursion_depth = 256;
LMCAS::ComputationContext context(limits);
LMCAS::Integrator integrator;
auto result = integrator.integrate_checked(expression, "x", context);
if (!result) {
    return handle(result.error().code,
                  result.error().operation,
                  result.error().message);
}
use(result.value());
```

`ComputationContext` is thread-confined. Create one context per operation or per request; do not share it across worker threads. A cancelled or exhausted context returns `CasErrc::Cancelled` or `CasErrc::ResourceLimit` instead of throwing.

## Consume complete numerical and transform results

All Simpson, Gaussian, and adaptive quadrature overloads now return
`Result<QuadratureEstimate>`. Read `.value().value` for the integral estimate and
`.value().estimated_error` for its absolute error estimate after checking success.
The former quadrature `ApproxReal::absolute_error` field becomes
`QuadratureEstimate::estimated_error`; numeric evaluation keeps `ApproxReal`
and its certified-bound semantics.

Lamina's three `std.cas.integrate_*` families return `(value, estimated_error)`.
Replace scalar uses with `.1` and retain `.2` where the estimate is needed.
Laplace, inverse Laplace, Fourier, inverse Fourier, Z, and convolution return
`(expression, conditions, roc)`: the expression is `.1`, and `.2`/`.3` are
expression arrays. Root, `integral_transforms`, and raw modules share this order;
unwrap raw `Result` values first. Preserve the constraints alongside projected
expressions. `evaluate_real` and `evaluate_complex` remain explicit scalar
projections.

## Error classification

Do not catch `std::exception` and relabel it as invalid input. Input validation reports `CasErrc::InvalidArgument`; domain, dimensional, unsupported, inconclusive, cancellation, resource, numeric, and invariant failures retain their specific codes. Unexpected C++ exceptions are internal failures.

The Lamina mathematical bridge preserves the error code, operation, and message through owned `LmValue` carriers. Raw Result entry points return `Result.Err(MathError)` as ordinary ADT data; high-level functions match that result and raise the original error. C boundaries classify exceptions as follows:

- `std::bad_alloc` becomes `MathErrorCode::ResourceLimit`;
- propagated `CasError` values keep their original classification;
- other standard and unknown exceptions become `MathErrorCode::InternalError`.

If constructing an error carrier cannot allocate, the boundary returns nullptr,
which the VM treats as ResourceLimit. The VM takes ownership before inspecting
an error or checking a native return constraint. Native extensions use
`lmx_valueError` for an owned failure result and preserve the distinction between
that failure carrier and an ordinary raw `Result.Err`.

## Proof obligations and lexical scope

Callers using `ProvedNonzeroResidual` must migrate to
`ProvedNonIdentityResidual`. The result propositions, pointwise obligations,
and lexical binding rules are documented in
[CAS mathematical contracts](cas-contracts.md#proof-obligations-and-lexical-scope).

## Public bridge boundary

Lamina's bridge uses LMCAS public headers rather than AST node classes or the
LMCAS `src` include directory. `symbol_name(expression)` returns an optional
borrowed `string_view` for a single symbol; `relation_op(expression)` returns an
optional relation operator. Null or nonmatching expressions return `nullopt`.
The name view must not outlive the expression or survive reassignment of its
wrapper; copy it when longer ownership is needed.

The language `solve` entry points still require an equality relation, whereas
`roots` accepts an expression interpreted as zero. Public inspection replaces
private AST casts without removing this language-level validation.

## Num and native ABI version 3

Lamina source annotations use num for exact, approximate, and symbolic scalars.
int/frac/real/complex express mathematical constraints. Native int and real
declarations additionally require concrete int64 and checked binary64
materialization. Native frac requires a concrete exact rational; native complex
requires concrete defined components and retains their exact/approximate data.
Ordinary language wrappers can return arbitrarily wide integers and exact real
expressions through a handle-carried Result.

Index, shape, and iteration-count consumers use checked concrete integer
materialization for every scalar carrier. Source unit contracts check the
coefficient in the declared unit while retaining the current display unit.
Named type parameters keep the baseline matching-domain rule; bind an element
to `num` before constructing a generic value that requires a `num` parameter.
Use `InferenceEngine::query_scalar_shape_checked` for shape-only filtering and
`query_domain_of_checked(..., Domain::Complex, ...)` for defined complex values.
Numeric evaluation applies working precision locally after evaluating children;
stored leaves preserve their bits and metadata.

The primitive `lmx_nonlinear_equations_root` ABI still returns double. Missing
or failed real extraction returns NaN, which the VM reports as
`NumericalFailure`; Result-returning entrypoints retain their typed errors.

Rebuild C extensions and recompile source modules for bytecode version 3.
Use only the installed `lmx.h` at the public C boundary. num/frac/complex and
container parameters are borrowed `const LmValue*`; their results are owned
`LmValue*`. `lmx_valueCopy` creates a retained snapshot and `lmx_valueRelease`
releases it. Successful status-returning APIs commit out parameters once;
failure leaves their previous contents unchanged.

Use `lmx_valueToInt64` and `lmx_valueToDouble` for checked concrete extraction.
Use `lmx_valueSize`, `lmx_valueAt`, `lmx_valueMatrixShape`,
`lmx_valueMatrixAt`, and `lmx_valueTableGet` for read-only container access.
Element access returns an owned snapshot. LmStatus has explicit values 0–22
and preserves mathematical, range, resource, cancellation, and callback errors.
The [bytecode reference](binary.md) records native ABI tags and recursive
numeric-contract encoding.

## Lamina bridge 命名迁移

本次迁移移除了 143 个旧 C 符号，并以 142 个当前符号替代。两个旧的多项式
GCD 名称合并到同一个当前符号，因此当前符号数少一个。
`lmx_cas_assumptions_query_periodic` 是本次新增入口，不属于重命名。旧符号未保留
兼容别名；外部 C 调用方和缓存模块必须使用当前符号。

下表给出完整的族级清单。除后续例外表列出的项目外，`<op>` 后缀保持不变：

| 原符号族 | 旧→当前 | 当前符号族/规则 |
| --- | ---: | --- |
| `lmx_computer_algebra_algebra_<op>` | 9 → 8 | `lmx_cas_<op>` |
| `lmx_computer_algebra_assumptions_<op>` | 11 → 11 | `lmx_cas_assumptions_<op>` |
| `lmx_computer_algebra_domain_<op>` | 2 → 2 | `lmx_cas_domain_<op>` |
| `lmx_computer_algebra_equation_solving_<op>` | 26 → 26 | `lmx_cas_<op>` |
| `lmx_computer_algebra_expression_<op>` | 14 → 14 | `lmx_cas_expr_<op>` |
| `lmx_computer_algebra_set_<op>` | 8 → 8 | `lmx_cas_set_<op>` |
| CAS `symbol`、`parse`、`pi`、`euler_number`、`golden_ratio` | 5 → 5 | `lmx_computer_algebra_` → `lmx_cas_` |
| `lmx_mathematics_<op>` | 28 → 28 | `lmx_math_<op>` |
| `lmx_statistics_<op>` | 40 → 40 | `lmx_stats_<op>` |

后缀发生变化或多个旧符号合并时，采用以下精确映射：

| 原 C 符号 | 当前 C 符号 |
| --- | --- |
| `lmx_computer_algebra_algebra_multivariate_greatest_common_divisor` | `lmx_cas_polynomial_gcd` |
| `lmx_computer_algebra_algebra_polynomial_greatest_common_divisor` | `lmx_cas_polynomial_gcd` |
| `lmx_computer_algebra_equation_solving_polynomial_system_full_by_names` | `lmx_cas_polynomial_system_by_names` |
| `lmx_computer_algebra_equation_solving_polynomial_system_full_by_symbols` | `lmx_cas_polynomial_system_by_symbols` |
| `lmx_computer_algebra_equation_solving_symbol` | `lmx_cas_solve_by_symbol` |
| `lmx_computer_algebra_equation_solving_with_assumptions` | `lmx_cas_solve_with_assumptions` |
| `lmx_mathematics_absolute_value` | `lmx_math_abs` |
| `lmx_mathematics_binary_exponential` | `lmx_math_exp2` |
| `lmx_mathematics_binary_logarithm` | `lmx_math_log2` |
| `lmx_mathematics_common_logarithm` | `lmx_math_log10` |
| `lmx_mathematics_cosine` | `lmx_math_cos` |
| `lmx_mathematics_euler_number` | `lmx_math_e` |
| `lmx_mathematics_exponential` | `lmx_math_exp` |
| `lmx_mathematics_golden_ratio` | `lmx_math_phi` |
| `lmx_mathematics_hypotenuse` | `lmx_math_hypot` |
| `lmx_mathematics_imaginary_unit` | `lmx_math_i` |
| `lmx_mathematics_inverse_cosine` | `lmx_math_acos` |
| `lmx_mathematics_inverse_sine` | `lmx_math_asin` |
| `lmx_mathematics_inverse_tangent` | `lmx_math_atan` |
| `lmx_mathematics_logarithm` | `lmx_math_log_base` |
| `lmx_mathematics_natural_logarithm` | `lmx_math_ln` |
| `lmx_mathematics_natural_logarithm_legacy` | `lmx_math_log` |
| `lmx_mathematics_power` | `lmx_math_pow` |
| `lmx_mathematics_sine` | `lmx_math_sin` |
| `lmx_mathematics_square_root` | `lmx_math_sqrt` |
| `lmx_mathematics_tangent` | `lmx_math_tan` |
| `lmx_statistics_binomial_cumulative_distribution` | `lmx_stats_binomial_cdf` |
| `lmx_statistics_binomial_probability_mass` | `lmx_stats_binomial_pmf` |
| `lmx_statistics_chi_squared_cumulative_distribution` | `lmx_stats_chi2_cdf` |
| `lmx_statistics_chi_squared_probability_density` | `lmx_stats_chi2_pdf` |
| `lmx_statistics_fisher_f_cumulative_distribution` | `lmx_stats_f_cdf` |
| `lmx_statistics_fisher_f_probability_density` | `lmx_stats_f_pdf` |
| `lmx_statistics_normal_cumulative_distribution` | `lmx_stats_normal_cdf` |
| `lmx_statistics_normal_probability_density` | `lmx_stats_normal_pdf` |
| `lmx_statistics_poisson_cumulative_distribution` | `lmx_stats_poisson_cdf` |
| `lmx_statistics_poisson_probability_mass` | `lmx_stats_poisson_pmf` |
| `lmx_statistics_standard_deviation` | `lmx_stats_stddev` |
| `lmx_statistics_student_t_cumulative_distribution` | `lmx_stats_t_cdf` |
| `lmx_statistics_student_t_probability_density` | `lmx_stats_t_pdf` |

`by_name`、`by_symbol` 及其复数形式继续区分文本变量和符号表达式输入。

CAS 实现按职责归入 `bridge/cas/`；原 advanced 文件中的代数、方程组、
理想和不等式操作分别归入 `algebra.cpp`、`systems.cpp`、`ideals.cpp`
和 `inequalities.cpp`。数值与统计入口位于 `bridge/math.cpp` 和
`bridge/stats.cpp`。

`std.cas`、`std.math`、`std.stats` 的语言模块路径、函数名、参数和结果类型
保持稳定，FFI 绑定与编译器内置表达式调用同步使用新符号。C ABI 以新名称为准；
外部 C 调用方和动态加载方需要更新符号并重新链接。

已编译的 `.lmc` 保存原生符号名，升级后应从源文件重新编译相关模块及其
`_lm_cache` 产物。来源于原生函数名的 `MathError.operation` 同步采用新名称，
例如 `lmx_cas_solve_by_symbol`、`lmx_stats_factorial` 和 `lmx_math_log2`；
显式操作标识（如 `math.sqrt`）及依赖库提供的诊断继续沿用各自的契约。

## Mathematical contracts

- [CAS mathematical contracts](cas-contracts.md)
- [Numeric mathematical contracts](numeric-contracts.md)

## Ownership

Bridge object parameters are borrowed for the duration of a call. Returned runtime object pointers transfer one owning reference to the VM caller. Composite results now build payloads under RAII and release ownership only after the complete `Result` object has been constructed.

## Development checks

Use the checked presets from the repository root:

```text
cmake --preset strict-debug
cmake --build --preset strict-debug --target lamina test_bridge_error_boundary test_runtime_values
ctest --preset strict-debug -R "^(bridge_error_boundary|runtime_values)$"
```

All root development presets share the Ninja tree `build/strict-debug`, with
parallelism 2. Rebuild selected targets directly during source iteration.
Linux sanitizer presets are `linux-asan-ubsan` and `linux-tsan`.
Standalone presets live in `external/LMCAS/CMakePresets.json` and
`external/LMCAS/LMMC/CMakePresets.json`; embedded libraries reuse the parent tree.
Standalone test and package commands are in the
[LMCAS README](../external/LMCAS/README.md) and
[LMMC README](../external/LMCAS/LMMC/README.md).

To check an installed SDK from the current checkout:

```sh
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cmake -S external/LMCAS -B "$work/build" -G Ninja -DCMAKE_BUILD_TYPE=Release
python3 external/LMCAS/LMMC/cmake/check_package.py \
  --project kernel --build-dir "$work/build" --work-dir "$work/package" \
  --config Release --parallel 2
```

The package check installs and relocates the SDK, then builds and runs its consumer.
