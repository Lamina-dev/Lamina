# Numeric mathematical contracts

This reference describes the owned Decimal/Numeric SDK and its Lamina boundary.

## Scalar values and precision

- `std.math.round_result(value, precision)` rounds the final value of an exact
  expression. `std.approximate` rounds intermediate operations at the requested
  precision. For example, at 45 significant digits the exact expression
  `std.special.zeta(100)` ends in `101` after final rounding and `103` after
  stepwise evaluation. See `examples/cas_workflows.lm`.
- `num` carries scalar mathematical expressions and propositions. `int`, `frac`,
  `real`, and `complex` select scalar domains. Vectors, matrices, sets, intervals,
  tensors, and dynamic quantities retain their own types.
- Integer and decimal source literals are exact. Division and integer powers
  preserve exact results, including integers wider than `int64_t`.
- Approximate components are owned Decimal values with explicit working
  precision. `approximate(value, precision)` requires a positive integer
  precision; positional and named arguments use the same contract. p15, p100,
  and higher precisions use the same implementation and resource accounting.
  Stored approximations retain coefficient, exponent, sign, and precision
  through containers, semantic encoding, and native handles.
- Arithmetic uses exact stored values and each operation's declared rounding
  policy. A new precision request operates on the value actually supplied;
  precision metadata records the requested computation. Complex multiplication
  evaluates each two-product component with one final rounding.
- Mathematical equality and ordering concern stored values. Structural equality
  additionally observes exact/approximate category, precision, and signed zero.
  `std.cas.same_structure` exposes structural equality; `===` yields
  `Equivalent`, `Different`, or `Unknown`.
- Conditions evaluate mathematical propositions under their available premises.
  With a Boolean operand, `and` and `or` short-circuit and check the truth of
  a comparison only if reached. Two mathematical operands build a proposition.
  Closed real ordering reuses certified outward Decimal enclosures and refines
  them until the endpoints establish the sign. Symbolic uncertainty remains
  `Inconclusive`; explicit approximation compares the resulting stored Decimal.
- The mathematical constants `pi`, `e`, `I`, and `phi` retain their exact graph
  identities. Named physical constants retain their declared decimal data,
  units, and source precision.

## Bindings, units, and generic identity

- Bindings, parameters, and returns check the complete declared contract.
  Unresolved domain constraints report `Inconclusive`.
  Functions with a `null` return type publish `null` when their body falls through.
- `sym` binds an immutable mathematical symbol by name. Function references use
  the existing Symbol operation, including references to module declarations.
  Parameters and local bindings retain lexical shadowing. Closed scalar
  constants continue to use the closed MathRecord bytecode representation.
- Static unit bindings normalize the coefficient to the declared scale.
  `int<mm>` accepts `1.5<cm>` as coefficient 15; `as scalar` yields 15 and
  `as num` yields the base-unit coefficient 3/200.
- Unit conversion adjusts inferred integer constraints to rational when needed.
  Recursive container conversion follows the same declared-unit rules.
- Generic instances preserve their mathematical parameter identity through
  ordinary and erased function calls. `Box<int>` can satisfy `Box<int?>`;
  constructing `Box<num>` requires the corresponding declared element contract.
  Unit-bearing callables retain explicit unit-bearing signatures.
- Standard-library ADTs use canonical `std.<declaring.module>::Type` identities.
  The compiler assigns them from resolved standard-library roots, so imports,
  aliases, and installation relocation preserve the same identity. Other
  modules retain their source-qualified identity; builtin `Result` remains
  distinct. Native publication validates the constructor schema and generic
  arguments before retaining metadata.

## Native and C boundaries

- The C extension interface in `lmx.h` uses opaque `LmValue` handles. Arguments
  are borrowed for the call. `lmx_valueCopy` creates an independent owner that
  must be released with `lmx_valueRelease`. Owned native results transfer to the
  VM before error and return-contract checks.
- Ordinary external C `int` and `real` arguments use checked `int64_t` and
  binary64 materialization. Mathematical values and containers use the Value
  ABI. This conversion boundary leaves the internal Decimal representation
  intact. C getters preserve output arguments on failure.
- Owned `lmx_kernel_*` text parameters borrow the existing `StringObj` through
  the TextObject ABI and consume its complete byte span. Ordinary external C
  text parameters use NUL-terminated strings. TextObject results transfer their
  retained object owner.
- Native overloads retain their own `compiled_symbol`, argument ABI, and return
  contract, including aliases and first-class native callable values.
- Calls evaluate the callee and arguments before binding checks. Checked
  integer extraction accepts proved integer-valued expressions and stored
  approximations. Sign, shape, and index rules apply afterward. Machine-integer
  overflow reports `NumericalRange`; numerical algorithm failure retains its
  separate error classification.
  Array indices and loop counts require dimensionless integer values.
- `printf` integer formats accept booleans and propositions with proved truth,
  passing 1 or 0. An unresolved proposition reports `Inconclusive`.
- Text parser syntax and unknown constructor failures become `ParseError`.
  Mathematical domain failures retain `DomainError`. Checked calls preserve
  the error's operation and message.
- Versioned bytecode records mathematical values, native ABI kinds, and callable
  contracts. Source-backed caches are rebuilt after incompatible format changes.
  The installed C handle ABI remains independent of private C++ layouts.

## Containers and callbacks

- Mathematical vector, matrix, and tensor values retain immutable expression
  graphs and component precision. Their algorithms publish independently owned
  results while preserving inputs.
- Array bindings share storage until a path write. The runtime validates the
  complete path and clones shared arrays along that path; failed allocation
  preserves the original root. Integer-range guards retain the checked
  mathematical value, and scalar constants reuse their module-owned graph.
  Unique paths update without allocation.
- Callback mathematical vectors carry their declared `vector<num>` contract.
  Escaped callback values retain their value after later invocations and context
  destruction. Callback exceptions and mathematical errors cross the native
  boundary through the existing checked error channel.
- Copy and move assignment retain the declared contract and stage the active
  payload in its concrete C++ type before releasing the destination. This
  preserves a child assigned back into its owner and keeps payload lifetime
  independent of reference-count release barriers.
- Allocating C numeric outputs require initialized empty descriptors. Success
  commits an independent owner; failure preserves the caller's output. Input
  views remain borrowed for the documented operation lifetime.
- Numeric C selectors are checked through their integer representation before C++
  enum access. Undefined selectors return `LMMC_NUMERIC_INVALID_ARGUMENT`;
  undefined callback status codes return `LMMC_NUMERIC_INTERNAL_INVARIANT`.

## Matrices, sparse values, and numerical algorithms

- Symbolic matrix arithmetic treats approximate entries as their exact stored
  Decimal values. Pivot, rank, singularity, and consistency decisions use exact
  criteria. Inverse, RREF, solves, and nullspaces use exact intermediates and
  round final components once at the highest participating precision.
- Exact inputs retain exact outputs. Rounded solutions describe the stored-value
  problem; exact residual certificates are separate results. Resource exhaustion
  preserves this algorithm contract.
- `std.linalg.numeric_eigendecomposition` selects symmetric or general work
  and optional vector columns. The symmetric spectrum is ascending; general
  eigenvalues can be complex. `numeric_singular_value_decomposition` returns
  full U and Vt with the singular values in kernel order. Both decompositions
  retain the iteration count and numerical status.
- Sparse construction merges duplicate coordinates and preserves the represented
  matrix across dense conversion, arithmetic, norms, and solvers. Coordinate
  bounds and extraction overflow remain distinct errors.
- Iterative solves report their convergence state, completed iteration count,
  and residual norms. Exhausted iterations can return an unconverged result.
  Callback failures preserve their original error.
- Omitted C++ work limits use `Budget::unlimited` for numerical ODE, optimization,
  quadrature, root search, sparse iteration, and probability requests. Explicit
  limits retain each method's zero and exhaustion behavior. Lamina forwards
  caller-supplied limits; internal Newton, line-search, and tanh-sinh refinement
  limits also default to unlimited. Precision, tolerances, stagnation criteria,
  cancellation, and integer storage bounds continue to control execution.
- Optimization results report the output point and its residual or gradient
  criterion. Least-squares stationarity can certify convergence with a nonzero
  residual. These criteria are distinct from a global optimum certificate.
- Sampling retains owned random state and the distribution's domain contract.
  Invalid parameters and failed operations preserve the documented state/output
  atomicity. Descriptive statistics, distributions, interpolation, and FFT use
  the owned numerical SDK with explicit requested precision.

## Calculus and ODE

- Numerical quadrature reports its value and estimated error separately from
  working precision and arithmetic status. The estimate describes the selected
  rule's refinement. Reversing bounds changes the value's sign while preserving
  the nonnegative error estimate.
- Symbolic integration and implicit differentiation preserve conditions in
  `ExpressionResult`. Transform results retain both parameter conditions and
  convergence regions. See [CAS contracts](cas-contracts.md).
- Symbolic ODE coordinates default to the real domain. The explicit complex
  selector includes the complete complex domain and is propagated to derivative
  and primitive operations. Numerical ODE methods retain their separate
  precision, sampling-grid, local-tolerance, and failure-atomicity contracts.

## Dependencies and failures

The production dependency direction is Lamina → CAS Kernel → LMMC Numeric/
Decimal → LMMP. libmpdec 4.0.1 is an independently built test oracle.
Allocation, cancellation, and computation-budget failures propagate through the
checked interfaces; successful reuse after failure is exercised separately from
ordinary numerical correctness.
