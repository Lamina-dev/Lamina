# CAS mathematical contracts

This reference describes the owned `lmcas` SDK and its Lamina projections.

## Expressions, numbers, and results

`Expression` owns an immutable graph. Exact numeric leaves preserve arbitrary
integers and rationals; approximate leaves preserve owned Decimal values and
working precision. Source decimal literals are exact. Mathematical constants,
ordinary symbols, and registered function applications retain distinct identities.

`Outcome<T>` separates operational failure from a successful task result.
Strategy-dependent APIs use their declared optional or semantic result:
`Value`, `Conditional`, or `Unevaluated`. A conditional result contains its
expression and every premise needed to use it. An unevaluated result preserves
the complete task, operands, binding domains, and coordinates.

`Expression::shape()` returns an optional shape. A graph with unresolved or
mixed branch shapes retains that uncertainty. The consumer checks the shape
required by its operation. Scalar values, propositions, vectors, matrices, sets,
intervals, tensors, and quantities keep their mathematical distinctions.

## Stored values, precision, and proofs

Explicit approximation takes a required positive precision. Positional and
named precision arguments have the same meaning. p15, p100, and higher-precision
computations share the owned implementation and resource policy.

Arithmetic and comparison use the actual stored Decimal values. Each operation
retains its declared local rounding boundary; matrix tasks additionally expose
their exact-intermediate/final-rounding contract. Structural equality observes
representation, precision, and signed zero. Mathematical equivalence concerns
defined values and their original domains.

Proofs carry `Proven`, `Disproven`, or `Undetermined` and any required conditions.
The Lamina equivalence projection exposes `Equivalent`, `Different`, or
`Unknown`. A symbolic function call compared with itself still needs evidence
of definedness for a mathematical equality proof; structural identity is a
separate query.

Pointwise relations consume available assumptions. Exact rational arithmetic
and supported algebraic comparisons retain exact decisions. When the proof
rules leave a symbolic order unresolved, callers can retain that proposition
or explicitly request numerical approximation. Comparison of the rounded
result concerns its stored value.

Default symbols are complex scalars. Realness, finiteness, and definedness are
separate properties. Extended-real infinities have explicit graph identities;
overflow in a finite numerical computation retains its error classification.
Real/imaginary/conjugate projections preserve unresolved expressions. Complex
functions use their declared principal branches and retain signed-zero branch
information through numerical evaluation.

## Assumptions and lexical scope

Assumptions retain declared roots and derive their closure. Child scopes inherit
visible facts while binding coordinates shadow facts about the same outer
coordinate. Unrelated free-symbol facts remain available. Failed declarations
preserve the prior assumption state.

Definedness obligations participate in simplification, cancellation, zero
absorption, powers, and equivalence. A condition-dependent rewrite retains its
premises until the available assumptions establish them.

`Bounded` means range boundedness. `Finite` means pointwise finiteness; functions
with finite values can have unbounded ranges. The historical `Finite => Bounded`
inference is recorded as a defect in the migration policy.

Functional conditions retain `Condition::scope`, including the coordinate and
interval. The coordinate binds the subject; interval endpoints remain in the
enclosing scope. Continuity, differentiability, and monotonicity therefore carry
their functional domain.

Binders identify the body positions they bind. Integral bounds, limit points,
and Primitive evaluation points remain outer expressions. Substitution and
free-variable traversal use these same rules and avoid capture.

`LMCAS-ASSUMPTIONS/2` encodes ordered declared roots and complete functional
scopes. Decoding reconstructs closure from those roots. Legacy `BOUNDED` records
require explicit declared/derived provenance because their old encoding merged
the two sources of evidence.

## Ordered Piecewise graphs and sets

Piecewise cases retain source order and first-match semantics. Evaluation
visits reachable predicates and branches according to their logical guards.
Unresolved guards preserve the remaining graph, including branch shapes and
domains. Calculus checks the actual reachable boundaries and one-sided behavior.

Finite sets use structural element identity for canonical storage. Mathematical
membership and equality use their declared proof operations. Returned Lamina
arrays retain independent container state.

Intervals preserve endpoints and openness. Symbolic endpoints retain free
variables while realness or ordering is unresolved. A proved nonreal endpoint
reports a domain failure. Membership retains unresolved realness/order
obligations; proved-empty intervals still preserve their structural endpoints.

## Algebra and solving

Polynomial and multivariate operations preserve variable identities, exact
coefficients, and their computation budgets. Factorization carries its
reconstruction and completeness contract. Gröbner bases describe the generated
ideal; equivalent bases can have different terms and ordering.

Transcendental factorization preserves the original domain and factor-product
certificate. Mathematical equivalence checks reconstruction across equivalent
sum/product spellings.

Lamina `solve` consumes an equality; `roots` consumes an expression equal to
zero. Polynomial roots retain exact algebraic identities and their requested
real/complex domain. The textual indexed constructor is
`algebraic_root(variable, index, polynomial)`.

Finite solutions, parameterized families, preimages, and unresolved tasks retain
their distinct result forms. Finite projection requires the corresponding
finiteness and condition proof. Complete real trigonometric solution families
retain integer parameters; bounded numerical search reports its searched domain
and unresolved intervals.

Parametric systems and inequalities preserve parameter-degenerate branches.
An unresolved pivot or root ordering remains unresolved, while operational
failure retains its original code. Candidate residuals and solution-set
completeness are separate certificates.

`std.cas.solve_set(context, equation, variable)` returns guarded empty,
universal, finite, interval, conditional or parametric solutions. A finite
set has premises for the set and for individual roots. Use
`std.cas.equation_solving.rational_inequality_result` for guarded interval
cases and `polynomial_system_result` for components with free parameters.
Each `IntervalCase` pairs the complete region with its own premises.

## Calculus and Primitive

Derivative binders declare real or complex coordinates. Their domain determines
the applicable derivative rules. Unresolved differentiability retains the full
derivative task and its point.

Primitive represents a general local antiderivative family. Its integration
coordinate binds the body, while its evaluation point remains free. Additive
constants can depend on other parameters; differentiating a family with respect
to such a parameter preserves the unresolved normalization obligation.

Lamina `std.cas.integrate`, `implicit_differentiate`, arc length, volume of
revolution, and surface area of revolution return the existing
`conditions.ExpressionResult` through their calculus and geometry facades.
Raw calls return `Result<ExpressionResult, MathError>`. Both symbol and name
overloads preserve the full SDK condition set.

The context-first `differentiate` and `integrate` overloads accept immutable
`assumptions` and return `ExpressionResult` for either variable spelling.
Their temporary Context inherits the active precision and budget. Context-first
`equivalence_proof` uses the same facts and preserves its proof conditions.
Verification extends the original domain with returned premises before further
calculus, then classifies the proof against the original domain. The existing
context-free differentiation overloads keep their complex-domain behavior.

To build a request before evaluating it, use `std.cas.derivative` or
`std.cas.primitive` with a body, symbol, evaluation point, and coordinate
domain (`"real"` or `"complex"`). `integral` binds the symbol in its body and
keeps the lower and upper bounds free. `limit_expression` takes the approach
point, domain, and direction. These expressions can be combined and serialized.

`std.cas.evaluate_real(context, expression)` evaluates a complete exact request
and returns `ExpressionResult`; the raw overload wraps it in `Result`.
The SDK entry is `calculus::evaluate_real`. Real calculus binders keep their
local coordinate and evaluation point. Real logarithms and radicals retain
their local domain premises; repeated derivatives retain source-domain holes.
Free-parameter premises remain in `Conditional`, and a calculus obligation
anywhere in the returned graph makes the result `Unevaluated`. Explicit complex
binders report `InvalidArgument`. The numerical `evaluate_real(value, precision)`
overload and the existing principal-complex derivative paths keep their contracts.

The calculator TSV runner reports `SOLVED`, `CONDITIONAL`, `UNEVALUATED`,
`NO_SOLUTION`, or `ERROR` with the actual expression and conditions.
`--verify` adds independent diagnostics in `detail`. An unknown proof remains a
diagnostic; a counterexample or a failing subprocess makes the runner fail while
preserving any answer already printed.

Integrating `x` in the real domain yields `x^2/2` conditional on its free
evaluation point being real. Implicit differentiation of `F(x,y)=0` retains
both the curve equation and the nonzero partial derivative `F_y`. Callers retain
and satisfy these conditions when consuming the expression.
For example, rotating the constant radius `x` about the `y` coordinate over
`[0,1]` yields `pi*x^2` with the real-radius condition. The result keeps this
parameter obligation alongside the formula for callers to satisfy.

Coordinate differentials and Gram–Schmidt return the existing
`GeometryResult<T>` with their actual scalar, array, or matrix payload and all
conditions. A matrix can contain complete formal derivative nodes while other
components have been evaluated. These nodes retain their body, binding
coordinate, evaluation point, and domain; conditions remain independent of that
partial evaluation. `GeometryUnevaluated(value, premises)` retains the
partially evaluated payload and the accompanying obligations.

Polar forms use `ExpressionResult`. Analyticity returns
`(assumptions.Truth, array<conditions.Condition>)`, preserving the verdict under
its parameter premises.

`std.cas.limit` returns `raw.Limit(result)` with an `ExpressionResult`, or
`raw.DoesNotExist` for a proved failure of the limit to exist. Pass a context
first to use a parameter domain. `std.cas.series.series` and
`series_at_infinity` return the expansion, remainder scale, and premises;
`series_coefficient` requests only one coefficient. `complex_analysis.residue_result`
returns a guarded residue without requiring a truncation order.

`std.cas.calculus.inflection_points` checks concavity changes. Its ordered
coordinates can be passed directly to `std.cas.integrate(context, expression,
variable, lower, upper)`. See `examples/cas_normal.lm` for the symbolic density,
serialization of its exact integral, and final rounding.

Definite integration denotes the ordinary real improper integral. Original
domains, interior boundaries, and one-sided limits participate in its result.
Unresolved convergence or antiderivative obligations retain the original
integral and bounds. Candidate antiderivatives use exact residual certificates
on their stated domains.

Interior cuts partition the original domain into open segments. Endpoint
convergence is checked with its own one-sided limit. Reflection, reciprocal
charts, and integrand-average limits transform complete requests together with
their bounds and convergence obligations.

Rational primitives reduce compatible numerator and denominator powers with
`t=x^k`, including the regular point `x=0`. Exponential and hyperbolic rational
expressions with commensurate exact rational slopes use `t=exp(c*x)`, where
`c` is positive. Both substitutions restore the original coordinates in
premises and unresolved remainders before checking the derivative certificate.
Recursive integration tracks active normalized requests so a repeated request
returns to the remaining strategies.

Finite trigonometric products and integration-by-parts reductions retain their
exact derivative certificate. Rational, quadratic-root, and commensurate
exponential substitutions restore source coordinates and parameter-degenerate
regions before a complete result is returned.

Two-sided limits combine the two certified one-sided results. Local identity,
pointwise equality, and a limiting zero value have separate meanings when
selecting Piecewise branches or proving continuity.

Real inverse-tangent tails retain the exact signed half-pi constant and the
inverse-power terms needed by exponential limits and integral averages.

Fourier coefficients retain unresolved integral tasks and their finiteness
premises. Collected coefficient premises are output obligations, while later
coefficient computations use their original input hypotheses. Projection
assembly preserves the checked coefficients.

Laurent/asymptotic classifications retain their singularity evidence independently
of the chosen truncation. Integral and discrete transforms preserve parameter
conditions and convergence regions alongside the transformed expression.

## ODE, geometry, and matrices

Symbolic first-order ODEs and variation of parameters use real coordinates by
default. The raising and raw Lamina wrappers accept explicit `"real"` or
`"complex"` selection for the supported name/symbol overloads; native entries
receive the selector explicitly. Complex selection covers the complete complex
domain, including real-valued points. Coordinate, derivative, and Primitive
operations share that selection. Numerical ODEs retain their separate contracts.

`std.cas.ordinary_differential_equations` exposes mathematical tasks directly.
`linear_initial_value` takes descending coefficients, forcing, the independent
variable, the initial point, and successive derivative values. `fit_linear`
fits a previously returned family. `LinearSolution` carries the remaining
basis, particular solution, free parameters, and premises. A unique solution
has an empty basis. Inconsistent data and an unresolved task have separate
constructors; operational failures use `Result.Err(MathError)` in the raw module.

`constant_system` solves coupled linear systems, `reduce_autonomous` reduces
order, and `integral_curves` preserves changes of coordinate. `ImplicitSolution`
keeps the equilibrium branches alongside the first integral. `laplace_initial_value`
returns the transformed expression, convergence region, conditions, and solution.

Constant-coefficient ODE forcing is a finite sum of polynomial, exponential,
and sine/cosine products with finite real rates, frequencies, and phases.
Exact characteristic-factor multiplicities determine polynomial resonance.
Symbolic first- and second-order coefficients retain discriminant regions;
parameter-proportional higher-order equations use their reduced characteristic
polynomial. General IC fitting consumes the returned family and supplied data.
Euler equations retain their stored-real constant-forcing path in the
logarithmic coordinate. Reference solutions serve as verification inputs.

Geometric results preserve nondegeneracy, realness, and metric assumptions.
Curvature and other derivative-dependent tasks retain unresolved derivative
obligations; a Lamina projection requiring a resolved number reports
`Inconclusive`. Inflection candidates carry their necessary derivative condition.

Symbolic matrix algorithms interpret approximate entries as exact stored values.
Pivot, rank, singularity, and consistency proofs use exact criteria. Inverse,
RREF, left/right solves, and nullspaces use exact intermediates; final components
round once at the highest participating precision. Exact inputs remain exact.
Residual and reconstruction checks describe the unrounded stored-value problem.

`std.cas.symbolic_matrix.quadratic_form_matrix` extracts the symmetric
coefficient matrix in the supplied variable order together with its domain.
`check_product(A, B, C)` returns the exact residual `A B - C` of the stored
values, its zero verdict and premises, or `ProductUnresolved`.

`std.cas.symbolic_matrix.eigenvalues` returns a vector with multiplicity.
`eigenspaces` associates each eigenvalue with its multiplicity, basis, and
premises. `JordanForm(P, J)` satisfies `A P = P J` with invertible `P`.
`rank_cases` preserves parameter strata. Numerical decompositions use the
separate precision and convergence contracts of `std.linalg`.

## Encoding, migration, and resources

The versioned semantic codec preserves immutable graph structure, numeric
payloads and precision, byte-length-delimited names, binding domains, scopes,
and explicit extended-real values. Display text serves presentation; semantic
encoding serves value exchange.

Offline migration consumes the frozen legacy formats with explicit domain,
basis, and assumption-provenance choices. Ambiguous records retain their
original data and a diagnostic. Ordinary decoders consume their supported
current formats.

Checked operations share the supplied context's cancellation and accounting.
`Budget` defaults to `Budget::unlimited` (`SIZE_MAX`) for all seven quotas;
callers can set finite quotas, including zero. Equivalence rewrite quotas also
default to unlimited. Counts remain representable, and unlimited step accounting
saturates at `SIZE_MAX`. Thread ownership and cancellation checks remain active.
Unlimited work can exhaust process memory or the native call stack; applications
requiring bounded execution set explicit quotas.

For SVD, the square left and right factors determine output storage requirements,
including matrices with an empty axis; their shape arithmetic remains checked.

An explicit step budget accumulates for the lifetime of its `Context`.
After exhaustion, the caller creates a new context to obtain a fresh budget.
Failure preserves its typed operational error. A strategy miss remains distinct
from resource exhaustion.
Fault-injection recovery, independent numerical reference checks, graph
semantics, and installed consumer tests establish separate guarantees; the
SDK acceptance record names the checks actually executed.
