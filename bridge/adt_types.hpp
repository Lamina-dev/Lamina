#pragma once

namespace lmx::bridge::adt_type {

inline constexpr char MathErrorCode[] = "std.mathematics_error::MathErrorCode";
inline constexpr char MathError[] = "std.mathematics_error::MathError";
inline constexpr char Condition[] = "std.cas.conditions::Condition";
inline constexpr char ExpressionResult[] = "std.cas.conditions::ExpressionResult";
inline constexpr char LimitResult[] = "std.cas.raw::LimitResult";
inline constexpr char Proof[] = "std.cas.raw::Proof";
inline constexpr char FiniteSolution[] = "std.cas.raw::FiniteSolution";
inline constexpr char ParametricSolution[] = "std.cas.raw::ParametricSolution";
inline constexpr char ConditionSet[] = "std.cas.raw::ConditionSet";
inline constexpr char SolutionSet[] = "std.cas.raw::SolutionSet";
inline constexpr char MultivariateFactorization[] = "std.cas.raw.algebra::MultivariateFactorization";
inline constexpr char MultivariateFactor[] = "std.cas.raw.algebra::MultivariateFactor";
inline constexpr char PolynomialCoefficients[] = "std.cas.raw.algebra::PolynomialCoefficients";
inline constexpr char TranscendentalFactorization[] = "std.cas.raw.algebra::TranscendentalFactorization";
inline constexpr char Truth[] = "std.cas.raw.assumptions::Truth";
inline constexpr char Asymptotes[] = "std.cas.raw.calculus::Asymptotes";
inline constexpr char IntervalCase[] = "std.cas.raw.equation_solving::IntervalCase";
inline constexpr char InequalitySolutions[] = "std.cas.raw.equation_solving::InequalitySolutions";
inline constexpr char PolynomialSystemSolutions[] = "std.cas.raw.equation_solving::PolynomialSystemSolutions";
inline constexpr char ParametricCase[] = "std.cas.raw.equation_solving::ParametricCase";
inline constexpr char ParametricPiecewise[] = "std.cas.raw.equation_solving::ParametricPiecewise";
inline constexpr char Line[] = "std.cas.raw.geometry::Line";
inline constexpr char Plane[] = "std.cas.raw.geometry::Plane";
inline constexpr char GeometryResult[] = "std.cas.raw.geometry::GeometryResult";
inline constexpr char ExtremaResult[] = "std.cas.raw.geometry::ExtremaResult";
inline constexpr char ODECurve[] = "std.cas.raw.ordinary_differential_equations::ODECurve";
inline constexpr char ODESolution[] = "std.cas.raw.ordinary_differential_equations::ODESolution";
inline constexpr char ODEClassification[] = "std.cas.raw.ordinary_differential_equations::ODEClassification";
inline constexpr char ODEBranch[] = "std.cas.raw.ordinary_differential_equations::ODEBranch";
inline constexpr char SeriesExpansion[] = "std.cas.raw.series::SeriesExpansion";
inline constexpr char ConvergenceInfo[] = "std.cas.raw.series::ConvergenceInfo";
inline constexpr char ExpansionResult[] = "std.cas.raw.series::ExpansionResult";
inline constexpr char LaurentResult[] = "std.cas.raw.series::LaurentResult";
inline constexpr char ConditionedValue[] = "std.cas.raw.series::ConditionedValue";
inline constexpr char ConvergenceResult[] = "std.cas.raw.series::ConvergenceResult";
inline constexpr char Eigenspace[] = "std.cas.raw.symbolic_matrix::Eigenspace";
inline constexpr char ProductCheck[] = "std.cas.raw.symbolic_matrix::ProductCheck";
inline constexpr char RankCase[] = "std.cas.raw.symbolic_matrix::RankCase";
inline constexpr char SymbolicLU[] = "std.cas.raw.symbolic_matrix::SymbolicLU";
inline constexpr char SymbolicQR[] = "std.cas.raw.symbolic_matrix::SymbolicQR";
inline constexpr char SymbolicCholesky[] = "std.cas.raw.symbolic_matrix::SymbolicCholesky";
inline constexpr char JordanForm[] = "std.cas.raw.symbolic_matrix::JordanForm";
inline constexpr char IntegralResult[] = "std.integrate.types::IntegralResult";
inline constexpr char LUFactor[] = "std.linalg.types::LUFactor";
inline constexpr char QRFactor[] = "std.linalg.types::QRFactor";
inline constexpr char EigenResult[] = "std.linalg.types::EigenResult";
inline constexpr char SvdResult[] = "std.linalg.types::SvdResult";
inline constexpr char RootResult[] = "std.nonlinear.types::RootResult";
inline constexpr char OdeResult[] = "std.ode.types::OdeResult";
inline constexpr char OptimizeResult[] = "std.optimize.types::OptimizeResult";
inline constexpr char IterativeOptions[] = "std.sparse.types::IterativeOptions";
inline constexpr char IterativeResult[] = "std.sparse.types::IterativeResult";

} // namespace lmx::bridge::adt_type
