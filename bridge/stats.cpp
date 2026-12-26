#include "runtime/builtin.hpp"
#include "bridge/value.hpp"
#include "bridge/result.hpp"
#include "bridge/conversions.hpp"
#include "runtime/math_context.hpp"
#include "runtime/object/table.hpp"

#include <lmcas/functions.hpp>
#include <lmcas/numbers.hpp>
#include <lmcas/statistics.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;

namespace {
using Statistic = lmcas::statistics::Statistic;
using MatrixStatistic = lmcas::statistics::MatrixStatistic;
using Distribution = lmcas::probability::Distribution;
using Operation = lmcas::probability::Operation;

Value count_integer_points(lmx::runtime::BuiltinArgs args, const std::vector<lmcas::Expression>& groups) {
    const char* operation = "stats.count_integer_points";
    auto result = lmcas::numbers::count_integer_points(math_argument(&args[0]),
        expression_triples<lmcas::IntegerRange>(&args[1], operation), groups, math_context());
    return Value(require_value(kernel_take(std::move(result), operation), operation));
}
} // namespace

namespace lmx::runtime::builtins {
Value stats_stats_mean(BuiltinArgs args) {
    const auto* value = &args[0];
    return Value(kernel_take(lmcas::statistics::summarize(
        {Statistic::Mean, math_argument(value), std::nullopt, std::nullopt}, math_context()),
        "stats.mean"));
}

Value stats_stats_variance(BuiltinArgs args) {
    const auto* value = &args[0];
    return Value(kernel_take(lmcas::statistics::summarize(
        {Statistic::VarianceSample, math_argument(value), std::nullopt, std::nullopt}, math_context()),
        "stats.variance"));
}

Value stats_stats_variance_population(BuiltinArgs args) {
    const auto* value = &args[0];
    return Value(kernel_take(lmcas::statistics::summarize(
        {Statistic::VariancePopulation, math_argument(value), std::nullopt, std::nullopt}, math_context()),
        "stats.variance_population"));
}

Value stats_stats_stddev(BuiltinArgs args) {
    const auto* value = &args[0];
    return Value(kernel_take(lmcas::statistics::summarize(
        {Statistic::StddevSample, math_argument(value), std::nullopt, std::nullopt}, math_context()),
        "stats.standard_deviation"));
}

Value stats_stats_stddev_population(BuiltinArgs args) {
    const auto* value = &args[0];
    return Value(kernel_take(lmcas::statistics::summarize(
        {Statistic::StddevPopulation, math_argument(value), std::nullopt, std::nullopt}, math_context()),
        "stats.stddev_population"));
}

Value stats_stats_median(BuiltinArgs args) {
    const auto* value = &args[0];
    return Value(kernel_take(lmcas::statistics::summarize(
        {Statistic::Median, math_argument(value), std::nullopt, std::nullopt}, math_context()),
        "stats.median"));
}

Value stats_stats_covariance(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    return Value(kernel_take(lmcas::statistics::summarize(
        {Statistic::CovarianceSample, math_argument(lhs), math_argument(rhs), std::nullopt}, math_context()),
        "stats.covariance"));
}

Value stats_stats_correlation(BuiltinArgs args) {
    const auto* lhs = &args[0];
    const auto* rhs = &args[1];
    return Value(kernel_take(lmcas::statistics::summarize(
        {Statistic::CorrelationSample, math_argument(lhs), math_argument(rhs), std::nullopt}, math_context()),
        "stats.correlation"));
}

Value stats_stats_quantile(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* p = &args[1];
    return Value(kernel_take(lmcas::statistics::summarize(
        {Statistic::Quantile, math_argument(value), std::nullopt, math_argument(p)}, math_context()),
        "stats.quantile"));
}

Value stats_stats_histogram(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto bins = concrete_integer(args[1], "histogram");
    const auto precision = concrete_integer(args[2], "histogram");
    if (bins <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "stats.histogram", "invalid bin count"});
    auto output = kernel_take(lmcas::statistics::histogram(math_argument(value),
        static_cast<std::size_t>(bins), precision, math_context()), "stats.histogram");
    std::vector<lmcas::Expression> counts;
    counts.reserve(output.counts.size());
    for (const auto count : output.counts)
        counts.push_back(kernel_take(lmcas::numbers::from_unsigned(count, math_context()), "stats.histogram"));
    std::vector<lmx::runtime::TableObj::Entry> entries;
    entries.emplace_back("counts", Value(kernel_take(lmcas::vector(std::move(counts), math_context()), "stats.histogram")));
    entries.emplace_back("edges", Value(std::move(output.edges)));
    return Value(new lmx::runtime::TableObj(std::move(entries)), ValueKind::Table);
}

Value stats_stats_factorial(BuiltinArgs args) {
    return Value(kernel_take(lmcas::apply(lmcas::Function::Factorial,
        math_argument(&args[0]), math_context()), "stats.factorial"));
}

Value stats_stats_combinations(BuiltinArgs args) {
    return Value(kernel_take(lmcas::apply(lmcas::Function::Binomial,
        {math_argument(&args[0]), math_argument(&args[1])}, math_context()), "stats.comb"));
}

Value stats_rising(BuiltinArgs args) {
    return Value(kernel_take(lmcas::apply(lmcas::Function::Rising,
        {math_argument(&args[0]), math_argument(&args[1])}, math_context()), "stats.rising"));
}

Value stats_falling(BuiltinArgs args) {
    return Value(kernel_take(lmcas::apply(lmcas::Function::Falling,
        {math_argument(&args[0]), math_argument(&args[1])}, math_context()), "stats.falling"));
}

Value stats_stats_permutations(BuiltinArgs args) {
    const auto n = concrete_integer(args[0], "perm");
    const auto r = concrete_integer(args[1], "perm");
    return Value(kernel_take(lmcas::numbers::permutations(
        kernel_take(lmcas::integer(n, math_context()), "stats.permutations"), kernel_take(lmcas::integer(r, math_context()), "stats.permutations"),
        math_context()), "stats.permutations"));
}

Value stats_count_integer_points(BuiltinArgs args) {
    return count_integer_points(args, {});
}

Value stats_count_integer_points_weighted(BuiltinArgs args) {
    return count_integer_points(args, array_expressions(checked_object<ArrayObj>(&args[2]),
        "stats.count_integer_points"));
}

Value stats_conditional_probability(BuiltinArgs args) {
    const char* operation = "stats.conditional_probability";
    auto result = lmcas::numbers::conditional_probability(math_argument(&args[0]), math_argument(&args[1]),
        expression_triples<lmcas::IntegerRange>(&args[2], operation), math_context());
    return Value(require_value(kernel_take(std::move(result), operation), operation));
}

Value stats_stats_column_mean(BuiltinArgs args) {
    const auto* value = &args[0];
    return Value(kernel_take(lmcas::statistics::matrix(
        MatrixStatistic::ColumnMean, math_argument(value), math_context()), "stats.column_mean"));
}

Value stats_stats_covariance_matrix_sample(BuiltinArgs args) {
    const auto* value = &args[0];
    return Value(kernel_take(lmcas::statistics::matrix(
        MatrixStatistic::CovarianceSample, math_argument(value), math_context()), "stats.covariance_matrix_sample"));
}

Value stats_stats_covariance_matrix_population(BuiltinArgs args) {
    const auto* value = &args[0];
    return Value(kernel_take(lmcas::statistics::matrix(
        MatrixStatistic::CovariancePopulation, math_argument(value), math_context()), "stats.covariance_matrix_population"));
}

Value stats_stats_correlation_matrix_sample(BuiltinArgs args) {
    const auto* value = &args[0];
    return Value(kernel_take(lmcas::statistics::matrix(
        MatrixStatistic::CorrelationSample, math_argument(value), math_context()), "stats.correlation_matrix_sample"));
}

Value stats_stats_correlation_matrix_population(BuiltinArgs args) {
    const auto* value = &args[0];
    return Value(kernel_take(lmcas::statistics::matrix(
        MatrixStatistic::CorrelationPopulation, math_argument(value), math_context()), "stats.correlation_matrix_population"));
}

Value stats_stats_normal_pdf(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* mean = &args[1];
    const auto* stddev = &args[2];
    const auto precision = concrete_integer(args[3], "normal_pdf");
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::Normal, Operation::Density, math_argument(x),
         {math_argument(mean), math_argument(stddev)}, 0, 0, 0},
        precision, math_context()), "stats.normal_probability_density"));
}

Value stats_stats_normal_cdf(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* mean = &args[1];
    const auto* stddev = &args[2];
    const auto precision = concrete_integer(args[3], "normal_cdf");
    const auto maximum_iterations = concrete_integer(args[4], "normal_cdf");
    if (maximum_iterations <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "stats.normal_cumulative_distribution", "invalid iteration limit"});
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::Normal, Operation::Cumulative, math_argument(x),
         {math_argument(mean), math_argument(stddev)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
        precision, math_context()), "stats.normal_cumulative_distribution"));
}

Value stats_stats_normal_quantile(BuiltinArgs args) {
    const auto* p = &args[0];
    const auto* mean = &args[1];
    const auto* stddev = &args[2];
    const auto precision = concrete_integer(args[3], "normal_quantile");
    const auto maximum_iterations = concrete_integer(args[4], "normal_quantile");
    if (maximum_iterations <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "stats.normal_quantile", "invalid iteration limit"});
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::Normal, Operation::Quantile, math_argument(p),
         {math_argument(mean), math_argument(stddev)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
        precision, math_context()), "stats.normal_quantile"));
}

Value stats_stats_t_pdf(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* df = &args[1];
    const auto precision = concrete_integer(args[2], "t_pdf");
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::StudentT, Operation::Density, math_argument(x),
         {math_argument(df)}, 0, 0, 0},
        precision, math_context()), "stats.student_t_probability_density"));
}

Value stats_stats_t_cdf(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* df = &args[1];
    const auto precision = concrete_integer(args[2], "t_cdf");
    const auto maximum_iterations = concrete_integer(args[3], "t_cdf");
    if (maximum_iterations <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "stats.student_t_cumulative_distribution", "invalid iteration limit"});
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::StudentT, Operation::Cumulative, math_argument(x),
         {math_argument(df)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
        precision, math_context()), "stats.student_t_cumulative_distribution"));
}

Value stats_stats_t_quantile(BuiltinArgs args) {
    const auto* p = &args[0];
    const auto* df = &args[1];
    const auto precision = concrete_integer(args[2], "t_quantile");
    const auto maximum_iterations = concrete_integer(args[3], "t_quantile");
    if (maximum_iterations <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "stats.t_quantile", "invalid iteration limit"});
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::StudentT, Operation::Quantile, math_argument(p),
         {math_argument(df)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
        precision, math_context()), "stats.t_quantile"));
}

Value stats_stats_chi2_pdf(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* df = &args[1];
    const auto precision = concrete_integer(args[2], "chi2_pdf");
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::ChiSquared, Operation::Density, math_argument(x),
         {math_argument(df)}, 0, 0, 0},
        precision, math_context()), "stats.chi_squared_probability_density"));
}

Value stats_stats_chi2_cdf(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* df = &args[1];
    const auto precision = concrete_integer(args[2], "chi2_cdf");
    const auto maximum_iterations = concrete_integer(args[3], "chi2_cdf");
    if (maximum_iterations <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "stats.chi_squared_cumulative_distribution", "invalid iteration limit"});
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::ChiSquared, Operation::Cumulative, math_argument(x),
         {math_argument(df)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
        precision, math_context()), "stats.chi_squared_cumulative_distribution"));
}

Value stats_stats_chi2_quantile(BuiltinArgs args) {
    const auto* p = &args[0];
    const auto* df = &args[1];
    const auto precision = concrete_integer(args[2], "chi2_quantile");
    const auto maximum_iterations = concrete_integer(args[3], "chi2_quantile");
    if (maximum_iterations <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "stats.chi2_quantile", "invalid iteration limit"});
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::ChiSquared, Operation::Quantile, math_argument(p),
         {math_argument(df)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
        precision, math_context()), "stats.chi2_quantile"));
}

Value stats_stats_f_pdf(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* df1 = &args[1];
    const auto* df2 = &args[2];
    const auto precision = concrete_integer(args[3], "f_pdf");
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::F, Operation::Density, math_argument(x),
         {math_argument(df1), math_argument(df2)}, 0, 0, 0},
        precision, math_context()), "stats.fisher_f_probability_density"));
}

Value stats_stats_f_cdf(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* df1 = &args[1];
    const auto* df2 = &args[2];
    const auto precision = concrete_integer(args[3], "f_cdf");
    const auto maximum_iterations = concrete_integer(args[4], "f_cdf");
    if (maximum_iterations <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "stats.fisher_f_cumulative_distribution", "invalid iteration limit"});
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::F, Operation::Cumulative, math_argument(x),
         {math_argument(df1), math_argument(df2)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
        precision, math_context()), "stats.fisher_f_cumulative_distribution"));
}

Value stats_stats_f_quantile(BuiltinArgs args) {
    const auto* p = &args[0];
    const auto* df1 = &args[1];
    const auto* df2 = &args[2];
    const auto precision = concrete_integer(args[3], "f_quantile");
    const auto maximum_iterations = concrete_integer(args[4], "f_quantile");
    if (maximum_iterations <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "stats.f_quantile", "invalid iteration limit"});
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::F, Operation::Quantile, math_argument(p),
         {math_argument(df1), math_argument(df2)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
        precision, math_context()), "stats.f_quantile"));
}

Value stats_stats_gamma_pdf(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* shape = &args[1];
    const auto* scale = &args[2];
    const auto precision = concrete_integer(args[3], "gamma_pdf");
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::Gamma, Operation::Density, math_argument(x),
         {math_argument(shape), math_argument(scale)}, 0, 0, 0},
        precision, math_context()), "stats.gamma_pdf"));
}

Value stats_stats_gamma_cdf(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* shape = &args[1];
    const auto* scale = &args[2];
    const auto precision = concrete_integer(args[3], "gamma_cdf");
    const auto maximum_iterations = concrete_integer(args[4], "gamma_cdf");
    if (maximum_iterations <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "stats.gamma_cdf", "invalid iteration limit"});
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::Gamma, Operation::Cumulative, math_argument(x),
         {math_argument(shape), math_argument(scale)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
        precision, math_context()), "stats.gamma_cdf"));
}

Value stats_stats_gamma_quantile(BuiltinArgs args) {
    const auto* p = &args[0];
    const auto* shape = &args[1];
    const auto* scale = &args[2];
    const auto precision = concrete_integer(args[3], "gamma_quantile");
    const auto maximum_iterations = concrete_integer(args[4], "gamma_quantile");
    if (maximum_iterations <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "stats.gamma_quantile", "invalid iteration limit"});
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::Gamma, Operation::Quantile, math_argument(p),
         {math_argument(shape), math_argument(scale)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
        precision, math_context()), "stats.gamma_quantile"));
}

Value stats_stats_beta_pdf(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* alpha = &args[1];
    const auto* beta = &args[2];
    const auto precision = concrete_integer(args[3], "beta_pdf");
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::Beta, Operation::Density, math_argument(x),
         {math_argument(alpha), math_argument(beta)}, 0, 0, 0},
        precision, math_context()), "stats.beta_pdf"));
}

Value stats_stats_beta_cdf(BuiltinArgs args) {
    const auto* x = &args[0];
    const auto* alpha = &args[1];
    const auto* beta = &args[2];
    const auto precision = concrete_integer(args[3], "beta_cdf");
    const auto maximum_iterations = concrete_integer(args[4], "beta_cdf");
    if (maximum_iterations <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "stats.beta_cdf", "invalid iteration limit"});
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::Beta, Operation::Cumulative, math_argument(x),
         {math_argument(alpha), math_argument(beta)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
        precision, math_context()), "stats.beta_cdf"));
}

Value stats_stats_beta_quantile(BuiltinArgs args) {
    const auto* p = &args[0];
    const auto* alpha = &args[1];
    const auto* beta = &args[2];
    const auto precision = concrete_integer(args[3], "beta_quantile");
    const auto maximum_iterations = concrete_integer(args[4], "beta_quantile");
    if (maximum_iterations <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "stats.beta_quantile", "invalid iteration limit"});
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::Beta, Operation::Quantile, math_argument(p),
         {math_argument(alpha), math_argument(beta)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
        precision, math_context()), "stats.beta_quantile"));
}

Value stats_stats_binomial_pmf(BuiltinArgs args) {
    const auto k = concrete_integer(args[0], "binomial_pmf");
    const auto n = concrete_integer(args[1], "binomial_pmf");
    const auto* p = &args[2];
    const auto precision = concrete_integer(args[3], "binomial_pmf");
    if (k < 0 || n < 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "stats.binomial_probability_mass", "invalid count or iteration limit"});
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::Binomial, Operation::Density, std::nullopt, {math_argument(p)},
         static_cast<std::size_t>(k), static_cast<std::size_t>(n), 0},
        precision, math_context()), "stats.binomial_probability_mass"));
}

Value stats_stats_binomial_cdf(BuiltinArgs args) {
    const auto k = concrete_integer(args[0], "binomial_cdf");
    const auto n = concrete_integer(args[1], "binomial_cdf");
    const auto* p = &args[2];
    const auto precision = concrete_integer(args[3], "binomial_cdf");
    const auto maximum_iterations = concrete_integer(args[4], "binomial_cdf");
    if (k < 0 || n < 0 || maximum_iterations <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "stats.binomial_cumulative_distribution", "invalid count or iteration limit"});
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::Binomial, Operation::Cumulative, std::nullopt, {math_argument(p)},
         static_cast<std::size_t>(k), static_cast<std::size_t>(n), static_cast<std::size_t>(maximum_iterations)},
        precision, math_context()), "stats.binomial_cumulative_distribution"));
}

Value stats_uniform_order_mean(BuiltinArgs args) {
    return project_result(kernel_take(lmcas::probability::uniform_order_mean(
        math_argument(&args[0]), math_argument(&args[1]), math_argument(&args[2]),
        math_argument(&args[3]), math_context()), "stats.uniform_order_mean"));
}

Value stats_poisson_variance(BuiltinArgs args) {
    return project_result(kernel_take(lmcas::probability::poisson_variance(
        math_argument(&args[0]), math_context()), "stats.poisson_variance"));
}

Value stats_stats_poisson_pmf(BuiltinArgs args) {
    const auto k = concrete_integer(args[0], "poisson_pmf");
    const auto* lambda = &args[1];
    const auto precision = concrete_integer(args[2], "poisson_pmf");
    if (k < 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "stats.poisson_probability_mass", "invalid count or iteration limit"});
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::Poisson, Operation::Density, std::nullopt, {math_argument(lambda)},
         static_cast<std::size_t>(k), 0, 0},
        precision, math_context()), "stats.poisson_probability_mass"));
}

Value stats_stats_poisson_cdf(BuiltinArgs args) {
    const auto k = concrete_integer(args[0], "poisson_cdf");
    const auto* lambda = &args[1];
    const auto precision = concrete_integer(args[2], "poisson_cdf");
    const auto maximum_iterations = concrete_integer(args[3], "poisson_cdf");
    if (k < 0 || maximum_iterations <= 0)
        throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, "stats.poisson_cumulative_distribution", "invalid count or iteration limit"});
    return Value(kernel_take(lmcas::probability::evaluate(
        {Distribution::Poisson, Operation::Cumulative, std::nullopt, {math_argument(lambda)},
         static_cast<std::size_t>(k), 0, static_cast<std::size_t>(maximum_iterations)},
        precision, math_context()), "stats.poisson_cumulative_distribution"));
}
} // namespace lmx::runtime::builtins
