#include "bridge/value.hpp"
#include "bridge/result.hpp"
#include "bridge/conversions.hpp"
#include "runtime/math_context.hpp"
#include "runtime/object/table.hpp"

#include <lmcas/numbers.hpp>
#include <lmcas/statistics.hpp>

using namespace lmx::bridge;
using lmx::runtime::math_context;

namespace {
using Statistic = lmcas::statistics::Statistic;
using MatrixStatistic = lmcas::statistics::MatrixStatistic;
using Distribution = lmcas::probability::Distribution;
using Operation = lmcas::probability::Operation;
} // namespace

extern "C" LM_API LmValue* lmx_kernel_stats_mean(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::statistics::summarize(
            {Statistic::Mean, math_argument(value), std::nullopt, std::nullopt}, math_context()),
            "stats.mean")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_variance(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::statistics::summarize(
            {Statistic::VarianceSample, math_argument(value), std::nullopt, std::nullopt}, math_context()),
            "stats.variance")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_variance_population(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::statistics::summarize(
            {Statistic::VariancePopulation, math_argument(value), std::nullopt, std::nullopt}, math_context()),
            "stats.variance_population")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_stddev(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::statistics::summarize(
            {Statistic::StddevSample, math_argument(value), std::nullopt, std::nullopt}, math_context()),
            "stats.standard_deviation")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_stddev_population(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::statistics::summarize(
            {Statistic::StddevPopulation, math_argument(value), std::nullopt, std::nullopt}, math_context()),
            "stats.stddev_population")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_median(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::statistics::summarize(
            {Statistic::Median, math_argument(value), std::nullopt, std::nullopt}, math_context()),
            "stats.median")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_covariance(const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::statistics::summarize(
            {Statistic::CovarianceSample, math_argument(lhs), math_argument(rhs), std::nullopt}, math_context()),
            "stats.covariance")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_correlation(const LmValue* lhs, const LmValue* rhs) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::statistics::summarize(
            {Statistic::CorrelationSample, math_argument(lhs), math_argument(rhs), std::nullopt}, math_context()),
            "stats.correlation")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_quantile(const LmValue* value, const LmValue* p) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::statistics::summarize(
            {Statistic::Quantile, math_argument(value), std::nullopt, math_argument(p)}, math_context()),
            "stats.quantile")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_histogram(const LmValue* value, LmInt bins, LmInt precision) noexcept {
    return abi_result_call(__func__, [&] {
        if (bins <= 0)
            return result_error(MathErrorCode::InvalidArgument, "stats.histogram", "invalid bin count");
        auto output = kernel_take(lmcas::statistics::histogram(math_argument(value),
            static_cast<std::size_t>(bins), precision, math_context()), "stats.histogram");
        std::vector<lmcas::Expression> counts;
        counts.reserve(output.counts.size());
        for (const auto count : output.counts)
            counts.push_back(kernel_take(lmcas::numbers::from_unsigned(count, math_context()), "stats.histogram"));
        std::vector<lmx::runtime::TableObj::Entry> entries;
        entries.emplace_back("counts", Value(kernel_take(lmcas::vector(std::move(counts), math_context()), "stats.histogram")));
        entries.emplace_back("edges", Value(std::move(output.edges)));
        return result_ok(new lmx::runtime::TableObj(std::move(entries)), ValueKind::Table);
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_factorial(LmInt n) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::numbers::factorial(
            kernel_take(lmcas::integer(n, math_context()), "stats.factorial"),
            math_context()), "stats.factorial")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_combinations(LmInt n, LmInt r) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::numbers::combinations(
            kernel_take(lmcas::integer(n, math_context()), "stats.combinations"), kernel_take(lmcas::integer(r, math_context()), "stats.combinations"),
            math_context()), "stats.combinations")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_permutations(LmInt n, LmInt r) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::numbers::permutations(
            kernel_take(lmcas::integer(n, math_context()), "stats.permutations"), kernel_take(lmcas::integer(r, math_context()), "stats.permutations"),
            math_context()), "stats.permutations")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_column_mean(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::statistics::matrix(
            MatrixStatistic::ColumnMean, math_argument(value), math_context()), "stats.column_mean")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_covariance_matrix_sample(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::statistics::matrix(
            MatrixStatistic::CovarianceSample, math_argument(value), math_context()), "stats.covariance_matrix_sample")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_covariance_matrix_population(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::statistics::matrix(
            MatrixStatistic::CovariancePopulation, math_argument(value), math_context()), "stats.covariance_matrix_population")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_correlation_matrix_sample(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::statistics::matrix(
            MatrixStatistic::CorrelationSample, math_argument(value), math_context()), "stats.correlation_matrix_sample")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_correlation_matrix_population(const LmValue* value) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::statistics::matrix(
            MatrixStatistic::CorrelationPopulation, math_argument(value), math_context()), "stats.correlation_matrix_population")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_normal_pdf(
    const LmValue* x, const LmValue* mean, const LmValue* stddev, LmInt precision) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::Normal, Operation::Density, math_argument(x),
             {math_argument(mean), math_argument(stddev)}, 0, 0, 0},
            precision, math_context()), "stats.normal_probability_density")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_normal_cdf(
    const LmValue* x, const LmValue* mean, const LmValue* stddev, LmInt precision, LmInt maximum_iterations) noexcept {
    return abi_result_call(__func__, [&] {
        if (maximum_iterations <= 0)
            return result_error(MathErrorCode::InvalidArgument, "stats.normal_cumulative_distribution", "invalid iteration limit");
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::Normal, Operation::Cumulative, math_argument(x),
             {math_argument(mean), math_argument(stddev)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
            precision, math_context()), "stats.normal_cumulative_distribution")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_normal_quantile(
    const LmValue* p, const LmValue* mean, const LmValue* stddev, LmInt precision, LmInt maximum_iterations) noexcept {
    return abi_result_call(__func__, [&] {
        if (maximum_iterations <= 0)
            return result_error(MathErrorCode::InvalidArgument, "stats.normal_quantile", "invalid iteration limit");
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::Normal, Operation::Quantile, math_argument(p),
             {math_argument(mean), math_argument(stddev)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
            precision, math_context()), "stats.normal_quantile")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_t_pdf(
    const LmValue* x, const LmValue* df, LmInt precision) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::StudentT, Operation::Density, math_argument(x),
             {math_argument(df)}, 0, 0, 0},
            precision, math_context()), "stats.student_t_probability_density")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_t_cdf(
    const LmValue* x, const LmValue* df, LmInt precision, LmInt maximum_iterations) noexcept {
    return abi_result_call(__func__, [&] {
        if (maximum_iterations <= 0)
            return result_error(MathErrorCode::InvalidArgument, "stats.student_t_cumulative_distribution", "invalid iteration limit");
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::StudentT, Operation::Cumulative, math_argument(x),
             {math_argument(df)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
            precision, math_context()), "stats.student_t_cumulative_distribution")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_t_quantile(
    const LmValue* p, const LmValue* df, LmInt precision, LmInt maximum_iterations) noexcept {
    return abi_result_call(__func__, [&] {
        if (maximum_iterations <= 0)
            return result_error(MathErrorCode::InvalidArgument, "stats.t_quantile", "invalid iteration limit");
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::StudentT, Operation::Quantile, math_argument(p),
             {math_argument(df)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
            precision, math_context()), "stats.t_quantile")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_chi2_pdf(
    const LmValue* x, const LmValue* df, LmInt precision) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::ChiSquared, Operation::Density, math_argument(x),
             {math_argument(df)}, 0, 0, 0},
            precision, math_context()), "stats.chi_squared_probability_density")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_chi2_cdf(
    const LmValue* x, const LmValue* df, LmInt precision, LmInt maximum_iterations) noexcept {
    return abi_result_call(__func__, [&] {
        if (maximum_iterations <= 0)
            return result_error(MathErrorCode::InvalidArgument, "stats.chi_squared_cumulative_distribution", "invalid iteration limit");
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::ChiSquared, Operation::Cumulative, math_argument(x),
             {math_argument(df)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
            precision, math_context()), "stats.chi_squared_cumulative_distribution")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_chi2_quantile(
    const LmValue* p, const LmValue* df, LmInt precision, LmInt maximum_iterations) noexcept {
    return abi_result_call(__func__, [&] {
        if (maximum_iterations <= 0)
            return result_error(MathErrorCode::InvalidArgument, "stats.chi2_quantile", "invalid iteration limit");
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::ChiSquared, Operation::Quantile, math_argument(p),
             {math_argument(df)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
            precision, math_context()), "stats.chi2_quantile")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_f_pdf(
    const LmValue* x, const LmValue* df1, const LmValue* df2, LmInt precision) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::F, Operation::Density, math_argument(x),
             {math_argument(df1), math_argument(df2)}, 0, 0, 0},
            precision, math_context()), "stats.fisher_f_probability_density")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_f_cdf(
    const LmValue* x, const LmValue* df1, const LmValue* df2, LmInt precision, LmInt maximum_iterations) noexcept {
    return abi_result_call(__func__, [&] {
        if (maximum_iterations <= 0)
            return result_error(MathErrorCode::InvalidArgument, "stats.fisher_f_cumulative_distribution", "invalid iteration limit");
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::F, Operation::Cumulative, math_argument(x),
             {math_argument(df1), math_argument(df2)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
            precision, math_context()), "stats.fisher_f_cumulative_distribution")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_f_quantile(
    const LmValue* p, const LmValue* df1, const LmValue* df2, LmInt precision, LmInt maximum_iterations) noexcept {
    return abi_result_call(__func__, [&] {
        if (maximum_iterations <= 0)
            return result_error(MathErrorCode::InvalidArgument, "stats.f_quantile", "invalid iteration limit");
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::F, Operation::Quantile, math_argument(p),
             {math_argument(df1), math_argument(df2)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
            precision, math_context()), "stats.f_quantile")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_gamma_pdf(
    const LmValue* x, const LmValue* shape, const LmValue* scale, LmInt precision) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::Gamma, Operation::Density, math_argument(x),
             {math_argument(shape), math_argument(scale)}, 0, 0, 0},
            precision, math_context()), "stats.gamma_pdf")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_gamma_cdf(
    const LmValue* x, const LmValue* shape, const LmValue* scale, LmInt precision, LmInt maximum_iterations) noexcept {
    return abi_result_call(__func__, [&] {
        if (maximum_iterations <= 0)
            return result_error(MathErrorCode::InvalidArgument, "stats.gamma_cdf", "invalid iteration limit");
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::Gamma, Operation::Cumulative, math_argument(x),
             {math_argument(shape), math_argument(scale)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
            precision, math_context()), "stats.gamma_cdf")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_gamma_quantile(
    const LmValue* p, const LmValue* shape, const LmValue* scale, LmInt precision, LmInt maximum_iterations) noexcept {
    return abi_result_call(__func__, [&] {
        if (maximum_iterations <= 0)
            return result_error(MathErrorCode::InvalidArgument, "stats.gamma_quantile", "invalid iteration limit");
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::Gamma, Operation::Quantile, math_argument(p),
             {math_argument(shape), math_argument(scale)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
            precision, math_context()), "stats.gamma_quantile")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_beta_pdf(
    const LmValue* x, const LmValue* alpha, const LmValue* beta, LmInt precision) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::Beta, Operation::Density, math_argument(x),
             {math_argument(alpha), math_argument(beta)}, 0, 0, 0},
            precision, math_context()), "stats.beta_pdf")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_beta_cdf(
    const LmValue* x, const LmValue* alpha, const LmValue* beta, LmInt precision, LmInt maximum_iterations) noexcept {
    return abi_result_call(__func__, [&] {
        if (maximum_iterations <= 0)
            return result_error(MathErrorCode::InvalidArgument, "stats.beta_cdf", "invalid iteration limit");
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::Beta, Operation::Cumulative, math_argument(x),
             {math_argument(alpha), math_argument(beta)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
            precision, math_context()), "stats.beta_cdf")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_beta_quantile(
    const LmValue* p, const LmValue* alpha, const LmValue* beta, LmInt precision, LmInt maximum_iterations) noexcept {
    return abi_result_call(__func__, [&] {
        if (maximum_iterations <= 0)
            return result_error(MathErrorCode::InvalidArgument, "stats.beta_quantile", "invalid iteration limit");
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::Beta, Operation::Quantile, math_argument(p),
             {math_argument(alpha), math_argument(beta)}, 0, 0, static_cast<std::size_t>(maximum_iterations)},
            precision, math_context()), "stats.beta_quantile")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_binomial_pmf(
    LmInt k, LmInt n, const LmValue* p, LmInt precision) noexcept {
    return abi_result_call(__func__, [&] {
        if (k < 0 || n < 0)
            return result_error(MathErrorCode::InvalidArgument, "stats.binomial_probability_mass", "invalid count or iteration limit");
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::Binomial, Operation::Density, std::nullopt, {math_argument(p)},
             static_cast<std::size_t>(k), static_cast<std::size_t>(n), 0},
            precision, math_context()), "stats.binomial_probability_mass")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_binomial_cdf(
    LmInt k, LmInt n, const LmValue* p, LmInt precision, LmInt maximum_iterations) noexcept {
    return abi_result_call(__func__, [&] {
        if (k < 0 || n < 0 || maximum_iterations <= 0)
            return result_error(MathErrorCode::InvalidArgument, "stats.binomial_cumulative_distribution", "invalid count or iteration limit");
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::Binomial, Operation::Cumulative, std::nullopt, {math_argument(p)},
             static_cast<std::size_t>(k), static_cast<std::size_t>(n), static_cast<std::size_t>(maximum_iterations)},
            precision, math_context()), "stats.binomial_cumulative_distribution")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_poisson_pmf(
    LmInt k, const LmValue* lambda, LmInt precision) noexcept {
    return abi_result_call(__func__, [&] {
        if (k < 0)
            return result_error(MathErrorCode::InvalidArgument, "stats.poisson_probability_mass", "invalid count or iteration limit");
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::Poisson, Operation::Density, std::nullopt, {math_argument(lambda)},
             static_cast<std::size_t>(k), 0, 0},
            precision, math_context()), "stats.poisson_probability_mass")));
    });
}

extern "C" LM_API LmValue* lmx_kernel_stats_poisson_cdf(
    LmInt k, const LmValue* lambda, LmInt precision, LmInt maximum_iterations) noexcept {
    return abi_result_call(__func__, [&] {
        if (k < 0 || maximum_iterations <= 0)
            return result_error(MathErrorCode::InvalidArgument, "stats.poisson_cumulative_distribution", "invalid count or iteration limit");
        return result_ok(Value(kernel_take(lmcas::probability::evaluate(
            {Distribution::Poisson, Operation::Cumulative, std::nullopt, {math_argument(lambda)},
             static_cast<std::size_t>(k), 0, static_cast<std::size_t>(maximum_iterations)},
            precision, math_context()), "stats.poisson_cumulative_distribution")));
    });
}
