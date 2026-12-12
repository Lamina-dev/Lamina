#include "bridge/value.hpp"
#include "bridge/result.hpp"
#include "bridge/conversions.hpp"
#include "runtime/math_context.hpp"
#include "runtime/object/random.hpp"

#include <lmcas/random.hpp>
#include <optional>
#include <random>

using namespace lmx::bridge;
using lmx::runtime::RandomObj;
using lmx::runtime::math_context;

namespace {
using Generator = lmcas::random::Generator;
using Distribution = lmcas::random::Distribution;

Generator& default_generator(const char* operation) {
    static thread_local std::optional<Generator> generator;
    if (!generator) {
        std::random_device entropy;
        const auto seed = (static_cast<std::uint64_t>(entropy()) << 32) ^ entropy();
        generator.emplace(kernel_take(Generator::create(seed, math_context()), operation));
    }
    return *generator;
}

// Publish the stream only after both the Result and its opaque handle exist.
template <typename Source, typename Operation>
LmValue* random_call(const char* operation, Source&& source, Operation&& call) noexcept {
    Generator* target = nullptr;
    std::optional<Generator> candidate;
    auto* result = abi_result_call(operation, [&] {
        target = &source();
        candidate.emplace(kernel_take(target->clone(math_context()), operation));
        return call(*candidate);
    });
    if (result && checked_object<AdtObj>(result)->constructor() == "Ok")
        *target = std::move(*candidate);
    return result;
}

AdtObj* sample(Generator& generator, Distribution distribution,
               std::vector<lmcas::Expression> parameters, const char* operation,
               std::size_t trials = 0) {
    // LSR random sampling uses fifteen significant decimal digits.
    return result_ok(Value(kernel_take(generator.sample(
        {distribution, std::move(parameters), trials}, 15, math_context()), operation)));
}
} // namespace

extern "C" LM_API LmValue* lmx_kernel_random_create(LmInt seed) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(new RandomObj(kernel_take(Generator::create(
            static_cast<std::uint64_t>(seed), math_context()), "random.create")), ValueKind::Random);
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_clone(const LmValue* source) noexcept {
    return abi_result_call(__func__, [&] {
        return result_ok(new RandomObj(kernel_take(
            checked_object<RandomObj>(source)->generator().clone(math_context()), "random.clone")),
            ValueKind::Random);
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_jump(const LmValue* value) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        kernel_take(generator.jump(math_context()), operation);
        return result_ok(borrow_value(value));
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_long_jump(const LmValue* value) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        kernel_take(generator.long_jump(math_context()), operation);
        return result_ok(borrow_value(value));
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_uniform(const LmValue* value, const LmValue* lower, const LmValue* upper) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return sample(generator, Distribution::Uniform, {math_argument(lower), math_argument(upper)}, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_normal_with_generator(const LmValue* value, const LmValue* mean, const LmValue* stddev) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return sample(generator, Distribution::Normal, {math_argument(mean), math_argument(stddev)}, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_exponential(const LmValue* value, const LmValue* rate) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return sample(generator, Distribution::Exponential, {math_argument(rate)}, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_gamma(const LmValue* value, const LmValue* shape, const LmValue* scale) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return sample(generator, Distribution::Gamma, {math_argument(shape), math_argument(scale)}, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_beta(const LmValue* value, const LmValue* alpha, const LmValue* beta) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return sample(generator, Distribution::Beta, {math_argument(alpha), math_argument(beta)}, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_chi_squared(const LmValue* value, const LmValue* degrees_of_freedom) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return sample(generator, Distribution::ChiSquared, {math_argument(degrees_of_freedom)}, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_fisher_f(const LmValue* value, const LmValue* first_df, const LmValue* second_df) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return sample(generator, Distribution::F, {math_argument(first_df), math_argument(second_df)}, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_student_t(const LmValue* value, const LmValue* degrees_of_freedom) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return sample(generator, Distribution::StudentT, {math_argument(degrees_of_freedom)}, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_poisson(const LmValue* value, const LmValue* lambda) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return sample(generator, Distribution::Poisson, {math_argument(lambda)}, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_int(const LmValue* value, LmInt lower, LmInt upper) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return result_ok(kernel_take(generator.integer(lower, upper, math_context()), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_vector(
    const LmValue* value, LmInt count, const LmValue* lower, const LmValue* upper) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        if (count <= 0)
            return result_error(MathErrorCode::InvalidArgument, operation, "random.vector: invalid count");
        return result_ok(Value(kernel_take(generator.uniform_vector(
            static_cast<std::size_t>(count), math_argument(lower), math_argument(upper),
            15, math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_binomial(
    const LmValue* value, LmInt count, const LmValue* probability) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        if (count < 0)
            return result_error(MathErrorCode::InvalidArgument, operation, "random.binomial: invalid count");
        return sample(generator, Distribution::Binomial, {math_argument(probability)},
                      operation, static_cast<std::size_t>(count));
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_shuffle(const LmValue* value, const LmValue* input) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return result_ok(Value(kernel_take(generator.shuffled(math_argument(input), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_seed(LmInt seed) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return default_generator(operation);
    }, [&](Generator& generator) {
        kernel_take(generator.seed(static_cast<std::uint64_t>(seed), math_context()), operation);
        return result_ok(true);
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_random_real() noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return default_generator(operation);
    }, [&](Generator& generator) {
        return sample(generator, Distribution::Uniform,
            {kernel_take(lmcas::integer(0, math_context()), operation),
             kernel_take(lmcas::integer(1, math_context()), operation)}, operation);
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_random_integer(LmInt lower, LmInt upper) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return default_generator(operation);
    }, [&](Generator& generator) {
        return result_ok(kernel_take(generator.integer(lower, upper, math_context()), operation));
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_choice(const LmValue* values) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return default_generator(operation);
    }, [&](Generator& generator) {
        return result_ok(Value(kernel_take(generator.choice(math_argument(values), math_context()), operation)));
    });
}

extern "C" LM_API LmValue* lmx_kernel_random_normal(const LmValue* mean, const LmValue* stddev) noexcept {
    const auto* operation = __func__;
    return random_call(operation, [&]() -> Generator& {
        return default_generator(operation);
    }, [&](Generator& generator) {
        return sample(generator, Distribution::Normal,
                      {math_argument(mean), math_argument(stddev)}, operation);
    });
}
