#include "runtime/builtin.hpp"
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

template <typename Source, typename Operation>
Value random_call(const char* operation, Source&& source, Operation&& call) {
    auto& target = source();
    auto candidate = kernel_take(target.clone(math_context()), operation);
    auto result = call(candidate);
    target = std::move(candidate);
    return result;
}

Value sample(Generator& generator, Distribution distribution,
               std::vector<lmcas::Expression> parameters, const char* operation,
               std::size_t trials = 0) {
    // LSR random sampling uses fifteen significant decimal digits.
    return Value(kernel_take(generator.sample(
        {distribution, std::move(parameters), trials}, 15, math_context()), operation));
}
} // namespace

namespace lmx::runtime::builtins {
Value random_random_create(BuiltinArgs args) {
    const auto seed = concrete_integer(args[0], "create");
    return Value(new RandomObj(kernel_take(Generator::create(
        static_cast<std::uint64_t>(seed), math_context()), "random.create")), ValueKind::Random);
}

Value random_random_clone(BuiltinArgs args) {
    const auto* source = &args[0];
    return Value(new RandomObj(kernel_take(
        checked_object<RandomObj>(source)->generator().clone(math_context()), "random.clone")),
        ValueKind::Random);
}

Value random_random_jump(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* operation = "jump";
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        kernel_take(generator.jump(math_context()), operation);
        return *value;
    });
}

Value random_random_long_jump(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* operation = "long_jump";
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        kernel_take(generator.long_jump(math_context()), operation);
        return *value;
    });
}

Value random_random_uniform(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* lower = &args[1];
    const auto* upper = &args[2];
    const auto* operation = "uniform";
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return sample(generator, Distribution::Uniform, {math_argument(lower), math_argument(upper)}, operation);
    });
}

Value random_random_normal_with_generator(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* mean = &args[1];
    const auto* stddev = &args[2];
    const auto* operation = "normal";
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return sample(generator, Distribution::Normal, {math_argument(mean), math_argument(stddev)}, operation);
    });
}

Value random_random_exponential(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* rate = &args[1];
    const auto* operation = "exponential";
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return sample(generator, Distribution::Exponential, {math_argument(rate)}, operation);
    });
}

Value random_random_gamma(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* shape = &args[1];
    const auto* scale = &args[2];
    const auto* operation = "gamma";
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return sample(generator, Distribution::Gamma, {math_argument(shape), math_argument(scale)}, operation);
    });
}

Value random_random_beta(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* alpha = &args[1];
    const auto* beta = &args[2];
    const auto* operation = "beta";
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return sample(generator, Distribution::Beta, {math_argument(alpha), math_argument(beta)}, operation);
    });
}

Value random_random_chi_squared(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* degrees_of_freedom = &args[1];
    const auto* operation = "chi_squared";
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return sample(generator, Distribution::ChiSquared, {math_argument(degrees_of_freedom)}, operation);
    });
}

Value random_random_fisher_f(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* first_df = &args[1];
    const auto* second_df = &args[2];
    const auto* operation = "fisher_f";
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return sample(generator, Distribution::F, {math_argument(first_df), math_argument(second_df)}, operation);
    });
}

Value random_random_student_t(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* degrees_of_freedom = &args[1];
    const auto* operation = "student_t";
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return sample(generator, Distribution::StudentT, {math_argument(degrees_of_freedom)}, operation);
    });
}

Value random_random_poisson(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* lambda = &args[1];
    const auto* operation = "poisson";
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return sample(generator, Distribution::Poisson, {math_argument(lambda)}, operation);
    });
}

Value random_random_int(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto lower = concrete_integer(args[1], "randint");
    const auto upper = concrete_integer(args[2], "randint");
    const auto* operation = "randint";
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return Value(kernel_take(generator.integer(lower, upper, math_context()), operation));
    });
}

Value random_random_vector(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto count = concrete_integer(args[1], "vector");
    const auto* lower = &args[2];
    const auto* upper = &args[3];
    const auto* operation = "vector";
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        if (count <= 0)
            throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "random.vector: invalid count"});
        return Value(kernel_take(generator.uniform_vector(
            static_cast<std::size_t>(count), math_argument(lower), math_argument(upper),
            15, math_context()), operation));
    });
}

Value random_random_binomial(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto count = concrete_integer(args[1], "binomial");
    const auto* probability = &args[2];
    const auto* operation = "binomial";
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        if (count < 0)
            throw lmx::runtime::VmFault({MathErrorCode::InvalidArgument, operation, "random.binomial: invalid count"});
        return sample(generator, Distribution::Binomial, {math_argument(probability)},
                      operation, static_cast<std::size_t>(count));
    });
}

Value random_random_shuffle(BuiltinArgs args) {
    const auto* value = &args[0];
    const auto* input = &args[1];
    const auto* operation = "shuffle";
    return random_call(operation, [&]() -> Generator& {
        return checked_object<RandomObj>(value)->generator();
    }, [&](Generator& generator) {
        return Value(kernel_take(generator.shuffled(math_argument(input), math_context()), operation));
    });
}

Value random_random_seed(BuiltinArgs args) {
    const auto seed = concrete_integer(args[0], "seed");
    const auto* operation = "seed";
    return random_call(operation, [&]() -> Generator& {
        return default_generator(operation);
    }, [&](Generator& generator) {
        kernel_take(generator.seed(static_cast<std::uint64_t>(seed), math_context()), operation);
        return Value(true);
    });
}

Value random_random_random_real(BuiltinArgs) {
    const auto* operation = "rand";
    return random_call(operation, [&]() -> Generator& {
        return default_generator(operation);
    }, [&](Generator& generator) {
        return sample(generator, Distribution::Uniform,
            {kernel_take(lmcas::integer(0, math_context()), operation),
             kernel_take(lmcas::integer(1, math_context()), operation)}, operation);
    });
}

Value random_random_random_integer(BuiltinArgs args) {
    const auto lower = concrete_integer(args[0], "randint");
    const auto upper = concrete_integer(args[1], "randint");
    const auto* operation = "randint";
    return random_call(operation, [&]() -> Generator& {
        return default_generator(operation);
    }, [&](Generator& generator) {
        return Value(kernel_take(generator.integer(lower, upper, math_context()), operation));
    });
}

Value random_random_choice(BuiltinArgs args) {
    const auto* values = &args[0];
    const auto* operation = "choice";
    return random_call(operation, [&]() -> Generator& {
        return default_generator(operation);
    }, [&](Generator& generator) {
        return Value(kernel_take(generator.choice(math_argument(values), math_context()), operation));
    });
}

Value random_random_normal(BuiltinArgs args) {
    const auto* mean = &args[0];
    const auto* stddev = &args[1];
    const auto* operation = "normal";
    return random_call(operation, [&]() -> Generator& {
        return default_generator(operation);
    }, [&](Generator& generator) {
        return sample(generator, Distribution::Normal,
                      {math_argument(mean), math_argument(stddev)}, operation);
    });
}
} // namespace lmx::runtime::builtins
