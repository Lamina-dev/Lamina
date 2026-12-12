#include <iostream>
#include <string_view>

extern "C" int lmx_test_c_abi_exception_boundaries(bool allocation_failures) noexcept;
extern "C" int lmx_test_symbolic_ode_bridge() noexcept;

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--symbolic-ode")
        return lmx_test_symbolic_ode_bridge();
    const bool allocations = argc == 2 && std::string_view(argv[1]) == "--allocations";
    if (argc != 1 && !allocations) return 1;
    if (allocations && !LMX_TEST_ALLOCATION_PROBES) {
        std::cerr << "allocation probes require a static kernel\n";
        return 1;
    }
    if (!allocations && lmx_test_symbolic_ode_bridge() != 0) return 1;
    const int result = lmx_test_c_abi_exception_boundaries(allocations);
    if (result == 0) return 0;
    std::cerr << "C ABI exception boundary probe failed: " << result << '\n';
    return 1;
}
