#include "utils.hpp"
#include <string_view>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace lmx {
namespace {
int module_anchor;
}

std::filesystem::path get_runtime_dir() noexcept {
#if defined(_WIN32)
    HMODULE module = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                               GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&module_anchor), &module))
        return {};
    wchar_t short_path[MAX_PATH];
    const DWORD short_length = GetModuleFileNameW(module, short_path, MAX_PATH);
    if (short_length == 0) return {};
    if (short_length < MAX_PATH)
        return std::filesystem::path(std::wstring_view(short_path, short_length)).parent_path();
    std::wstring buffer(MAX_PATH * 2, L'\0');
    for (;;) {
        const DWORD length = GetModuleFileNameW(module, buffer.data(),
                                                static_cast<DWORD>(buffer.size()));
        if (length == 0) return {};
        if (length < buffer.size()) {
            buffer.resize(length);
            return std::filesystem::path(buffer).parent_path();
        }
        buffer.resize(buffer.size() * 2);
    }
#else
    Dl_info info{};
    if (!dladdr(&module_anchor, &info) || !info.dli_fname) return {};
    return std::filesystem::absolute(info.dli_fname).parent_path();
#endif
}

const std::filesystem::path module_path = (std::filesystem::current_path() / ".." / "modules").lexically_normal();
std::filesystem::path toolchain_module_path = [] {
    const auto dir = get_runtime_dir();
    if (dir.empty()) return std::filesystem::path{};
    if (std::filesystem::is_directory(dir / "modules" / "std")) return dir / "modules";
    return dir.parent_path() / "modules";
}();
std::filesystem::path current_module_path{};

}
