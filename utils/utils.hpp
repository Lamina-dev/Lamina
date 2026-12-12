
#pragma once

#include "lmx.h"
#include <filesystem>
#include <memory>

namespace lmx {
struct Module;


// Source-tree search roots and the loaded runtime's sibling modules directory.
extern const std::filesystem::path module_path;
extern std::filesystem::path current_module_path;
extern std::filesystem::path toolchain_module_path;
extern std::shared_ptr<Module> main_module;

inline constexpr auto file_suffix = ".lm";
inline constexpr auto file_suffix_binary = ".lmc";
inline constexpr auto file_default_mod = "module";

inline constexpr auto module_cache_fold = "_lm_cache";

std::filesystem::path get_runtime_dir() noexcept;
}
