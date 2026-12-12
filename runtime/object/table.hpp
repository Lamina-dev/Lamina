#pragma once

#include "object.hpp"
#include "value.hpp"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lmx::runtime {

class TableObj final : public Object {
public:
    using Entry = std::pair<std::string, Value>;

private:
    std::vector<Entry> entries_;
    explicit TableObj(const TableObj& other);
    [[nodiscard]] std::size_t find_index(std::string_view key) const noexcept;
    friend void store_array_path(Value& root, const Value* indices_end,
                                 size_t count, Value&& replacement);

public:
    explicit TableObj(std::vector<Entry> entries);
    [[nodiscard]] TableObj* clone() const;

    [[nodiscard]] const std::vector<Entry>& entries() const noexcept { return entries_; }
    [[nodiscard]] const Value* find(std::string_view key) const noexcept;
    [[nodiscard]] bool equals(const TableObj& other) const;
    [[nodiscard]] std::size_t hash() const;
    [[nodiscard]] std::string to_string() const;
};

}
