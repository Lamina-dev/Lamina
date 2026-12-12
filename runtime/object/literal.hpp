#pragma once

#include "object.hpp"
#include "value.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace lmx::runtime {

class LiteralObj : public Object {
public:
    enum class Kind : uint8_t {
        Tuple,
        Set,
    };

    LiteralObj(Kind kind, std::vector<Value> elements);

    [[nodiscard]] Kind literal_kind() const noexcept { return kind_; }
    [[nodiscard]] const std::vector<Value>& elements() const noexcept { return elements_; }
    [[nodiscard]] bool contains(const Value& value) const;
    [[nodiscard]] bool equals(const LiteralObj& other) const;
    [[nodiscard]] std::size_t hash() const;
    [[nodiscard]] std::string to_string() const;
    [[nodiscard]] std::vector<Value> union_elements(const LiteralObj& other) const;
    [[nodiscard]] std::vector<Value> intersection_elements(const LiteralObj& other) const;
    [[nodiscard]] std::vector<Value> difference_elements(const LiteralObj& other) const;
    [[nodiscard]] std::vector<Value> symmetric_difference_elements(const LiteralObj& other) const;
    [[nodiscard]] bool subset_of(const LiteralObj& other) const;

private:
    Kind kind_;
    std::vector<Value> elements_;
};

}
