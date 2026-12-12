#include "literal.hpp"

#include <algorithm>
#include <functional>
#include <sstream>

using namespace lmx::runtime;

namespace {
void combine_hash(std::size_t& seed, const std::size_t value) noexcept {
    seed ^= value + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
}

bool set_element_equal(const Value& lhs, const Value& rhs) {
    return lhs == rhs;
}

std::size_t set_element_hash(const Value& value) {
    return value.hash();
}
}

LiteralObj::LiteralObj(const Kind kind, std::vector<Value> elements)
    : Object(ObjectKind::Literal), kind_(kind), elements_(std::move(elements)) {
    if (kind_ == Kind::Set) {
        auto output = elements_.begin();
        for (auto input = elements_.begin(); input != elements_.end(); ++input) {
            if (std::none_of(elements_.begin(), output,
                             [&](const Value& existing) {
                                 return set_element_equal(existing, *input);
                             })) {
                if (output != input) *output = std::move(*input);
                ++output;
            }
        }
        elements_.erase(output, elements_.end());
    }
}

bool LiteralObj::contains(const Value& value) const {
    if (kind_ == Kind::Set) {
        return std::any_of(elements_.begin(), elements_.end(),
                           [&](const Value& element) {
                               return set_element_equal(element, value);
                           });
    }
    return false;
}

bool LiteralObj::equals(const LiteralObj& other) const {
    if (kind_ != other.kind_ || elements_.size() != other.elements_.size()) return false;
    if (kind_ != Kind::Set) return elements_ == other.elements_;
    return std::all_of(elements_.begin(), elements_.end(), [&](const Value& value) {
        return other.contains(value);
    });
}

std::size_t LiteralObj::hash() const {
    if (kind_ == Kind::Tuple) {
        std::size_t result = std::hash<size_t>{}(elements_.size());
        for (const auto& value : elements_) combine_hash(result, value.hash());
        return result;
    }
    std::size_t result = std::hash<unsigned>{}(static_cast<unsigned>(kind_));
    std::size_t unordered = 0;
    for (const auto& value : elements_)
        unordered ^= set_element_hash(value);
    combine_hash(result, unordered);
    return result;
}
std::vector<Value> LiteralObj::union_elements(const LiteralObj& other) const {
    std::vector<Value> result = elements_;
    result.reserve(elements_.size() + other.elements_.size());
    for (const auto& value : other.elements_) {
        if (std::none_of(result.begin(), result.end(),
                         [&](const Value& existing) {
                             return set_element_equal(existing, value);
                         }))
            result.push_back(value);
    }
    return result;
}

std::vector<Value> LiteralObj::intersection_elements(
    const LiteralObj& other) const {
    std::vector<Value> result;
    result.reserve(std::min(elements_.size(), other.elements_.size()));
    for (const auto& value : elements_) {
        if (other.contains(value)) result.push_back(value);
    }
    return result;
}

std::vector<Value> LiteralObj::difference_elements(
    const LiteralObj& other) const {
    std::vector<Value> result;
    result.reserve(elements_.size());
    for (const auto& value : elements_) {
        if (!other.contains(value)) result.push_back(value);
    }
    return result;
}

std::vector<Value> LiteralObj::symmetric_difference_elements(
    const LiteralObj& other) const {
    auto result = difference_elements(other);
    auto right_only = other.difference_elements(*this);
    result.reserve(result.size() + right_only.size());
    result.insert(result.end(), right_only.begin(), right_only.end());
    return result;
}

bool LiteralObj::subset_of(const LiteralObj& other) const {
    return std::all_of(elements_.begin(), elements_.end(),
                       [&](const Value& value) {
                           return other.contains(value);
                       });
}

std::string LiteralObj::to_string() const {
    std::ostringstream out;
    const char open = kind_ == Kind::Set ? '{' : '(';
    const char close = kind_ == Kind::Set ? '}' : ')';
    out << open;
    for (std::size_t i = 0; i < elements_.size(); ++i) {
        if (i != 0) out << ", ";
        out << elements_[i].to_string();
    }
    if (kind_ == Kind::Tuple && elements_.size() == 1) out << ',';
    out << close;
    return out.str();
}
