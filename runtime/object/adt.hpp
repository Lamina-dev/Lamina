#pragma once

#include "object.hpp"
#include "value.hpp"

#include <string>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace lmx::runtime {

class AdtObj : public Object {
    std::string type_name_;
    std::string constructor_;
    std::vector<Value> fields_;
    std::shared_ptr<const ParsedContract> declared_type_;

    friend void declare_value_type(Value& value, const NativeContract& contract);

public:
    AdtObj(std::string type_name,
           std::string constructor,
           std::vector<Value> fields,
           std::shared_ptr<const ParsedContract> declared_type = {}) noexcept;

    [[nodiscard]] const std::string& type_name() const noexcept { return type_name_; }
    [[nodiscard]] const std::string& constructor() const noexcept { return constructor_; }
    [[nodiscard]] const std::vector<Value>& fields() const noexcept { return fields_; }
    [[nodiscard]] const std::shared_ptr<const ParsedContract>& declared_type() const noexcept {
        return declared_type_;
    }
    [[nodiscard]] const Value* field(std::size_t index) const noexcept;
    [[nodiscard]] bool equals(const AdtObj& other) const;
    [[nodiscard]] std::size_t hash() const;
    [[nodiscard]] std::string to_string() const;
};

}
