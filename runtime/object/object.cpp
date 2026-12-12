#include "object.hpp"

#include "array.hpp"
#include "code_module.hpp"
#include "StringObj.hpp"
#include "math_error.hpp"
#include "adt.hpp"
#include "literal.hpp"
#include "tuple.hpp"
#include "table.hpp"
#include "random.hpp"
#include "sparse.hpp"
#include "assumptions.hpp"
#include "rule.hpp"

using namespace lmx::runtime;

Object::Object(const uint32_t kind) noexcept: kind(kind) {}

std::string Object::to_string(Object *obj) {
    if (!obj) return "Null";
    switch (obj->get_kind()) {
    case ObjectKind::SymbolicFunction:
        return static_cast<SymbolicFunctionObj*>(obj)->to_string();
    case ObjectKind::Rule:
        return static_cast<RuleObj*>(obj)->to_string();
    case ObjectKind::Object: {
        return "<Object:" + std::to_string(reinterpret_cast<LmInt>(obj)) + ">";
    }
    case ObjectKind::Code  : {
        return reinterpret_cast<CodeModuleObj*>(obj)->to_string();
    }
    case ObjectKind::String: {
        return reinterpret_cast<StringObj*>(obj)->to_string();
    }
    case ObjectKind::Table : {
        return reinterpret_cast<TableObj*>(obj)->to_string();
    }
    case ObjectKind::Array : {
        std::string result = "[";
        const auto& values = static_cast<const ArrayObj*>(obj)->values();
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (i != 0) result += ", ";
            result += values[i].to_string();
        }
        return result + "]";
    }
    case ObjectKind::Tuple: {
        return reinterpret_cast<TupleObj*>(obj)->to_string();
    }
    case ObjectKind::MathError: {
        return static_cast<MathErrorObj*>(obj)->to_string();
    }
    case ObjectKind::Adt: {
        return reinterpret_cast<AdtObj*>(obj)->to_string();
    }
    case ObjectKind::Literal: {
        return reinterpret_cast<LiteralObj*>(obj)->to_string();
    }
    case ObjectKind::Random: {
        return reinterpret_cast<RandomObj*>(obj)->to_string();
    }
    case ObjectKind::Sparse:
        return reinterpret_cast<SparseMatrixObj*>(obj)->to_string();
    case ObjectKind::Assumptions:
        return reinterpret_cast<AssumptionsObj*>(obj)->to_string();
    default:
        return "";
    }
    return {};
}

Object::~Object() noexcept = default;

uint32_t Object::get_kind() const noexcept {
    return this->kind;
}

Object *Object::get() noexcept {
    rc++;
    return this;
}

void Object::release() noexcept {
    if (--rc <= 0) {
        switch (kind) {
        case ObjectKind::SymbolicFunction:
            delete static_cast<SymbolicFunctionObj*>(this);
            return;
        case ObjectKind::Rule:
            delete static_cast<RuleObj*>(this);
            return;
        case ObjectKind::Object: {
            delete this;
            return;
        }
        case ObjectKind::Code  : {
            delete reinterpret_cast<CodeModuleObj*>(this);
            return;
        }
        case ObjectKind::String: {
            delete reinterpret_cast<StringObj*>(this);
            return;
        }
        case ObjectKind::Table : {
            delete reinterpret_cast<TableObj*>(this);
            return;
        }
        case ObjectKind::Array : {
            delete reinterpret_cast<ArrayObj*>(this);
            return;
        }
        case ObjectKind::Tuple: {
            delete reinterpret_cast<TupleObj*>(this);
            return;
        }
        case ObjectKind::MathError: {
            delete static_cast<MathErrorObj*>(this);
            return;
        }
        case ObjectKind::Adt: {
            delete reinterpret_cast<AdtObj*>(this);
            return;
        }
        case ObjectKind::Literal: {
            delete reinterpret_cast<LiteralObj*>(this);
            return;
        }
        case ObjectKind::Random: {
            delete reinterpret_cast<RandomObj*>(this);
            return;
        }
        case ObjectKind::Sparse:
            delete reinterpret_cast<SparseMatrixObj*>(this);
            return;
        case ObjectKind::Assumptions:
            delete reinterpret_cast<AssumptionsObj*>(this);
            return;
        default:
            return;
        }
    }
}
