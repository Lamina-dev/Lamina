
#include "array.hpp"

namespace lmx::runtime {

ArrayObj::ArrayObj(const ArrayObj& other)
    : Object(ObjectKind::Array), arr(other.arr) {}

ArrayObj* ArrayObj::clone() const {
    return new ArrayObj(*this);
}

}
