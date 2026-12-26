#include "sparse.hpp"

#include <utility>

namespace lmx::runtime {

SparseMatrixObj::SparseMatrixObj(lmcas::sparse::Matrix matrix) noexcept
    : Object(ObjectKind::Sparse), matrix_(std::move(matrix)) {}

bool SparseMatrixObj::equals(const SparseMatrixObj& other) const noexcept {
    return lmcas::sparse::same_structure(matrix_, other.matrix_);
}

std::size_t SparseMatrixObj::hash() const noexcept {
    return lmcas::sparse::structural_hash(matrix_);
}

std::string SparseMatrixObj::to_string() const {
    return "sparse(" + std::to_string(matrix_.rows()) + "x" +
           std::to_string(matrix_.columns()) + ", stored_entries=" +
           std::to_string(matrix_.stored_entries()) + ")";
}

} // namespace lmx::runtime
