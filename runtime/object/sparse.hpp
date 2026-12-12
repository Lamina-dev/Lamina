#pragma once

#include "object.hpp"
#include <lmcas/sparse.hpp>

#include <cstddef>
#include <string>

namespace lmx::runtime {

class SparseMatrixObj final : public Object {
    lmcas::sparse::Matrix matrix_;

public:
    explicit SparseMatrixObj(lmcas::sparse::Matrix matrix) noexcept;

    SparseMatrixObj(const SparseMatrixObj&) = delete;
    SparseMatrixObj& operator=(const SparseMatrixObj&) = delete;

    [[nodiscard]] const lmcas::sparse::Matrix& matrix() const noexcept { return matrix_; }
    [[nodiscard]] bool valid() const noexcept { return static_cast<bool>(matrix_); }
    [[nodiscard]] bool equals(const SparseMatrixObj& other) const noexcept;
    [[nodiscard]] std::size_t hash() const noexcept;
    [[nodiscard]] std::string to_string() const;
};

} // namespace lmx::runtime
