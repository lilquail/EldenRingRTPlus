// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "d3d12_util.hpp"

namespace erdlss::prop_blas_internal {

using erdlss::AlignUp256;
using erdlss::AlignUp64K;

inline bool SameTransform3x3(const float a[3][4], const float b[3][4], float eps = 0.05f) {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      if (std::fabs(a[r][c] - b[r][c]) > eps) return false;
    }
  }
  return true;
}

inline bool SameTransform(const float a[3][4], const float b[3][4]) {
  const float dx = a[0][3] - b[0][3];
  const float dy = a[1][3] - b[1][3];
  const float dz = a[2][3] - b[2][3];
  return (dx * dx + dy * dy + dz * dz) < (0.02f * 0.02f) && SameTransform3x3(a, b, 0.02f);
}

// Only the prefix is sorted by X. Visit the bounded append tail too, stopping when the caller
// accepts a placement or finds an ambiguous native material.
template <class Bucket, class Visit>
bool VisitMatching(Bucket& bucket, const float transform[3][4], Visit visit) {
  auto& items = bucket.items;
  auto tail = items.begin() + static_cast<ptrdiff_t>(bucket.sorted_count);
  const float x = transform[0][3];
  auto check = [&](auto& kp) { return !SameTransform(kp.rec.transform, transform) || visit(kp); };
  auto it = std::lower_bound(items.begin(), tail, x - 0.02f,
                             [](const auto& kp, float min_x) { return kp.rec.transform[0][3] < min_x; });
  for (; it != tail && it->rec.transform[0][3] <= x + 0.02f; ++it) {
    if (!check(*it)) return false;
  }
  return std::all_of(tail, items.end(), check);
}

inline bool TransformValid(const float m[3][4]) {
  for (int r = 0; r < 3; ++r) {
    float row_sq = 0.0f;
    for (int c = 0; c < 4; ++c) {
      if (!std::isfinite(m[r][c])) return false;
      if (c < 3) row_sq += m[r][c] * m[r][c];
    }
    if (row_sq < 0.01f || row_sq > 100.0f) return false;
  }
  return true;
}

inline float PropTransformDet(const float m[3][4]) {
  return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
         m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
         m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
}

}  // namespace erdlss::prop_blas_internal
