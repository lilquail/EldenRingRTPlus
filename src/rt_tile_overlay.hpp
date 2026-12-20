// 3D world-space tile & floating-origin border HUD drawn on ImGui's background draw list.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

namespace erdlss {

void DrawWorldTileBordersHud(const float vp[16], const float cam[3], const float orig[3], uint64_t orig_epoch,
                             uint64_t origin_snaps);

}  // namespace erdlss
