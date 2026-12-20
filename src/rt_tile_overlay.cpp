// 3D world-space tile & floating-origin border HUD implementation.
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_tile_overlay.hpp"

#define ImTextureID ImU64
#include <imgui.h>
#include <reshade.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>


namespace erdlss {

void DrawWorldTileBordersHud(const float vp[16], const float cam[3], const float orig[3], uint64_t orig_epoch,
                             uint64_t origin_snaps) {
  ImDrawList* const dl = ImGui::GetBackgroundDrawList();
  if (dl == nullptr) return;

  const ImVec2 disp = ImGui::GetIO().DisplaySize;
  if (disp.x < 64.0f || disp.y < 64.0f) return;

  auto to_clip = [&](float wx, float wy, float wz, float out[4]) {
    const float rx = wx - cam[0];
    const float ry = wy - cam[1];
    const float rz = wz - cam[2];
    out[0] = vp[0] * rx + vp[1] * ry + vp[2] * rz + vp[3];
    out[1] = vp[4] * rx + vp[5] * ry + vp[6] * rz + vp[7];
    out[2] = vp[8] * rx + vp[9] * ry + vp[10] * rz + vp[11];
    out[3] = vp[12] * rx + vp[13] * ry + vp[14] * rz + vp[15];
  };

  auto clip_to_screen = [&](const float c[4]) -> ImVec2 {
    const float inv_w = 1.0f / c[3];
    const float nx = c[0] * inv_w;
    const float ny = c[1] * inv_w;
    return ImVec2((nx * 0.5f + 0.5f) * disp.x, (0.5f - ny * 0.5f) * disp.y);
  };

  auto draw_seg = [&](float ax, float ay, float az, float bx, float by, float bz, ImU32 col, float thick) {
    float ca[4], cb[4];
    to_clip(ax, ay, az, ca);
    to_clip(bx, by, bz, cb);
    constexpr float kNearW = 0.35f;
    if (ca[3] < kNearW && cb[3] < kNearW) return;
    if (ca[3] < kNearW) {
      const float t = (kNearW - ca[3]) / (cb[3] - ca[3]);
      for (int i = 0; i < 4; ++i) ca[i] += t * (cb[i] - ca[i]);
    } else if (cb[3] < kNearW) {
      const float t = (kNearW - cb[3]) / (ca[3] - cb[3]);
      for (int i = 0; i < 4; ++i) cb[i] += t * (ca[i] - cb[i]);
    }
    const ImVec2 sa = clip_to_screen(ca);
    const ImVec2 sb = clip_to_screen(cb);
    if ((sa.x < -disp.x && sb.x < -disp.x) || (sa.x > 2.0f * disp.x && sb.x > 2.0f * disp.x) ||
        (sa.y < -disp.y && sb.y < -disp.y) || (sa.y > 2.0f * disp.y && sb.y > 2.0f * disp.y))
      return;
    dl->AddLine(sa, sb, col, thick);
  };

  auto draw_label_3d = [&](float wx, float wy, float wz, ImU32 col, const char* text) {
    float c[4];
    to_clip(wx, wy, wz, c);
    if (c[3] < 2.0f || c[3] > 320.0f) return;
    const ImVec2 s = clip_to_screen(c);
    if (s.x < 10.0f || s.x > disp.x - 120.0f || s.y < 10.0f || s.y > disp.y - 24.0f) return;
    const ImVec2 sz = ImGui::CalcTextSize(text);
    dl->AddRectFilled(ImVec2(s.x - 4.0f, s.y - 2.0f), ImVec2(s.x + sz.x + 4.0f, s.y + sz.y + 2.0f),
                      IM_COL32(12, 14, 18, 185), 3.0f);
    dl->AddText(s, col, text);
  };

  const float sx = cam[0] - orig[0];
  const float sy = cam[1] - orig[1];
  const float sz = cam[2] - orig[2];
  const float y0 = cam[1] - 1.8f;

  // 1. Subtle 32 m ground grid (ER floating-origin / RtPropBlas near-chunk grid) within +-96 m.
  const ImU32 col_32 = IM_COL32(90, 235, 130, 75);
  const float base32_x = std::floor(sx / 32.0f) * 32.0f;
  const float base32_z = std::floor(sz / 32.0f) * 32.0f;
  for (int i = -3; i <= 4; ++i) {
    const float gx = base32_x + static_cast<float>(i) * 32.0f;
    const int m = (static_cast<int>(std::llround(gx)) % 128 + 128) % 128;
    if (m == 0) continue;  // covered by 256 m gold/cyan borders
    const float wx = gx + orig[0];
    for (int s = -3; s < 3; ++s) {
      const float wz0 = base32_z + static_cast<float>(s) * 32.0f + orig[2];
      draw_seg(wx, y0, wz0, wx, y0, wz0 + 32.0f, col_32, 1.0f);
    }
  }
  for (int i = -3; i <= 4; ++i) {
    const float gz = base32_z + static_cast<float>(i) * 32.0f;
    const int m = (static_cast<int>(std::llround(gz)) % 128 + 128) % 128;
    if (m == 0) continue;
    const float wz = gz + orig[2];
    for (int s = -3; s < 3; ++s) {
      const float wx0 = base32_x + static_cast<float>(s) * 32.0f + orig[0];
      draw_seg(wx0, y0, wz, wx0 + 32.0f, y0, wz, col_32, 1.0f);
    }
  }

  // Helper to draw a 256 m plane fence along X = const or Z = const.
  auto draw_fence = [&](bool along_x, float stable_coord, ImU32 col_main, ImU32 col_post, float height,
                        const char* prefix) {
    const float span = 256.0f;
    const float step = 32.0f;
    const float center_other = along_x ? sz : sx;
    const float start_o = std::floor((center_other - span) / step) * step;
    const int segs = static_cast<int>((2.0f * span) / step);
    const float fixed_w = stable_coord + (along_x ? orig[0] : orig[2]);
    for (int s = 0; s < segs; ++s) {
      const float o0 = start_o + static_cast<float>(s) * step + (along_x ? orig[2] : orig[0]);
      const float o1 = o0 + step;
      if (along_x) {
        draw_seg(fixed_w, y0, o0, fixed_w, y0, o1, col_main, 2.2f);
        draw_seg(fixed_w, y0 + height * 0.4f, o0, fixed_w, y0 + height * 0.4f, o1, col_post, 1.3f);
        draw_seg(fixed_w, y0 + height, o0, fixed_w, y0 + height, o1, col_post, 1.2f);
        draw_seg(fixed_w, y0 - 4.0f, o0, fixed_w, y0 + height, o0, col_post, 1.2f);
      } else {
        draw_seg(o0, y0, fixed_w, o1, y0, fixed_w, col_main, 2.2f);
        draw_seg(o0, y0 + height * 0.4f, fixed_w, o1, y0 + height * 0.4f, fixed_w, col_post, 1.3f);
        draw_seg(o0, y0 + height, fixed_w, o1, y0 + height, fixed_w, col_post, 1.2f);
        draw_seg(o0, y0 - 4.0f, fixed_w, o0, y0 + height, fixed_w, col_post, 1.2f);
      }
    }
    char lbl[64];
    std::snprintf(lbl, sizeof(lbl), "%s %c=%.0fm", prefix, along_x ? 'X' : 'Z', stable_coord);
    if (along_x)
      draw_label_3d(fixed_w, y0 + 5.0f, cam[2], col_main, lbl);
    else
      draw_label_3d(cam[0], y0 + 5.0f, fixed_w, col_main, lbl);
  };

  // 2. Gold vertical fences at +-128 + 256*k (FromSoft m60 256 m map tile borders).
  const ImU32 col_gold = IM_COL32(255, 200, 55, 220);
  const ImU32 col_gold_post = IM_COL32(255, 190, 45, 105);
  const float edge_x0 = std::floor((sx - 128.0f) / 256.0f) * 256.0f + 128.0f;
  const float edge_z0 = std::floor((sz - 128.0f) / 256.0f) * 256.0f + 128.0f;
  for (int k = 0; k <= 1; ++k) {
    const float ex = edge_x0 + static_cast<float>(k) * 256.0f;
    if (std::fabs(ex - sx) <= 300.0f) draw_fence(true, ex, col_gold, col_gold_post, 36.0f, "TILE");
    const float ez = edge_z0 + static_cast<float>(k) * 256.0f;
    if (std::fabs(ez - sz) <= 300.0f) draw_fence(false, ez, col_gold, col_gold_post, 36.0f, "TILE");
  }

  // 3. Cyan fences at 256*k (tile centers / RtPropBlas far-chunk grid).
  const ImU32 col_cyan = IM_COL32(60, 225, 255, 175);
  const ImU32 col_cyan_post = IM_COL32(60, 215, 255, 75);
  const float grid_x0 = std::floor(sx / 256.0f) * 256.0f;
  const float grid_z0 = std::floor(sz / 256.0f) * 256.0f;
  for (int k = 0; k <= 1; ++k) {
    const float gx = grid_x0 + static_cast<float>(k) * 256.0f;
    if (std::fabs(gx - sx) <= 280.0f) draw_fence(true, gx, col_cyan, col_cyan_post, 14.0f, "GRID");
    const float gz = grid_z0 + static_cast<float>(k) * 256.0f;
    if (std::fabs(gz - sz) <= 280.0f) draw_fence(false, gz, col_cyan, col_cyan_post, 14.0f, "GRID");
  }

  auto dist_to_grid = [](float v, float phase) {
    const float m = std::fmod(std::fmod(v - phase, 256.0f) + 256.0f, 256.0f);
    return (std::min)(m, 256.0f - m);
  };
  const int tile_x = static_cast<int>(std::floor((sx + 128.0f) / 256.0f));
  const int tile_z = static_cast<int>(std::floor((sz + 128.0f) / 256.0f));
  char lines[5][160];
  std::snprintf(lines[0], sizeof(lines[0]), "ER local cam:  (%7.1f, %6.1f, %7.1f)", cam[0], cam[1], cam[2]);
  std::snprintf(lines[1], sizeof(lines[1]), "Stable world:  (%7.1f, %6.1f, %7.1f)  tile=(%d, %d)", sx, sy, sz, tile_x,
                tile_z);
  std::snprintf(lines[2], sizeof(lines[2]), "Origin accum:  (%6.0f, %5.0f, %6.0f)  epoch=%llu  snaps=%llu", orig[0],
                orig[1], orig[2], static_cast<unsigned long long>(orig_epoch),
                static_cast<unsigned long long>(origin_snaps));
  std::snprintf(lines[3], sizeof(lines[3]), "Gold 256m edge (+-128): dX=%5.1fm  dZ=%5.1fm", dist_to_grid(sx, 128.0f),
                dist_to_grid(sz, 128.0f));
  std::snprintf(lines[4], sizeof(lines[4]), "Cyan 256m grid (0):     dX=%5.1fm  dZ=%5.1fm", dist_to_grid(sx, 0.0f),
                dist_to_grid(sz, 0.0f));

  const float line_h = ImGui::GetTextLineHeightWithSpacing();
  float max_w = 0.0f;
  for (const auto& line : lines) max_w = (std::max)(max_w, ImGui::CalcTextSize(line).x);
  const float pad = 10.0f;
  const float box_w = max_w + pad * 2.0f;
  const float box_h = line_h * IM_ARRAYSIZE(lines) + pad * 2.0f;
  const ImVec2 p0(disp.x - box_w - 16.0f, 16.0f);
  const ImVec2 p1(p0.x + box_w, p0.y + box_h);
  dl->AddRectFilled(p0, p1, IM_COL32(12, 14, 18, 185), 6.0f);
  dl->AddRect(p0, p1, IM_COL32(255, 200, 55, 160), 6.0f, 0, 1.2f);
  for (int i = 0; i < IM_ARRAYSIZE(lines); ++i) {
    ImU32 tc = IM_COL32(230, 235, 240, 240);
    if (i == 3) tc = col_gold;
    if (i == 4) tc = col_cyan;
    dl->AddText(ImVec2(p0.x + pad, p0.y + pad + line_h * static_cast<float>(i)), tc, lines[i]);
  }
}

}  // namespace erdlss
