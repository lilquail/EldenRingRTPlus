// Internal shared constants and helpers for RtHitScene translation units.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "d3d12_util.hpp"
#include "rt_hit_scene.hpp"

namespace erdlss::hit_scene_internal {

// Single b0 root constant for the snapshot pixel shader.
enum BakeMode : uint32_t { kLinear, kDecodeSrgb, kCoverage, kFoliage, kFoliageDecodeSrgb };

inline bool IsSrgb(DXGI_FORMAT format) {
  switch (format) {
    case DXGI_FORMAT_BC1_UNORM_SRGB:
    case DXGI_FORMAT_BC2_UNORM_SRGB:
    case DXGI_FORMAT_BC3_UNORM_SRGB:
    case DXGI_FORMAT_BC7_UNORM_SRGB:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
      return true;
    default:
      return false;
  }
}

// Resolves a safe 2D color SRV format for ER's diffuse prop textures and reports whether manual sRGB->linear is needed.
inline bool ResolvePropTexSrvFormat(DXGI_FORMAT res_fmt, DXGI_FORMAT* out_srv_fmt, bool* out_manual_srgb) {
  *out_manual_srgb = false;
  if (IsSrgb(res_fmt)) {
    *out_srv_fmt = res_fmt;
    return true;
  }
  switch (res_fmt) {
    case DXGI_FORMAT_BC1_TYPELESS:
      *out_srv_fmt = DXGI_FORMAT_BC1_UNORM_SRGB;
      return true;
    case DXGI_FORMAT_BC2_TYPELESS:
      *out_srv_fmt = DXGI_FORMAT_BC2_UNORM_SRGB;
      return true;
    case DXGI_FORMAT_BC3_TYPELESS:
      *out_srv_fmt = DXGI_FORMAT_BC3_UNORM_SRGB;
      return true;
    case DXGI_FORMAT_BC7_TYPELESS:
      *out_srv_fmt = DXGI_FORMAT_BC7_UNORM_SRGB;
      return true;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
      *out_srv_fmt = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
      return true;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
      *out_srv_fmt = DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
      return true;
    case DXGI_FORMAT_BC1_UNORM:
    case DXGI_FORMAT_BC2_UNORM:
    case DXGI_FORMAT_BC3_UNORM:
    case DXGI_FORMAT_BC7_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_B8G8R8A8_UNORM:
      *out_srv_fmt = res_fmt;
      *out_manual_srgb = true;
      return true;
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R11G11B10_FLOAT:
    case DXGI_FORMAT_BC6H_UF16:
    case DXGI_FORMAT_BC6H_SF16:
      *out_srv_fmt = res_fmt;
      return true;
    default:
      return false;
  }
}

// Prefer UNORM for raw channels. A fully typed sRGB resource keeps its original
// view format for cutouts (alpha is linear either way).
inline bool ResolveAlphaTexSrvFormat(DXGI_FORMAT res_fmt, DXGI_FORMAT* out_srv_fmt) {
  if (IsSrgb(res_fmt)) {
    *out_srv_fmt = res_fmt;
    return true;
  }
  switch (res_fmt) {
    case DXGI_FORMAT_BC1_TYPELESS:
    case DXGI_FORMAT_BC1_UNORM:
      *out_srv_fmt = DXGI_FORMAT_BC1_UNORM;
      return true;
    case DXGI_FORMAT_BC2_TYPELESS:
    case DXGI_FORMAT_BC2_UNORM:
      *out_srv_fmt = DXGI_FORMAT_BC2_UNORM;
      return true;
    case DXGI_FORMAT_BC4_TYPELESS:
    case DXGI_FORMAT_BC4_UNORM:
      *out_srv_fmt = DXGI_FORMAT_BC4_UNORM;
      return true;
    case DXGI_FORMAT_BC3_TYPELESS:
    case DXGI_FORMAT_BC3_UNORM:
      *out_srv_fmt = DXGI_FORMAT_BC3_UNORM;
      return true;
    case DXGI_FORMAT_BC7_TYPELESS:
    case DXGI_FORMAT_BC7_UNORM:
      *out_srv_fmt = DXGI_FORMAT_BC7_UNORM;
      return true;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
      *out_srv_fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
      return true;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_UNORM:
      *out_srv_fmt = DXGI_FORMAT_B8G8R8A8_UNORM;
      return true;
    case DXGI_FORMAT_R8_TYPELESS:
    case DXGI_FORMAT_R8_UNORM:
      *out_srv_fmt = DXGI_FORMAT_R8_UNORM;
      return true;
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
      *out_srv_fmt = res_fmt;
      return true;
    default:
      return false;
  }
}

inline uint16_t FloatToHalf(float v) {
  if (!std::isfinite(v)) return 0;
  uint32_t f = 0;
  std::memcpy(&f, &v, sizeof(f));
  const uint32_t sign = (f >> 16u) & 0x8000u;
  int32_t exp = static_cast<int32_t>((f >> 23u) & 0xFFu) - 127 + 15;
  uint32_t mant = f & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    return static_cast<uint16_t>(sign | (mant >> shift));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | (mant >> 13u));
}

inline uint32_t PackHalf2(float x, float y) {
  return static_cast<uint32_t>(FloatToHalf(x)) | (static_cast<uint32_t>(FloatToHalf(y)) << 16u);
}

// VS b11 acts on the mesh UV first. PS b1 then tiles each texture independently.
inline RtMapBinding BindPropMap(uint32_t handle, const float* scroll, const float* tile) {
  return {handle, PackHalf2(scroll[0] * tile[0], scroll[1] * tile[1]),
          PackHalf2(scroll[2] * tile[0] + tile[2], scroll[3] * tile[1] + tile[3])};
}

constexpr D3D12_RESOURCE_STATES kAllShaderResource =
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

}  // namespace erdlss::hit_scene_internal
