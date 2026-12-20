// RtHitScene helper shaders:
// 1. Snapshot material maps and bake coverage from game textures without changing their resource state.
// 2. VSCaptureDirLight / PSCaptureDirLight (vs_6_5 / ps_6_5): zero-transition 1x1 GPU reader for ER's
//    DEFAULT-heap cbLight (b5 at GXLightAcc_DDirLightShadowed1).
// SPDX-License-Identifier: MIT

#ifdef RTHITSCENE_BAKE_ONLY

Texture2D<float4> g_srcTex : register(t0);
SamplerState g_linearClamp : register(s0);

cbuffer BakeAlbedoCB : register(b0) {
  uint g_bakeMode;  // BakeMode in rt_hit_scene_internal.hpp
};

struct VsOut {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD0;
};

VsOut VSBakeAlbedo(uint vid : SV_VertexID) {
  VsOut o;
  o.uv = float2((vid << 1) & 2, vid & 2);
  o.pos = float4(o.uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
  return o;
}

float3 SrgbToLinear(float3 s) {
  const float3 lo = s / 12.92f;
  const float3 hi = pow(max((s + 0.055f) / 1.055f, 0.0f), 2.4f);
  return lerp(lo, hi, step(0.04045f, s));
}

float4 PSBakeAlbedo(VsOut i) : SV_Target0 {
  if (g_bakeMode >= 3u) {
    // Alpha-weighted linear diffuse RGB bake (row y=1 of 2048x2 albedo_palette):
    // Point-loads an 8x8 mip-0 grid (zero bilinear black-padding bleed across cutout edges) and averages
    // linear RGB across ONLY opaque texels (a >= 0.30).
    const bool doSrgb = g_bakeMode == 4u;
    uint texW = 1u, texH = 1u;
    g_srcTex.GetDimensions(texW, texH);
    const float fw = float(max(texW, 1u));
    const float fh = float(max(texH, 1u));
    float3 rgbSum = float3(0.0f, 0.0f, 0.0f);
    float wSum = 0.0f;
    [unroll]
    for (uint y = 0u; y < 8u; ++y) {
      [unroll]
      for (uint x = 0u; x < 8u; ++x) {
        const float2 uv = (float2(x, y) + 0.5f) * (1.0f / 8.0f);
        const int tx = min(int(uv.x * fw), int(max(texW, 1u)) - 1);
        const int ty = min(int(uv.y * fh), int(max(texH, 1u)) - 1);
        const float4 s = g_srcTex.Load(int3(tx, ty, 0));
        if (s.a >= 0.30f) {
          float3 c = max(s.rgb, float3(0.0f, 0.0f, 0.0f));
          if (doSrgb) c = SrgbToLinear(saturate(c));
          rgbSum += c * s.a;
          wSum += s.a;
        }
      }
    }
    if (wSum <= 1e-4f) return float4(0.18f, 0.18f, 0.18f, 0.0f);
    const float3 avg = clamp(rgbSum / wSum, float3(0.02f, 0.02f, 0.02f), float3(0.95f, 0.95f, 0.95f));
    return float4(avg, 1.0f);
  }
  if (g_bakeMode == 2u) {
    // Alpha coverage bake (row y=0 of 2048x2 albedo_palette):
    // 8x8 stratified mip-0 alpha grid -> exact opaque fraction at alphaRef = {0.30, 0.50, 0.70}, w = 1.0 (baked).
    float3 cov = float3(0.0f, 0.0f, 0.0f);
    [unroll]
    for (uint y = 0u; y < 8u; ++y) {
      [unroll]
      for (uint x = 0u; x < 8u; ++x) {
        const float2 uv = (float2(x, y) + 0.5f) * (1.0f / 8.0f);
        const float a = g_srcTex.SampleLevel(g_linearClamp, uv, 0.0f).a;
        cov.x += (a >= 0.30f) ? 1.0f : 0.0f;
        cov.y += (a >= 0.50f) ? 1.0f : 0.0f;
        cov.z += (a >= 0.70f) ? 1.0f : 0.0f;
      }
    }
    return float4(cov * (1.0f / 64.0f), 1.0f);
  }
  // Pixel derivatives select the source mip for the snapshot footprint.
  float4 sampleValue = g_srcTex.Sample(g_linearClamp, i.uv);
  if (g_bakeMode == 1u) sampleValue.rgb = SrgbToLinear(sampleValue.rgb);
  return sampleValue;
}

#elif defined(RTHITSCENE_SUN_ONLY)

// Zero-transition 1x1 ps_6_5 GPU reader for ER's DEFAULT-heap cbLight (b5 at GXLightAcc_DDirLightShadowed1).
cbuffer ErCbLight : register(b0) {
  float4 g_vec0;  // +0:  FC_DirLight[0].Vec_0 (world dir toward sun)
  float4 g_vec1;  // +16: FC_DirLight[0].Vec_1
  float4 g_vec2;  // +32
  float4 g_vec3;  // +48
  float4 g_col0;  // +64: FC_DirLight[0].Col_0 (sun irradiance before 1/PI & preExposure)
  float4 g_col1;  // +80: FC_DirLight[0].Col_1
};

RWByteAddressBuffer g_outSun : register(u0);

struct VsOutSun {
  float4 pos : SV_Position;
};

VsOutSun VSCaptureDirLight(uint vid : SV_VertexID) {
  VsOutSun o;
  const float2 uv = float2((vid << 1) & 2, vid & 2);
  o.pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
  return o;
}

void PSCaptureDirLight(VsOutSun i) {
  if (uint(i.pos.x) != 0u || uint(i.pos.y) != 0u) return;
  g_outSun.Store4(0u, asuint(g_vec0));
  g_outSun.Store4(16u, asuint(g_vec1));
  g_outSun.Store4(32u, asuint(g_col0));
  g_outSun.Store4(48u, asuint(g_col1));
}

#else

#include "rt_er_light.hlsli"

StructuredBuffer<ErPointLight> g_erPoints : register(t0);
StructuredBuffer<ErSpotLight> g_erSpots : register(t1);
StructuredBuffer<uint> g_lightIndices : register(t2);        // ER t59: active tiled light indices (bit 31 = live)
StructuredBuffer<uint3> g_lightLookup : register(t3);        // ER t60: per-tile {offset, nPoint|(nSpot<<16), activeCheck}
RWStructuredBuffer<RtHitLight> g_outLights : register(u0);
RWBuffer<uint> g_activeMask : register(u1);                  // 4 uints: [0..1] = point 0..63, [2..3] = spot 0..63

cbuffer ExtractLightsCB : register(b0) {
  float4 g_camMat[4];     // ER cbLightAccParam.g_CameraMatrix (rows 0..2: view -> world)
  uint4 g_counts;         // x = pointCount, y = spotCount, z = heroCount (<=16), w = flags (bit 0: hasTileBufs, bit 1: hasLookup)
  float4 g_scaleParams;   // x = localGain, y = asfloat(tileCount), z = asfloat(maxIndices), w = unused
  RtHitLight g_heroLights[16];
};

bool IsTileLightActive(uint targetIdx, bool isSpot) {
  if (targetIdx >= 64u) return false;
  const uint word = (isSpot ? 2u : 0u) + (targetIdx >> 5u);
  return (g_activeMask[word] & (1u << (targetIdx & 31u))) != 0u;
}

float3 ViewToWorldPos(float3 pV) {
  return float3(dot(g_camMat[0].xyz, pV) + g_camMat[0].w,
                dot(g_camMat[1].xyz, pV) + g_camMat[1].w,
                dot(g_camMat[2].xyz, pV) + g_camMat[2].w);
}

float3 ViewToWorldDir(float3 dV) {
  return float3(dot(g_camMat[0].xyz, dV),
                dot(g_camMat[1].xyz, dV),
                dot(g_camMat[2].xyz, dV));
}

struct VsOut {
  float4 pos : SV_Position;
};

VsOut VSExtractHitLights(uint vid : SV_VertexID) {
  VsOut o;
  const float2 uv = float2((vid << 1) & 2, vid & 2);
  o.pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
  return o;
}

// Parallel zero-transition tile scanner: 64x64 viewport (4,096 threads across all SMs) scans 1-2 tiles per thread
// and wave-reduces active point/spot light IDs into g_activeMask[0..3], turning PSExtractHitLights into O(1).
void PSMarkActiveTileLights(VsOut i) {
  const uint tid = uint(i.pos.y) * 64u + uint(i.pos.x);
  const uint tileCount = asuint(g_scaleParams.y);
  const uint maxIndices = asuint(g_scaleParams.z);
  uint pLo = 0u, pHi = 0u, sLo = 0u, sHi = 0u;
  [loop]
  for (uint t = tid; t < tileCount; t += 4096u) {
    const uint3 lk = g_lightLookup[t];
    if (((lk.z & 0xFFFFu) + (lk.z >> 16u)) == 0u) continue;
    const uint nPoint = lk.y & 0xFFFFu;
    const uint nSpot = lk.y >> 16u;
    const uint pEnd = min(lk.x + nPoint, maxIndices);
    [loop]
    for (uint k = lk.x; k < pEnd; ++k) {
      const uint v = g_lightIndices[k];
      if ((v & 0x80000000u) != 0u) {
        const uint id = v & 0xFFFFu;
        if (id < 32u)
          pLo |= (1u << id);
        else if (id < 64u)
          pHi |= (1u << (id - 32u));
      }
    }
    const uint sBase = lk.x + nPoint;
    const uint sEnd = min(sBase + nSpot, maxIndices);
    [loop]
    for (uint ks = sBase; ks < sEnd; ++ks) {
      const uint v = g_lightIndices[ks];
      if ((v & 0x80000000u) != 0u) {
        const uint id = v & 0xFFFFu;
        if (id < 32u)
          sLo |= (1u << id);
        else if (id < 64u)
          sHi |= (1u << (id - 32u));
      }
    }
  }
  pLo = WaveActiveBitOr(pLo);
  pHi = WaveActiveBitOr(pHi);
  sLo = WaveActiveBitOr(sLo);
  sHi = WaveActiveBitOr(sHi);
  if (WaveIsFirstLane()) {
    if (pLo != 0u) InterlockedOr(g_activeMask[0], pLo);
    if (pHi != 0u) InterlockedOr(g_activeMask[1], pHi);
    if (sLo != 0u) InterlockedOr(g_activeMask[2], sLo);
    if (sHi != 0u) InterlockedOr(g_activeMask[3], sHi);
  }
}

// Dispatched over a 1x1 viewport with 0 RTVs: packs hero lights contiguously into [0..15] and active tiled
// lights contiguously into [16..63] (zero-terminated in each bank) so secondary-hit shaders early-out in O(active).
void PSExtractHitLights(VsOut i) {
  if (uint(i.pos.x) != 0u || uint(i.pos.y) != 0u) return;

  const RtHitLight zeroLight = (RtHitLight)0;

  // Slots 0..15: CPU-captured hero shadow-mapped lights (Sites of Grace, bonfires, major lamps).
  const uint heroCount = min(g_counts.z, 16u);
  [loop]
  for (uint h = 0u; h < 16u; ++h) {
    RtHitLight hl = zeroLight;
    if (h < heroCount) hl = g_heroLights[h];
    g_outLights[h] = hl;
  }

  // Bit 2 = preserve_tiles: hero-only sync leaves slots 16..63 untouched.
  if ((g_counts.w & 4u) != 0u) return;

  // Slots 16..63: compact live tiled point & spot lights contiguously starting at slot 16.
  uint dst = 16u;
  if ((g_counts.w & 1u) != 0u) {
    const uint pCount = min(g_counts.x, 40u);
    const uint sCount = min(g_counts.y, 48u - pCount);
    const float localGain = g_scaleParams.x;
    const bool filterByTiles = (g_counts.w & 2u) != 0u;

    [loop]
    for (uint pi = 0u; pi < pCount && dst < 64u; ++pi) {
      if (filterByTiles && !IsTileLightActive(pi, false)) continue;
      const ErPointLight pl = g_erPoints[pi];
      const float invR2 = pl.posAndInvR2.w;
      const float3 col = max(pl.diffAndInvA.rgb, float3(0.0f, 0.0f, 0.0f)) * localGain;
      const float3 spec = all(isfinite(pl.specColor.rgb)) ? max(pl.specColor.rgb, 0.0f) * localGain : 0.0f;
      const bool ok = all(isfinite(pl.posAndInvR2)) && all(isfinite(pl.diffAndInvA)) &&
                      invR2 >= 1e-6f && invR2 < 1e4f && any(col + spec > 1e-6f) &&
                      all(max(col, spec) <= 500.0f);
      if (!ok) continue;
      RtHitLight o = zeroLight;
      o.pos_w = ViewToWorldPos(pl.posAndInvR2.xyz);
      o.inv_r2 = invR2;
      o.color = col;
      o.inv_a = clamp(pl.diffAndInvA.w, 1e-4f, 100.0f);
      o.spec_color = spec;
      g_outLights[dst++] = o;
    }

    [loop]
    for (uint si = 0u; si < sCount && dst < 64u; ++si) {
      if (filterByTiles && !IsTileLightActive(si, true)) continue;
      const ErSpotLight sl = g_erSpots[si];
      const float rng = sl.posAndRange.w;
      const float3 col = max(sl.diffAndInvA.rgb, float3(0.0f, 0.0f, 0.0f)) * localGain;
      const float3 spec = all(isfinite(sl.specColor.rgb)) ? max(sl.specColor.rgb, 0.0f) * localGain : 0.0f;
      const bool ok = all(isfinite(sl.posAndRange)) && all(isfinite(sl.diffAndInvA)) &&
                      rng > 1e-3f && rng <= 1000.0f && any(col + spec > 1e-6f) &&
                      all(max(col, spec) <= 500.0f);
      if (!ok) continue;
      RtHitLight o = zeroLight;
      o.pos_w = ViewToWorldPos(sl.posAndRange.xyz);
      o.inv_r2 = 1.0f / (rng * rng);
      o.color = col;
      o.inv_a = clamp(sl.diffAndInvA.w, 1e-4f, 100.0f);
      o.spec_color = spec;
      o.is_spot = 1u;
      [unroll]
      for (uint row = 0u; row < 4u; ++row) {
        const float4 v = sl.viewToLight[row];
        o.projection[row] = float4(ViewToWorldDir(v.xyz), dot(v, float4(sl.posAndRange.xyz, 1.0f)));
      }
      g_outLights[dst++] = o;
    }
  }

  [loop]
  for (uint z = dst; z < 64u; ++z) {
    g_outLights[z] = zeroLight;
  }
}

#endif
