// GPU test probe shader for RtSurfaceCache (read-only table queries, SM 6.6).
// SPDX-License-Identifier: MIT

#include "../src/rt_surface_cache.hlsli"

cbuffer SurfProbeCB : register(b0) {
  float4 g_posAndCap;       // xyz = stablePos, w = asfloat(capacity)
  float4 g_normAndFrame;    // xyz = faceNormal, w = asfloat(curFrame)
  float4 g_baseAndRough;    // unused pad
  float4 g_emisAndMetal;    // unused pad
  float4 g_sharcAndFlags;   // w = asfloat(flags: bit0=isStatic)
};

StructuredBuffer<RtSurfaceRecord> g_surfTable : register(t0);
RWStructuredBuffer<float4> g_out : register(u0);

[numthreads(1, 1, 1)]
void CSSurfProbeQuery(uint3 tid : SV_DispatchThreadID) {
  const uint cap = asuint(g_posAndCap.w);
  const uint curFrame = asuint(g_normAndFrame.w);
  const bool isStatic = (asuint(g_sharcAndFlags.w) & 1u) != 0u;

  const RtSurfaceQueryResult q =
      SurfQueryTable(g_surfTable, cap, curFrame, g_posAndCap.xyz, g_normAndFrame.xyz, isStatic);
  g_out[0] = float4(q.material.baseColor, q.hasMaterial ? 1.0f : 0.0f);
  g_out[1] = float4(q.material.roughness, q.material.metalness, 0.0f, q.hasEmission ? 1.0f : 0.0f);
  g_out[2] = float4(q.emission, 0.0f);
}
