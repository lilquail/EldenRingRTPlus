// Shared secondary-hit shading helpers for Full-Res RTAO and RT GGX Reflections.
// Single source of truth for hemisphere sampling, per-triangle hit material/emission resolution,
// directional sky sampling, and Layer 1 Screen-Space History reprojection.
// SPDX-License-Identifier: MIT

#ifndef ERDLSS_RT_INDIRECT_COMMON_HLSLI
#define ERDLSS_RT_INDIRECT_COMMON_HLSLI

#include "rt_er_light.hlsli"
#include "rt_hit_geometry.hlsli"
#include "rt_light_sampling.hlsli"
#include "rt_pbr.hlsli"
#include "rt_sampling.hlsli"
#include "rt_sun_common.hlsli"
#include "rt_surface_cache.hlsli"

// Cosine-weighted hemisphere direction around unit normal N (Malley's method).
float3 RtSampleCosineHemisphere(float3 N, float2 u) {
  float3 T, B;
  RtBuildOrthonormalBasis(N, T, B);
  const float r = sqrt(saturate(u.x));
  const float phi = kRtTwoPi * u.y;
  float sPhi, cPhi;
  sincos(phi, sPhi, cPhi);
  const float z = sqrt(max(1.0f - saturate(u.x), 0.0f));
  return normalize(T * (r * cPhi) + B * (r * sPhi) + N * z);
}

// Samples our calibrated 128x128x6 directional ER environment cubemap in scene-linear units.
float3 RtSampleSkyEnv(TextureCube<float4> envCube, ByteAddressBuffer envCalib, SamplerState linearClamp,
                      float3 dir, float mip, bool hasEnv) {
  if (!hasEnv) return float3(0.0f, 0.0f, 0.0f);
  const float diffScale = asfloat(envCalib.Load(0u));
  const float safeScale = (isfinite(diffScale) && diffScale > 0.0f && diffScale < 100.0f) ? diffScale : 1.0f;
  const float3 rgb = max(envCube.SampleLevel(linearClamp, dir, mip).rgb, 0.0f);
  return all(isfinite(rgb)) ? (rgb * safeScale) : float3(0.0f, 0.0f, 0.0f);
}

// Resolves full PBR material (baseColor, metalness, roughness) and self-emission (Le) for a secondary hit:
//   1. Confirmed 5 cm static RtSurfaceCache entry (preserves off-screen metals, real albedos, and t8 emitters).
//   2. Interpolated per-triangle hit material from the shared RT materials table.
//   3. Alpha-weighted foliage color from the alpha coverage palette.
//   4. Neutral diffuse fallback (defaultAlbedo, typically 0.18).
void RtResolveHitMaterial(StructuredBuffer<RtSurfaceRecord> surfTable, uint surfCap, uint curFrame,
                          float3 stableHitPos, float3 Ng, RtHitMaterial hit, uint instIdx, uint geomIdx, bool isStatic,
                          uint maxInstCount, uint maxGeomCount, float defaultAlbedo,
                          out RtMaterial outMat, out float3 outEmission) {
  outMat = RtDiffuseOnly(float3(defaultAlbedo, defaultAlbedo, defaultAlbedo));
  outEmission = float3(0.0f, 0.0f, 0.0f);

  // 1. 5 cm static surface & emission cache (if enabled and populated).
  if (surfCap > 0u) {
    const RtSurfaceQueryResult sq = SurfQueryTable(surfTable, surfCap, curFrame, stableHitPos, Ng, isStatic);
    if (sq.hasEmission) outEmission = sq.emission;
    if (sq.hasMaterial) {
      outMat = sq.material;
      return;
    }
  }

  // 2. Shared per-triangle RT material (preserves independently observed emission above).
  RtMaterial material;
  if (RtSampleHitMaterial(hit, material)) {
    outMat = material;
    return;
  }

  // 3. Alpha-weighted foliage color from the alpha coverage palette.
  if (maxInstCount >= 5u && maxGeomCount > 0u) {
    const uint liveInst = min(g_instToGeom[0], maxInstCount - 4u);
    const uint liveGeom = min(g_instToGeom[1], maxGeomCount);
    if (instIdx < liveInst) {
      const uint geomBase = g_instToGeom[4u + instIdx];
      if (geomBase != 0xFFFFFFFFu && geomBase + geomIdx < liveGeom) {
        const RtAlphaMeta am = g_alphaMeta[geomBase + geomIdx];
        const uint mode = am.packed0 & 3u;
        const uint alphaTexSrv = (am.packed0 >> 2u) & 0xFFFu;
        if (mode == 1u && alphaTexSrv < 2048u) {
          const float4 fol = g_albedoPalette.Load(int3(int(alphaTexSrv), 1, 0));
          if (fol.a > 0.5f) {
            outMat = RtDiffuseOnly(clamp(fol.rgb, 0.02f, 0.95f));
          }
        }
      }
    }
  }
}

// Layer 1 Screen-Space History Reprojection:
// Reprojects `hitPosW` (current frame world space) into previous frame's camera using exact floating-origin delta,
// validates UV bounds and reversed-Z linear depth continuity, and returns scene-linear pre-fog diffuse+emissive HDR.
bool RtSampleScreenHistory(Texture2D<float4> prevHdr, Texture2D<float> prevDepthTex, SamplerState linearClamp,
                           float3 hitPosW, float3 prevCamPos, float3 originDelta, float4 prevViewProj[4],
                           float prevDepthScale, float prevDepthBias, uint2 prevDims,
                           float2 prevScaleUv, out float3 outRadiance) {
  outRadiance = float3(0.0f, 0.0f, 0.0f);
  if (prevDims.x == 0u || prevDims.y == 0u) return false;

  // Convert current-frame world hit into previous frame's camera-relative space (immune to floating-origin snaps).
  const float3 relPrev = (hitPosW - originDelta) - prevCamPos;
  const float4 p4 = float4(relPrev, 1.0f);
  const float4 clip = float4(dot(prevViewProj[0], p4), dot(prevViewProj[1], p4),
                             dot(prevViewProj[2], p4), dot(prevViewProj[3], p4));
  if (clip.w <= 0.1f) return false;

  const float invW = 1.0f / clip.w;
  const float2 ndc = clip.xy * invW;
  const float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
  if (any(uv <= 0.002f) || any(uv >= 0.998f)) return false;

  const int2 prevPx = clamp(int2(uv * float2(prevDims)), int2(0, 0), int2(prevDims) - 1);
  const float prevDevZ = prevDepthTex.Load(int3(prevPx, 0));
  if (prevDevZ <= 1e-6f) return false;

  // Compare linear view-Z of the projected hit against previous frame's recorded depth.
  const float hitLinZ = clip.w;
  const float prevLinZ = abs(prevDepthBias) / max(prevDevZ - prevDepthScale, 1e-7f);
  const float depthTol = max(0.20f, hitLinZ * 0.055f);
  if (abs(hitLinZ - prevLinZ) > depthTol) return false;

  const float4 hdr = prevHdr.SampleLevel(linearClamp, uv * prevScaleUv, 0.0f);
  if (!all(isfinite(hdr))) return false;
  outRadiance = max(hdr.rgb, 0.0f);
  return true;
}

#endif  // ERDLSS_RT_INDIRECT_COMMON_HLSLI
