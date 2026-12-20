// Canonical Physical Sun representation, angular-disk visibility, and PBR evaluation.
// Single source of truth shared by Direct Sun and off-screen Reflection shading.
// SPDX-License-Identifier: MIT

#ifndef ERDLSS_RT_SUN_COMMON_HLSLI
#define ERDLSS_RT_SUN_COMMON_HLSLI

#include "rt_pbr.hlsli"
#include "rt_sampling.hlsli"

// Samples a uniform-solid-angle ray direction on the solar disk.
float3 RtSampleSunDiskDir(float3 sunDir, float tanHalfAngle, float2 u) {
  return RtSampleCone(sunDir, tanHalfAngle, u);
}

// Closest direction on the solar disk to the mirror reflection vector R = reflect(-V, N) (Karis representative point).
// Eliminates specular fireflies on smooth armor/water while preserving exact solar-disk reflection width.
float3 RtSunSpecRepresentativeDir(float3 N, float3 V, float3 sunDir, float tanHalfAngle) {
  if (tanHalfAngle <= 1e-6f) return sunDir;
  const float3 R = reflect(-V, N);
  const float rDotS = dot(R, sunDir);
  if (rDotS <= 1e-4f) return sunDir;
  const float3 dPerp = R - sunDir * rDotS;
  const float dLen = length(dPerp);
  const float diskR = tanHalfAngle * rDotS;
  if (dLen <= 1e-6f) return sunDir;
  return normalize(sunDir * rDotS + dPerp * min(1.0f, diskR / dLen));
}

// Physical direct sun BRDF (Turquin multi-scatter GGX + Fresnel-conserving diffuse + ER wrap / physical transmittance).
// `outDiff` is in ER RT[0] irradiance/pi units (before albedo * (1 - metallic)).
// `outSpec` is in ER RT[1] specular radiance units.
void RtEvalSunBrdf(float3 N, float3 V, float3 sunDir, RtMaterial mat, float wrapRaw, float tanHalfAngle,
                   float3 diffRad, float3 specRad, out float3 outDiff, out float3 outSpec,
                   float thicknessM = 0.0f, bool enableTransmittance = true) {
  const float NoL = dot(N, sunDir);
  const float wrap = wrapRaw * 10.0f;
  const float fresnelDiff = PbrDirectDiffuseWeight(V, sunDir);
  float specScale = 1.0f;

  if (wrapRaw > 1e-4f && !enableTransmittance) {
    // Exact vanilla Elden Ring wrap diffuse + backlit forward-scattering glow (verified from
    // GXLightAcc_DDirLightShadowed1.ll lines 457-550):
    //   erWrapCos = max(NoL + wrap, 0) / (1 + 2 * wrap)
    //   backGlow  = pow(saturate(dot(L, -V)), 32) * (max(dot(V, N) + 1, 0) * 0.5)^2 * (wrap / (wrap + 1))
    // Matches vanilla grass/foliage/cloth brightness & golden rim glow identically (1/pi, no Fresnel crush).
    const float erWrapCos = max(NoL + wrap, 0.0f) / (1.0f + 2.0f * wrap);
    const float backDot = saturate(dot(sunDir, -V));
    const float backMask = max(dot(V, N) + 1.0f, 0.0f) * 0.5f;
    const float backGlow = pow(backDot, 32.0f) * (backMask * backMask) * (wrap / (wrap + 1.0f));
    outDiff = max(diffRad * ((erWrapCos + backGlow) * kPbrInvPi), 0.0f);
    // Damp white dielectric specular on high-wrap foliage/grass so leaves never wash out gray.
    specScale = rcp(1.0f + wrap * 0.65f);
  } else if (NoL > 1e-4f) {
    const float tau = enableTransmittance ? PbrTransmittanceWeight(wrapRaw) : 0.0f;
    if (tau > 1e-4f) {
      // Soft energy-bounded wrapped diffuse (matches PbrEvalTransmittanceOverPi's g0 = wrap/(1+2*wrap) at NoL = 0
      // with zero black seam) plus forward-scattered grazing backlit sheen when looking toward the sun.
      const float frontCos = (NoL + wrap) / (1.0f + 2.0f * wrap);
      const float kInv4Pi = 0.25f * kPbrInvPi;
      const float fwdScatter = max(PbrHenyeyGreenstein(dot(-V, sunDir), 0.55f) - kInv4Pi, 0.0f);
      const float lobe = kPbrInvPi + fwdScatter * (0.85f * tau * (1.0f - NoL));
      outDiff = max(diffRad * (frontCos * lobe), 0.0f);
      specScale = 1.0f - tau;
    } else {
      outDiff = max(diffRad * (NoL * fresnelDiff * kPbrInvPi), 0.0f);
    }
  } else if (enableTransmittance) {
    outDiff = max(diffRad * PbrEvalTransmittanceOverPi(N, V, sunDir, mat.baseColor, wrapRaw, thicknessM), 0.0f);
    specScale = 0.0f;
  } else {
    outDiff = float3(0.0f, 0.0f, 0.0f);
    specScale = 0.0f;
  }

  const float3 Lspec = RtSunSpecRepresentativeDir(N, V, sunDir, tanHalfAngle);
  const float3 specBrdf = PbrEvalGgxSpec(N, V, Lspec, RtF0(mat), mat.roughness, tanHalfAngle);
  outSpec = max(specRad * specBrdf * specScale, 0.0f);
}

#ifdef RT_HIT_GEOMETRY_HLSLI
// Distance-aware secondary-hit sun visibility ray (used by off-screen reflection shading):
// - Instance mask kRtSunMask (sun shadow casters only; excludes AO-only geometry just like primary sun).
// - 0..exactAlphaDist: exact mip-sampled alpha cutout via g_hitTextures[] (mipSlope smoothly pre-filters distant cards).
// - exactAlphaDist..maxDist: O(1) baked mip-0 SpeedTree coverage from g_albedoPalette row y=0.
float RtTraceSunVisibility(float3 posWorld, float3 N, float3 sunRayDir, float camDist, float maxDist,
                           bool alphaEnabled, uint maxInstCount, uint maxGeomCount,
                           float exactAlphaDist = 48.0f, uint maxSteps = 0u, float stochasticMinDist = 0.0f) {
  RayDesc ray;
  ray.Origin = RtShadowRayOrigin(posWorld, N, sunRayDir, camDist);
  ray.Direction = sunRayDir;
  ray.TMin = 0.001f;
  ray.TMax = max(maxDist, 1.0f);
  return TraceAlphaVisibility(ray, RAY_FLAG_NONE, kRtSunMask, alphaEnabled, maxInstCount, maxGeomCount,
                              exactAlphaDist, maxSteps, 0.0f, 0.04f, stochasticMinDist)
             ? 1.0f
             : 0.0f;
}
#endif

#endif
