// Physical Direct Sun pass (SM 6.6) replacing Elden Ring's GXLightAcc_DDirLightShadowed1 in-place.
// - RT_SUN_TRACE == 0: shades with ER's existing t32.a sun shadow visibility (zero rays, zero TLAS).
// - RT_SUN_TRACE == 1: traces soft 0.53 deg solar-disk visibility via DXR 1.1 RayQuery (full-distance UV
//   alpha, ER-matched back-face culling + live l_rayGenCB bias, fallback on unresolved metadata) with fullscreen debug.
// Both variants share live cbLight (b1), RtDecodePrimarySurface, and canonical RtEvalSunBrdf (zero SSAO on direct sun).
// Additive MRT output: SV_Target0 = diffuse irradiance/pi * preExposure, SV_Target1 = specular radiance * preExposure.
// SPDX-License-Identifier: MIT

#ifndef RT_SUN_TRACE
#define RT_SUN_TRACE 0
#endif

#if RT_SUN_TRACE
#include "rt_hit_geometry.hlsli"
Texture2D<float4> g_gbuf0 : register(t6);     // world normal * 0.5 + 0.5
Texture2D<float>  g_depth : register(t7);     // reversed-Z depth (0 = sky, 1 = near)
Texture2D<float4> g_gbuf1 : register(t8);     // r = metallic, g = smoothness, b = wrap/10
Texture2D<float4> g_gbuf2 : register(t9);     // sRGB linear baseColor, a = lightGroup
Texture2D<float4> g_shadowAo : register(t10); // ER t32 g_ShadowTexture (a = sun visibility, rg = AO)
RWTexture2D<float4> g_debugOut : register(u0);
SamplerState g_linearClamp : register(s1);
#else
Texture2D<float4> g_gbuf0 : register(t0);     // world normal * 0.5 + 0.5
Texture2D<float>  g_depth : register(t1);     // reversed-Z depth (0 = sky, 1 = near)
Texture2D<float4> g_gbuf1 : register(t2);     // r = metallic, g = smoothness, b = wrap/10
Texture2D<float4> g_gbuf2 : register(t3);     // sRGB linear baseColor, a = lightGroup
Texture2D<float4> g_shadowAo : register(t4);  // ER t32 g_ShadowTexture (a = sun visibility, rg = AO)
SamplerState g_linearClamp : register(s0);
#endif

#include "rt_sun_common.hlsli"

cbuffer RtSunCB : register(b0) {
  float4 g_invProj[4];       // ER cbLightAccParam +0
  float4 g_camMat[4];        // ER cbLightAccParam +128
  float4 g_shadowColAndExp;  // rgb = ER FC_ShadowColor, w = SC_PreExposure
  float4 g_sunParams;        // xy = dynScale for t32 UV, z = specTanHalfAngle, w = asfloat(flags)
  uint4  g_traceParams;      // x = maxInstCount, y = maxGeomCount, z = debugMode (0..2), w = asuint(maxDist)
  uint4  g_frameParams;      // x = frameIndex, y = asuint(shadowTanHalfAngle), z = asuint(erCulledRayBias), w = native instances only
  uint4  g_lightGroupParams; // x = available 224B ErDirLightSet records in b1 (1..256), yzw = pad
};

struct ErDirLightSet {
  float4 vec[4];       // [0]: xyz = world dir toward sun; [1..3]: ER unshadowed directional fill lights
  float4 col[4];       // rgb = diffuse color (before 1/pi & preExposure)
  float4 spc[4];       // rgb = specular color (before preExposure)
  uint4  bLocalLight;  // .x enables light 2, .y enables light 3 (verified from GXLightAcc_DDirLightShadowed1.ll)
  float4 ssaoWeight;
};

static const uint kMaxErDirLightGroups = 256u;

cbuffer ErDirLightCB : register(b1) {
  ErDirLightSet g_dirLight[kMaxErDirLightGroups];
};

static const uint kRtSunFlagDropFakeFill = 1u << 0u;
static const uint kRtSunFlagErSunSkipped = 1u << 1u;
static const uint kRtSunFlagTransmittance = 1u << 3u;

struct VsOut {
  float4 pos : SV_Position;
  float2 ndc : TEXCOORD0;
  float2 uv  : TEXCOORD1;
};

VsOut VSRtSun(uint vid : SV_VertexID) {
  VsOut o;
  o.uv = float2((vid << 1) & 2, vid & 2);
  o.ndc = float2(o.uv.x * 2.0f - 1.0f, 1.0f - o.uv.y * 2.0f);
  o.pos = float4(o.ndc, 0.0f, 1.0f);
  return o;
}

struct PsOut {
  float4 diff : SV_Target0;
  float4 spec : SV_Target1;
};

#if RT_SUN_TRACE
void WriteSunDebug(uint2 px, uint debugMode, float4 rgba) {
  if (debugMode != 0u) {
    g_debugOut[px] = rgba;
  }
}

// Per-pixel spatially decorrelated R2 low-discrepancy sequence for 2D solar disk sampling.
float2 RtSunDiskSample(uint2 px, uint frame) {
  return RtSampleR2(px, frame, 0x517CC1B7u);
}
#endif

PsOut PSRtSun(VsOut inp) {
  const uint2 px = uint2(inp.pos.xy);
  const float depth = g_depth.Load(int3(px, 0));
#if RT_SUN_TRACE
  const uint debugMode = g_traceParams.z;
#endif
  // Quad-uniform pure-sky early discard BEFORE G-buffer loads and derivatives (all 4 lanes discard together,
  // preserving exact silhouette helper lanes whenever any pixel in the 2x2 quad hits geometry).
  const float maxQuadDepth = max(max(depth, QuadReadAcrossX(depth)),
                                 max(QuadReadAcrossY(depth), QuadReadAcrossDiagonal(depth)));
  if (maxQuadDepth <= 1e-6f) {
#if RT_SUN_TRACE
    WriteSunDebug(px, debugMode, float4(0.03f, 0.05f, 0.12f, 1.0f));
#endif
    discard;
  }

  // Decode primary surface and 2x2 derivatives BEFORE per-pixel sky discard so silhouette quad derivatives stay exact.
  const float3 g0 = g_gbuf0.Load(int3(px, 0)).xyz;
  const float3 g1 = g_gbuf1.Load(int3(px, 0)).xyz;
  const float4 g2 = g_gbuf2.Load(int3(px, 0));
  RtPrimarySurface surf = RtDecodePrimarySurface(inp.ndc, max(depth, 1e-6f), g0, g1, g2, g_invProj, g_camMat);
  const float3 dPdx = ddx_fine(surf.posWorld);
  const float3 dPdy = ddy_fine(surf.posWorld);
  const float dDdx = ddx_fine(depth);
  const float dDdy = ddy_fine(depth);
  const float3 rawDNdx = ddx_fine(surf.N);
  const float3 rawDNdy = ddy_fine(surf.N);
  const float minQuadDepth = min(depth, min(depth + dDdx, depth + dDdy));

  if (depth <= 1e-6f) {
#if RT_SUN_TRACE
    WriteSunDebug(px, debugMode, float4(0.03f, 0.05f, 0.12f, 1.0f));
#endif
    discard;
  }

  const float depthGate = max(depth * 0.05f, 1e-4f);
  const float3 dNdx = (abs(dDdx) <= depthGate) ? rawDNdx : float3(0.0f, 0.0f, 0.0f);
  const float3 dNdy = (abs(dDdy) <= depthGate) ? rawDNdy : float3(0.0f, 0.0f, 0.0f);
  surf.mat.roughness = PbrGeometricSpecularAA(surf.mat.roughness, dNdx, dNdy);

  float3 geomN;
  bool hasGeomN;
  RtReconstructGeomNormal(dPdx, dPdy, minQuadDepth, surf, geomN, hasGeomN);

  const uint groupCount = clamp(g_lightGroupParams.x, 1u, kMaxErDirLightGroups);
  const uint groupIdx = (surf.lightGroup < groupCount) ? surf.lightGroup : 0u;
  const ErDirLightSet dl = g_dirLight[groupIdx];
  const uint flags = asuint(g_sunParams.w);
  const bool dropFakeFill = (flags & kRtSunFlagDropFakeFill) != 0u;
  const bool transEnabled = (flags & kRtSunFlagTransmittance) != 0u;
  const float wrapRaw = surf.wrapSss;
  const float preExp = g_shadowColAndExp.w;
  const float tanHalfAngle = g_sunParams.z;

  float3 outDiff = float3(0.0f, 0.0f, 0.0f);
  float3 outSpec = float3(0.0f, 0.0f, 0.0f);

#if RT_SUN_TRACE
  bool wroteDebug = false;
#endif

  // 1. Primary Sun (directional light 0) with zero SSAO on direct sunlight.
  const float3 col0 = max(dl.col[0].rgb, float3(0.0f, 0.0f, 0.0f));
  const float3 spc0 = max(dl.spc[0].rgb, float3(0.0f, 0.0f, 0.0f));
  const float l0Len2 = dot(dl.vec[0].xyz, dl.vec[0].xyz);
  if (l0Len2 > 1e-6f && (col0.r + col0.g + col0.b + spc0.r + spc0.g + spc0.b) > 1e-6f) {
    const float3 sunDir = dl.vec[0].xyz * rsqrt(l0Len2);
    const float NoL = dot(surf.N, sunDir);
    const float wrap = wrapRaw * 10.0f;
    const bool isWrapSurface = wrapRaw > 1e-4f;
    const bool backlitTrans = transEnabled && isWrapSurface && (NoL <= 1e-4f);
    const bool wrappedNonTrans = (!transEnabled) && isWrapSurface && (NoL <= 1e-4f) &&
                                 (NoL > -wrap || dot(sunDir, -surf.V) > 0.0f);
    if (NoL > 1e-4f || backlitTrans || wrappedNonTrans) {
      const bool erSunSkipped = (flags & kRtSunFlagErSunSkipped) != 0u;
      const float2 aoUV = inp.uv * g_sunParams.xy;
      const float erVis = erSunSkipped ? 1.0f : saturate(g_shadowAo.SampleLevel(g_linearClamp, aoUV, 0.0f).a);
      float thicknessM = 0.0f;
#if RT_SUN_TRACE
      const uint sunMask = g_frameParams.w != 0u ? 0x02u : kRtSunMask;
      float sunVis = erVis;
      uint visCode = kDirectSunFallback;
      const float shadowTanHalf = asfloat(g_frameParams.y);
      const float geomNoL = dot(geomN, sunDir);
      // PBRT §9.1: on solid opaque non-wrap surfaces, the geometric normal decides whether direct sun is on the visible
      // side. Never apply screen-space depth-derivative geomTerm to thin alpha-cutout foliage/grass/SSS (isWrapSurface).
      const float geomTerm = (hasGeomN && !isWrapSurface) ? smoothstep(-0.18f, -0.02f, geomNoL) : 1.0f;
      const float maxSunDist = max(asfloat(g_traceParams.w), 1.0f);
      // High-wrap thin foliage/grass (wrap > 1.0) are 2D sheets: trace the same clean culled shadow ray as front-lit
      // blades so neighboring SpeedTree leaf cards never trigger false 3D Beer-Lambert solid-slab darkening.
      // Low-wrap 3D subsurface (0 < wrap <= 1.0: skin, ears, fingers) runs the 12 cm solid-thickness probe.
      const bool frontTrace = (NoL > 1e-4f || wrappedNonTrans || (backlitTrans && wrap > 1.0f));
      RayDesc sunRay = (RayDesc)0;
      bool sunCullBack = true;
      bool needFarTrace = false;

      if (NoL > 1e-4f && geomTerm <= 0.0f) {
        sunVis = 0.0f;
        visCode = kDirectSunOccluded;
      } else if (frontTrace) {
        float3 sunRayDir = sunDir;
        if (shadowTanHalf > 1e-6f) {
          const float2 u = RtSunDiskSample(px, g_frameParams.x);
          const float3 candDir = RtSampleSunDiskDir(sunDir, shadowTanHalf, u);
          if (NoL <= 1e-4f || dot(surf.N, candDir) > 1e-4f) {
            sunRayDir = candDir;
          }
        }
        const float3 biasN = isWrapSurface ? (NoL > 1e-4f ? surf.N : sunRayDir) : geomN;
        sunRay.Origin = RtCulledShadowRayOrigin(surf.posWorld, biasN, surf.camDist, asfloat(g_frameParams.z));
        sunRay.Direction = sunRayDir;
        sunRay.TMin = 0.0f;
        sunRay.TMax = maxSunDist;
        sunCullBack = true;
        needFarTrace = true;
      } else {
        // Backlit translucent pixel (NoL < 0, wrap > 0): run local 12 cm probe first, then merge the far trace into the
        // unified 2000 m TraceDirectSunVisibility call below so front-lit and backlit foliage lanes trace in lockstep!
        float3 sunRayDir = sunDir;
        if (shadowTanHalf > 1e-6f) {
          const float2 u = RtSunDiskSample(px, g_frameParams.x);
          const float3 candDir = RtSampleSunDiskDir(sunDir, shadowTanHalf, u);
          if (dot(surf.N, candDir) < -1e-4f) {
            sunRayDir = candDir;
          }
        }
        const uint st = PrepareTransmittanceSunRay(surf.posWorld, sunRayDir, surf.camDist, maxSunDist,
                                                   kPbrTransMaxThickness, g_traceParams.x, g_traceParams.y, 0u,
                                                   !erSunSkipped, sunMask, sunRay, sunCullBack, thicknessM);
        if (st == 0u) {
          needFarTrace = true;
        } else if (st == 1u) {
          visCode = kDirectSunLit;
          sunVis = 1.0f;
        } else if (st == 2u) {
          visCode = kDirectSunOccluded;
          sunVis = 0.0f;
        } else {
          visCode = kDirectSunFallback;
        }
      }

      if (needFarTrace) {
        visCode = TraceDirectSunVisibility(sunRay, sunCullBack, g_traceParams.x, g_traceParams.y, 0u, 0.0f, 0.0f,
                                           !erSunSkipped, sunMask);
        if (frontTrace) {
          if (visCode == kDirectSunLit) {
            sunVis = geomTerm;
          } else if (visCode == kDirectSunOccluded) {
            sunVis = 0.0f;
          } else {
            sunVis *= geomTerm;
          }
        } else {
          if (visCode == kDirectSunLit) {
            sunVis = 1.0f;
          } else if (visCode == kDirectSunOccluded) {
            sunVis = 0.0f;
            thicknessM = 0.0f;
          } else {
            thicknessM = 0.0f;
          }
        }
      }

      if (debugMode == 1u) {
        WriteSunDebug(px, debugMode, float4(sunVis, sunVis, sunVis, 1.0f));
        wroteDebug = true;
      } else if (debugMode == 2u) {
        if (visCode == kDirectSunFallback) {
          // Yellow = unresolved alpha metadata or candidate budget exhausted -> fell back to ER t32.a.
          WriteSunDebug(px, debugMode, float4(1.0f, 0.92f, 0.10f, 1.0f));
        } else {
          const float diff = sunVis - erVis;
          const float baseGray = lerp(0.18f, 0.85f, sunVis);
          const float3 neutral = float3(baseGray, baseGray, baseGray);
          const float3 mismatch = (diff > 0.0f) ? float3(0.12f, 0.95f, 0.25f) : float3(0.98f, 0.18f, 0.15f);
          const float3 col = lerp(neutral, mismatch, saturate(abs(diff) * 2.0f));
          WriteSunDebug(px, debugMode, float4(col, 1.0f));
        }
        wroteDebug = true;
      }
#else
      const float sunVis = erVis;
#endif

      float3 sDiff, sSpec;
      RtEvalSunBrdf(surf.N, surf.V, sunDir, surf.mat, wrapRaw, tanHalfAngle, col0, spc0, sDiff, sSpec,
                    thicknessM, transEnabled);
      if (dropFakeFill) {
        outDiff += sDiff * sunVis;
      } else {
        const float3 shadowTint =
            lerp(float3(1.0f, 1.0f, 1.0f) - g_shadowColAndExp.rgb, float3(1.0f, 1.0f, 1.0f), sunVis);
        outDiff += sDiff * shadowTint;
      }
      outSpec += sSpec * sunVis;
    }
  }

#if RT_SUN_TRACE
  if (!wroteDebug) {
    WriteSunDebug(px, debugMode, float4(0.05f, 0.18f, 0.22f, 1.0f));
  }
#endif

  // 2. ER secondary unshadowed directional fill lights [1..3] (preserved unless Drop Fake ER Fill is checked).
  // Verified from GXLightAcc_DDirLightShadowed1.ll:
  //   - Light 1 is always active.
  //   - Light 2 is gated by bLocalLight.x != 0 (otherwise Vec_2/Col_2/Spc_2 hold uninitialized garbage!).
  //   - Light 3 is gated by bLocalLight.y != 0 (otherwise Vec_3/Col_3/Spc_3 hold uninitialized garbage!).
  //   - Lights 2 & 3 use half-Lambert squared diffuse: ((dot(N, L) * 0.5 + 0.5)^2) / pi.
  if (!dropFakeFill) {
    {
      const float3 c1 = max(dl.col[1].rgb, float3(0.0f, 0.0f, 0.0f));
      const float3 s1 = max(dl.spc[1].rgb, float3(0.0f, 0.0f, 0.0f));
      const float l1Len2 = dot(dl.vec[1].xyz, dl.vec[1].xyz);
      if (l1Len2 > 1e-6f && (c1.r + c1.g + c1.b + s1.r + s1.g + s1.b) > 1e-6f) {
        const float3 L1 = dl.vec[1].xyz * rsqrt(l1Len2);
        float3 fDiff, fSpec;
        RtEvalSunBrdf(surf.N, surf.V, L1, surf.mat, wrapRaw, 0.0f, c1, s1, fDiff, fSpec, 0.0f, transEnabled);
        outDiff += fDiff;
        outSpec += fSpec;
      }
    }
    [unroll]
    for (uint i = 2u; i < 4u; ++i) {
      const bool enabled = (i == 2u) ? (dl.bLocalLight.x != 0u) : (dl.bLocalLight.y != 0u);
      if (!enabled) continue;
      const float3 ci = max(dl.col[i].rgb, float3(0.0f, 0.0f, 0.0f));
      const float3 si = max(dl.spc[i].rgb, float3(0.0f, 0.0f, 0.0f));
      const float liLen2 = dot(dl.vec[i].xyz, dl.vec[i].xyz);
      if (liLen2 > 1e-6f && (ci.r + ci.g + ci.b + si.r + si.g + si.b) > 1e-6f) {
        const float3 Li = dl.vec[i].xyz * rsqrt(liLen2);
        float3 fDiff, fSpec;
        RtEvalSunBrdf(surf.N, surf.V, Li, surf.mat, wrapRaw, 0.0f, float3(0.0f, 0.0f, 0.0f), si, fDiff, fSpec);
        const float hl = dot(surf.N, Li) * 0.5f + 0.5f;
        const float hl2 = saturate(hl * hl);
        outDiff += ci * (hl2 * kPbrInvPi);
        outSpec += fSpec;
      }
    }
  }

  if (all(outDiff <= 0.0f) && all(outSpec <= 0.0f)) discard;

  PsOut o;
  o.diff = float4(FitHdrRgb(outDiff * preExp, kLightAccMaxRgb), 0.0f);
  o.spec = float4(FitHdrRgb(outSpec * preExp, kLightAccMaxRgb), 0.0f);
  return o;
}
