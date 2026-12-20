// Native ER RT Local Light Shadows pass (SM 6.6) replacing Elden Ring's GXRend_TileBasedLighting and
// hero point/spot light draws (GXLightAcc_DPointLightShadowed1 / DSpotLightShadowed1) in-place.
// Preserves ER's exact vanilla distance attenuation paired with Frostbite horizon-clamped sphere-form-factor
// diffuse (eliminates low-poly shadow terminator facets on characters), Turquin multi-scatter GGX specular,
// DXR 1.1 soft local shadows, lamp-fixture clearance, alpha cutouts, and energy-conserving
// thin-surface / Beer-Lambert subsurface transmittance.
// Additive MRT output: SV_Target0 = diffuse irradiance/pi * preExposure, SV_Target1 = specular radiance * preExposure.
// SPDX-License-Identifier: MIT

#include "rt_hit_geometry.hlsli"
#include "rt_er_light.hlsli"
#include "rt_light_sampling.hlsli"
#include "rt_sampling.hlsli"

Texture2D<float4> g_gbuf0 : register(t6);          // world normal * 0.5 + 0.5
Texture2D<float>  g_depth : register(t7);          // reversed-Z depth (0 = sky, 1 = near)
Texture2D<float4> g_gbuf1 : register(t8);          // r = metallic, g = smoothness, b = wrap/10
Texture2D<float4> g_gbuf2 : register(t9);          // sRGB linear baseColor, a = lightGroup

StructuredBuffer<uint>         g_lightIndices : register(t10);  // ER t59: bit 31 = live, low 16 = index
StructuredBuffer<uint3>        g_lightLookup  : register(t11);  // ER t60: {offset, nPoint|(nSpot<<16), activeCheck}
StructuredBuffer<ErPointLight> g_erPoints     : register(t12);  // ER t61: 208 B stride
StructuredBuffer<ErSpotLight>  g_erSpots      : register(t13);  // ER t62: 192 B stride

RWTexture2D<float4> g_debugOut : register(u0);

#ifdef RT_LOCAL_HERO
cbuffer RtLocalHeroCB : register(b0) {
  float4 g_invProj[4];         // ER cbLightAccParam +0
  float4 g_camMat[4];          // ER cbLightAccParam +128
  float4 g_heroPosAndInvR2;    // xyz = world-space position, w = 1 / range^2
  float4 g_heroDiffAndInvA;    // rgb = diffuse color (includes 1/pi), w = invA
  float4 g_heroSpecAndSpot;    // rgb = specular color (includes 1/pi), w = asfloat(isSpot)
  float4 g_heroViewToLight[4]; // view-space -> ER light clip space (spot only)
  uint4  g_traceParams;        // x = maxInstCount, y = maxGeomCount, z = debugMode (0..2), w = flags
  uint4  g_frameParams;        // x = frameIndex, y = asuint(preExposure), z = 0 (pad), w = asuint(erCulledRayBias)
};
#else
cbuffer RtLocalCB : register(b0) {
  float4 g_invProj[4];    // ER cbLightAccParam +0
  float4 g_camMat[4];     // ER cbLightAccParam +128
  uint4  g_tileParams;    // x = tileSize (32), y = tilesX, z = maxTiles, w = maxIndices
  uint4  g_lightCounts;   // x = maxPoints, y = maxSpots, z = 0 (pad), w = flags
  uint4  g_traceParams;   // x = maxInstCount, y = maxGeomCount, z = debugMode (0..3), w = shadowRaysPerPx (1..2)
  uint4  g_frameParams;   // x = frameIndex, y = asuint(preExposure), z = 0 (pad), w = asuint(erCulledRayBias)
};
#endif

static const uint kRtLocalFlagHasErTiles    = 1u << 0u;
static const uint kRtLocalFlagTraceEnabled  = 1u << 1u;
static const uint kRtLocalFlagTransmittance = 1u << 2u;

static const uint kTagKindMask    = 0xF0000000u;
static const uint kTagKindErPoint = 0u << 28u;
static const uint kTagKindErSpot  = 1u << 28u;
static const uint kTagIndexMask   = 0x0FFFFFFFu;

struct VsOut {
  float4 pos : SV_Position;
  float2 ndc : TEXCOORD0;
};

VsOut VSRtLocal(uint vid : SV_VertexID) {
  VsOut o;
  const float2 uv = float2((vid << 1) & 2, vid & 2);
  o.ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
  o.pos = float4(o.ndc, 0.0f, 1.0f);
  return o;
}

struct PsOut {
  float4 diff : SV_Target0;
  float4 spec : SV_Target1;
};

float3 ViewToWorldPos(float3 pV) {
  return float3(dot(g_camMat[0].xyz, pV) + g_camMat[0].w,
                dot(g_camMat[1].xyz, pV) + g_camMat[1].w,
                dot(g_camMat[2].xyz, pV) + g_camMat[2].w);
}

void WriteLocalDebug(uint2 px, uint debugMode, float4 rgba) {
  if (debugMode != 0u) {
    g_debugOut[px] = rgba;
  }
}

float3 LightCountHeatmap(uint count) {
  if (count == 0u) return float3(0.06f, 0.06f, 0.08f);
  if (count <= 2u) return lerp(float3(0.08f, 0.25f, 0.75f), float3(0.10f, 0.65f, 0.90f), float(count - 1u));
  if (count <= 6u) return lerp(float3(0.10f, 0.72f, 0.35f), float3(0.55f, 0.88f, 0.18f), float(count - 3u) / 3.0f);
  if (count <= 14u) return lerp(float3(0.95f, 0.82f, 0.12f), float3(0.98f, 0.42f, 0.08f), float(count - 7u) / 7.0f);
  return float3(0.98f, 0.12f, 0.12f);
}

#ifndef RT_LOCAL_HERO
bool EvalErPointCandidate(uint id, RtPrimarySurface surf, float3 geomN, bool hasGeomN, bool enableTrans,
                          out float3 outDiff, out float3 outSpec, out float3 outPosW, out float outInvA) {
  outDiff = 0.0f;
  outSpec = 0.0f;
  outPosW = 0.0f;
  outInvA = 1.0f;
  if (id >= g_lightCounts.x) return false;

  const ErPointLight pl = g_erPoints[id];
  const float invR2 = pl.posAndInvR2.w;
  const float3 col = max(pl.diffAndInvA.rgb, 0.0f);
  const float3 spec = all(isfinite(pl.specColor.rgb)) ? max(pl.specColor.rgb, 0.0f) : 0.0f;
  if (!all(isfinite(pl.posAndInvR2)) || !all(isfinite(pl.diffAndInvA)) ||
      invR2 < 1e-6f || invR2 >= 1e4f || !any(col + spec > 1e-6f)) {
    return false;
  }

  outPosW = ViewToWorldPos(pl.posAndInvR2.xyz);
  outInvA = clamp(pl.diffAndInvA.w, 1e-4f, 100.0f);
  ErLightSample ls;
  if (!SampleErLight(outPosW - surf.posWorld, invR2, outInvA, 1.0f, surf.N, ls)) return false;

  // PBRT §9.1 geometric-normal bevel fade on opaque non-wrap surfaces (skip on foliage/cloth/skin wrap cards).
  const float geomTerm = (hasGeomN && surf.wrapSss <= 1e-4f) ? smoothstep(-0.30f, -0.05f, dot(geomN, ls.L)) : 1.0f;
  if (geomTerm <= 0.0f) return false;

  EvalErLightPbr(ls, surf.N, surf.V, surf.mat, col, spec, surf.wrapSss, enableTrans,
                 ErLocalEmitterRadius(outInvA), outDiff, outSpec);
  outDiff *= geomTerm;
  outSpec *= geomTerm;
  return any(outDiff + outSpec > 1e-6f);
}

bool EvalErSpotCandidate(uint id, RtPrimarySurface surf, float3 geomN, bool hasGeomN, bool enableTrans,
                         out float3 outDiff, out float3 outSpec, out float3 outPosW, out float outInvA) {
  outDiff = 0.0f;
  outSpec = 0.0f;
  outPosW = 0.0f;
  outInvA = 1.0f;
  if (id >= g_lightCounts.y) return false;

  const ErSpotLight sl = g_erSpots[id];
  const float rng = sl.posAndRange.w;
  const float3 col = max(sl.diffAndInvA.rgb, 0.0f);
  const float3 spec = all(isfinite(sl.specColor.rgb)) ? max(sl.specColor.rgb, 0.0f) : 0.0f;
  if (!all(isfinite(sl.posAndRange)) || !all(isfinite(sl.diffAndInvA)) ||
      rng <= 1e-3f || rng > 1000.0f || !any(col + spec > 1e-6f)) {
    return false;
  }

  const float4 pV = float4(surf.posView, 1.0f);
  const float4 clipPos = float4(dot(sl.viewToLight[0], pV), dot(sl.viewToLight[1], pV),
                                dot(sl.viewToLight[2], pV), dot(sl.viewToLight[3], pV));
  const float cone = ErSpotFade(clipPos);
  if (cone <= 1e-6f) return false;

  outPosW = ViewToWorldPos(sl.posAndRange.xyz);
  outInvA = clamp(sl.diffAndInvA.w, 1e-4f, 100.0f);
  ErLightSample ls;
  if (!SampleErLight(outPosW - surf.posWorld, 1.0f / (rng * rng), outInvA, cone, surf.N, ls)) return false;

  const float geomTerm = (hasGeomN && surf.wrapSss <= 1e-4f) ? smoothstep(-0.30f, -0.05f, dot(geomN, ls.L)) : 1.0f;
  if (geomTerm <= 0.0f) return false;

  EvalErLightPbr(ls, surf.N, surf.V, surf.mat, col, spec, surf.wrapSss, enableTrans,
                 ErLocalEmitterRadius(outInvA), outDiff, outSpec);
  outDiff *= geomTerm;
  outSpec *= geomTerm;
  return any(outDiff + outSpec > 1e-6f);
}
#endif

float TraceLocalShadowRay(float3 centerPosW, float3 samplePosW, float endClearance, RtPrimarySurface surf,
                          float3 geomN, bool hasGeomN, bool enableTrans, float erCulledRayBias,
                          out float3 outTransTint) {
  outTransTint = float3(1.0f, 1.0f, 1.0f);
  const float3 toCenter = centerPosW - surf.posWorld;
  const float centerDist2 = dot(toCenter, toCenter);
  if (centerDist2 <= 1e-6f) return 1.0f;
  const float3 centerL = toCenter * rsqrt(centerDist2);
  const float NoL = dot(surf.N, centerL);
  const bool isWrap = surf.wrapSss > 1e-4f;
  const bool highWrap = surf.wrapSss * 10.0f > 1.0f;
  const bool backlitWrap = isWrap && NoL <= 1e-4f;

  // Only low-wrap subsurface materials (skin, ears, fingers) use the solid thickness probe.
  if (enableTrans && backlitWrap && !highWrap) {
    float3 toTarget = samplePosW - surf.posWorld;
    float targetDist2 = dot(toTarget, toTarget);
    if (targetDist2 <= 1e-6f) return 1.0f;
    float targetDist = sqrt(targetDist2);
    float3 rayDir = toTarget / targetDist;
    if (dot(surf.N, rayDir) >= -1e-4f) {
      toTarget = toCenter;
      targetDist = sqrt(centerDist2);
      rayDir = centerL;
    }
    const float maxDist = targetDist - endClearance;
    if (maxDist <= 1e-4f) return 1.0f;
    float thicknessM = 0.0f;
    const uint visCode = TraceTransmittanceVisibility(surf.posWorld, rayDir, surf.camDist, maxDist,
                                                      kPbrTransMaxThickness, g_traceParams.x, g_traceParams.y,
                                                      0u, false, thicknessM, kRtSceneMask);
    if (visCode == kDirectSunOccluded) return 0.0f;
    outTransTint = PbrBeerLambertTransmittance(surf.mat.baseColor, thicknessM);
    return 1.0f;
  }

  // High-wrap crystal facets and foliage receive light on both sides. A normal map can face the
  // light while the triangle faces away. Start on the sample's side of the actual triangle so
  // the ray cannot cross its own face. Keep the shading normal for the BRDF.
  const bool twoSidedFacet = highWrap && hasGeomN;
  const bool cullBack = !backlitWrap || enableTrans;
  float3 origin;
  float tMin;
  if (twoSidedFacet || !backlitWrap) {
    float3 biasN = isWrap ? surf.N : geomN;
    if (twoSidedFacet) biasN = dot(geomN, samplePosW - surf.posWorld) < 0.0f ? -geomN : geomN;
    origin = RtCulledShadowRayOrigin(surf.posWorld, biasN, surf.camDist, erCulledRayBias);
    tMin = 0.0f;
  } else {
    const float push = clamp(0.015f + surf.camDist * 0.0005f, 0.015f, 0.12f);
    origin = surf.posWorld + centerL * push;
    tMin = 0.001f;
  }

  float3 toTarget = samplePosW - origin;
  float targetDist2 = dot(toTarget, toTarget);
  if (targetDist2 <= 1e-6f) return 1.0f;
  float targetDist = sqrt(targetDist2);
  float3 rayDir = toTarget / targetDist;

  // Prevent soft emitter disk sampling from diving below the geometric triangle plane (which self-intersects
  // double-sided cloth) or below the shading tangent plane on grazing terminators.
  if (!twoSidedFacet && !backlitWrap) {
    const bool badSample = (!isWrap && hasGeomN && dot(geomN, rayDir) <= 0.01f) ||
                           (!hasGeomN && NoL <= 1e-4f) ||
                           (NoL > 1e-4f && dot(surf.N, rayDir) <= 1e-4f);
    if (badSample) {
      toTarget = centerPosW - origin;
      targetDist2 = dot(toTarget, toTarget);
      if (targetDist2 <= 1e-6f) return 1.0f;
      targetDist = sqrt(targetDist2);
      rayDir = toTarget / targetDist;
    }
  }

  const float tMax = targetDist - endClearance;
  if (tMax <= tMin + 1e-4f) return 1.0f;

  RayDesc ray;
  ray.Origin = origin;
  ray.Direction = rayDir;
  ray.TMin = tMin;
  ray.TMax = tMax;
  // Instance mask kRtSceneMask includes indoor AO-only furniture/characters (0x01) alongside sun-shadow casters (0x02).
  const uint visCode = TraceDirectSunVisibility(ray, cullBack, g_traceParams.x, g_traceParams.y,
                                                0u, 0.0f, 0.0f, false, kRtSceneMask);
  return (visCode == kDirectSunOccluded) ? 0.0f : 1.0f;
}

#ifdef RT_LOCAL_HERO
PsOut PSRtLocalHero(VsOut inp) {
  const uint2 px = uint2(inp.pos.xy);
  const float depth = g_depth.Load(int3(px, 0));
  const uint debugMode = g_traceParams.z;

  // Decode primary surface and 2x2 derivatives BEFORE sky discard so quad derivatives stay well-defined.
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

  if (depth <= 1e-6f) discard;

  const float3 lightPosW = g_heroPosAndInvR2.xyz;
  const float invR2 = g_heroPosAndInvR2.w;
  const float3 toLight = lightPosW - surf.posWorld;
  const float d2 = dot(toLight, toLight);
  if (invR2 <= 1e-8f || d2 * invR2 >= 1.0f) discard;

  float cone = 1.0f;
  if (asuint(g_heroSpecAndSpot.w) != 0u) {
    const float4 pV = float4(surf.posView, 1.0f);
    const float4 clipPos = float4(dot(g_heroViewToLight[0], pV), dot(g_heroViewToLight[1], pV),
                                  dot(g_heroViewToLight[2], pV), dot(g_heroViewToLight[3], pV));
    cone = ErSpotFade(clipPos);
    if (cone <= 1e-6f) discard;
  }

  const float depthGate = max(depth * 0.05f, 1e-4f);
  const float3 dNdx = (abs(dDdx) <= depthGate) ? rawDNdx : float3(0.0f, 0.0f, 0.0f);
  const float3 dNdy = (abs(dDdy) <= depthGate) ? rawDNdy : float3(0.0f, 0.0f, 0.0f);
  surf.mat.roughness = PbrGeometricSpecularAA(surf.mat.roughness, dNdx, dNdy);

  float3 geomN;
  bool hasGeomN;
  RtReconstructGeomNormal(dPdx, dPdy, minQuadDepth, surf, geomN, hasGeomN);

  const float invA = clamp(g_heroDiffAndInvA.w, 1e-4f, 100.0f);
  const bool traceEnabled = (g_traceParams.w & kRtLocalFlagTraceEnabled) != 0u;
  const bool enableTrans = (g_traceParams.w & kRtLocalFlagTransmittance) != 0u;

  ErLightSample ls;
  if (!SampleErLight(toLight, invR2, invA, cone, surf.N, ls)) discard;

  const float geomTerm = (hasGeomN && surf.wrapSss <= 1e-4f) ? smoothstep(-0.30f, -0.05f, dot(geomN, ls.L)) : 1.0f;
  if (geomTerm <= 0.0f) discard;

  float3 lDiff, lSpec;
  EvalErLightPbr(ls, surf.N, surf.V, surf.mat, max(g_heroDiffAndInvA.rgb, 0.0f),
                 max(g_heroSpecAndSpot.rgb, 0.0f), surf.wrapSss, enableTrans,
                 ErLocalEmitterRadius(invA), lDiff, lSpec);
  lDiff *= geomTerm;
  lSpec *= geomTerm;
  if (!any(lDiff + lSpec > 1e-6f)) discard;

  float vis = 1.0f;
  float3 transTint = float3(1.0f, 1.0f, 1.0f);
  if (traceEnabled) {
    const float2 uDisk = RtSampleR2(px, g_frameParams.x, 0x3C6EF372u);
    float endClearance;
    const float3 samplePosW = RtSampleErEmitterPoint(lightPosW, surf.posWorld, invA, uDisk, endClearance);
    vis = TraceLocalShadowRay(lightPosW, samplePosW, endClearance, surf, geomN, hasGeomN, enableTrans,
                              asfloat(g_frameParams.w), transTint);
  }

  const float3 outDiff = lDiff * (transTint * vis);
  const float3 outSpec = lSpec * vis;

  if (debugMode == 1u) {
    const float3 lit = outDiff * RtDiffuse(surf.mat) + outSpec;
    const float3 mapped = lit / (1.0f + lit);
    const float3 heroRgb = pow(saturate(mapped), 1.0f / 2.2f);
    WriteLocalDebug(px, debugMode, float4(max(g_debugOut[px].rgb, heroRgb), 1.0f));
  } else if (debugMode == 2u) {
    WriteLocalDebug(px, debugMode, float4(vis, vis, vis, 1.0f));
  }

  if (all(outDiff <= 0.0f) && all(outSpec <= 0.0f)) discard;

  const float preExp = asfloat(g_frameParams.y);
  PsOut o;
  o.diff = float4(FitHdrRgb(outDiff * preExp, kLightAccMaxRgb), 0.0f);
  o.spec = float4(FitHdrRgb(outSpec * preExp, kLightAccMaxRgb), 0.0f);
  return o;
}
#else
PsOut PSRtLocal(VsOut inp) {
  const uint2 px = uint2(inp.pos.xy);
  const uint debugMode = g_traceParams.z;

  // Zero-work daytime fast path BEFORE G-buffer/depth loads: ER tiles (16x16/32x32) are even multiples of 2x2 pixel
  // quads, so all 4 lanes in a quad uniformly take this early discard without breaking quad derivatives.
  uint nPoint = 0u;
  uint nSpot = 0u;
  uint tileOffset = 0u;
  if ((g_lightCounts.w & kRtLocalFlagHasErTiles) != 0u && g_tileParams.x > 0u && g_tileParams.y > 0u) {
    const uint tx = px.x / g_tileParams.x;
    const uint ty = px.y / g_tileParams.x;
    const uint tileIdx = ty * g_tileParams.y + tx;
    if (tileIdx < g_tileParams.z) {
      const uint3 lk = g_lightLookup[tileIdx];
      if (((lk.z & 0xFFFFu) + (lk.z >> 16u)) != 0u) {
        tileOffset = lk.x;
        nPoint = lk.y & 0xFFFFu;
        nSpot = lk.y >> 16u;
      }
    }
  }
  const uint totalCandidates = nPoint + nSpot;
  if (debugMode == 0u && totalCandidates == 0u && (g_tileParams.x & 1u) == 0u) {
    discard;
  }

  const float depth = g_depth.Load(int3(px, 0));
  const float maxQuadDepth = max(max(depth, QuadReadAcrossX(depth)),
                                 max(QuadReadAcrossY(depth), QuadReadAcrossDiagonal(depth)));
  if (maxQuadDepth <= 1e-6f) {
    WriteLocalDebug(px, debugMode, float4(0.03f, 0.05f, 0.12f, 1.0f));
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
    WriteLocalDebug(px, debugMode, float4(0.03f, 0.05f, 0.12f, 1.0f));
    discard;
  }

  if (totalCandidates == 0u) {
    if (debugMode == 1u) {
      WriteLocalDebug(px, debugMode, float4(0.0f, 0.0f, 0.0f, 1.0f));
    } else if (debugMode == 2u) {
      WriteLocalDebug(px, debugMode, float4(0.05f, 0.14f, 0.18f, 1.0f));
    } else if (debugMode == 3u) {
      WriteLocalDebug(px, debugMode, float4(LightCountHeatmap(0u), 1.0f));
    }
    discard;
  }

  const float depthGate = max(depth * 0.05f, 1e-4f);
  const float3 dNdx = (abs(dDdx) <= depthGate) ? rawDNdx : float3(0.0f, 0.0f, 0.0f);
  const float3 dNdy = (abs(dDdy) <= depthGate) ? rawDNdy : float3(0.0f, 0.0f, 0.0f);
  surf.mat.roughness = PbrGeometricSpecularAA(surf.mat.roughness, dNdx, dNdy);

  float3 geomN;
  bool hasGeomN;
  RtReconstructGeomNormal(dPdx, dPdy, minQuadDepth, surf, geomN, hasGeomN);

  const bool traceEnabled = (g_lightCounts.w & kRtLocalFlagTraceEnabled) != 0u;
  const bool enableTrans = (g_lightCounts.w & kRtLocalFlagTransmittance) != 0u;
  const float3 diffProxy = max(RtDiffuse(surf.mat), 0.04f);
  const uint budget = clamp(g_traceParams.w, 1u, 2u);
  uint rng = RtInitRng(px, g_frameParams.x, 0x71B3A429u);

  DirectLightSelection sel = (DirectLightSelection)0;
  float3 unshadowedDiff = 0.0f;
  float3 unshadowedSpec = 0.0f;
  uint contributingCount = 0u;

  // 1. ER tiled point lights (t59/t60/t61).
  const uint pEnd = min(tileOffset + nPoint, g_tileParams.w);
  [loop]
  for (uint k = tileOffset; k < pEnd; ++k) {
    const uint entry = g_lightIndices[k];
    if ((entry & 0x80000000u) == 0u) continue;
    const uint id = entry & 0xFFFFu;
    float3 lDiff, lSpec, posW;
    float invA;
    if (EvalErPointCandidate(id, surf, geomN, hasGeomN, enableTrans, lDiff, lSpec, posW, invA)) {
      if (traceEnabled) {
        const float w = Luma(lDiff * diffProxy + lSpec);
        SelectDirectLight(sel, budget, kTagKindErPoint | id, w, rng);
      } else {
        unshadowedDiff += lDiff;
        unshadowedSpec += lSpec;
      }
      ++contributingCount;
    }
  }

  // 2. ER tiled spot lights (t59/t60/t62).
  const uint sBase = tileOffset + nPoint;
  const uint sEnd = min(sBase + nSpot, g_tileParams.w);
  [loop]
  for (uint ks = sBase; ks < sEnd; ++ks) {
    const uint entry = g_lightIndices[ks];
    if ((entry & 0x80000000u) == 0u) continue;
    const uint id = entry & 0xFFFFu;
    float3 lDiff, lSpec, posW;
    float invA;
    if (EvalErSpotCandidate(id, surf, geomN, hasGeomN, enableTrans, lDiff, lSpec, posW, invA)) {
      if (traceEnabled) {
        const float w = Luma(lDiff * diffProxy + lSpec);
        SelectDirectLight(sel, budget, kTagKindErSpot | id, w, rng);
      } else {
        unshadowedDiff += lDiff;
        unshadowedSpec += lSpec;
      }
      ++contributingCount;
    }
  }

  if (contributingCount == 0u || (traceEnabled && sel.count == 0u)) {
    if (debugMode == 1u) {
      WriteLocalDebug(px, debugMode, float4(0.0f, 0.0f, 0.0f, 1.0f));
    } else if (debugMode == 2u) {
      WriteLocalDebug(px, debugMode, float4(0.05f, 0.14f, 0.18f, 1.0f));
    } else if (debugMode == 3u) {
      WriteLocalDebug(px, debugMode, float4(LightCountHeatmap(totalCandidates), 1.0f));
    }
    discard;
  }

  float3 outDiff = 0.0f;
  float3 outSpec = 0.0f;
  float visSum = 0.0f;
  uint visCount = 0u;

  if (!traceEnabled) {
    outDiff = unshadowedDiff;
    outSpec = unshadowedSpec;
    visSum = 1.0f;
    visCount = 1u;
  } else {
    const float tailScale = FinishDirectLights(sel, rng);
    const float erCulledRayBias = asfloat(g_frameParams.w);

    for (uint s = 0u; s < sel.count; ++s) {
      const uint tag = sel.tags[s];
      const uint kind = tag & kTagKindMask;
      const float risWeight = (s + 1u == sel.count) ? tailScale : 1.0f;
      const float2 uDisk = RtSampleR2(px, g_frameParams.x, 0x9E3779B9u + s * 0x85EBCA6Bu);

      float3 lDiff = 0.0f;
      float3 lSpec = 0.0f;
      float3 centerPosW = 0.0f;
      float3 samplePosW = 0.0f;
      float endClearance = 0.02f;
      bool ok = false;

      if (kind == kTagKindErPoint) {
        float invA;
        ok = EvalErPointCandidate(tag & kTagIndexMask, surf, geomN, hasGeomN, enableTrans,
                                  lDiff, lSpec, centerPosW, invA);
        if (ok) {
          samplePosW = RtSampleErEmitterPoint(centerPosW, surf.posWorld, invA, uDisk, endClearance);
        }
      } else {
        float invA;
        ok = EvalErSpotCandidate(tag & kTagIndexMask, surf, geomN, hasGeomN, enableTrans,
                                 lDiff, lSpec, centerPosW, invA);
        if (ok) {
          samplePosW = RtSampleErEmitterPoint(centerPosW, surf.posWorld, invA, uDisk, endClearance);
        }
      }

      if (!ok) continue;

      float3 transTint = float3(1.0f, 1.0f, 1.0f);
      const float vis = TraceLocalShadowRay(centerPosW, samplePosW, endClearance, surf, geomN, hasGeomN,
                                            enableTrans, erCulledRayBias, transTint);
      visSum += vis;
      ++visCount;

      const float mult = risWeight * vis;
      outDiff += lDiff * (transTint * mult);
      outSpec += lSpec * mult;
    }
  }

  if (debugMode == 1u) {
    const float3 lit = outDiff * RtDiffuse(surf.mat) + outSpec;
    const float3 mapped = lit / (1.0f + lit);
    WriteLocalDebug(px, debugMode, float4(pow(saturate(mapped), 1.0f / 2.2f), 1.0f));
  } else if (debugMode == 2u) {
    const float v = (visCount > 0u) ? (visSum / float(visCount)) : 0.0f;
    WriteLocalDebug(px, debugMode, float4(v, v, v, 1.0f));
  } else if (debugMode == 3u) {
    WriteLocalDebug(px, debugMode, float4(LightCountHeatmap(contributingCount), 1.0f));
  }

  if (all(outDiff <= 0.0f) && all(outSpec <= 0.0f)) discard;

  const float preExp = asfloat(g_frameParams.y);
  PsOut o;
  o.diff = float4(FitHdrRgb(outDiff * preExp, kLightAccMaxRgb), 0.0f);
  o.spec = float4(FitHdrRgb(outSpec * preExp, kLightAccMaxRgb), 0.0f);
  return o;
}
#endif
