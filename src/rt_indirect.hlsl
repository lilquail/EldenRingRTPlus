// Vanilla+ Full-Res RTAO & 2-pass RT GGX Reflections SM 6.6 shader suite:
//   1. RT_INDIRECT_CAP_COMPOSITE — CSIndirectCapComposite (captures pre-fog diffuse+emissive HDR into prev_hdr_)
//   2. RT_INDIRECT_CAP_DEPTH     — CSIndirectCapDepth (copies reversed-Z depth into prev_depth_)
//   3. RT_INDIRECT_AO_TRACE      — CSIndirectAoTrace (full-res 1-ray/px closest-hit RTAO over ER's t6 IBL)
//   4. RT_INDIRECT_REFL_TRACE    — CSIndirectReflTrace (lean 1-RayQuery screen-order GGX trace + sky/Layer 1 + miss enqueue)
//   5. RT_INDIRECT_REFL_ARGS     — CSIndirectReflArgs (builds 2D 4K/8K-safe ExecuteIndirect dispatch args & resets counter)
//   6. RT_INDIRECT_REFL_SHADE    — CSIndirectReflShade (compacted 100%-active off-screen shading via ExecuteIndirect)
//   7. RT_INDIRECT_GI_BLIT       — VSIndirectGiBlit / PSIndirectGiBlit (RT[1] refl) / PSIndirectAoBlit (RT[0]+RT[1] RTAO)
// SPDX-License-Identifier: MIT

#include "rt_pbr.hlsli"

// 64-thread off-screen shade groups stay on one row unless D3D12's 65,535 X dispatch limit would be exceeded (4K/8K).
static const uint kMissGroupWidth = 64u;
static const uint kMissRowGroups = 256u;

// Exact 64-byte (1 cache line) compacted off-screen reflection hit record passed from Pass 1 to Pass 2.
struct ReflMissRec {
  float3 hitPosW;
  uint   packedPx;    // x | (y << 16)
  uint   instIdx;
  uint   geomIdx;
  uint   primIdx;
  uint   packedBary;  // f16(bary.x) | (f16(bary.y) << 16)
  uint   packedW0;    // f16(specWeight.r) | (f16(specWeight.g) << 16)
  uint   packedW1;    // f16(specWeight.b) | (f16(roughFade) << 16)
  uint   packedDir0;  // f16(rayDir.x) | (f16(rayDir.y) << 16)
  uint   packedDir1;  // f16(rayDir.z) | (f16(o2w[2].z) << 16)
  uint   packedM0;    // f16(o2w[0].x) | (f16(o2w[0].y) << 16)
  uint   packedM1;    // f16(o2w[0].z) | (f16(o2w[1].x) << 16)
  uint   packedM2;    // f16(o2w[1].y) | (f16(o2w[1].z) << 16)
  uint   packedM3;    // f16(o2w[2].x) | (f16(o2w[2].y) << 16)
};

#if defined(RT_INDIRECT_CAP_COMPOSITE)

Texture2D<float4> g_diffPostAlbedo : register(t0);  // ER Composite t6 (post-albedo diffuse HDR, pre-exposed)
Texture2D<float4> g_emissiveTex : register(t1);     // ER Composite t8 (emissive HDR, pre-exposed)
RWTexture2D<float4> g_outPrevHdr : register(u0);

cbuffer CapCompCB : register(b0) {
  uint4 g_dimsAndFlags;  // x = activeW, y = activeH, z = hasEmissive, w = pad
  float4 g_expAndPad;    // x = invPreExposure
};

[numthreads(8, 8, 1)]
void CSIndirectCapComposite(uint3 tid : SV_DispatchThreadID) {
  if (tid.x >= g_dimsAndFlags.x || tid.y >= g_dimsAndFlags.y) return;
  const float invExp = g_expAndPad.x;
  const float3 diff = max(g_diffPostAlbedo.Load(int3(tid.xy, 0)).rgb, 0.0f) * invExp;
  const float3 emis = (g_dimsAndFlags.z != 0u) ? (max(g_emissiveTex.Load(int3(tid.xy, 0)).rgb, 0.0f) * invExp)
                                               : float3(0.0f, 0.0f, 0.0f);
  g_outPrevHdr[tid.xy] = float4(FitHdrRgb(diff + emis, kHalfMaxRgb), 1.0f);
}

#elif defined(RT_INDIRECT_CAP_DEPTH)

Texture2D<float> g_depthSrc : register(t0);
RWTexture2D<float> g_outPrevDepth : register(u0);

cbuffer CapDepthCB : register(b0) {
  uint4 g_dims;  // x = activeW, y = activeH, zw = pad
};

[numthreads(8, 8, 1)]
void CSIndirectCapDepth(uint3 tid : SV_DispatchThreadID) {
  if (tid.x >= g_dims.x || tid.y >= g_dims.y) return;
  g_outPrevDepth[tid.xy] = g_depthSrc.Load(int3(tid.xy, 0));
}

#elif defined(RT_INDIRECT_REFL_ARGS)

cbuffer ArgsCB : register(b0) {
  uint4 g_argsCap;  // x = maxQueueEntries
};

RWByteAddressBuffer g_missMetaRw : register(u0);
RWByteAddressBuffer g_dispatchArgsRw : register(u1);

[numthreads(1, 1, 1)]
void CSIndirectReflArgs(uint3 tid : SV_DispatchThreadID) {
  const uint raw = g_missMetaRw.Load(0u);
  const uint count = min(raw, g_argsCap.x);
  g_missMetaRw.Store(0u, 0u);
  g_missMetaRw.Store(4u, count);
  const uint groups = (count + kMissGroupWidth - 1u) / kMissGroupWidth;
  const bool splitRows = groups > 65535u;
  const uint width = splitRows ? kMissRowGroups : groups;
  const uint height = splitRows ? (groups + kMissRowGroups - 1u) / kMissRowGroups : 1u;
  g_dispatchArgsRw.Store3(0u, uint3(width, height, 1u));
}

#elif defined(RT_INDIRECT_AO_TRACE) || defined(RT_INDIRECT_REFL_TRACE) || defined(RT_INDIRECT_REFL_SHADE)

#include "rt_indirect_common.hlsli"

Texture2D<float4> g_gbuf0 : register(t6);
Texture2D<float>  g_depth : register(t7);
Texture2D<float4> g_gbuf1 : register(t8);
Texture2D<float4> g_gbuf2 : register(t9);
TextureCube<float4> g_envCube : register(t10);
ByteAddressBuffer g_envCalib : register(t11);
StructuredBuffer<RtSurfaceRecord> g_surfTable : register(t12);
StructuredBuffer<RtHitLight> g_erHitLights : register(t13);
Texture2D<float4> g_prevHdr : register(t14);
Texture2D<float>  g_prevDepth : register(t15);

RWTexture2D<float4> g_outIndirect : register(u0);
RWTexture2D<float>  g_outSpecHitDist : register(u1);  // R16_FLOAT world-space specular hit distance for DLSS-RR
RWStructuredBuffer<ReflMissRec> g_missQueue : register(u2);
RWByteAddressBuffer g_missMeta : register(u3);

SamplerState g_linearClamp : register(s1);

cbuffer TraceCB : register(b0) {
  float4 g_invProj[4];
  float4 g_camMat[4];
  float4 g_prevViewProj[4];
  float4 g_prevCamAndMaxD;    // xyz = prevCamPos, w = maxRayDist
  float4 g_originAndDefAlb;   // xyz = curOriginAccum, w = defaultAlbedo
  float4 g_originDeltaAndPad; // xyz = curOriginAccum - prevOriginAccum, w = pad
  float4 g_prevDepthAndUv;    // x = prevDepthScale, y = prevDepthBias, z = prevUvScaleX, w = prevUvScaleY
  float4 g_sunDir0AndFlags;   // xyz = sunDir0, w = asfloat(sunFlags)
  float4 g_sunCol0AndPad;     // rgb = sunCol0 (ER scene-linear), w = pad
  float4 g_sunDir1AndPad;     // xyz = sunDir1, w = pad
  float4 g_sunCol1AndPad;     // rgb = sunCol1 (ER scene-linear), w = pad
  float4 g_shadowColAndPad;   // rgb = ER FC_ShadowColor, w = pad
  float4 g_aoParams;          // x = aoRadius, y = aoStrength (0..1), z = aoBias, w = pad
  float4 g_reflParams;        // x = maxRoughness, y = fadeBand, z = asfloat(missQueueCap), w = pad
  uint4  g_dimsAndFrame;      // x = activeW, y = activeH, z = frame, w = flags (bit0:alpha, bit1:hasEnv, bit2:hasHist, bit3:dropFill, bit4:debugSource)
  uint4  g_sceneCounts;       // x = instCount, y = geomCount, z = xformCount, w = pad
  uint4  g_prevDimsAndSurf;   // x = prevW, y = prevH, z = surfCap, w = erLightCount
};

#if defined(RT_INDIRECT_AO_TRACE)

// Full-resolution 1-ray/px first-hit binary RTAO:
//   - Pure screen-order [8,8,1] with per-pixel R2 low-discrepancy cosine hemisphere sampling (zero tiling/striping)
//   - Hardware early-out first-hit traversal (RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH) + alpha-cutout support
//   - Physical binary sky visibility (solid-angle falloff, no quadratic wash-out) matching vanilla ER's AO model
//   - Gently expands ray reach beyond 20 m camera distance (+0.08 * (camDist - 20), up to 150 m) so distant cliffs/castles keep 3D large-scale AO
[numthreads(8, 8, 1)]
void CSIndirectAoTrace(uint3 tid : SV_DispatchThreadID) {
  const uint2 px = tid.xy;
  if (px.x >= g_dimsAndFrame.x || px.y >= g_dimsAndFrame.y) return;

  const float depth = g_depth.Load(int3(px, 0));
  if (depth <= 1e-6f) {
    g_outIndirect[px] = float4(1.0f, 1.0f, 1.0f, 1.0f);
    return;
  }

  const float2 uv = (float2(px) + 0.5f) / float2(g_dimsAndFrame.xy);
  const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
  const RtPrimarySurface surf = RtDecodePrimarySurface(
      ndc, depth, g_gbuf0.Load(int3(px, 0)).xyz, g_gbuf1.Load(int3(px, 0)).xyz, g_gbuf2.Load(int3(px, 0)),
      g_invProj, g_camMat);

  const float baseRadius = max(g_aoParams.x, 0.25f);
  const float aoRadius =
      clamp(baseRadius + max(surf.camDist - 20.0f, 0.0f) * 0.08f, baseRadius, max(baseRadius, 150.0f));
  const float aoStrength = saturate(g_aoParams.y);
  const float aoBias = clamp(g_aoParams.z + surf.camDist * 0.0012f, 0.015f, 2.00f);
  const bool alphaEnabled = (g_dimsAndFrame.w & 1u) != 0u;

  const float2 u = RtSampleR2(px, g_dimsAndFrame.z, 0x5254414Fu);
  const float3 rayDir = RtSampleCosineHemisphere(surf.N, u);

  RayDesc ray;
  ray.Origin = surf.posWorld + surf.N * aoBias;
  ray.Direction = rayDir;
  ray.TMin = clamp(0.005f + surf.camDist * 0.0005f, 0.005f, 0.75f);
  ray.TMax = aoRadius;

  const bool open = TraceAlphaVisibility(ray, RAY_FLAG_CULL_BACK_FACING_TRIANGLES, kRtAoMask, alphaEnabled,
                                         g_sceneCounts.x, g_sceneCounts.y, min(aoRadius, 12.0f), 0u, 1.0f, 0.05f, 0.0f);
  const float ao = open ? 1.0f : (1.0f - aoStrength);
  g_outIndirect[px] = float4(ao, ao, ao, ao);
}

#elif defined(RT_INDIRECT_REFL_SHADE)

struct LocalLightCand {
  float3 posW;
  float3 rad;
  float w;
  float clearance;
};

void OfferTop2OrTail(LocalLightCand c, inout LocalLightCand top0, inout LocalLightCand top1,
                     inout LightReservoir tailRes, inout LocalLightCand tailCand, inout uint rng) {
  if (c.w <= 1e-8f) return;
  LocalLightCand demoted = (LocalLightCand)0;
  if (c.w > top0.w) {
    demoted = top1;
    top1 = top0;
    top0 = c;
  } else if (c.w > top1.w) {
    demoted = top1;
    top1 = c;
  } else {
    demoted = c;
  }
  if (demoted.w > 1e-8f && OfferLight(tailRes, 0u, demoted.w, rng)) {
    tailCand = demoted;
  }
}

bool TraceHitLightVisibility(float3 hitPosW, float3 Ng, float hitCamDist, float3 targetPos, float endClearance) {
  const float bias = clamp(0.03f + hitCamDist * 0.0015f, 0.03f, 0.25f);
  const float3 origin = hitPosW + Ng * bias;
  const float3 toTarget = targetPos - origin;
  const float dist = length(toTarget);
  if (dist <= 1e-4f) return true;
  const float tMax = dist - min(endClearance, max(dist - 0.03f, 0.0f) * 0.65f);
  if (tMax <= 0.01f) return true;
  RayDesc lray;
  lray.Origin = origin;
  lray.Direction = toTarget / dist;
  lray.TMin = 0.001f;
  lray.TMax = tMax;
  RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
  q.TraceRayInline(g_tlas, RAY_FLAG_NONE, kRtSceneMask, lray);
  q.Proceed();
  return q.CommittedStatus() == COMMITTED_NOTHING;
}

void AccumErHitLight(RtHitLight lt, float3 hitPosW, float3 Ng, float3 hitV, RtMaterial hitMat, float3 hitRho,
                     inout LocalLightCand top0, inout LocalLightCand top1,
                     inout LightReservoir tailRes, inout LocalLightCand tailCand, inout uint rng) {
  const float cone = HitSpotFade(lt, hitPosW);
  if (cone <= 0.0f) return;
  ErLightSample ls;
  if (!SampleErLight(lt.pos_w - hitPosW, lt.inv_r2, lt.inv_a, cone, Ng, ls)) return;
  float3 cDiff, cSpec;
  const float emitR = ErLocalEmitterRadius(lt.inv_a);
  EvalErLightPbr(ls, Ng, hitV, hitMat, lt.color, lt.spec_color, 0.0f, false, emitR, cDiff, cSpec);
  const float3 contrib = hitRho * cDiff + cSpec;
  const float w = Luma(contrib);
  if (w > 1e-8f) {
    LocalLightCand c;
    c.posW = lt.pos_w;
    c.rad = contrib;
    c.w = w;
    c.clearance = max(emitR * 1.15f, 0.10f);
    OfferTop2OrTail(c, top0, top1, tailRes, tailCand, rng);
  }
}

// Shades a compacted off-screen / disoccluded reflection hit:
//   - Shared per-triangle RT material (or RtSurfaceCache observed material/emission)
//   - Hardware-opaque secondary visibility rays (zero SM alpha ping-pong; primary reflection silhouettes stay alpha-exact)
//   - Direct ER Sun diffuse + metallic/glossy GGX directional specular
//   - Compacted ER hero+tiled local lights (top-2 deterministic + residual RIS; top-1 on low-Fresnel matte)
//   - Interior-safe ER directional environment diffuse + metallic/glossy env specular (sky-vis skipped when sunlit)
//   - Self-emission preserved unconditionally even in total darkness
float3 ShadeOffscreenReflectionHit(
    float3 hitPosW, float3 rayDir, float3 camPos, uint instIdx, uint geomIdx, uint primIdx, float2 bary,
    float3x4 objToWorld, float specPeak, bool hasEnv, bool dropFakeFill, inout uint rng, out float outSourceTag) {
  float3 Ng;
  RtHitMaterial hit;
  bool isStatic;
  ReconstructHitGeometry(instIdx, geomIdx, primIdx, bary, objToWorld, rayDir,
                         g_sceneCounts.x, g_sceneCounts.y, g_sceneCounts.z, Ng, hit, isStatic);

  const float3 originAccum = g_originAndDefAlb.xyz;
  const float3 hitStable = hitPosW - originAccum;
  RtMaterial hitMat;
  float3 hitEmis;
  RtResolveHitMaterial(g_surfTable, g_prevDimsAndSurf.z, g_dimsAndFrame.z, hitStable, Ng, hit, instIdx, geomIdx,
                       isStatic, g_sceneCounts.x, g_sceneCounts.y, g_originAndDefAlb.w, hitMat, hitEmis);

  const float3 hitV = -rayDir;
  const float hitNoV = saturate(dot(Ng, hitV));
  const float3 hitRho = RtDiffuse(hitMat);
  const float3 hitF0 = RtF0(hitMat);
  const float hitCamDist = length(hitPosW - camPos);
  const uint maxInst = g_sceneCounts.x;
  const uint maxGeom = g_sceneCounts.y;
  const bool lowImportance = (specPeak < 0.06f);

  float3 rad = hitEmis;
  bool sunOpenSky = false;

  // 1. Direct ER Sun (hardware-opaque secondary shadow ray + directional GGX specular for metallic/glossy hits).
  const uint sunFlags = asuint(g_sunDir0AndFlags.w);
  if ((sunFlags & 1u) != 0u) {
    const float3 sunDir0 = g_sunDir0AndFlags.xyz;
    const float3 sunCol0 = max(g_sunCol0AndPad.rgb, 0.0f);
    const float NoL0 = saturate(dot(Ng, sunDir0));
    if (NoL0 > 1e-4f && (sunCol0.r + sunCol0.g + sunCol0.b) > 1e-5f) {
      const float vis = RtTraceSunVisibility(hitPosW, Ng, sunDir0, hitCamDist, 150.0f, false,
                                             maxInst, maxGeom, 0.0f, 0u, 0.0f);
      sunOpenSky = (vis > 0.5f);
      const float3 shd = dropFakeFill ? float3(vis, vis, vis) : lerp(1.0f - g_shadowColAndPad.rgb, 1.0f, vis);
      rad += hitRho * sunCol0 * shd * (NoL0 * kPbrInvPi * PbrDirectDiffuseWeight(hitV, sunDir0));
      if (!lowImportance && vis > 0.0f) {
        rad += sunCol0 * vis * PbrEvalGgxSpec(Ng, hitV, sunDir0, hitF0, hitMat.roughness, 0.0f);
      }
    }
    if (!dropFakeFill) {
      const float3 sunCol1 = max(g_sunCol1AndPad.rgb, 0.0f);
      const float NoL1 = saturate(dot(Ng, g_sunDir1AndPad.xyz));
      if (NoL1 > 1e-4f && (sunCol1.r + sunCol1.g + sunCol1.b) > 1e-5f) {
        rad += hitRho * sunCol1 * (NoL1 * kPbrInvPi);
      }
    }
  }

  // 2. Nearby native ER tiled+hero local lights:
  //    Hero [0..15] and tiled [16..63] banks are compacted contiguously and zero-terminated by PSExtractHitLights
  //    so most outdoor frames exit in 1-3 iterations instead of scanning all 64 slots.
  const uint erLightCount = min(g_prevDimsAndSurf.w, 64u);
  if (erLightCount > 0u) {
    LocalLightCand top0 = (LocalLightCand)0;
    LocalLightCand top1 = (LocalLightCand)0;
    LightReservoir tailRes = (LightReservoir)0;
    LocalLightCand tailCand = (LocalLightCand)0;

    const uint heroEnd = min(erLightCount, 16u);
    for (uint i = 0u; i < heroEnd; ++i) {
      const RtHitLight lt = g_erHitLights[i];
      if (lt.inv_r2 <= 0.0f) break;
      AccumErHitLight(lt, hitPosW, Ng, hitV, hitMat, hitRho, top0, top1, tailRes, tailCand, rng);
    }
    for (uint j = 16u; j < erLightCount; ++j) {
      const RtHitLight lt = g_erHitLights[j];
      if (lt.inv_r2 <= 0.0f) break;
      AccumErHitLight(lt, hitPosW, Ng, hitV, hitMat, hitRho, top0, top1, tailRes, tailCand, rng);
    }

    if (top0.w > 1e-8f && TraceHitLightVisibility(hitPosW, Ng, hitCamDist, top0.posW, top0.clearance)) {
      rad += top0.rad;
    }
    if (!lowImportance) {
      if (top1.w > 1e-8f && TraceHitLightVisibility(hitPosW, Ng, hitCamDist, top1.posW, top1.clearance)) {
        rad += top1.rad;
      }
      if (tailRes.weight > 1e-9f && tailRes.sum > 1e-8f &&
          TraceHitLightVisibility(hitPosW, Ng, hitCamDist, tailCand.posW, tailCand.clearance)) {
        rad += tailCand.rad * (tailRes.sum / tailRes.weight);
      }
    }
  }

  // 3. ER Directional Environment (diffuse + metallic/glossy env reflection), gated by hardware-opaque sky visibility
  //    so sealed caves/interiors never leak bright outdoor skylight. Skipped when direct sun already confirmed open sky.
  if (hasEnv) {
    const bool glossyOrMetal = !lowImportance && ((hitMat.metalness > 0.20f) || (hitMat.roughness < 0.45f));
    const float3 reflDir = reflect(rayDir, Ng);
    bool skyVis = sunOpenSky;
    if (!skyVis) {
      const float3 envOrig = RtBounceRayOrigin(hitPosW, Ng, hitCamDist);
      const float envTMin = RtBounceRayTMin(hitCamDist);
      const bool useSpecDir = glossyOrMetal && (dot(reflDir, Ng) > 0.02f);
      const float3 skyProbeDir = useSpecDir ? normalize(reflDir) : RtSampleCosineHemisphere(Ng, RtNextFloat2(rng));

      RayDesc sray;
      sray.Origin = envOrig;
      sray.Direction = skyProbeDir;
      sray.TMin = envTMin;
      sray.TMax = lowImportance ? 16.0f : 32.0f;
      RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_FORCE_OPAQUE |
               RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> sq;
      sq.TraceRayInline(g_tlas, RAY_FLAG_NONE, kRtSceneMask, sray);
      sq.Proceed();
      skyVis = (sq.CommittedStatus() == COMMITTED_NOTHING);
    }
    if (skyVis) {
      const float3 diffEnv = RtSampleSkyEnv(g_envCube, g_envCalib, g_linearClamp, Ng, 4.0f, true);
      rad += hitRho * diffEnv * PbrDiffuseFresnelWeight(max(hitNoV, 0.05f));
      if (glossyOrMetal) {
        const float envSpecMip = clamp(hitMat.roughness * 2.5f, 0.0f, 3.0f);
        const float3 specDir = (dot(reflDir, Ng) > 0.02f) ? normalize(reflDir) : Ng;
        const float3 specEnv = RtSampleSkyEnv(g_envCube, g_envCalib, g_linearClamp, specDir, envSpecMip, true);
        const float3 F = PbrFresnelSchlick(hitF0, max(hitNoV, 0.05f));
        const float3 ms = PbrMultiScatterComp(hitF0, hitMat.roughness, max(hitNoV, 0.05f));
        rad += specEnv * (F * ms);
      }
    }
  }

  outSourceTag = (rad.r + rad.g + rad.b > 1e-6f) ? 0.75f : 1.00f;
  return max(rad, 0.0f);
}

// Pass 2 — Compacted 100%-active ExecuteIndirect off-screen hit shader (4K/8K 2D dispatch safe).
[numthreads(kMissGroupWidth, 1, 1)]
void CSIndirectReflShade(uint3 tid : SV_DispatchThreadID) {
  const uint idx = tid.x + tid.y * (kMissRowGroups * kMissGroupWidth);
  const uint count = g_missMeta.Load(4u);
  if (idx >= count) return;

  const ReflMissRec rec = g_missQueue[idx];
  const uint2 px = uint2(rec.packedPx & 0xFFFFu, rec.packedPx >> 16u);
  const float2 bary = RtUnpackHalf2(rec.packedBary);
  const float2 w0 = RtUnpackHalf2(rec.packedW0);
  const float2 w1 = RtUnpackHalf2(rec.packedW1);
  const float3 specWeight = float3(w0.x, w0.y, w1.x);
  const float roughFade = w1.y;
  const float2 d0 = RtUnpackHalf2(rec.packedDir0);
  const float2 d1 = RtUnpackHalf2(rec.packedDir1);
  const float3 rayDir = normalize(float3(d0.x, d0.y, d1.x));
  const float2 m0 = RtUnpackHalf2(rec.packedM0);
  const float2 m1 = RtUnpackHalf2(rec.packedM1);
  const float2 m2 = RtUnpackHalf2(rec.packedM2);
  const float2 m3 = RtUnpackHalf2(rec.packedM3);
  const float3x4 o2w = float3x4(
      float4(m0.x, m0.y, m1.x, 0.0f),
      float4(m1.y, m2.x, m2.y, 0.0f),
      float4(m3.x, m3.y, d1.y, 0.0f));

  const float3 camPos = float3(g_camMat[0].w, g_camMat[1].w, g_camMat[2].w);
  const bool hasEnv = (g_dimsAndFrame.w & 2u) != 0u;
  const bool dropFakeFill = (g_dimsAndFrame.w & 8u) != 0u;
  const bool debugSource = (g_dimsAndFrame.w & 16u) != 0u;
  const float specPeak = max(specWeight.r, max(specWeight.g, specWeight.b));

  uint rng = RtInitRng(px, g_dimsAndFrame.z, 0x5245464Cu);
  float sourceTag = 0.0f;
  const float3 radiance = ShadeOffscreenReflectionHit(
      rec.hitPosW, rayDir, camPos, rec.instIdx, rec.geomIdx, rec.primIdx, bary, o2w,
      specPeak, hasEnv, dropFakeFill, rng, sourceTag);
  g_outIndirect[px] = float4(FitHdrRgb(radiance * specWeight, kHalfMaxRgb), debugSource ? sourceTag : roughFade);
}

#elif defined(RT_INDIRECT_REFL_TRACE)

uint PackHalf2(float a, float b) {
  return (f32tof16(a) & 0xFFFFu) | ((f32tof16(b) & 0xFFFFu) << 16u);
}

// Pass 1 — Lean 1-RayQuery screen-order GGX reflection trace:
//   - High SM occupancy (zero secondary RayQueries, zero bindless material textures, zero light loops!)
//   - Resolves sky misses and Layer 1 Screen History immediately
//   - Wave-aggregates off-screen hits into g_missQueue (u2) for coherent 100%-active Pass 2 shading
[numthreads(8, 8, 1)]
void CSIndirectReflTrace(uint3 tid : SV_DispatchThreadID) {
  const uint2 px = tid.xy;
  const bool inBounds = (px.x < g_dimsAndFrame.x && px.y < g_dimsAndFrame.y);

  bool needShade = false;
  ReflMissRec missRec = (ReflMissRec)0;

  if (inBounds) {
    const float depth = g_depth.Load(int3(px, 0));
    if (depth <= 1e-6f) {
      g_outIndirect[px] = float4(0.0f, 0.0f, 0.0f, 0.0f);
      g_outSpecHitDist[px] = 65504.0f;  // FP16_MAX for primary sky pixels (NVIDIA DLSS-RR 310.9.1 §3.4.9)
    } else {
      const float2 uv = (float2(px) + 0.5f) / float2(g_dimsAndFrame.xy);
      const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
      const RtPrimarySurface surf = RtDecodePrimarySurface(
          ndc, depth, g_gbuf0.Load(int3(px, 0)).xyz, g_gbuf1.Load(int3(px, 0)).xyz, g_gbuf2.Load(int3(px, 0)),
          g_invProj, g_camMat);

      const bool perfectMirror = (g_dimsAndFrame.w & 32u) != 0u;
      const float maxRough = g_reflParams.x;
      const float fadeBand = max(g_reflParams.y, 0.02f);
      const float roughFade =
          (perfectMirror || maxRough >= 0.995f) ? 1.0f : saturate((maxRough - surf.mat.roughness) / fadeBand);
      if (roughFade <= 1e-4f) {
        g_outIndirect[px] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        g_outSpecHitDist[px] = 0.0f;
      } else {
        const bool debugSource = (g_dimsAndFrame.w & 16u) != 0u;
        float3 Vuse = surf.V;
        float NoV = dot(surf.N, Vuse);
        if (NoV <= 1e-3f) {
          Vuse = normalize(Vuse + surf.N * (0.05f - NoV));
          NoV = saturate(dot(surf.N, Vuse));
        }

        bool validRay = true;
        float3 rayDir = float3(0.0f, 1.0f, 0.0f);
        float3 specWeight = float3(1.0f, 1.0f, 1.0f);
        float skyMip = 0.0f;
        float alphaMaxDist = 64.0f;
        float stochasticMinDist = 64.0f;

        if (perfectMirror) {
          // Diagnostic perfect mirror: deterministic reflect(-V, N), neutral F0 = 1, sharpest env mip & exact cutouts.
          rayDir = normalize(reflect(-Vuse, surf.N));
        } else {
          // Depth-gated geometric specular AA on curved/normal-mapped metal so fluted armor reflects smoothly without
          // aliasing while flat mirrors/puddles keep their exact base roughness.
          const uint2 pxR = uint2(min(px.x + 1u, g_dimsAndFrame.x - 1u), px.y);
          const uint2 pxD = uint2(px.x, min(px.y + 1u, g_dimsAndFrame.y - 1u));
          const float depR = g_depth.Load(int3(pxR, 0));
          const float depD = g_depth.Load(int3(pxD, 0));
          const float depthGate = max(depth * 0.05f, 1e-4f);
          const float3 rawNr = g_gbuf0.Load(int3(pxR, 0)).xyz * 2.0f - 1.0f;
          const float3 rawNd = g_gbuf0.Load(int3(pxD, 0)).xyz * 2.0f - 1.0f;
          const float nrLen2 = dot(rawNr, rawNr);
          const float ndLen2 = dot(rawNd, rawNd);
          const float3 dNdx = (depR > 1e-6f && abs(depR - depth) <= depthGate && nrLen2 > 1e-5f)
                                  ? (rawNr * rsqrt(nrLen2) - surf.N)
                                  : float3(0.0f, 0.0f, 0.0f);
          const float3 dNdy = (depD > 1e-6f && abs(depD - depth) <= depthGate && ndLen2 > 1e-5f)
                                  ? (rawNd * rsqrt(ndLen2) - surf.N)
                                  : float3(0.0f, 0.0f, 0.0f);
          const float aaRough = PbrGeometricSpecularAA(surf.mat.roughness, dNdx, dNdy, 0.12f);

          float3 T, B;
          RtBuildOrthonormalBasis(surf.N, T, B);
          const float3 Ve = normalize(float3(dot(Vuse, T), dot(Vuse, B), NoV));
          const float alpha = max(aaRough * aaRough, 0.002f);
          const float3 F0 = RtF0(surf.mat);

          const float2 u = RtSampleR2(px, g_dimsAndFrame.z, 0x5245464Cu);
          float3 Ltan;
          const float3 ggxSingle = PbrSampleGgx(Ve, alpha, u, F0, Ltan);
          if (Ltan.z <= 1e-4f || max(ggxSingle.r, max(ggxSingle.g, ggxSingle.b)) <= 1e-6f) {
            validRay = false;
          } else {
            rayDir = normalize(T * Ltan.x + B * Ltan.y + surf.N * Ltan.z);
            specWeight = ggxSingle * PbrMultiScatterComp(F0, aaRough, Ve.z);
            skyMip = clamp(aaRough * 2.5f, 0.0f, 3.0f);
            // Crisp mirrors/puddles (< 0.25 roughness) evaluate exact UV alpha cutouts to 32 m; rougher glossy lobes
            // use O(1) deterministic baked SpeedTree coverage from 0 m (zero IB/VB/UV texture fetches on tree canopies).
            alphaMaxDist = (aaRough < 0.25f) ? 32.0f : ((aaRough < 0.55f) ? 16.0f : 8.0f);
            stochasticMinDist = (aaRough < 0.25f) ? 32.0f : 0.0f;
          }
        }

        if (!validRay) {
          g_outIndirect[px] = float4(0.0f, 0.0f, 0.0f, debugSource ? 0.0f : roughFade);
          g_outSpecHitDist[px] = 0.0f;
        } else {
          RayDesc ray;
          ray.Origin = RtBounceRayOrigin(surf.posWorld, surf.N, surf.camDist);
          ray.Direction = rayDir;
          ray.TMin = RtBounceRayTMin(surf.camDist);
          ray.TMax = g_prevCamAndMaxD.w;

          const bool alphaEnabled = (g_dimsAndFrame.w & 1u) != 0u;
          const bool hasEnv = (g_dimsAndFrame.w & 2u) != 0u;
          const bool hasHist = (g_dimsAndFrame.w & 4u) != 0u;

          RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
          TraceClosestHitAlpha(q, ray, RAY_FLAG_CULL_BACK_FACING_TRIANGLES, kRtSceneMask, alphaEnabled, g_sceneCounts.x,
                               g_sceneCounts.y, alphaMaxDist, 1.0f, 0.05f, stochasticMinDist);

          if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
            const float3 skyRad = RtSampleSkyEnv(g_envCube, g_envCalib, g_linearClamp, rayDir, skyMip, hasEnv);
            g_outIndirect[px] = float4(FitHdrRgb(skyRad * specWeight, kHalfMaxRgb), debugSource ? 0.25f : roughFade);
            g_outSpecHitDist[px] = 65504.0f;
          } else {
            const float hitT = q.CommittedRayT();
            const float3 hitPosW = ray.Origin + rayDir * hitT;
            g_outSpecHitDist[px] = clamp(hitT, 0.01f, 65504.0f);

            float3 histRad = float3(0.0f, 0.0f, 0.0f);
            if (hasHist && RtSampleScreenHistory(g_prevHdr, g_prevDepth, g_linearClamp, hitPosW, g_prevCamAndMaxD.xyz,
                                                 g_originDeltaAndPad.xyz, g_prevViewProj, g_prevDepthAndUv.x,
                                                 g_prevDepthAndUv.y, g_prevDimsAndSurf.xy, g_prevDepthAndUv.zw,
                                                 histRad)) {
              g_outIndirect[px] = float4(FitHdrRgb(histRad * specWeight, kHalfMaxRgb), debugSource ? 0.50f : roughFade);
            } else {
              // Normalize upper-3x3 object-to-world matrix before FP16 packing so extreme scales never overflow/underflow;
              // ReconstructHitGeometry normalizes cross(e1, e2), so uniform positive scaling cancels identically.
              const float3x4 o2w = q.CommittedObjectToWorld3x4();
              const float3 a0 = abs(o2w[0].xyz);
              const float3 a1 = abs(o2w[1].xyz);
              const float3 a2 = abs(o2w[2].xyz);
              const float maxM = max(max(max(a0.x, a0.y), max(a0.z, a1.x)),
                                     max(max(a1.y, a1.z), max(a2.x, max(a2.y, a2.z))));
              const float invM = (maxM > 1e-6f) ? rcp(maxM) : 1.0f;
              const float3 m0 = o2w[0].xyz * invM;
              const float3 m1 = o2w[1].xyz * invM;
              const float3 m2 = o2w[2].xyz * invM;

              const float2 bary = q.CommittedTriangleBarycentrics();
              missRec.hitPosW = hitPosW;
              missRec.packedPx = (px.x & 0xFFFFu) | ((px.y & 0xFFFFu) << 16u);
              missRec.instIdx = q.CommittedInstanceIndex();
              missRec.geomIdx = q.CommittedGeometryIndex();
              missRec.primIdx = q.CommittedPrimitiveIndex();
              missRec.packedBary = PackHalf2(bary.x, bary.y);
              missRec.packedW0 = PackHalf2(specWeight.r, specWeight.g);
              missRec.packedW1 = PackHalf2(specWeight.b, roughFade);
              missRec.packedDir0 = PackHalf2(rayDir.x, rayDir.y);
              missRec.packedDir1 = PackHalf2(rayDir.z, m2.z);
              missRec.packedM0 = PackHalf2(m0.x, m0.y);
              missRec.packedM1 = PackHalf2(m0.z, m1.x);
              missRec.packedM2 = PackHalf2(m1.y, m1.z);
              missRec.packedM3 = PackHalf2(m2.x, m2.y);
              needShade = true;
            }
          }
        }
      }
    }
  }

  // Wave-aggregated append (at most 1 InterlockedAdd per wave, zero atomic traffic on sky/history warps).
  if (WaveActiveAnyTrue(needShade)) {
    const uint laneOff = WavePrefixCountBits(needShade);
    const uint waveTot = WaveActiveCountBits(needShade);
    uint waveBase = 0u;
    if (WaveIsFirstLane()) {
      g_missMeta.InterlockedAdd(0u, waveTot, waveBase);
    }
    waveBase = WaveReadLaneFirst(waveBase);
    if (needShade) {
      const uint slot = waveBase + laneOff;
      const uint cap = asuint(g_reflParams.z);
      if (slot < cap) {
        g_missQueue[slot] = missRec;
      } else {
        g_outIndirect[px] = float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
  }
}

#endif  // RT_INDIRECT_AO_TRACE / RT_INDIRECT_REFL_TRACE / RT_INDIRECT_REFL_SHADE

#elif defined(RT_INDIRECT_GI_BLIT)

Texture2D<float4> g_giTex : register(t0);
Texture2D<float>  g_depth : register(t1);
Texture2D<float4> g_erIbl : register(t2);  // ER t6 g_IrradianceTexture (unoccluded, pre-exposed; null for Refl)

cbuffer GiBlitCB : register(b0) {
  float4 g_params;  // x = preExposure, y = blend (0..1), zw = unused
};

struct VsOut {
  float4 pos : SV_Position;
};

VsOut VSIndirectGiBlit(uint vid : SV_VertexID) {
  VsOut o;
  const float2 uv = float2((vid << 1) & 2, vid & 2);
  o.pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
  return o;
}

float4 PSIndirectGiBlit(VsOut inp) : SV_Target0 {
  const uint2 px = uint2(inp.pos.xy);
  if (g_depth.Load(int3(px, 0)) <= 1e-6f) discard;

  const float4 src = g_giTex.Load(int3(px, 0));
  const float preExp = g_params.x;
  const float blend = src.a * g_params.y;
  if (blend <= 1e-4f) discard;
  return float4(FitHdrRgb(src.rgb * preExp, kLightAccMaxRgb), blend);
}

struct AoBlitOut {
  float4 diff : SV_Target0;  // alpha-blended into RT[0] (replaces ER half-res RTAO diffuse IBL)
  float4 spec : SV_Target1;  // multiplied into RT[1] (applies full-res RTAO to ER fallback specular IBL)
};

AoBlitOut PSIndirectAoBlit(VsOut inp) {
  const uint2 px = uint2(inp.pos.xy);
  if (g_depth.Load(int3(px, 0)) <= 1e-6f) discard;

  const float blend = g_params.y;
  if (blend <= 1e-4f) discard;

  const float3 erIbl = g_erIbl.Load(int3(px, 0)).rgb;
  const float ao = saturate(g_giTex.Load(int3(px, 0)).a);

  AoBlitOut o;
  o.diff = float4(FitHdrRgb(erIbl * ao, kLightAccMaxRgb), blend);
  o.spec = float4(ao, ao, ao, 1.0f);
  return o;
}

#endif
