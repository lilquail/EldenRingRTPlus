// Bindless scene geometry and alpha traversal for inline ray queries.
// SPDX-License-Identifier: MIT
#ifndef RT_HIT_GEOMETRY_HLSLI
#define RT_HIT_GEOMETRY_HLSLI

#include "rt_material.hlsli"

// Shared TLAS. ER uses bits 0/1 for AO/sun. Additions without ER shader records mirror them on bits 6/7.
static const uint kRtAoMask = 0x41u;
static const uint kRtSunMask = 0x82u;
static const uint kRtSceneMask = kRtAoMask | kRtSunMask;

struct RtGeomMeta {
  uint vbSrv;        // index into g_rawBufs[] (0xFFFFFFFF = invalid)
  uint vbOffset;     // byte offset of vertex 0 + pos_offset
  uint vbStride;     // byte stride (>= 12)
  uint vbMaxByte;    // vb buffer byte size - 12

  uint ibSrv;        // 0xFFFFFFFF = non-indexed, 0xFFFFFFFE = indexed but unavailable
  uint ibOffset;     // byte offset of index 0
  uint packedFlags;  // bit 0: ib_is_32bit, bit 13: static, bits 16..31: xform_idx (0xFFFF=identity)
  uint ibMaxByte;    // ib buffer byte size - 4
  uint attrSrv, attrOffset, attrStride, attrCount; // native FLVER stream or zero stride for interleaved props
  RtMaterialBinding material;
};

// Self-contained per-geometry alpha-test metadata (32 bytes = 2 x uint4), parallel to g_geomMeta[gIdx].
// Packs IB + UV + alpha texture descriptors together so EvalCandidateAlphaHit never touches g_geomMeta[gIdx].
struct RtAlphaMeta {
  uint packed0;      // bits 0..1: mode (0=opaque, 1=SpeedTree f16x2, 2=FLVER i16x2/2048, 3=ignore); 2..13: alphaTexSrv; 14..27: uvBufSrv; 28: ibIs32; 29: hasIb
  uint packed1;      // bits 0..13: ibSrv (0x3FFF=invalid/non-indexed); 14..25: uvStride
  uint ibOffset;     // byte offset of index 0 inside ibSrv
  uint uvOffset;     // byte offset in uvBuf (FirstElement*4 + vertex UV offset)

  uint uvMaxVert;    // max valid vertex index: (uvBufBytes - 4 - uvOffset) / uvStride
  float alphaRef;    // FC_AlphaRef.x (ignore if alpha < alphaRef)
  uint uvScaleXy;    // packed f16x2 (FC_TextureTilingScale[0].x, .y)
  uint uvBiasXy;     // packed f16x2 (FC_TextureTilingScale[0].z, .w)
};

RaytracingAccelerationStructure g_tlas : register(t0);
StructuredBuffer<uint> g_instToGeom : register(t1);
StructuredBuffer<RtGeomMeta> g_geomMeta : register(t2);
StructuredBuffer<float4> g_geomXforms : register(t3);
Texture2D<float4> g_albedoPalette : register(t4);
StructuredBuffer<RtAlphaMeta> g_alphaMeta : register(t5);
StructuredBuffer<RtLayerSet> g_layers : register(t17);
ByteAddressBuffer g_rawBufs[] : register(t0, space1);
Texture2D<float4> g_hitTextures[] : register(t0, space2);
SamplerState g_wrapLinear : register(s0);

static const uint kAlphaFlagUnresolved = 1u << 30u;

// Result codes for TraceDirectSunVisibility (direct primary sun visibility with explicit ER fallback).
static const uint kDirectSunOccluded = 0u;  // Confirmed opaque or alpha-passing hit
static const uint kDirectSunLit      = 1u;  // Confirmed clear line of sight to sun
static const uint kDirectSunFallback = 2u;  // Missing/unresolved alpha metadata or step budget exhausted -> use ER t32.a

bool LoadRawTriIndices(uint ibSrv, uint ibOffset, bool is32, bool checkBounds, uint ibMaxByte, uint primIdx,
                       out uint i0, out uint i1, out uint i2) {
  i0 = primIdx * 3u;
  i1 = i0 + 1u;
  i2 = i0 + 2u;
  if (ibSrv >= 8192u) return false;
  ByteAddressBuffer ib = g_rawBufs[NonUniformResourceIndex(ibSrv)];
  if (is32) {
    const uint byteOff = ibOffset + primIdx * 12u;
    if (checkBounds && byteOff + 8u > ibMaxByte) return false;
    const uint3 idx3 = ib.Load3(byteOff);
    i0 = idx3.x;
    i1 = idx3.y;
    i2 = idx3.z;
  } else {
    const uint byteOff = ibOffset + primIdx * 6u;
    const uint aligned = byteOff & ~3u;
    if (checkBounds && aligned + 4u > ibMaxByte) return false;
    const uint2 w = ib.Load2(aligned);
    if ((byteOff & 2u) == 0u) {
      i0 = w.x & 0xFFFFu;
      i1 = (w.x >> 16u) & 0xFFFFu;
      i2 = w.y & 0xFFFFu;
    } else {
      i0 = (w.x >> 16u) & 0xFFFFu;
      i1 = w.y & 0xFFFFu;
      i2 = (w.y >> 16u) & 0xFFFFu;
    }
  }
  return true;
}

bool LoadTriangleIndices(RtGeomMeta meta, uint primIdx, out uint i0, out uint i1, out uint i2) {
  if (meta.ibSrv == 0xFFFFFFFFu) {
    i0 = primIdx * 3u;
    i1 = i0 + 1u;
    i2 = i0 + 2u;
    return true;
  }
  return LoadRawTriIndices(meta.ibSrv, meta.ibOffset, (meta.packedFlags & 1u) != 0u, true, meta.ibMaxByte, primIdx,
                           i0, i1, i2);
}

float2 RtUnpackUv(uint word, uint mode) {
  if (mode == 1u) return RtUnpackHalf2(word);
  if (mode == 3u) return float2(word & 255u, (word >> 8u) & 255u) * (1.0f / 255.0f);
  const int u = asint(word << 16u) >> 16;
  const int v = asint(word) >> 16;
  return float2(float(u), float(v)) * (1.0f / 2048.0f);
}

// Alpha queries and committed hits must agree on FLVER UV packing, tiling and interpolation.
float2 RtTriangleUv(uint slot, uint offset, uint stride, uint3 indices, uint mode, float2 bary) {
  ByteAddressBuffer vb = g_rawBufs[NonUniformResourceIndex(slot)];
  const uint3 address = offset + indices * stride;
  const float2 a = RtUnpackUv(vb.Load(address.x), mode);
  const float2 b = RtUnpackUv(vb.Load(address.y), mode);
  const float2 c = RtUnpackUv(vb.Load(address.z), mode);
  return a * (1.0f - bary.x - bary.y) + b * bary.x + c * bary.y;
}

float4 RtSampleMap(RtMapBinding map, float2 uv) {
  const float2 st = RtTransformUv(uv, map.scale, map.bias);
  return g_hitTextures[NonUniformResourceIndex(map.handle)].SampleLevel(g_wrapLinear, st, 0);
}

bool RtSampleHitMaterial(RtHitMaterial hit, out RtMaterial material, bool needSurface = true) {
  material = (RtMaterial)0;
  const RtMaterialBinding b = hit.binding;
  if (!b.color) return false;
  const float2 uv = RtSecondUv(b.variantBAndShader >> 16u) ? hit.extra : hit.uv;
  const RtMapBinding baseMap = {b.color, b.colorScale, b.colorBias};
  float4 color = RtSampleMap(baseMap, uv);
  float4 surface = 0;
  if (needSurface && b.surface) {
    const RtMapBinding surfaceMap = {b.surface, b.surfaceScale, b.surfaceBias};
    surface = RtSampleMap(surfaceMap, uv);
  }
  [branch] if (b.layerIndex) {
    const RtLayerSet layers = g_layers[b.layerIndex - 1u];
    if (layers.mask.handle && !layers.detail.handle) {
      color.rgb *= RtFarTint(layers, RtSampleMap(layers.mask, hit.uv).rgb);
    } else if (layers.detail.handle) {
      float3 mask = float3(hit.extra, 0);
      if (layers.mask.handle) mask = RtSampleMap(layers.mask, hit.uv).rgb;
      const float3 w = RtLayerWeights(layers, mask, RtSampleMap(layers.detail, hit.uv).r);
      [unroll] for (uint i = 0; i < 3; ++i) {
        [branch] if (layers.colors[i].handle && w[i] > 0) {
          color.rgb = lerp(color.rgb, RtSampleMap(layers.colors[i], uv).rgb, w[i]);
          if (needSurface && layers.surfaces[i].handle) {
            surface.b = lerp(surface.b, RtSampleMap(layers.surfaces[i], uv).b, w[i]);
          }
        }
      }
    }
    if (layers.overlay.handle) {
      const float3 overlay = RtSampleMap(layers.overlay, hit.uv).rgb;
      color.rgb = RtOverlayColor(color.rgb, overlay, layers.overlayAmount, layers.mask.handle != 0);
    }
  }
  material = RtDecodePropMaterial(b, color, surface);
  return true;
}

bool LoadAlphaTriIndices(RtAlphaMeta am, uint primIdx, out uint i0, out uint i1, out uint i2) {
  if (((am.packed0 >> 29u) & 1u) == 0u) {
    i0 = primIdx * 3u;
    i1 = i0 + 1u;
    i2 = i0 + 2u;
    return true;
  }
  return LoadRawTriIndices(am.packed1 & 0x3FFFu, am.ibOffset, ((am.packed0 >> 28u) & 1u) != 0u, false, 0u, primIdx,
                           i0, i1, i2);
}

// Canonical O(1) alpha-mode lookup matching EvalCandidateAlphaHit's 4-uint header indexing:
//   0 = opaque/unresolved, 1 = SpeedTree foliage, 2 = FLVER alpha cutout, 3 = always-ignore.
uint RtLookupAlphaMode(uint instIdx, uint geomIdx, uint maxInstCount, uint maxGeomCount) {
  if (maxInstCount < 5u || maxGeomCount == 0u) return 0u;
  const uint liveInstCount = min(g_instToGeom[0], maxInstCount - 4u);
  const uint liveGeomCount = min(g_instToGeom[1], maxGeomCount);
  if (instIdx >= liveInstCount) return 0u;
  const uint geomBase = g_instToGeom[4u + instIdx];
  if (geomBase == 0xFFFFFFFFu) return 0u;
  const uint gIdx = geomBase + geomIdx;
  if (gIdx >= liveGeomCount) return 0u;
  return g_alphaMeta[gIdx].packed0 & 3u;
}

// Evaluates candidate non-opaque triangle hit against Elden Ring's alpha cutout texture.
// Returns true to commit the hit (opaque / passes alpha test), false to ignore (transparent hole / HitGroup_Ignore).
// When stochasticMinDist < 1e8, SpeedTree foliage (mode=1) at rayT >= stochasticMinDist uses baked mip-0 coverage
// from g_albedoPalette row y=0 with a spatially/temporally deterministic 8x8 barycentric micro-cell hash (zero IB/UV/tex).
// Deterministic O(1) SpeedTree mip-0 foliage coverage test (zero IB/VB/UV/bindless texture fetches).
// Keyed strictly by object-space (alphaTexSrv, geomIdx, primIdx, 16x16 barycentric cell) — NEVER by transient
// TLAS instIdx — so foliage cutouts stay 100% temporally locked when unrelated instances stream in/out or reorder.
bool EvalSpeedTreeBakedCoverage(uint alphaTexSrv, float alphaRef, uint geomIdx, uint primIdx,
                                float2 bary, out bool outHit) {
  outHit = true;
  const float4 cov = g_albedoPalette.Load(int3(alphaTexSrv, 0, 0));
  if (cov.a <= 0.5f) return false;
  const float tLo = saturate((alphaRef - 0.30f) * 5.0f);
  const float tHi = saturate((alphaRef - 0.50f) * 5.0f);
  const float pHit = (alphaRef <= 0.50f) ? lerp(cov.r, cov.g, tLo) : lerp(cov.g, cov.b, tHi);
  const uint2 cell = min(uint2(floor(bary * 16.0f)), uint2(15u, 15u));
  uint h = (alphaTexSrv * 747796405u) ^ (geomIdx * 2891336453u) ^ (primIdx * 277803737u) ^
           ((cell.x | (cell.y << 4u)) * 1664525u);
  h ^= h >> 16u;
  h *= 0x7FEB352Du;
  h ^= h >> 15u;
  const float u = float(h & 0xFFFFu) * (1.0f / 65536.0f);
  outHit = (u < pHit);
  return true;
}

// Internal pre-hoisted alpha candidate evaluator (avoids reloading g_instToGeom[0..1] on every candidate step).
bool EvalCandidateAlphaHitLive(uint instIdx, uint geomIdx, uint primIdx, float2 bary, float rayT,
                               uint liveInstCount, uint liveGeomCount, float maxDist,
                               float mipLevel, float mipSlope, float stochasticMinDist) {
  if (instIdx >= liveInstCount) return true;
  const uint geomBase = g_instToGeom[4u + instIdx];
  if (geomBase == 0xFFFFFFFFu) return true;
  const uint gIdx = geomBase + geomIdx;
  if (gIdx >= liveGeomCount) return true;

  const RtAlphaMeta am = g_alphaMeta[gIdx];
  const uint mode = am.packed0 & 3u;
  [branch]
  if (mode == 0u) return true;   // Solid native geometry (e.g. trunk inside mixed tree BLAS): O(1) fast commit.
  [branch]
  if (mode == 3u) return false;  // HitGroup_Ignore / FC_AlphaRef > 1: always transparent.

  const uint alphaTexSrv = (am.packed0 >> 2u) & 0xFFFu;
  const uint uvBufSrv = (am.packed0 >> 14u) & 0x3FFFu;
  const uint uvStride = (am.packed1 >> 14u) & 0xFFFu;
  if (alphaTexSrv >= 2048u) return true;

  // Distance-aware O(1) SpeedTree foliage coverage: evaluated before maxDist so distant trees (48..500 m)
  // keep accurate mip-0 canopy transmittance instead of turning into solid opaque cards!
  [branch]
  if (stochasticMinDist < 1e8f && mode == 1u && rayT >= stochasticMinDist) {
    bool stochHit = true;
    if (EvalSpeedTreeBakedCoverage(alphaTexSrv, am.alphaRef, geomIdx, primIdx, bary, stochHit)) {
      return stochHit;
    }
  }

  [branch]
  if (rayT > maxDist) return true;

  if (uvBufSrv >= 8192u || uvStride < 4u) return true;

  uint i0, i1, i2;
  if (!LoadAlphaTriIndices(am, primIdx, i0, i1, i2)) return true;
  if (max(i0, max(i1, i2)) > am.uvMaxVert) return true;

  const float2 uv = RtTriangleUv(uvBufSrv, am.uvOffset, uvStride, uint3(i0, i1, i2), mode, bary);
  const float2 sampleUv = mode == 2u ? RtTransformUv(uv, am.uvScaleXy, am.uvBiasXy) : uv;
  const float sampleMip = mipLevel + min(rayT * mipSlope, 2.5f);
  const float alpha = g_hitTextures[NonUniformResourceIndex(alphaTexSrv)].SampleLevel(g_wrapLinear, sampleUv, sampleMip).a;
  return alpha >= am.alphaRef;
}

// Inline alpha-aware visibility query (returns true when unoccluded, false when blocked).
// Always includes RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH so opaque hits terminate immediately in RT hardware!
bool TraceAlphaVisibility(RayDesc ray, uint extraFlags, uint instanceMask, bool alphaEnabled,
                          uint maxInstCount, uint maxGeomCount, float maxDist = 32.0f, uint maxSteps = 0u,
                          float mipLevel = 0.0f, float mipSlope = 0.0f, float stochasticMinDist = 1e9f) {
  RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
  const uint flags = extraFlags | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | (alphaEnabled ? 0u : RAY_FLAG_FORCE_OPAQUE);
  q.TraceRayInline(g_tlas, flags, instanceMask, ray);
  if (alphaEnabled) {
    const bool hasTable = (maxInstCount >= 5u && maxGeomCount > 0u);
    const uint liveInstCount = hasTable ? min(g_instToGeom[0], maxInstCount - 4u) : 0u;
    const uint liveGeomCount = hasTable ? min(g_instToGeom[1], maxGeomCount) : 0u;
    uint steps = 0u;
    while (q.Proceed()) {
      if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
        // Explicit [branch] avoids HLSL 2018 evaluating EvalCandidateAlphaHit after step budget is exhausted.
        bool accept = true;
        [branch]
        if (hasTable && (maxSteps == 0u || steps < maxSteps)) {
          accept = EvalCandidateAlphaHitLive(q.CandidateInstanceIndex(), q.CandidateGeometryIndex(),
                                             q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics(),
                                             q.CandidateTriangleRayT(), liveInstCount, liveGeomCount, maxDist, mipLevel,
                                             mipSlope, stochasticMinDist);
        }
        if (accept) {
          q.CommitNonOpaqueTriangleHit();
          q.Abort();
          break;
        }
        if (maxSteps > 0u) ++steps;
      }
    }
  } else {
    q.Proceed();
  }
  return q.CommittedStatus() != COMMITTED_TRIANGLE_HIT;
}

// Evaluates a non-opaque candidate triangle for direct primary sun visibility using exact UV alpha cutouts at all distances.
bool EvalDirectSunCandidateLive(uint instIdx, uint geomIdx, uint primIdx, float2 bary, float rayT,
                                uint liveInstCount, uint liveGeomCount, float mipLevel, float mipSlope,
                                out bool outUnresolved) {
  outUnresolved = false;
  if (instIdx >= liveInstCount) {
    outUnresolved = true;
    return false;
  }
  const uint geomBase = g_instToGeom[4u + instIdx];
  if (geomBase == 0xFFFFFFFFu) {
    outUnresolved = true;
    return false;
  }
  const uint gIdx = geomBase + geomIdx;
  if (gIdx >= liveGeomCount) {
    outUnresolved = true;
    return false;
  }

  const RtAlphaMeta am = g_alphaMeta[gIdx];
  [branch]
  if ((am.packed0 & kAlphaFlagUnresolved) != 0u) {
    outUnresolved = true;
    return false;
  }
  const uint mode = am.packed0 & 3u;
  [branch]
  if (mode == 0u) return true;   // Verified solid native geometry.
  [branch]
  if (mode == 3u) return false;  // Verified HitGroup_Ignore / FC_AlphaRef > 1.

  const uint alphaTexSrv = (am.packed0 >> 2u) & 0xFFFu;
  const uint uvBufSrv = (am.packed0 >> 14u) & 0x3FFFu;
  const uint uvStride = (am.packed1 >> 14u) & 0xFFFu;
  if (alphaTexSrv >= 2048u || uvBufSrv >= 8192u || uvStride < 4u) {
    outUnresolved = true;
    return false;
  }

  uint i0, i1, i2;
  if (!LoadAlphaTriIndices(am, primIdx, i0, i1, i2)) {
    outUnresolved = true;
    return false;
  }
  if (max(i0, max(i1, i2)) > am.uvMaxVert) {
    outUnresolved = true;
    return false;
  }

  const float2 uv = RtTriangleUv(uvBufSrv, am.uvOffset, uvStride, uint3(i0, i1, i2), mode, bary);
  const float2 sampleUv = mode == 2u ? RtTransformUv(uv, am.uvScaleXy, am.uvBiasXy) : uv;
  const float sampleMip = (mipSlope > 0.0f) ? (mipLevel + min(rayT * mipSlope, 2.5f)) : mipLevel;
  const float alpha = g_hitTextures[NonUniformResourceIndex(alphaTexSrv)].SampleLevel(g_wrapLinear, sampleUv, sampleMip).a;
  return alpha >= am.alphaRef;
}

// Direct primary sun visibility query:
// - Instance mask 0x02 (sun shadow casters only; excludes AO-only geometry).
// - Full mip-0 UV alpha cutouts at all distances (zero distance-transition shadow pop or stochastic flicker).
uint TraceDirectSunVisibility(RayDesc ray, bool cullBackFaces, uint maxInstCount, uint maxGeomCount,
                              uint maxSteps = 256u, float mipLevel = 0.0f, float mipSlope = 0.0f,
                              bool fallbackOnUnresolved = true, uint instanceMask = kRtSunMask) {
  RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
  const uint flags = RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH |
                     (cullBackFaces ? RAY_FLAG_CULL_BACK_FACING_TRIANGLES : RAY_FLAG_NONE);
  q.TraceRayInline(g_tlas, flags, instanceMask, ray);
  const bool hasTable = (maxInstCount >= 5u && maxGeomCount > 0u);
  const uint liveInstCount = hasTable ? min(g_instToGeom[0], maxInstCount - 4u) : 0u;
  const uint liveGeomCount = hasTable ? min(g_instToGeom[1], maxGeomCount) : 0u;
  uint steps = 0u;
  bool unresolved = false;
  while (q.Proceed()) {
    if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
      if (maxSteps > 0u && steps >= maxSteps) {
        if (fallbackOnUnresolved) unresolved = true;
        q.Abort();
        break;
      }
      bool candUnresolved = false;
      bool hit = false;
      if (hasTable) {
        hit = EvalDirectSunCandidateLive(q.CandidateInstanceIndex(), q.CandidateGeometryIndex(),
                                         q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics(),
                                         q.CandidateTriangleRayT(), liveInstCount, liveGeomCount,
                                         mipLevel, mipSlope, candUnresolved);
      } else {
        candUnresolved = true;
      }
      if (candUnresolved) {
        if (fallbackOnUnresolved) {
          unresolved = true;
          q.Abort();
          break;
        }
        ++steps;
        continue;
      }
      if (hit) {
        q.CommitNonOpaqueTriangleHit();
        q.Abort();
        break;
      }
      ++steps;
    }
  }
  if (unresolved) return kDirectSunFallback;
  return (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? kDirectSunOccluded : kDirectSunLit;
}

// Local (<= 12 cm) closest-hit probe for backlit transmittance.
// Returns:
//   0 = probe missed or exited thin 3D solid -> caller should trace outRay with outCullBack via TraceDirectSunVisibility!
//   1 = immediately lit (no remaining distance past exit/probe)
//   2 = immediately occluded (front-facing hit or thickness > maxThicknessM)
//   3 = unresolved fallback
uint PrepareTransmittanceSunRay(float3 posWorld, float3 rayDir, float camDist, float maxDist,
                                float maxThicknessM, uint maxInstCount, uint maxGeomCount,
                                uint maxSteps, bool fallbackOnUnresolved, uint instanceMask,
                                out RayDesc outRay, out bool outCullBack, out float outThicknessM) {
  outRay = (RayDesc)0;
  outCullBack = false;
  outThicknessM = 0.0f;

  const float entryPush = clamp(0.008f + camDist * 0.0004f, 0.008f, 0.045f);
  const float remDist = maxDist - entryPush;
  if (remDist <= 0.002f) return 1u;

  const float3 origin = posWorld + rayDir * entryPush;
  const float probeTMax = min(remDist, max(maxThicknessM - entryPush, 0.0f));

  if (probeTMax > 0.001f) {
    RayDesc probeRay;
    probeRay.Origin = origin;
    probeRay.Direction = rayDir;
    probeRay.TMin = 0.001f;
    probeRay.TMax = probeTMax;

    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(g_tlas, RAY_FLAG_NONE, instanceMask, probeRay);
    const bool hasTable = (maxInstCount >= 5u && maxGeomCount > 0u);
    while (q.Proceed()) {
      if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
        // Local (<= 12 cm) probe measures solid 3D mesh thickness (ears, fingers, torsos). Only solid mode==0
        // geometry defines a 3D slab; skip alpha-cutout foliage cards (mode!=0) so air gaps between nearby
        // leaves never trigger false Beer-Lambert blackout.
        if (hasTable && RtLookupAlphaMode(q.CandidateInstanceIndex(), q.CandidateGeometryIndex(),
                                          maxInstCount, maxGeomCount) != 0u) {
          continue;
        }
        q.CommitNonOpaqueTriangleHit();
      }
    }
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
      if (q.CommittedTriangleFrontFace()) return 2u;
      const float hitT = q.CommittedRayT();
      const float thickness = entryPush + hitT;
      if (thickness > maxThicknessM) return 2u;

      outThicknessM = thickness;
      const float exitBias = clamp(0.006f + camDist * 0.0003f, 0.006f, 0.03f);
      const float exitRem = remDist - (hitT + exitBias);
      if (exitRem <= 0.002f) return 1u;

      outRay.Origin = origin + rayDir * (hitT + exitBias);
      outRay.Direction = rayDir;
      outRay.TMin = 0.001f;
      outRay.TMax = exitRem;
      outCullBack = true;
      return 0u;
    }
  }

  const float farStart = max(probeTMax - 1e-4f, 0.001f);
  if (remDist <= farStart + 1e-4f) return 1u;

  outRay.Origin = origin;
  outRay.Direction = rayDir;
  outRay.TMin = farStart;
  outRay.TMax = remDist;
  outCullBack = false;
  return 0u;
}

uint TraceTransmittanceVisibility(float3 posWorld, float3 rayDir, float camDist, float maxDist,
                                  float maxThicknessM, uint maxInstCount, uint maxGeomCount,
                                  uint maxSteps, bool fallbackOnUnresolved, out float outThicknessM,
                                  uint instanceMask = kRtSunMask) {
  RayDesc farRay;
  bool cullBack = false;
  const uint st = PrepareTransmittanceSunRay(posWorld, rayDir, camDist, maxDist, maxThicknessM, maxInstCount,
                                             maxGeomCount, maxSteps, fallbackOnUnresolved, instanceMask,
                                             farRay, cullBack, outThicknessM);
  if (st == 1u) return kDirectSunLit;
  if (st == 2u) return kDirectSunOccluded;
  if (st == 3u) return kDirectSunFallback;
  const uint farCode = TraceDirectSunVisibility(farRay, cullBack, maxInstCount, maxGeomCount, maxSteps,
                                                0.0f, 0.0f, fallbackOnUnresolved, instanceMask);
  if (farCode != kDirectSunLit) outThicknessM = 0.0f;
  return farCode;
}

// A committed triangle is only the nearest hit so far. Evaluate cutouts independently of
// traversal order and let Proceed finish the search for RTAO and glossy reflections.
void TraceClosestHitAlpha(inout RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q, RayDesc ray, uint extraFlags,
                          uint instanceMask, bool alphaEnabled, uint maxInstCount, uint maxGeomCount,
                          float maxDist, float mipLevel, float mipSlope,
                          float stochasticMinDist = 1e9f) {
  const uint flags = extraFlags | (alphaEnabled ? RAY_FLAG_NONE : RAY_FLAG_FORCE_OPAQUE);
  q.TraceRayInline(g_tlas, flags, instanceMask, ray);
  if (!alphaEnabled) {
    q.Proceed();
    return;
  }
  const bool hasTable = (maxInstCount >= 5u && maxGeomCount > 0u);
  const uint liveInstCount = hasTable ? min(g_instToGeom[0], maxInstCount - 4u) : 0u;
  const uint liveGeomCount = hasTable ? min(g_instToGeom[1], maxGeomCount) : 0u;
  while (q.Proceed()) {
    if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
    bool accept = true;
    [branch]
    if (hasTable) {
      accept = EvalCandidateAlphaHitLive(q.CandidateInstanceIndex(), q.CandidateGeometryIndex(),
                                         q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics(),
                                         q.CandidateTriangleRayT(), liveInstCount, liveGeomCount,
                                         maxDist, mipLevel, mipSlope, stochasticMinDist);
    }
    if (accept) q.CommitNonOpaqueTriangleHit();
  }
}

// Reconstructs exact world-space geometric normal (oriented into incoming -rayDir hemisphere), material ID, and
// stationary-world eligibility flag from bindless raw IB + VB buffers for any committed DXR 1.1 triangle hit.
bool ReconstructHitGeometry(uint instIdx, uint geomIdx, uint primIdx, float2 bary, float3x4 objToWorld, float3 rayDir,
                              uint maxInstCount, uint maxGeomCount, uint maxXformCount,
                              out float3 outNg, out RtHitMaterial outMaterial, out bool outIsStatic) {
  outNg = normalize(-rayDir);
  outMaterial = (RtHitMaterial)0;
  outIsStatic = false;
  if (maxInstCount < 5u || maxGeomCount == 0u) return false;
  // g_instToGeom[0..3] holds the GPU-synced frame header {instCount, geomCount, xformCount, frame} written on BuildAS_Top(N).
  const uint liveInstCount = min(g_instToGeom[0], maxInstCount - 4u);
  const uint liveGeomCount = min(g_instToGeom[1], maxGeomCount);
  const uint liveXformCount = min(g_instToGeom[2], maxXformCount);
  if (instIdx >= liveInstCount || liveGeomCount == 0u) return false;

  const uint geomBase = g_instToGeom[4u + instIdx];
  if (geomBase == 0xFFFFFFFFu) return false;
  const uint gIdx = geomBase + geomIdx;
  if (gIdx >= liveGeomCount) return false;

  const RtGeomMeta meta = g_geomMeta[gIdx];
  outIsStatic = (meta.packedFlags & (1u << 13u)) != 0u;
  if (meta.vbSrv == 0xFFFFFFFFu || meta.vbSrv >= 8192u) return false;
  if (meta.ibSrv != 0xFFFFFFFFu && meta.ibSrv >= 8192u) return false;

  uint i0, i1, i2;
  if (!LoadTriangleIndices(meta, primIdx, i0, i1, i2)) return false;

  const uint safeStride = max(meta.vbStride, 12u);
  if (meta.vbMaxByte < meta.vbOffset) return false;
  const uint maxVertIdx = (meta.vbMaxByte - meta.vbOffset) / safeStride;
  if (i0 > maxVertIdx || i1 > maxVertIdx || i2 > maxVertIdx) return false;
  const uint off0 = meta.vbOffset + i0 * safeStride;
  const uint off1 = meta.vbOffset + i1 * safeStride;
  const uint off2 = meta.vbOffset + i2 * safeStride;

  ByteAddressBuffer vb = g_rawBufs[NonUniformResourceIndex(meta.vbSrv)];
  const float3 p0 = asfloat(vb.Load3(off0));
  const float3 p1 = asfloat(vb.Load3(off1));
  const float3 p2 = asfloat(vb.Load3(off2));

  float3 d1 = p1 - p0;
  float3 d2 = p2 - p0;

  // Apply per-geometry 3x3 rotation baked into multi-geometry spatial cluster BLASes (Transform3x4).
  const uint xfIdx = (meta.packedFlags >> 16u) & 0xFFFFu;
  if (xfIdx != 0xFFFFu && xfIdx < liveXformCount) {
    const float3 r0 = g_geomXforms[xfIdx * 3u + 0u].xyz;
    const float3 r1 = g_geomXforms[xfIdx * 3u + 1u].xyz;
    const float3 r2 = g_geomXforms[xfIdx * 3u + 2u].xyz;
    d1 = float3(dot(r0, d1), dot(r1, d1), dot(r2, d1));
    d2 = float3(dot(r0, d2), dot(r1, d2), dot(r2, d2));
  }

  // Transform edges directly by instance 3x4 upper 3x3 -> cross product is exact even under non-uniform scale or mirroring!
  const float3 e1 = float3(dot(objToWorld[0].xyz, d1), dot(objToWorld[1].xyz, d1), dot(objToWorld[2].xyz, d1));
  const float3 e2 = float3(dot(objToWorld[0].xyz, d2), dot(objToWorld[1].xyz, d2), dot(objToWorld[2].xyz, d2));
  const float3 rawN = cross(e1, e2);
  const float nLen2 = dot(rawN, rawN);
  if (!isfinite(nLen2) || nLen2 <= 1e-20f) return false;

  float3 Ng = rawN * rsqrt(nLen2);
  if (dot(Ng, -rayDir) < 0.0f) Ng = -Ng;
  outNg = Ng;
  const uint uvOffset = meta.material.tintBAndUv >> 16u;
  if (meta.material.color) {
    if (uvOffset) {
      const uint shader = meta.material.variantBAndShader >> 16u;
      const bool extra = RtVertexWeights(shader) || RtSecondUv(shader);
      const uint end = uvOffset + (extra ? 8u : 4u);
      // vbMaxByte is the final legal start of a 12-byte position.
      const uint lastPosition = max(off0, max(off1, off2));
      const bool separate = meta.attrStride != 0u;
      const uint slot = separate ? meta.attrSrv : meta.vbSrv;
      const uint offset = separate ? meta.attrOffset : meta.vbOffset;
      const uint stride = separate ? meta.attrStride : safeStride;
      if (slot >= 8192u || uvOffset < 12u || end > stride || ((offset | uvOffset | stride) & 3u)) return true;
      if (separate ? max(i0, max(i1, i2)) >= meta.attrCount : end - 12u > meta.vbMaxByte - lastPosition) return true;
      const uint address = offset + uvOffset;
      const uint3 indices = uint3(i0, i1, i2);
      outMaterial.uv = RtTriangleUv(slot, address, stride, indices, 2u, bary);
      if (extra)
        outMaterial.extra = RtTriangleUv(slot, address + 4u, stride, indices, RtSecondUv(shader) ? 2u : 3u, bary);
    }
    outMaterial.binding = meta.material;
  }
  return true;
}

#endif
