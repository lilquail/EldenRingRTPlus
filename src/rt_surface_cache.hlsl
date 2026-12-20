// Off-Screen Secondary-Hit Surface & Emission Cache (RtSurfaceCache) Compute Shaders (SM 6.6).
// Passes:
//   1. CSSurfClear           — zero-initializes table, winner ranks, and staging buffers.
//   2. CSSurfObserveDeferred — 1/64th-res (8x8 tile) visible G-buffer observation (depth-edge & face-normal validated).
//   3. CSSurfObserveEmissive — 1/64th-res (8x8 tile) raw t8 emission capture (paired strictly by producer frame & coord).
//   4. CSSurfVote            — Pass 1 deterministic single-winner integer-rank election (InterlockedMax).
//   5. CSSurfPublish         — Pass 2 single-owner atomic 32-byte record commit + rank reset (zero races).
// SPDX-License-Identifier: MIT

#include "rt_surface_cache.hlsli"

cbuffer SurfCB : register(b0) {
  row_major float4x4 g_invViewProj;
  float4 g_camPosAndInvPreExp;   // xyz = camPos (for ObserveDeferred), w = producer invPreExposure (for Vote/Publish)
  float4 g_originAndDepth;       // xyz = originAccum (for ObserveDeferred), w = depthScale
  float4 g_depthBiasAndPad;      // x = depthBias, y = asfloat(hasGbuf1), z = asfloat(hasEmissiveTex), w = asfloat(capacity)
  uint4 g_dimsAndFrame;          // x = activeW, y = activeH, z = producerFrame, w = curFrame
  uint4 g_tileDims;              // x = tilesW, y = tilesH, z = totalTiles, w = flags
};

Texture2D<float4> g_gbufNormal : register(t0);   // 45520 world shading normal
Texture2D<float> g_depth : register(t1);         // 45509 reversed-Z depth
Texture2D<float4> g_gbuf1 : register(t2);        // 45521 metalness, smoothness
Texture2D<float4> g_gbuf2 : register(t3);        // 45522 linear baseColor
Texture2D<float4> g_emissiveTex : register(t4);  // Composite t8 raw emission (pre-exposed)
StructuredBuffer<RtSurfaceSample> g_stagingSurfRo : register(t5);
StructuredBuffer<RtEmisSample> g_stagingEmisRo : register(t6);

RWStructuredBuffer<RtSurfaceRecord> g_surfTable : register(u0);
RWStructuredBuffer<uint> g_winnerRank : register(u1);
RWStructuredBuffer<RtSurfaceSample> g_stagingSurfRw : register(u2);
RWStructuredBuffer<RtEmisSample> g_stagingEmisRw : register(u3);

float SurfLinearDepth(float devZ) {
  const float denom = max(devZ - g_originAndDepth.w, 1e-7f);
  return abs(g_depthBiasAndPad.x) / denom;
}

float3 SurfWorldPos(uint2 px, float devZ, uint2 activeDims) {
  const float2 uv = (float2(px) + 0.5f) / float2(activeDims);
  const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
  const float4 rel = mul(float4(ndc, devZ, 1.0f), g_invViewProj);
  const float invW = abs(rel.w) > 1e-7f ? (1.0f / rel.w) : 1.0f;
  return g_camPosAndInvPreExp.xyz + rel.xyz * invW;
}

uint2 SurfSamplePixel(uint2 tile, uint frame) {
  return tile * 8u + uint2(frame & 7u, (frame >> 3u) & 7u);
}

// --- 1. Clear -----------------------------------------------------------------------------------------------
[numthreads(256, 1, 1)]
void CSSurfClear(uint3 tid : SV_DispatchThreadID) {
  const uint idx = tid.x;
  const uint cap = asuint(g_depthBiasAndPad.w);
  if (idx < cap) {
    RtSurfaceRecord z = (RtSurfaceRecord)0;
    g_surfTable[idx] = z;
    g_winnerRank[idx] = 0u;
  }
  const uint totalTiles = g_tileDims.z;
  if (idx < totalTiles) {
    RtSurfaceSample zs = (RtSurfaceSample)0;
    RtEmisSample ze = (RtEmisSample)0;
    g_stagingSurfRw[idx] = zs;
    g_stagingEmisRw[idx] = ze;
  }
}

// --- 2. Sparse Deferred G-Buffer Observation (1 pixel per 8x8 tile) ----------------------------------------
[numthreads(8, 8, 1)]
void CSSurfObserveDeferred(uint3 tid : SV_DispatchThreadID) {
  const uint2 tiles = g_tileDims.xy;
  if (tid.x >= tiles.x || tid.y >= tiles.y) return;

  const uint tileIdx = tid.y * tiles.x + tid.x;
  RtSurfaceSample outS = (RtSurfaceSample)0;
  const uint2 activeDims = g_dimsAndFrame.xy;
  const uint frame = g_dimsAndFrame.z;
  const uint2 px = SurfSamplePixel(tid.xy, frame);

  // Reject border pixels so 4-neighbor depth continuity & face-normal estimation stay strictly in bounds.
  if (px.x == 0u || px.y == 0u || px.x + 1u >= activeDims.x || px.y + 1u >= activeDims.y) {
    g_stagingSurfRw[tileIdx] = outS;
    return;
  }

  const float zC = g_depth.Load(int3(px, 0));
  if (zC <= 0.0f) {
    g_stagingSurfRw[tileIdx] = outS;
    return;
  }

  const float zL = g_depth.Load(int3(px + uint2(-1, 0), 0));
  const float zR = g_depth.Load(int3(px + uint2(1, 0), 0));
  const float zU = g_depth.Load(int3(px + uint2(0, -1), 0));
  const float zD = g_depth.Load(int3(px + uint2(0, 1), 0));
  if (zL <= 0.0f || zR <= 0.0f || zU <= 0.0f || zD <= 0.0f) {
    g_stagingSurfRw[tileIdx] = outS;
    return;
  }

  // Reject depth discontinuities / silhouettes by requiring continuous neighbors on at least one X and one Y side.
  const float linC = SurfLinearDepth(zC);
  if (linC < 0.15f || linC > 500.0f) {
    g_stagingSurfRw[tileIdx] = outS;
    return;
  }
  const float edgeTol = max(0.04f, linC * 0.025f);
  const float dL = abs(SurfLinearDepth(zL) - linC);
  const float dR = abs(SurfLinearDepth(zR) - linC);
  const float dU = abs(SurfLinearDepth(zU) - linC);
  const float dD = abs(SurfLinearDepth(zD) - linC);
  if (min(dL, dR) > edgeTol || min(dU, dD) > edgeTol) {
    g_stagingSurfRw[tileIdx] = outS;
    return;
  }

  const float3 encN = g_gbufNormal.Load(int3(px, 0)).xyz * 2.0f - 1.0f;
  const float nLen2 = dot(encN, encN);
  if (nLen2 < 1e-4f) {
    g_stagingSurfRw[tileIdx] = outS;
    return;
  }
  const float3 Ns = encN * rsqrt(nLen2);

  // Estimate geometric face normal from the continuous neighbor pair (kept separate from shading normal Ns).
  const float3 P = SurfWorldPos(px, zC, activeDims);
  const float3 Px = (dR <= dL) ? (SurfWorldPos(px + uint2(1, 0), zR, activeDims) - P)
                               : (P - SurfWorldPos(px + uint2(-1, 0), zL, activeDims));
  const float3 Py = (dD <= dU) ? (SurfWorldPos(px + uint2(0, 1), zD, activeDims) - P)
                               : (P - SurfWorldPos(px + uint2(0, -1), zU, activeDims));
  float3 Nf = cross(Px, Py);
  const float nfLen2 = dot(Nf, Nf);
  if (nfLen2 > 1e-12f) {
    Nf *= rsqrt(nfLen2);
    const float3 toCam = g_camPosAndInvPreExp.xyz - P;
    if (dot(Nf, toCam) < 0.0f) Nf = -Nf;
  } else {
    Nf = Ns;
  }
  // Reject inconsistent shading vs geometric orientation (silhouettes / normal-mapped thin cards).
  if (dot(Nf, Ns) < 0.25f) {
    g_stagingSurfRw[tileIdx] = outS;
    return;
  }

  const bool hasGbuf1 = asuint(g_depthBiasAndPad.y) != 0u;
  const float3 baseCol = saturate(g_gbuf2.Load(int3(px, 0)).rgb);
  const float2 surf1 = hasGbuf1 ? g_gbuf1.Load(int3(px, 0)).xy : float2(0.0f, 0.0f);
  RtMaterial mat;
  if (hasGbuf1)
    mat = DecodeRtMaterial(baseCol, surf1);
  else
    mat = RtDiffuseOnly(baseCol);

  const uint faceBin = SurfNormalBin6(Nf);
  outS.stablePos = P - g_originAndDepth.xyz;
  outS.packedFlags = (faceBin & 7u) | (1u << 3u) | (hasGbuf1 ? (1u << 4u) : 0u) | ((tileIdx & 0xFFFFFFu) << 8u);
  outS.baseAndRough = float16_t4(float16_t3(mat.baseColor), float16_t(mat.roughness));
  const uint metal16 = uint(round(saturate(mat.metalness) * 65535.0f));
  outS.packedNormAndMetal = SurfPackOct16(Ns) | ((metal16 & 0xFFFFu) << 16u);
  outS.producerFrame = frame;
  g_stagingSurfRw[tileIdx] = outS;
}

// --- 3. Sparse Composite t8 Emission Capture (1 pixel per 8x8 tile) ----------------------------------------
[numthreads(8, 8, 1)]
void CSSurfObserveEmissive(uint3 tid : SV_DispatchThreadID) {
  const uint2 tiles = g_tileDims.xy;
  if (tid.x >= tiles.x || tid.y >= tiles.y) return;

  const uint tileIdx = tid.y * tiles.x + tid.x;
  RtEmisSample outE = (RtEmisSample)0;
  const uint2 activeDims = g_dimsAndFrame.xy;
  const uint frame = g_dimsAndFrame.z;
  const uint2 px = SurfSamplePixel(tid.xy, frame);
  const bool hasEmis = asuint(g_depthBiasAndPad.z) != 0u;

  if (!hasEmis || any(px >= activeDims)) {
    g_stagingEmisRw[tileIdx] = outE;
    return;
  }

  float3 rawEmis = g_emissiveTex.Load(int3(px, 0)).rgb;
  if (!all(isfinite(rawEmis))) rawEmis = float3(0.0f, 0.0f, 0.0f);
  rawEmis = clamp(max(rawEmis, 0.0f), 0.0f, 65504.0f);

  outE.emisAndValid = float16_t4(float16_t3(rawEmis), float16_t(1.0f));
  outE.producerFrame = frame;
  outE.packedSampleHash = SurfSampleHash(px, activeDims);
  g_stagingEmisRw[tileIdx] = outE;
}

// Shared candidate decode & deterministic priority rank used identically by Vote and Publish.
bool BuildCandidate(uint tileIdx, out uint64_t outKey, out uint outSlot, out uint outPlaneOff, out uint outRank,
                    out float3 outBase, out float outRough, out float outMetal, out uint outOct16,
                    out bool outHasGbuf1, out bool outHasEmisObs, out float3 outEmis) {
  outKey = 0ull;
  outSlot = 0u;
  outPlaneOff = 32u;
  outRank = 0u;
  outBase = 0.0f;
  outRough = 1.0f;
  outMetal = 0.0f;
  outOct16 = 0u;
  outHasGbuf1 = false;
  outHasEmisObs = false;
  outEmis = 0.0f;

  const RtSurfaceSample s = g_stagingSurfRo[tileIdx];
  if ((s.packedFlags & (1u << 3u)) == 0u) return false;
  if (s.producerFrame != g_dimsAndFrame.z || s.producerFrame == 0u) return false;

  const uint faceBin = s.packedFlags & 7u;
  outKey = SurfEncodeKey(s.stablePos, faceBin, outPlaneOff);
  if (outKey == 0ull) return false;

  const uint cap = asuint(g_depthBiasAndPad.w);
  if (cap == 0u) return false;
  outSlot = SurfHashSlot(outKey, cap);

  outBase = saturate(float3(s.baseAndRough.xyz));
  outRough = clamp(float(s.baseAndRough.w), 0.05f, 1.0f);
  outOct16 = s.packedNormAndMetal & 0xFFFFu;
  outMetal = float((s.packedNormAndMetal >> 16u) & 0xFFFFu) * (1.0f / 65535.0f);
  outHasGbuf1 = (s.packedFlags & (1u << 4u)) != 0u;

  // Join emission strictly on matching producer frame, active dims, and exact sampled pixel coordinate.
  const uint2 tiles = g_tileDims.xy;
  const uint2 tileCoord = uint2(tileIdx % tiles.x, tileIdx / tiles.x);
  const uint2 px = SurfSamplePixel(tileCoord, s.producerFrame);
  const uint wantHash = SurfSampleHash(px, g_dimsAndFrame.xy);
  const RtEmisSample e = g_stagingEmisRo[tileIdx];
  if (e.producerFrame == s.producerFrame && e.packedSampleHash == wantHash && float(e.emisAndValid.w) > 0.5f) {
    const float invPreExp = max(g_camPosAndInvPreExp.w, 1e-6f);
    const float3 le = max(float3(e.emisAndValid.xyz), 0.0f) * invPreExp;
    if (all(isfinite(le))) {
      outHasEmisObs = true;
      outEmis = clamp(le, 0.0f, 65504.0f);
    }
  }

  const bool isMetal = outHasGbuf1 && outMetal >= 0.75f;
  const bool isEmissive = outHasEmisObs && max(outEmis.r, max(outEmis.g, outEmis.b)) > 1e-4f;
  const RtSurfaceRecord existing = g_surfTable[outSlot];
  const bool sameKey = (existing.key == outKey);

  // Conservative admission (docs/secondary-hit-surfaces.md):
  // Only admit metals, emitters, or observations that update/invalidate an existing stored key.
  if (!isMetal && !isEmissive && !sameKey) return false;

  // Deterministic integer priority (bits 20..23) + unique tileIndex tie-breaker (bits 0..19).
  uint prio = 1u;
  if (sameKey) {
    prio = 4u;  // updating/invalidating an existing key has highest priority
  } else if (isEmissive) {
    prio = 3u;
  } else if (isMetal) {
    prio = 2u;
  }
  outRank = (prio << 20u) | (tileIdx & 0xFFFFFu);
  return true;
}

// --- 4. Deterministic Single-Winner Election (Pass 1) ------------------------------------------------------
[numthreads(64, 1, 1)]
void CSSurfVote(uint3 tid : SV_DispatchThreadID) {
  const uint tileIdx = tid.x;
  if (tileIdx >= g_tileDims.z) return;

  uint64_t key;
  uint slot, planeOff, rank, oct16;
  float3 base, emis;
  float rough, metal;
  bool hasGbuf1, hasEmisObs;
  if (!BuildCandidate(tileIdx, key, slot, planeOff, rank, base, rough, metal, oct16, hasGbuf1, hasEmisObs, emis))
    return;

  InterlockedMax(g_winnerRank[slot], rank);
}

// --- 5. Deterministic Single-Owner Record Publish & Rank Reset (Pass 2) ------------------------------------
[numthreads(64, 1, 1)]
void CSSurfPublish(uint3 tid : SV_DispatchThreadID) {
  const uint tileIdx = tid.x;
  if (tileIdx >= g_tileDims.z) return;

  uint64_t key;
  uint slot, planeOff, rank, oct16;
  float3 base, emis;
  float rough, metal;
  bool hasGbuf1, hasEmisObs;
  if (!BuildCandidate(tileIdx, key, slot, planeOff, rank, base, rough, metal, oct16, hasGbuf1, hasEmisObs, emis))
    return;

  if (g_winnerRank[slot] != rank) return;
  g_winnerRank[slot] = 0u;  // Reset winner slot for next frame (exact single owner -> race-free).

  const uint curFrame = g_dimsAndFrame.w;
  const uint frame16 = curFrame & 0xFFFFu;
  const bool isEmissive = hasEmisObs && max(emis.r, max(emis.g, emis.b)) > 1e-4f;
  const bool isMetal = hasGbuf1 && metal >= 0.75f;

  RtSurfaceRecord rec = g_surfTable[slot];

  if (rec.key == key) {
    // --- Existing key update / confirmation / invalidation ---
    uint matConf = SurfMetaMatConf(rec.packedMeta);
    uint emisConf = SurfMetaEmisConf(rec.packedMeta);
    bool hasMat = SurfMetaHasMat(rec.packedMeta);
    bool hasEmis = SurfMetaHasEmis(rec.packedMeta);
    uint matStamp = rec.packedStamps & 0xFFFFu;
    uint emisStamp = (rec.packedStamps >> 16u) & 0xFFFFu;
    uint outPlane = SurfMetaPlaneOffset(rec.packedMeta);
    uint outOct = rec.packedMeta & 0xFFFFu;
    float3 outBase = float3(rec.baseAndRough.xyz);
    float outRough = float(rec.baseAndRough.w);
    float outMetal = float(rec.emisAndMetal.w);
    float3 outEmis = float3(rec.emisAndMetal.xyz);

    if (hasGbuf1) {
      const bool matExpired = !hasMat || SurfFrameAge16(curFrame, matStamp) > kSurfMatTtlFrames;
      if (matExpired) {
        if (isMetal) {
          outBase = base;
          outRough = rough;
          outMetal = metal;
          outOct = oct16;
          outPlane = planeOff;
          matConf = 1u;
          hasMat = true;
          matStamp = frame16;
        } else {
          matConf = 0u;
          hasMat = false;
        }
      } else {
        // Consistency check: reject mixed metal/matte stripes or changed surfaces in the same 5 cm cell!
        const float3 oldN = SurfUnpackOct16(outOct);
        const float3 newN = SurfUnpackOct16(oct16);
        const float planeDiff = abs(float(planeOff) - float(outPlane)) * (kSurfCellSize / 63.0f);
        const bool consistent = (abs(metal - outMetal) <= 0.15f) && (abs(rough - outRough) <= 0.15f) &&
                                all(abs(base - outBase) <= 0.15f) && (dot(oldN, newN) >= 0.70f) &&
                                (planeDiff <= kSurfMaxPlaneSep);
        if (consistent) {
          outBase = lerp(outBase, base, 0.25f);
          outRough = lerp(outRough, rough, 0.25f);
          outMetal = lerp(outMetal, metal, 0.25f);
          outOct = oct16;
          outPlane = planeOff;
          matConf = min(matConf + 1u, 15u);
          hasMat = true;
          matStamp = frame16;
        } else {
          // Ambiguous or replaced material -> invalidate so stale/mixed stripes never flicker!
          matConf = 0u;
          hasMat = false;
          outMetal = 0.0f;
        }
      }
    }

    if (hasEmisObs) {
      if (!isEmissive) {
        // Valid black t8 sample -> emission stopped! Clear immediately.
        outEmis = float3(0.0f, 0.0f, 0.0f);
        emisConf = 0u;
        hasEmis = false;
        emisStamp = frame16;
      } else {
        const bool emisExpired = !hasEmis || SurfFrameAge16(curFrame, emisStamp) > kSurfEmisTtlFrames;
        if (emisExpired) {
          outEmis = emis;
          outPlane = planeOff;
          outOct = oct16;
          emisConf = 1u;
          hasEmis = true;
          emisStamp = frame16;
        } else {
          const float3 diff = abs(emis - outEmis);
          const float3 lim = max(outEmis * 0.35f, float3(0.05f, 0.05f, 0.05f));
          if (all(diff <= lim)) {
            outEmis = lerp(outEmis, emis, 0.35f);
            emisConf = min(emisConf + 1u, 15u);
            hasEmis = true;
            emisStamp = frame16;
          } else {
            outEmis = emis;
            emisConf = 1u;
            hasEmis = true;
            emisStamp = frame16;
          }
        }
      }
    }

    // If neither material nor emission remains live, retire the slot cleanly.
    if (!hasMat && !hasEmis) {
      RtSurfaceRecord emptyRec = (RtSurfaceRecord)0;
      g_surfTable[slot] = emptyRec;
      return;
    }

    rec.baseAndRough = float16_t4(float16_t3(outBase), float16_t(outRough));
    rec.emisAndMetal = float16_t4(float16_t3(outEmis), float16_t(outMetal));
    rec.packedMeta = SurfPackMeta(outOct, outPlane, matConf, emisConf, hasMat, hasEmis);
    rec.packedStamps = (matStamp & 0xFFFFu) | ((emisStamp & 0xFFFFu) << 16u);
    g_surfTable[slot] = rec;
    return;
  }

  // --- Different key (empty slot or hash collision): protect recent confirmed records! ---
  if (rec.key != 0ull) {
    const uint oldMatAge = SurfFrameAge16(curFrame, rec.packedStamps & 0xFFFFu);
    const uint oldEmisAge = SurfFrameAge16(curFrame, (rec.packedStamps >> 16u) & 0xFFFFu);
    const bool matLive =
        SurfMetaHasMat(rec.packedMeta) && SurfMetaMatConf(rec.packedMeta) >= kSurfConfirmNeeded &&
        oldMatAge <= kSurfMatTtlFrames;
    const bool emisLive =
        SurfMetaHasEmis(rec.packedMeta) && SurfMetaEmisConf(rec.packedMeta) >= kSurfConfirmNeeded &&
        oldEmisAge <= kSurfEmisTtlFrames;
    if (matLive || emisLive) return;  // Protect active confirmed surface against hash collision churn.
  }

  if (!isMetal && !isEmissive) return;

  RtSurfaceRecord fresh = (RtSurfaceRecord)0;
  fresh.key = key;
  fresh.baseAndRough = float16_t4(float16_t3(base), float16_t(rough));
  fresh.emisAndMetal = float16_t4(float16_t3(isEmissive ? emis : float3(0.0f, 0.0f, 0.0f)),
                                  float16_t(isMetal ? metal : 0.0f));
  fresh.packedMeta = SurfPackMeta(oct16, planeOff, isMetal ? 1u : 0u, isEmissive ? 1u : 0u, isMetal, isEmissive);
  fresh.packedStamps = (frame16 & 0xFFFFu) | ((frame16 & 0xFFFFu) << 16u);
  g_surfTable[slot] = fresh;
}
