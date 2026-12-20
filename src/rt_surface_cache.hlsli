// Off-Screen Secondary-Hit Surface & Emission Cache (RtSurfaceCache) HLSL core (SM 6.6 + 16-bit types).
// Strictly separated from screen-space HDR radiance: stores material properties + independent t8 self-emission only.
//   - Fixed 5 cm cells in floating-origin-invariant world space (P - originAccum).
//   - Single-slot-per-hash with deterministic integer-rank winner selection (zero multi-thread write races).
//   - Conservative admission (metals, emitters, and updates/invalidations of existing keys) + multi-frame confirmation.
//   - Explicit static-geometry eligibility guard so dynamic characters/shields never pollute or read static cells.
// SPDX-License-Identifier: MIT

#ifndef ERDLSS_RT_SURFACE_CACHE_HLSLI
#define ERDLSS_RT_SURFACE_CACHE_HLSLI

#include "rt_material.hlsli"

static const float kSurfCellSize = 0.05f;
static const float kSurfInvCellSize = 20.0f;
static const uint kSurfConfirmNeeded = 2u;
static const uint kSurfMatTtlFrames = 240u;
static const uint kSurfEmisTtlFrames = 64u;
static const float kSurfMaxPlaneSep = 0.025f;      // reject opposing/parallel surfaces > 2.5 cm apart

// 32-byte published surface record (read-only during reflection tracing; single-owner write in Publish).
struct RtSurfaceRecord {
  uint64_t key;              // bits 0..59: 3x20-bit signed 5cm cell coords; bits 60..62: faceBin6; bit 63: valid (1)
  float16_t4 baseAndRough;   // xyz = linear baseColor, w = perceptual roughness
  float16_t4 emisAndMetal;   // xyz = scene-linear self-emission Le, w = metalness
  uint packedMeta;           // 0..15: oct16(Ns); 16..21: planeOffset6; 22..25: matConf; 26..29: emisConf; 30: hasMat; 31: hasEmis
  uint packedStamps;         // 0..15: matFrame16; 16..31: emisFrame16
};

// 32-byte per-tile deferred observation staging record (1 rotating pixel per 8x8 tile).
struct RtSurfaceSample {
  float3 stablePos;          // worldPos - originAccum
  uint packedFlags;          // bits 0..2: faceBin6; bit 3: valid; bit 4: hasGbuf1; bits 8..31: tileIndex
  float16_t4 baseAndRough;   // xyz = linear baseColor, w = perceptual roughness
  uint packedNormAndMetal;   // bits 0..15: oct16(Ns); bits 16..31: metalness unorm16
  uint producerFrame;        // LightAcc frame ID for strict producer-frame pairing
};

// 16-byte per-tile composite emission staging record (raw t8 RGB captured before combining with t6).
struct RtEmisSample {
  float16_t4 emisAndValid;   // xyz = raw t8 emission (pre-exposed), w = 1.0 if t8 bound & valid else 0.0
  uint producerFrame;        // Composite frame ID (must match RtSurfaceSample::producerFrame)
  uint packedSampleHash;     // hash(px.x, px.y, activeW, activeH) for strict coordinate & dimension match
};

struct RtSurfaceQueryResult {
  RtMaterial material;
  float3 emission;
  bool hasMaterial;
  bool hasEmission;
};

// Octahedral 16-bit unit normal encode/decode (signed 8-bit x2 packed into uint16).
uint SurfPackOct16(float3 n) {
  const float l1 = abs(n.x) + abs(n.y) + abs(n.z);
  float2 p = (l1 > 1e-6f) ? (n.xy / l1) : float2(0.0f, 0.0f);
  if (n.z < 0.0f) {
    p = (1.0f - abs(p.yx)) * float2(p.x >= 0.0f ? 1.0f : -1.0f, p.y >= 0.0f ? 1.0f : -1.0f);
  }
  const uint2 q = uint2(round(saturate(p * 0.5f + 0.5f) * 255.0f));
  return (q.x & 0xFFu) | ((q.y & 0xFFu) << 8u);
}

float3 SurfUnpackOct16(uint packed) {
  const float2 f = float2(float(packed & 0xFFu), float((packed >> 8u) & 0xFFu)) * (2.0f / 255.0f) - 1.0f;
  float3 n = float3(f.x, f.y, 1.0f - abs(f.x) - abs(f.y));
  if (n.z < 0.0f) {
    const float2 old = n.xy;
    n.x = (1.0f - abs(old.y)) * (old.x >= 0.0f ? 1.0f : -1.0f);
    n.y = (1.0f - abs(old.x)) * (old.y >= 0.0f ? 1.0f : -1.0f);
  }
  const float len2 = dot(n, n);
  return (len2 > 1e-8f) ? (n * rsqrt(len2)) : float3(0.0f, 1.0f, 0.0f);
}

uint SurfNormalBin6(float3 n) {
  const float3 a = abs(n);
  if (a.x >= a.y && a.x >= a.z) return (n.x >= 0.0f) ? 0u : 1u;
  if (a.y >= a.z) return (n.y >= 0.0f) ? 2u : 3u;
  return (n.z >= 0.0f) ? 4u : 5u;
}

float3 SurfNormalBinDir(uint bin) {
  if (bin == 0u) return float3(1.0f, 0.0f, 0.0f);
  if (bin == 1u) return float3(-1.0f, 0.0f, 0.0f);
  if (bin == 2u) return float3(0.0f, 1.0f, 0.0f);
  if (bin == 3u) return float3(0.0f, -1.0f, 0.0f);
  if (bin == 4u) return float3(0.0f, 0.0f, 1.0f);
  return float3(0.0f, 0.0f, -1.0f);
}

uint SurfSampleHash(uint2 px, uint2 activeDims) {
  uint h = (px.x & 0xFFFFu) | ((px.y & 0xFFFFu) << 16u);
  h ^= (activeDims.x * 2654435761u) ^ (activeDims.y * 2246822519u);
  h ^= h >> 16u;
  h *= 0x7FEB352Du;
  h ^= h >> 15u;
  return h;
}

// Encodes stable world position (P - originAccum) + 6-axis oriented face bin into a 64-bit key.
// Covers +-26 km at 5 cm resolution (20-bit signed cell coordinates). Returns 0ull on overflow/non-finite.
uint64_t SurfEncodeKey(float3 stablePos, uint faceBin6, out uint outPlaneOffset6) {
  outPlaneOffset6 = 32u;
  const float3 scaled = stablePos * kSurfInvCellSize;
  const float3 fCell = floor(scaled);
  if (!all(isfinite(fCell)) || any(fCell < -524288.0f) || any(fCell > 524287.0f)) return 0ull;
  const int3 ic = int3(fCell);
  const float3 localFrac = scaled - fCell;  // [0, 1) inside 5 cm cell
  const float3 nDir = SurfNormalBinDir(min(faceBin6, 5u));
  // Signed projection of (localFrac - 0.5) along face normal in [-0.5, +0.5] -> 6-bit [0..63].
  const float planeOff = dot(localFrac - 0.5f, nDir);
  outPlaneOffset6 = uint(clamp(round((planeOff + 0.5f) * 63.0f), 0.0f, 63.0f));
  const uint64_t xBits = uint64_t(uint(ic.x) & 0xFFFFFu);
  const uint64_t yBits = uint64_t(uint(ic.y) & 0xFFFFFu);
  const uint64_t zBits = uint64_t(uint(ic.z) & 0xFFFFFu);
  const uint64_t nBits = uint64_t(min(faceBin6, 5u) & 7u);
  return xBits | (yBits << 20u) | (zBits << 40u) | (nBits << 60u) | (1ull << 63u);
}

uint SurfHashSlot(uint64_t key, uint capacity) {
  if (key == 0ull || capacity == 0u) return 0u;
  const uint lo = uint(key & 0xFFFFFFFFull);
  const uint hi = uint(key >> 32u);
  uint h = lo ^ (hi * 0x9E3779B9u);
  h ^= h >> 16u;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13u;
  h *= 0xC2B2AE35u;
  h ^= h >> 16u;
  return h % capacity;
}

uint SurfFrameAge16(uint curFrame, uint stamp16) {
  return (curFrame - stamp16) & 0xFFFFu;
}

uint SurfMetaPlaneOffset(uint packedMeta) { return (packedMeta >> 16u) & 63u; }
uint SurfMetaMatConf(uint packedMeta) { return (packedMeta >> 22u) & 15u; }
uint SurfMetaEmisConf(uint packedMeta) { return (packedMeta >> 26u) & 15u; }
bool SurfMetaHasMat(uint packedMeta) { return (packedMeta & (1u << 30u)) != 0u; }
bool SurfMetaHasEmis(uint packedMeta) { return (packedMeta & (1u << 31u)) != 0u; }

uint SurfPackMeta(uint oct16, uint planeOffset6, uint matConf, uint emisConf, bool hasMat, bool hasEmis) {
  return (oct16 & 0xFFFFu) | ((planeOffset6 & 63u) << 16u) | ((min(matConf, 15u) & 15u) << 22u) |
         ((min(emisConf, 15u) & 15u) << 26u) | (hasMat ? (1u << 30u) : 0u) | (hasEmis ? (1u << 31u) : 0u);
}

// Read-only lookup into the published off-screen surface table.
// Strictly rejects non-static geometry, key collisions, opposing faces, plane separation > 2.5 cm,
// unconfirmed entries (< kSurfConfirmNeeded), and expired material/emission timestamps independently.
RtSurfaceQueryResult SurfQueryTable(StructuredBuffer<RtSurfaceRecord> table, uint capacity, uint curFrame,
                                    float3 stablePos, float3 faceNormal, bool isStaticEligible) {
  RtSurfaceQueryResult o = (RtSurfaceQueryResult)0;
  if (!isStaticEligible || capacity == 0u) return o;

  const uint faceBin = SurfNormalBin6(faceNormal);
  uint planeOff = 32u;
  const uint64_t key = SurfEncodeKey(stablePos, faceBin, planeOff);
  if (key == 0ull) return o;

  const uint slot = SurfHashSlot(key, capacity);
  const RtSurfaceRecord rec = table[slot];
  if (rec.key != key) return o;

  // Reject parallel/opposing surfaces separated along the face normal inside the 5 cm cell.
  const float storedPlane = (float(SurfMetaPlaneOffset(rec.packedMeta)) / 63.0f - 0.5f) * kSurfCellSize;
  const float queryPlane = (float(planeOff) / 63.0f - 0.5f) * kSurfCellSize;
  if (abs(storedPlane - queryPlane) > kSurfMaxPlaneSep) return o;

  // Verify stored shading normal agrees with geometric face orientation.
  const float3 storedNs = SurfUnpackOct16(rec.packedMeta & 0xFFFFu);
  if (dot(storedNs, faceNormal) < 0.25f) return o;

  const uint matStamp = rec.packedStamps & 0xFFFFu;
  const uint emisStamp = (rec.packedStamps >> 16u) & 0xFFFFu;
  const uint matAge = SurfFrameAge16(curFrame, matStamp);
  const uint emisAge = SurfFrameAge16(curFrame, emisStamp);

  if (SurfMetaHasMat(rec.packedMeta) && SurfMetaMatConf(rec.packedMeta) >= kSurfConfirmNeeded &&
      matAge <= kSurfMatTtlFrames) {
    o.hasMaterial = true;
    o.material.baseColor = saturate(float3(rec.baseAndRough.xyz));
    o.material.roughness = clamp(float(rec.baseAndRough.w), 0.05f, 1.0f);
    o.material.metalness = saturate(float(rec.emisAndMetal.w));
  }

  if (SurfMetaHasEmis(rec.packedMeta) && SurfMetaEmisConf(rec.packedMeta) >= kSurfConfirmNeeded &&
      emisAge <= kSurfEmisTtlFrames) {
    const float3 le = max(float3(rec.emisAndMetal.xyz), 0.0f);
    if (all(isfinite(le)) && any(le > 0.0f)) {
      o.hasEmission = true;
      o.emission = le;
    }
  }
  return o;
}

#endif  // ERDLSS_RT_SURFACE_CACHE_HLSLI
