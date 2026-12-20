// Scene diagnostics only. Native ER shaders own shadows and AO.
// SPDX-License-Identifier: MIT

cbuffer g_sceneCB : register(b0) {
  float4 g_viewToWorld[3];
  float2 g_fovTan;
  float2 g_clipDist;
  float3 g_lightDir;
  float g_lightSharpness;
  float4 g_lightDiffColor;
  float4 g_lightSpecColor;
  int g_useMipLevel;
  float g_mipLevelOffset;
  float2 g_bufferSizeRatio;
  int g_rayTypeRadianceIndex;
  int g_rayTypeShadowIndex;
  int g_rayTypeIndexReserve;
  int g_rayTypeNum;
  float4 g_screenPercentage;
  int4 g_debug;
  float4 g_clipToView[4];
  float g_frameRandom;
  uint g_frameIndex;
  float g_sunCullDist;
};

Texture2D<float> l_depth : register(t68);

RWByteAddressBuffer g_extraOut : register(u0, space1);
RaytracingAccelerationStructure g_customScene : register(t0, space1);
cbuffer ExtraPassCB : register(b0, space1) {
  uint g_outWidth;
  uint g_outRowPitch;
  uint g_param2;
  uint g_param3;
};

uint HashU32(uint x) {
  x ^= x >> 16u;
  x *= 0x7FEB352Du;
  x ^= x >> 15u;
  x *= 0x846CA68Bu;
  x ^= x >> 16u;
  return x;
}

float3 InstanceColor(uint instanceIdx, uint primIdx) {
  const uint h = HashU32(instanceIdx + 1u);
  const float3 base = float3((h & 255u) / 255.0f, ((h >> 8u) & 255u) / 255.0f, ((h >> 16u) & 255u) / 255.0f);
  const float3 vivid = 0.20f + 0.80f * base;
  const float primShade = 0.84f + 0.16f * float(HashU32(primIdx ^ h) & 255u) / 255.0f;
  return vivid * primShade;
}

float3 HeatRamp(float t) {
  t = saturate(t);
  const float3 c0 = float3(0.05f, 0.12f, 0.35f);
  const float3 c1 = float3(0.05f, 0.70f, 0.75f);
  const float3 c2 = float3(0.25f, 0.90f, 0.25f);
  const float3 c3 = float3(1.00f, 0.80f, 0.10f);
  const float3 c4 = float3(1.00f, 0.15f, 0.08f);
  if (t < 0.25f) return lerp(c0, c1, t * 4.0f);
  if (t < 0.50f) return lerp(c1, c2, (t - 0.25f) * 4.0f);
  if (t < 0.75f) return lerp(c2, c3, (t - 0.50f) * 4.0f);
  return lerp(c3, c4, (t - 0.75f) * 4.0f);
}

void PrimaryRay(uint2 pixel, float2 size, out float3 origin, out float3 dir) {
  origin = float3(g_viewToWorld[0].w, g_viewToWorld[1].w, g_viewToWorld[2].w);
  const float2 uv = (float2(pixel) + 0.5f) / size;
  const float4 clip = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, 0.5f, 1.0f);
  const float w = dot(g_clipToView[3], clip);
  const float invW = abs(w) > 1e-6f ? (1.0f / w) : 1.0f;
  const float3 view = float3(dot(g_clipToView[0], clip), dot(g_clipToView[1], clip), dot(g_clipToView[2], clip)) * invW;
  const float3 worldVec = float3(dot(g_viewToWorld[0].xyz, view), dot(g_viewToWorld[1].xyz, view),
                                 dot(g_viewToWorld[2].xyz, view));
  dir = normalize(worldVec);
}

void StoreRgba8Alpha(uint2 pixel, float4 rgba) {
  if (pixel.x >= g_outWidth) return;
  const uint4 c = uint4(saturate(rgba) * 255.0f + 0.5f);
  const uint packed = (c.r & 255u) | ((c.g & 255u) << 8u) | ((c.b & 255u) << 16u) | ((c.a & 255u) << 24u);
  g_extraOut.Store(pixel.y * g_outRowPitch + pixel.x * 4u, packed);
}

void StoreRgba8(uint2 pixel, float3 rgb) {
  StoreRgba8Alpha(pixel, float4(rgb, 1.0f));
}

[shader("raygeneration")]
void ErdlssDebugInstancesRayGen() {
  const uint2 pixel = DispatchRaysIndex().xy;
  const float2 size = float2(DispatchRaysDimensions().xy);
  float3 origin, dir;
  PrimaryRay(pixel, size, origin, dir);

  RayDesc ray;
  ray.Origin = origin;
  ray.TMin = 0.05f;
  ray.Direction = dir;
  ray.TMax = 100000.0f;

  RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> q;
  q.TraceRayInline(g_customScene, RAY_FLAG_NONE, 0xFF, ray);
  q.Proceed();

  float3 color = float3(0.03f, 0.05f, 0.10f);  // sky / missing from TLAS
  if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
    color = InstanceColor(q.CommittedInstanceIndex(), q.CommittedPrimitiveIndex());
  }
  StoreRgba8(pixel, color);
}

[shader("raygeneration")]
void ErdlssDebugHitDistRayGen() {
  const uint2 pixel = DispatchRaysIndex().xy;
  const float2 size = float2(DispatchRaysDimensions().xy);
  float3 origin, dir;
  PrimaryRay(pixel, size, origin, dir);

  RayDesc ray;
  ray.Origin = origin;
  ray.TMin = 0.05f;
  ray.Direction = dir;
  ray.TMax = 100000.0f;

  RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> q;
  q.TraceRayInline(g_customScene, RAY_FLAG_NONE, 0xFF, ray);
  q.Proceed();

  float3 color = float3(0.02f, 0.04f, 0.14f);  // miss
  if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
    const float dist = q.CommittedRayT();
    const float v = 1.0f / (1.0f + dist * 0.04f);
    color = float3(v, v, v);
  }
  StoreRgba8(pixel, color);
}

[shader("raygeneration")]
void ErdlssDebugAlphaRayGen() {
  const uint2 pixel = DispatchRaysIndex().xy;
  const float2 size = float2(DispatchRaysDimensions().xy);
  float3 origin, dir;
  PrimaryRay(pixel, size, origin, dir);

  RayDesc ray;
  ray.Origin = origin;
  ray.TMin = 0.05f;
  ray.Direction = dir;
  ray.TMax = 100000.0f;

  RayQuery<RAY_FLAG_CULL_BACK_FACING_TRIANGLES> q;
  q.TraceRayInline(g_customScene, RAY_FLAG_NONE, 0xFF, ray);
  uint layers = 0u;
  while (q.Proceed()) {
    if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
      ++layers;
      if (layers >= 32u) {
        q.Abort();
        break;
      }
    }
  }
  const float3 color = layers == 0u ? float3(0.02f, 0.03f, 0.08f) : HeatRamp(float(layers) / 24.0f);
  StoreRgba8(pixel, color);
}

float3 MissingCategoryColor(uint cat) {
  if (cat == 1u) return float3(0.12f, 0.95f, 0.25f);  // Grass / foliage: vivid green
  if (cat == 2u) return float3(1.00f, 0.88f, 0.08f);  // SpeedTree: bright yellow
  if (cat == 3u) return float3(1.00f, 0.12f, 0.92f);  // Character / NPC: bright magenta
  if (cat == 4u) return float3(0.06f, 0.82f, 1.00f);  // Terrain / ground: electric cyan
  if (cat == 5u) return float3(1.00f, 0.22f, 0.06f);  // FLVER prop / map: vivid red-orange
  return float3(0.85f, 0.78f, 1.00f);                 // Other / unclassified: soft lavender
}

// Highlights raster surfaces (up to camera far clip; excludes sky depth=0 and past-far sky dome) with no matching
// TLAS geometry within +-tol (1.5% + 0.04 m) along the camera ray:
//   - matched / sky: alpha 0 (untouched game image)
//   - when g_param3 != 0 (category map copied into g_extraOut at g_param3): tinted by draw category (0..5)
//   - when g_param3 == 0: vivid red-magenta (<= 100 m) / electric cyan (> 100 m)
// When g_param2 != 0, accumulates 16 uint32 counters at byte offset g_param2:
//   [0]=totalSurf, [1]=missTotal, [2]=nearSurf, [3]=nearMiss, [4..9]=missTotal[cat0..5], [10..15]=nearMiss[cat0..5].
[shader("raygeneration")]
void ErdlssDebugMissingRayGen() {
  const uint2 pixel = DispatchRaysIndex().xy;
  const float2 size = float2(DispatchRaysDimensions().xy);
  const bool inBounds = pixel.x < g_outWidth;

  const float depth = l_depth.Load(int3(pixel, 0));
  const float2 uv = (float2(pixel) + 0.5f) / size;
  const float4 clip = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, depth, 1.0f);
  const float w = dot(g_clipToView[3], clip);
  const bool validW = abs(w) > 1e-6f;
  const float3 view = validW ? float3(dot(g_clipToView[0], clip), dot(g_clipToView[1], clip),
                                      dot(g_clipToView[2], clip)) / w
                             : float3(0.0f, 0.0f, -1.0f);
  const bool validDepth = inBounds && (depth > 0.0f) && validW && isfinite(view.z) && (view.z > 0.0f);

  float3 origin = float3(0.0f, 0.0f, 0.0f);
  float3 dir = float3(0.0f, 0.0f, 1.0f);
  float gbufDist = 0.0f;
  if (validDepth) {
    origin = float3(g_viewToWorld[0].w, g_viewToWorld[1].w, g_viewToWorld[2].w);
    const float3 worldVec = float3(dot(g_viewToWorld[0].xyz, view), dot(g_viewToWorld[1].xyz, view),
                                   dot(g_viewToWorld[2].xyz, view));
    gbufDist = length(worldVec);
    dir = worldVec / max(gbufDist, 1e-5f);
  }
  const float maxSurfDist = (isfinite(g_clipDist.y) && g_clipDist.y > 0.0f) ? g_clipDist.y : 100000.0f;
  const bool validSurface = validDepth && isfinite(gbufDist) && (gbufDist > 0.0f) && (gbufDist <= maxSurfDist);

  uint cat = 0u;
  if (validSurface && g_param3 != 0u) {
    const uint catPitch = (g_outWidth + 255u) & ~255u;
    const uint byteAddr = g_param3 + pixel.y * catPitch + pixel.x;
    const uint word = g_extraOut.Load(byteAddr & ~3u);
    cat = min((word >> ((byteAddr & 3u) * 8u)) & 255u, 5u);
  }

  bool matched = true;
  float4 outColor = float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (validSurface) {
    const float3 camForward = normalize(float3(g_viewToWorld[0].z, g_viewToWorld[1].z, g_viewToWorld[2].z));
    const float cosAngle = max(dot(dir, camForward), 1e-4f);
    const float nearT = max(g_clipDist.x / cosAngle, 0.01f);
    const float tol = 0.04f + 0.015f * gbufDist;

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = max(0.01f, min(max(nearT, gbufDist - tol), gbufDist));
    ray.TMax = gbufDist + tol;

    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(g_customScene, RAY_FLAG_NONE, 0xFF, ray);
    q.Proceed();
    matched = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT);
    if (!matched) {
      if (g_param3 != 0u) {
        const float alpha = (gbufDist <= 100.0f) ? 0.74f : 0.48f;
        outColor = float4(MissingCategoryColor(cat), alpha);
      } else {
        outColor = (gbufDist <= 100.0f) ? float4(1.0f, 0.04f, 0.28f, 0.72f) : float4(0.05f, 0.85f, 1.0f, 0.55f);
      }
    }
  }
  StoreRgba8Alpha(pixel, outColor);

  if (g_param2 != 0u) {
    const bool miss = validSurface && !matched;
    const bool nearSurf = validSurface && (gbufDist <= 100.0f);
    const bool nearMiss = nearSurf && !matched;
    const uint cSurf = WaveActiveCountBits(validSurface);
    const uint cMiss = WaveActiveCountBits(miss);
    const uint cNearSurf = WaveActiveCountBits(nearSurf);
    const uint cNearMiss = WaveActiveCountBits(nearMiss);
    if (WaveIsFirstLane()) {
      if (cSurf != 0u) g_extraOut.InterlockedAdd(g_param2 + 0u, cSurf);
      if (cMiss != 0u) g_extraOut.InterlockedAdd(g_param2 + 4u, cMiss);
      if (cNearSurf != 0u) g_extraOut.InterlockedAdd(g_param2 + 8u, cNearSurf);
      if (cNearMiss != 0u) g_extraOut.InterlockedAdd(g_param2 + 12u, cNearMiss);
    }
    [unroll]
    for (uint ci = 0u; ci < 6u; ++ci) {
      const uint cm = WaveActiveCountBits(miss && cat == ci);
      const uint cnm = WaveActiveCountBits(nearMiss && cat == ci);
      if (WaveIsFirstLane()) {
        if (cm != 0u) g_extraOut.InterlockedAdd(g_param2 + (4u + ci) * 4u, cm);
        if (cnm != 0u) g_extraOut.InterlockedAdd(g_param2 + (10u + ci) * 4u, cnm);
      }
    }
  }
}
