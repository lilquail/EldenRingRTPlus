// Directional Environment Radiance (PS cubemap bake vs_5_0/ps_5_0 + CS mip / calib cs_6_5).
// - VSEnvBake / PSEnvBake: bakes one face (0..5) of ER's active GXEnvMapRegion cubemap(s) directly into env_cube_ mip 0
//   with exact time-of-day lerp, g_envMapColorScale, SC_EnvColorConvert, and smoothstep region alpha blending.
//   Runs in PS so ER's t25/t26 require ZERO D3D12 resource-state transitions.
// - CSEnvDownsample: box-filters mip N -> mip N+1 on env_cube_ (mips 1..4) for rough sky reflections.
// - CSEnvCalibrate: integrates mip 4 (8x8x6) with solid-angle weights and matches ER's blended region g_ivShLuminance.
// SPDX-License-Identifier: MIT

#ifdef RTENVMAP_BAKE_ONLY

TextureCube<float4> g_cube0 : register(t0);
TextureCube<float4> g_cube1 : register(t1);
SamplerState g_linearClamp : register(s0);

cbuffer RtEnvBakeCB : register(b0) {
  float4 g_envConvRow0;  // xyz = SC_EnvColorConvert row 0, w = interpRatio (0..1)
  float4 g_envConvRow1;  // xyz = SC_EnvColorConvert row 1, w = colorScale
  float4 g_envConvRow2;  // xyz = SC_EnvColorConvert row 2, w = blendAlpha (0..1)
  uint4 g_faceAndFlags;  // x = faceIndex (0..5), y = hasCube1 (0/1), zw = unused
};

struct VsOut {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD0;
};

VsOut VSEnvBake(uint vid : SV_VertexID) {
  VsOut o;
  o.uv = float2((vid << 1) & 2, vid & 2);
  o.pos = float4(o.uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
  return o;
}

// Standard D3D12 cubemap face UV [0, 1]^2 -> world direction (verified bit-for-bit against GXEnvMapRegion_CopyCubeToCubeLerp).
float3 CubeFaceDir(uint face, float2 uv) {
  const float u = uv.x * 2.0f - 1.0f;
  const float v = uv.y * 2.0f - 1.0f;
  float3 d;
  if (face == 0u)
    d = float3(1.0f, -v, -u);
  else if (face == 1u)
    d = float3(-1.0f, -v, u);
  else if (face == 2u)
    d = float3(u, 1.0f, v);
  else if (face == 3u)
    d = float3(u, -1.0f, -v);
  else if (face == 4u)
    d = float3(u, -v, 1.0f);
  else
    d = float3(-u, -v, -1.0f);
  return normalize(d);
}

float4 PSEnvBake(VsOut i) : SV_Target0 {
  const float3 dir = CubeFaceDir(g_faceAndFlags.x, i.uv);
  float3 c = g_cube0.SampleLevel(g_linearClamp, dir, 0.0f).rgb;
  if (g_faceAndFlags.y != 0u) {
    const float3 c1 = g_cube1.SampleLevel(g_linearClamp, dir, 0.0f).rgb;
    c = lerp(c, c1, g_envConvRow0.w);
  }
  c = max(c, float3(0.0f, 0.0f, 0.0f)) * g_envConvRow1.w;
  const float3 graded = float3(dot(c, g_envConvRow0.xyz), dot(c, g_envConvRow1.xyz), dot(c, g_envConvRow2.xyz));
  return float4(max(graded, float3(0.0f, 0.0f, 0.0f)), g_envConvRow2.w);
}

#else

Texture2DArray<float4> g_srcMip : register(t0);
RWTexture2DArray<float4> g_dstMip : register(u0);
RWByteAddressBuffer g_calibOut : register(u1);

cbuffer RtEnvFinalCB : register(b0) {
  float4 g_shLum;  // blended region g_ivShLuminance
  uint4  g_dims;   // x = dstFaceSize, y = srcMipIdx, zw = unused
};

[numthreads(8, 8, 1)]
void CSEnvDownsample(uint3 tid : SV_DispatchThreadID) {
  const uint dstSize = g_dims.x;
  if (tid.x >= dstSize || tid.y >= dstSize || tid.z >= 6u) return;
  const int2 p = int2(tid.xy * 2u);
  const int f = int(tid.z);
  const float3 c00 = g_srcMip.Load(int4(p.x + 0, p.y + 0, f, 0)).rgb;
  const float3 c10 = g_srcMip.Load(int4(p.x + 1, p.y + 0, f, 0)).rgb;
  const float3 c01 = g_srcMip.Load(int4(p.x + 0, p.y + 1, f, 0)).rgb;
  const float3 c11 = g_srcMip.Load(int4(p.x + 1, p.y + 1, f, 0)).rgb;
  g_dstMip[tid] = float4((c00 + c10 + c01 + c11) * 0.25f, 1.0f);
}

groupshared float4 gs_accum[64];  // x = E(+Y)*dw luma, y = dw*cos(+Y), z = sphere L*dw luma, w = sphere dw

// Integrates the 8x8x6 mip 4 cubemap (384 texels across 64 threads, 6 faces per thread) with exact solid-angle
// weights dw = (1 + u^2 + v^2)^(-3/2).
[numthreads(64, 1, 1)]
void CSEnvCalibrate(uint gid : SV_GroupIndex) {
  const uint ix = gid & 7u;
  const uint iy = gid >> 3u;
  const float u = ((float(ix) + 0.5f) / 8.0f) * 2.0f - 1.0f;
  const float v = ((float(iy) + 0.5f) / 8.0f) * 2.0f - 1.0f;
  const float r2 = 1.0f + u * u + v * v;
  const float invR = rsqrt(r2);
  const float dw = invR / r2;

  float sumUpL = 0.0f;
  float sumUpW = 0.0f;
  float sumSphL = 0.0f;
  float sumSphW = 0.0f;

  [unroll]
  for (uint f = 0u; f < 6u; ++f) {
    float dy;
    if (f == 2u)
      dy = 1.0f * invR;
    else if (f == 3u)
      dy = -1.0f * invR;
    else
      dy = -v * invR;

    const float3 rgb = max(g_srcMip.Load(int4(int(ix), int(iy), int(f), 0)).rgb, float3(0.0f, 0.0f, 0.0f));
    const float l = dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
    sumSphL += l * dw;
    sumSphW += dw;
    if (dy > 0.0f) {
      sumUpL += l * dy * dw;
      sumUpW += dy * dw;
    }
  }

  gs_accum[gid] = float4(sumUpL, sumUpW, sumSphL, sumSphW);
  GroupMemoryBarrierWithGroupSync();

  [unroll]
  for (uint stride = 32u; stride > 0u; stride >>= 1u) {
    if (gid < stride) gs_accum[gid] += gs_accum[gid + stride];
    GroupMemoryBarrierWithGroupSync();
  }

  if (gid == 0u) {
    const float4 tot = gs_accum[0];
    const float upIrrad = (tot.y > 1e-6f) ? (tot.x / tot.y) : 0.0f;
    const float sphAvg = (tot.w > 1e-6f) ? (tot.z / tot.w) : 0.0f;

    float diffScale = 1.0f;
    if (g_shLum.w > 1e-6f && upIrrad > 1e-6f) {
      const float erUp = max(g_shLum.w + g_shLum.y, g_shLum.w * 0.5f);
      diffScale = clamp(erUp / upIrrad, 0.25f, 1.5f);
    }

    g_calibOut.Store(0u, asuint(diffScale));
    g_calibOut.Store(4u, asuint(upIrrad));
    g_calibOut.Store(8u, asuint(sphAvg));
    g_calibOut.Store(12u, 1u);
  }
}

#endif
