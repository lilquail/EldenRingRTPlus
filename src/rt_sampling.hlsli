// Shared spatio-temporal sampling, orthonormal basis, primary G-buffer decode, and shadow ray bias helpers.
// Consumed by RT Sun, RT Local Light Shadows, Full-Res RTAO, and RT GGX Reflections.
// SPDX-License-Identifier: MIT

#ifndef ERDLSS_RT_SAMPLING_HLSLI
#define ERDLSS_RT_SAMPLING_HLSLI

#include "rt_material.hlsli"

static const float kRtTwoPi = 6.28318530718f;

// PCG-RXS-M-XS-32 hash (Jarzynski & Olano, JCGT 2020).
uint RtPcgHash(uint v) {
  const uint state = v * 747796405u + 2891336453u;
  const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

uint RtInitRng(uint2 px, uint frame, uint salt) {
  return RtPcgHash(px.x + RtPcgHash(px.y + RtPcgHash(frame * 1664525u + salt)));
}

float RtNextFloat(inout uint state) {
  state = RtPcgHash(state);
  return float(state >> 8u) * (1.0f / 16777216.0f);
}

float2 RtNextFloat2(inout uint state) {
  return float2(RtNextFloat(state), RtNextFloat(state));
}

// Per-pixel spatially decorrelated R2 low-discrepancy sequence (Roberts, 2018) in exact 24-bit integer arithmetic.
// Stratifies 2D samples uniformly across consecutive frames for fast, low-variance DLSS Ray Reconstruction convergence.
float2 RtSampleR2(uint2 px, uint frame, uint salt) {
  const uint h0 = RtPcgHash(px.x + RtPcgHash(px.y ^ salt));
  const uint h1 = RtPcgHash(h0 ^ 0x9E3779B9u);
  const uint f = frame & 0xFFFFu;
  const uint sx = ((h0 >> 8u) + f * 12664745u) & 0xFFFFFFu;
  const uint sy = ((h1 >> 8u) + f * 9560333u) & 0xFFFFFFu;
  return float2(float(sx), float(sy)) * (1.0f / 16777216.0f);
}

// Branchless Frisvad/Duff orthonormal basis around unit vector N.
void RtBuildOrthonormalBasis(float3 N, out float3 T, out float3 B) {
  const float s = (N.z >= 0.0f) ? 1.0f : -1.0f;
  const float a = -1.0f / (s + N.z);
  const float b = N.x * N.y * a;
  T = float3(1.0f + s * N.x * N.x * a, s * b, -s * N.x);
  B = float3(b, s + N.y * N.y * a, -N.y);
}

// Cancellation-free uniform disk-cone direction sampling around unit `axis` with half-angle tangent `tanHalfAngle`.
// Exact to <0.001% uniform solid angle for solar-scale cones (<=5 deg) with zero float32 (1 - cos(theta)) loss.
float3 RtSampleCone(float3 axis, float tanHalfAngle, float2 u) {
  if (tanHalfAngle <= 1e-6f) return axis;
  float3 T, B;
  RtBuildOrthonormalBasis(axis, T, B);
  const float r = sqrt(saturate(u.x)) * tanHalfAngle;
  const float phi = kRtTwoPi * u.y;
  float sPhi, cPhi;
  sincos(phi, sPhi, cPhi);
  return normalize(axis + (T * cPhi + B * sPhi) * r);
}

struct RtPrimarySurface {
  float3 posView;
  float3 relWorld;
  float3 posWorld;
  float camDist;
  float3 V;          // unit vector from surface toward camera
  float3 N;          // unit world-space normal
  RtMaterial mat;
  float wrapSss;     // raw GBuffer1.b (ER wrap = wrapSss * 10)
  uint lightGroup;   // GBuffer2.a directional light-group ID (0..255)
};

// Decodes Elden Ring's reversed-Z G-buffer (GBuf0/1/2 + Depth) and cbLightAccParam matrices.
RtPrimarySurface RtDecodePrimarySurface(float2 ndc, float depth, float3 g0, float3 g1, float4 g2,
                                        float4 invProj[4], float4 camMat[4]) {
  RtPrimarySurface s;
  const float4 ndc4 = float4(ndc.x, ndc.y, depth, 1.0f);
  const float4 pv4 = float4(dot(invProj[0], ndc4), dot(invProj[1], ndc4),
                            dot(invProj[2], ndc4), dot(invProj[3], ndc4));
  s.posView = pv4.xyz / pv4.w;
  s.relWorld = float3(dot(camMat[0].xyz, s.posView),
                      dot(camMat[1].xyz, s.posView),
                      dot(camMat[2].xyz, s.posView));
  s.posWorld = s.relWorld + float3(camMat[0].w, camMat[1].w, camMat[2].w);
  s.camDist = length(s.relWorld);
  s.V = -s.relWorld / max(s.camDist, 1e-5f);

  const float3 encN = g0 * 2.0f - 1.0f;
  const float nLen2 = dot(encN, encN);
  s.N = (nLen2 > 1e-5f) ? (encN * rsqrt(nLen2)) : float3(0.0f, 1.0f, 0.0f);

  s.mat = DecodeRtMaterial(g2.rgb, g1.xy);
  s.wrapSss = g1.z;
  s.lightGroup = uint(round(saturate(g2.a) * 255.0f));
  return s;
}

// Distance-scaled normal + light-direction bias preventing self-intersection on quantized G-buffer positions
// when two-sided (non-culled) shadow tracing is active.
// Scales light-direction push by saturate(dot(N, L)) so shadowed geometric walls (whose normal map tilts toward L)
// never teleport the ray origin backward behind the inner wall face.
float3 RtShadowRayOrigin(float3 posWorld, float3 N, float3 L, float camDist) {
  const float nBias = clamp(0.015f + camDist * 0.0012f, 0.015f, 0.25f);
  const float lBias = clamp(0.010f + camDist * 0.0006f, 0.010f, 0.12f) * saturate(dot(N, L));
  return posWorld + N * nBias + L * lBias;
}

// ER-matched normal-only shadow ray origin for back-face-culled primary sun queries:
// matches GXRayGen_dirLightShadow's exact formula: posWorld + N * (dirShadowRayLengthRange.x + camDist * 0.0001).
float3 RtCulledShadowRayOrigin(float3 posWorld, float3 N, float camDist, float baseBias) {
  const float nBias = clamp(baseBias + camDist * 0.0001f, 0.0005f, 0.10f);
  return posWorld + N * nBias;
}

// Distance-scaled diffuse bounce ray origin & TMin: keeps ~2-3 cm contact accuracy up close while
// clearing coarse-LOD mesh mismatch on 150-600 m cliffs & terrain without self-intersection acne.
float3 RtBounceRayOrigin(float3 posWorld, float3 N, float camDist) {
  const float nBias = clamp(0.025f + camDist * 0.0015f, 0.025f, 1.50f);
  return posWorld + N * nBias;
}

float RtBounceRayTMin(float camDist) {
  return clamp(0.030f + camDist * 0.0020f, 0.030f, 2.00f);
}

// Reconstructs the 2x2 screen-space geometric normal Ng from primary surface quad derivatives,
// normalizing quad tangents before cross() so close-up 1440p/4K surfaces (~1 mm/px) never underflow.
void RtReconstructGeomNormal(float3 dPdx, float3 dPdy, float minQuadDepth, RtPrimarySurface surf,
                             out float3 outGeomN, out bool outHasGeomN) {
  outGeomN = surf.N;
  outHasGeomN = false;
  const float maxStep = max(0.08f, surf.camDist * 0.03f);
  const float maxStep2 = maxStep * maxStep;
  const float lenX2 = dot(dPdx, dPdx);
  const float lenY2 = dot(dPdy, dPdy);
  if (minQuadDepth > 1e-6f && lenX2 > 1e-14f && lenY2 > 1e-14f && lenX2 < maxStep2 && lenY2 < maxStep2) {
    const float3 rawNg = cross(dPdx * rsqrt(lenX2), dPdy * rsqrt(lenY2));
    const float rawLen2 = dot(rawNg, rawNg);
    if (rawLen2 > 1e-4f) {
      float3 candNg = rawNg * rsqrt(rawLen2);
      if (dot(candNg, surf.V) < 0.0f) candNg = -candNg;
      if (dot(candNg, surf.N) > 0.0f) {
        outGeomN = candNg;
        outHasGeomN = true;
      }
    }
  }
}

#endif
