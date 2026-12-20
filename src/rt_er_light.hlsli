// Canonical Elden Ring native local-light decoder, attenuation, GGX + transmittance shading,
// and conservative soft-shadow emitter sampling (shared by RtHitScene, RtLocal, and RtIndirect).
// SPDX-License-Identifier: MIT
#ifndef ERDLSS_RT_ER_LIGHT_HLSLI
#define ERDLSS_RT_ER_LIGHT_HLSLI

#include "rt_pbr.hlsli"
#include "rt_sampling.hlsli"

// Exact ER tiled light structs (t61 = 208 B, t62 = 192 B).
struct ErPointLight {
  float4 posAndInvR2;     // xyz = view-space position, w = 1 / range^2
  float4 diffAndInvA;     // xyz = diffuse color (includes 1/pi), w = invA
  float4 specColor;       // xyz = specular color (includes 1/pi)
  float4 transParam;
  float4 extra[9];
};

struct ErSpotLight {
  float4 posAndRange;     // xyz = view-space position, w = range
  float4 diffAndInvA;     // xyz = diffuse color (includes 1/pi), w = invA
  float4 specColor;       // xyz = specular color (includes 1/pi)
  float4 transParam;
  float4 viewToLight[4];  // view-space position -> ER light clip space (row-major)
  float4 extra[4];
};

// Seven float4 rows (112 bytes), shared by RtHitScene hero CB, tile extraction UAV, and RtIndirect off-screen shading.
struct RtHitLight {
  float3 pos_w;
  float inv_r2;
  float3 color;
  float inv_a;
  float3 spec_color;
  uint is_spot;
  float4 projection[4];  // light-relative world space to ER light clip space
};

float ErSpotFade(float4 clipPos) {
  if (clipPos.z <= 0.0f || abs(clipPos.w) < 1e-6f) return 0.0f;
  const float2 uv = clipPos.xy / clipPos.w;
  return saturate(1.0f - dot(uv, uv));
}

float HitSpotFade(RtHitLight light, float3 pos) {
  if (light.is_spot == 0u) return 1.0f;
  const float4 p = float4(pos - light.pos_w, 1.0f);
  return ErSpotFade(float4(dot(light.projection[0], p), dot(light.projection[1], p),
                           dot(light.projection[2], p), dot(light.projection[3], p)));
}

// ER stores point-light inverse squared range and spot-light range in different layouts.
// Callers normalize these and project the cone in the light's own space.
struct ErLightSample {
  float3 L;
  float distance;
  float scaledDistance;
  float area;
  float attenuation;
  float NoL;
};

bool SampleErLight(float3 toLight, float invRange2, float invArea, float coneFade,
                   float3 N, out ErLightSample light, float minDist2 = 1e-10f) {
  light = (ErLightSample)0;
  const float d2 = dot(toLight, toLight);
  const float fade = coneFade * saturate(1.0f - d2 * invRange2);
  if (fade <= 0.0f || d2 <= minDist2) return false;
  const float invDist = rsqrt(d2);
  light.L = toLight * invDist;
  light.distance = d2 * invDist;
  const float d = light.distance * invArea;
  light.scaledDistance = d;
  light.area = 1.4f / (d + 1.4f);
  light.attenuation = fade / (0.7f * d * d + 1.0f);
  light.NoL = dot(N, light.L);
  return true;
}

float ErBroadenRoughness(ErLightSample light, float roughness) {
  const float a = roughness * roughness;
  const float d = light.scaledDistance;
  return sqrt(a + (1.0f - a) * rsqrt(3.5f * d * d + 5.0f));
}

// Canonical finite emitter radius for native ER point/spot lights derived from ER's invA.
// Calibrated to physical flame/fixture scale (2.5-12 cm) so shadows stay contact-hardening and
// match Frostbite's horizon-clamped sphere form factor used for diffuse terminator roll-off.
float ErLocalEmitterRadius(float invA) {
  return clamp(0.05f / max(invA, 0.40f), 0.025f, 0.12f);
}

// Horizon-clamped Frostbite sphere-form-factor diffuse irradiance/pi for RT-shadowed ER lights
// (shared by RtLocal primary lighting and RtIndirect off-screen reflections for exact radiometric parity).
// Preserves ER's exact distance attenuation and 1.0 peak brightness at NoL = 1 while replacing ER's
// unphysical +area2 back-wrap hack (which held 90-deg grazing surfaces at ~40% peak and exposed low-poly
// geometric triangle facets on characters) with Lagarde & de Rousiers' smooth sphere form factor.
float3 EvalErLightIrradiance(ErLightSample light, float3 diffuseColor, float sss, float emitterRadius) {
  const float R = max(emitterRadius, 0.02f);
  const float sinSigmaSqr = clamp((R * R) / max(light.distance * light.distance, R * R), 1e-5f, 0.9999f);
  float cosine = PbrSphereFormFactor(light.NoL, sinSigmaSqr) / sinSigmaSqr;
  if (sss > 1e-3f) {
    const float wrapCos = max((light.NoL + sss) / ((1.0f + sss) * (1.0f + sss)), 0.0f);
    cosine = max(cosine, wrapCos);
  }
  return diffuseColor * (light.attenuation * cosine);
}

// Evaluates one native ER local light with exact ER attenuation and Frostbite sphere-form-factor diffuse
// paired with Turquin multi-scatter GGX specular and optional energy-conserving thin-surface transmittance.
// ER colors already include 1/pi; undo that factor for the normalized GGX lobe and transmittance BTDF.
// Diffuse remains before receiver albedo (RT[0] units); specular already includes colored F0 (RT[1] units).
void EvalErLightPbr(ErLightSample light, float3 N, float3 V, RtMaterial material,
                    float3 diffuseColor, float3 specColor, float wrapRaw, bool enableTransmittance,
                    float emitterRadius, out float3 diffuse, out float3 specular) {
  const bool useTrans = enableTransmittance && (wrapRaw > 1e-4f);
  const float wrap = wrapRaw * 10.0f;
  const float tau = useTrans ? PbrTransmittanceWeight(wrapRaw) : 0.0f;
  const float specScale = 1.0f - tau;

  if (useTrans) {
    if (light.NoL > 1e-4f) {
      const float R = max(emitterRadius, 0.02f);
      const float sinSigmaSqr = clamp((R * R) / max(light.distance * light.distance, R * R), 1e-5f, 0.9999f);
      const float sphereCos = PbrSphereFormFactor(light.NoL, sinSigmaSqr) / sinSigmaSqr;
      const float frontCos = max(sphereCos, (light.NoL + wrap) / (1.0f + 2.0f * wrap));
      const float kInv4Pi = 0.25f * kPbrInvPi;
      const float fwdScatter = max(PbrHenyeyGreenstein(dot(-V, light.L), 0.55f) - kInv4Pi, 0.0f);
      const float fwdScale = 1.0f + fwdScatter * (kPbrPi * 0.85f * tau * (1.0f - light.NoL));
      diffuse = diffuseColor * (light.attenuation * frontCos * fwdScale);
    } else {
      // Backlit foliage/cloth/skin upper-bound thin-sheet transmittance (thickness = 0 for RIS weighting;
      // TraceLocalShadowRay applies exact ray-traced Beer-Lambert thickness attenuation to winning rays).
      const float3 incE = diffuseColor * (kPbrPi * light.attenuation);
      diffuse = incE * PbrEvalTransmittanceOverPi(N, V, light.L, material.baseColor, wrapRaw, 0.0f);
    }
  } else {
    diffuse = EvalErLightIrradiance(light, diffuseColor, wrap, emitterRadius) * PbrDirectDiffuseWeight(V, light.L);
  }
  const float rough = ErBroadenRoughness(light, material.roughness);
  specular = specColor * (kPbrPi * light.attenuation * specScale) *
             PbrEvalGgxSpec(N, V, light.L, RtF0(material), rough, 0.0f);
}

// Conservative apparent-disk emitter sample + lamp-fixture end-cap clearance for native ER local lights.
// Uses the exact same ErLocalEmitterRadius(invA) as EvalErLightIrradiance so shadow penumbras and
// diffuse terminator roll-off match, while clearing iron sconce cages cleanly.
float3 RtSampleErEmitterPoint(float3 centerW, float3 receiverPosW, float invA, float2 u, out float outClearance) {
  const float R = ErLocalEmitterRadius(invA);
  const float3 toL = centerW - receiverPosW;
  const float dist = sqrt(max(dot(toL, toL), 1e-6f));
  const float3 L = toL / dist;
  float3 T, B;
  RtBuildOrthonormalBasis(L, T, B);
  const float r = sqrt(saturate(u.x)) * R;
  const float phi = kRtTwoPi * u.y;
  float sPhi, cPhi;
  sincos(phi, sPhi, cPhi);
  outClearance = min(max(R * 1.15f, 0.10f), max(dist - 0.03f, 0.0f) * 0.65f);
  return centerW + (T * cPhi + B * sPhi) * r;
}

#endif  // ERDLSS_RT_ER_LIGHT_HLSLI
