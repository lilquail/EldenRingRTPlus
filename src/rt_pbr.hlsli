// Shared Physically-Based Material BRDF (Turquin Multi-Scatter GGX + Fresnel-Conserving Diffuse
// + Beer-Lambert Transmittance + Frostbite Sphere Form Factor).
// SPDX-License-Identifier: MIT

#ifndef RT_PBR_HLSLI
#define RT_PBR_HLSLI

#include "rt_material.hlsli"

static const float kPbrPi = 3.14159265359f;
static const float kPbrInvPi = 0.31830988618f;

// Preserve ratios until a channel reaches the destination's finite range.
// Test the exponent bits so fast-math cannot fold away the nonfinite check.
static const float kHalfMaxRgb = 65504.0f;
static const float kLightAccMaxRgb = 64512.0f; // R11G11B10_FLOAT's blue channel
float3 FitHdrRgb(float3 rgb, float limit) {
  if (any((asuint(rgb) & 0x7F800000u) == 0x7F800000u)) return 0.0f;
  rgb = max(rgb, 0.0f);
  const float peak = max(rgb.r, max(rgb.g, rgb.b));
  return peak > limit ? rgb * (limit / peak) : rgb;
}

// Analytic GGX directional albedo E_ss(NoV, roughness) (Karis / Lazarov fit, max error < 1.2%).
float2 PbrEnvBrdfApprox(float roughness, float NoV) {
  const float4 c0 = float4(-1.0f, -0.0275f, -0.572f, 0.022f);
  const float4 c1 = float4(1.0f, 0.0425f, 1.04f, -0.04f);
  const float4 r = roughness * c0 + c1;
  const float a004 = min(r.x * r.x, exp2(-9.28f * NoV)) * r.x + r.y;
  return float2(-1.04f, 1.04f) * a004 + r.zw;
}

// Turquin (2019) multi-scattering GGX energy compensation factor.
// Conserves multiple microfacet bounces so rough stone, brick, wood, and tarnished armor keep realistic grazing sheen.
float3 PbrMultiScatterComp(float3 F0, float roughness, float NoV) {
  const float2 ab = PbrEnvBrdfApprox(roughness, saturate(NoV));
  const float Ess = clamp(ab.x + ab.y, 0.05f, 1.0f);
  return 1.0f + F0 * ((1.0f / Ess) - 1.0f);
}

float3 PbrFresnelSchlick(float3 F0, float VoH) {
  const float f = pow(saturate(1.0f - VoH), 5.0f);
  return F0 + (1.0f - F0) * f;
}

// Heitz (2018) "Sampling the GGX Distribution of Visible Normals" (JCGT Vol. 7, No. 4).
// Ve: view vector in tangent space (Ve.z > 0), alpha: GGX roughness^2, u: uniform 2D in [0, 1)^2.
float3 SampleGGXVNDF(float3 Ve, float alpha, float2 u) {
  const float3 Vh = normalize(float3(alpha * Ve.x, alpha * Ve.y, Ve.z));
  const float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
  const float3 T1 = (lensq > 1e-7f) ? (float3(-Vh.y, Vh.x, 0.0f) * rsqrt(lensq)) : float3(1.0f, 0.0f, 0.0f);
  const float3 T2 = cross(Vh, T1);
  const float r = sqrt(saturate(u.x));
  const float phi = (2.0f * kPbrPi) * u.y;
  float t1 = r * cos(phi);
  float t2 = r * sin(phi);
  const float s = 0.5f * (1.0f + Vh.z);
  t2 = (1.0f - s) * sqrt(max(0.0f, 1.0f - t1 * t1)) + s * t2;
  const float3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0f, 1.0f - t1 * t1 - t2 * t2)) * Vh;
  return normalize(float3(alpha * Nh.x, alpha * Nh.y, max(0.0f, Nh.z)));
}

float SmithLambdaGGX(float a2, float NoX) {
  const float NoX2 = max(NoX * NoX, 1e-6f);
  return 0.5f * (sqrt(1.0f + a2 * (1.0f - NoX2) / NoX2) - 1.0f);
}

// Visible-normal sampling cancels D and G1. The residual is F * G2 / G1.
float3 PbrSampleGgx(float3 Ve, float alpha, float2 u, float3 F0, out float3 L) {
  const float3 H = SampleGGXVNDF(Ve, alpha, u);
  L = reflect(-Ve, H);
  if (L.z <= 1e-4f) return 0.0f;
  const float a2 = alpha * alpha;
  const float v = 1.0f + SmithLambdaGGX(a2, Ve.z);
  return PbrFresnelSchlick(F0, dot(Ve, H)) * (v / (v + SmithLambdaGGX(a2, L.z)));
}

// Dielectric Fresnel reflectance (F0 = 0.04) used to enforce (1 - F) diffuse energy conservation on ER's RT[0]
// (GXLightComposite already applies albedo * (1 - metallic) to RT[0]).
float PbrDiffuseFresnelWeight(float VoH) {
  const float f = pow(saturate(1.0f - VoH), 5.0f);
  return 1.0f - (0.04f + 0.96f * f);
}

// V and L are unit length. The half-angle identity avoids normalizing a zero vector.
float PbrDirectDiffuseWeight(float3 V, float3 L) {
  return PbrDiffuseFresnelWeight(sqrt(saturate(0.5f + 0.5f * dot(V, L))));
}

// Normalized Henyey-Greenstein phase function (integrates to 1 over the sphere).
// cosTheta = dot(-V, L) = +1 when looking directly through a backlit surface toward the light.
float PbrHenyeyGreenstein(float cosTheta, float g) {
  const float g2 = g * g;
  const float denom = max(1.0f + g2 - 2.0f * g * cosTheta, 1e-4f);
  return (1.0f - g2) / (4.0f * kPbrPi * denom * sqrt(denom));
}

// Maps ER's GBuffer1.b (wrap = wrapRaw * 10) into a physical thin-surface transmittance split tau in [0, 0.55].
// wrap=0 (stone/armor) -> 0.0; wrap=0.3 (skin) -> 0.23; wrap=0.5 (foliage/cloth) -> 0.33; wrap=1.0 (petals) -> 0.50.
float PbrTransmittanceWeight(float wrapRaw) {
  if (wrapRaw <= 1e-4f) return 0.0f;
  const float wrap = wrapRaw * 10.0f;
  return clamp(wrap / (1.0f + wrap), 0.0f, 0.55f);
}

// Spectral Beer-Lambert transmittance through optical thickness (meters) derived from linear baseColor:
// sigma_t,c = -ln(max(baseColor_c, 0.02)) / mfp  =>  T_c(d) = max(baseColor_c, 0.02)^(d / mfp).
// d = 0 (thin 2D leaf/cloth sheet) -> (1, 1, 1); thin 3D skin (1.5-3 cm) -> warm red-dominant transmission;
// thick solid meshes (>12 cm trunks/torsos) -> extinct.
static const float kPbrTransMeanFreePath = 0.015f;
static const float kPbrTransMaxThickness = 0.12f;

float3 PbrBeerLambertTransmittance(float3 baseColor, float thicknessM) {
  if (thicknessM <= 1e-5f) return float3(1.0f, 1.0f, 1.0f);
  const float3 rho = clamp(baseColor, float3(0.02f, 0.02f, 0.02f), float3(0.98f, 0.98f, 0.98f));
  return pow(rho, thicknessM / kPbrTransMeanFreePath);
}

// Continuous thin-surface + Beer-Lambert subsurface transmission BTDF (in ER RT[0] irradiance/pi units).
// Meets wrapped front diffuse g0 = wrap / (1 + 2 * wrap) with exact C0 continuity across NoL = 0 so grass blades
// and tree canopies never develop a harsh black crease at grazing angles, then rises smoothly toward max(g0, tau)
// under direct backlighting with an additive forward-peaked Henyey-Greenstein backlit glow when looking toward L.
float3 PbrEvalTransmittanceOverPi(float3 N, float3 V, float3 L, float3 baseColor, float wrapRaw, float thicknessM) {
  const float tau = PbrTransmittanceWeight(wrapRaw);
  const float NoL = dot(N, L);
  if (tau <= 1e-4f || NoL > 1e-4f) return float3(0.0f, 0.0f, 0.0f);

  const float backCos = saturate(-NoL);
  const float wrap = wrapRaw * 10.0f;
  const float g0 = wrap / (1.0f + 2.0f * wrap);
  const float transCos = lerp(g0, max(g0, tau), backCos);

  // Full Lambertian diffuse transmission (1/pi) plus forward-peaked Henyey-Greenstein glow when looking toward L.
  const float kInv4Pi = 0.25f * kPbrInvPi;
  const float fwdScatter = max(PbrHenyeyGreenstein(dot(-V, L), 0.55f) - kInv4Pi, 0.0f);
  const float lobe = kPbrInvPi + fwdScatter * (0.85f * tau);
  return PbrBeerLambertTransmittance(baseColor, thicknessM) * (transCos * lobe);
}

// Tokuyoshi & Kaplanyan (2021) / Filament geometric specular anti-aliasing:
// Converts screen-space normal curvature/normal-map derivatives across the pixel footprint into isotropic
// GGX alpha^2 variance. Flat mirrors (dN = 0) stay untouched; curved engraved armor filters sub-pixel
// ridges smoothly instead of aliasing into pinpoint white fireflies with black gaps.
float PbrGeometricSpecularAA(float roughness, float3 dNdx, float3 dNdy, float maxVariance = 0.18f) {
  const float a = roughness * roughness;
  const float kernelA2 = min(dot(dNdx, dNdx) + dot(dNdy, dNdy), maxVariance);
  if (kernelA2 <= 1e-6f) return roughness;
  return sqrt(sqrt(saturate(a * a + kernelA2)));
}

// Height-correlated Smith-GGX specular BRDF with Turquin multi-scattering compensation (returns f_spec * NoL).
float3 PbrEvalGgxSpec(float3 N, float3 V, float3 L, float3 F0, float roughness, float areaAlphaBoost) {
  const float NoL = saturate(dot(N, L));
  if (NoL <= 1e-5f) return float3(0.0f, 0.0f, 0.0f);
  const float NoV = max(dot(N, V), 1e-4f);
  const float3 Hvec = V + L;
  const float hLen2 = dot(Hvec, Hvec);
  if (hLen2 <= 1e-8f) return float3(0.0f, 0.0f, 0.0f);
  const float3 H = Hvec * rsqrt(hLen2);
  const float NoH = saturate(dot(N, H));
  const float VoH = saturate(dot(V, H));

  // Broaden GGX alpha^2 by the finite emitter's angular slope variance (a^2 + areaAlphaBoost^2) inside D & Vis
  // so area lights preserve exact peak height AND integrate to 1.0 across curved metal instead of losing energy.
  const float aBase = max(roughness * roughness, 0.002f);
  const float a2 = min(aBase * aBase + areaAlphaBoost * areaAlphaBoost, 1.0f);
  const float3 NxH = cross(N, H);
  const float denomD = max(dot(NxH, NxH) + a2 * NoH * NoH, 1e-8f);
  const float D = a2 / (kPbrPi * denomD * denomD);

  const float lambdaV = NoL * sqrt(NoV * NoV * (1.0f - a2) + a2);
  const float lambdaL = NoV * sqrt(NoL * NoL * (1.0f - a2) + a2);
  const float Vis = 0.5f / max(lambdaV + lambdaL, 1e-6f);

  const float3 F = PbrFresnelSchlick(F0, VoH);
  const float3 msComp = PbrMultiScatterComp(F0, roughness, NoV);
  return F * msComp * (D * Vis * NoL);
}

// Exact horizon-clamped sphere illuminance form factor (Lagarde & de Rousiers, SIGGRAPH 2014 Frostbite PBR).
// Returns E / (PI * L_e) in [0, 1], where L_e = flux / (4 * PI^2 * R^2).
float PbrSphereFormFactor(float NoL, float sinSigmaSqr) {
  const float s2 = clamp(sinSigmaSqr, 1e-6f, 0.9999f);
  const float cosTheta = clamp(NoL, -1.0f, 1.0f);
  if (cosTheta * cosTheta >= s2) {
    return (cosTheta > 0.0f) ? (s2 * cosTheta) : 0.0f;
  }
  const float a = sqrt(max(1.0f - s2, 1e-6f));
  const float t = sqrt(max(s2 - cosTheta * cosTheta, 0.0f));
  const float sinTheta = sqrt(max(1.0f - cosTheta * cosTheta, 1e-6f));
  const float y = clamp(-a * cosTheta / max(sinTheta * sqrt(s2), 1e-6f), -1.0f, 1.0f);
  const float u = t / a;
  // Exact identity: atan(t/a) - a*t = (t*s2)/a - (u - atan(u)), avoiding float32 cancellation for small s2.
  const float u2 = u * u;
  const float atanDiff = (u < 0.05f)
      ? (t * s2 / a - u * u2 * (1.0f / 3.0f - u2 * (1.0f / 5.0f - u2 * (1.0f / 7.0f))))
      : (atan(u) - a * t);
  return max((s2 * cosTheta * acos(y) + atanDiff) * kPbrInvPi, 0.0f);
}

#endif  // RT_PBR_HLSLI
