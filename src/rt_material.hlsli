// Shared ER G-buffer decode for lighting, secondary hits and Ray Reconstruction.
// SPDX-License-Identifier: MIT

#ifndef ERDLSS_RT_MATERIAL_HLSLI
#define ERDLSS_RT_MATERIAL_HLSLI

// Matches RtGpuBinding. Indices address the texture table in space2.
struct RtMaterialBinding {
  uint color;
  uint surface;
  uint colorScale;
  uint colorBias;
  uint surfaceScale;
  uint surfaceBias;
  uint tintRG;
  uint tintBAndUv;
  uint variantRG;
  uint variantBAndShader;
  uint layerIndex;
};

struct RtMapBinding {
  uint handle, scale, bias;
};

struct RtLayerSet {
  RtMapBinding colors[3], surfaces[3], mask, detail, overlay;
  uint sharpXY, sharpZStrength;
  float overlayAmount;
  uint2 palette[4];
};

// RtPropShader in rt_hit_scene.hpp
bool RtVertexWeights(uint shader) { return shader >= 5u && shader <= 7u; }
bool RtSecondUv(uint shader) { return shader == 11u; }


struct RtHitMaterial {
  RtMaterialBinding binding;
  float2 uv;
  float2 extra;  // TEXCOORD1 weights or the second short2 in TEXCOORD0
};

float2 RtUnpackHalf2(uint packed) {
  return float2(f16tof32(packed & 0xFFFFu), f16tof32(packed >> 16u));
}

float2 RtTransformUv(float2 uv, uint scale, uint bias) {
  return uv * RtUnpackHalf2(scale) + RtUnpackHalf2(bias);
}

struct RtMaterial {
  float3 baseColor;  // linear, before metalness
  float metalness;
  float roughness;   // perceptual, square once for GGX alpha
};

float RtPerceptualRoughness(float smoothness) {
  return 1.0f - 0.95f * sqrt(saturate(smoothness));
}

RtMaterial DecodeRtMaterial(float3 linearBase, float2 surface) {
  RtMaterial m;
  m.baseColor = saturate(linearBase);  // GBuffer2 is already read through an sRGB view
  m.metalness = saturate(surface.x);
  m.roughness = RtPerceptualRoughness(surface.y);
  return m;
}

// A palette color or GBuffer2 alone carries no evidence of a specular lobe.
RtMaterial RtDiffuseOnly(float3 rho) {
  RtMaterial m;
  m.baseColor = saturate(rho);
  m.metalness = 0.0f;
  m.roughness = 1.0f;
  return m;
}

// Mask channels are sequential lerps, not normalized splat weights. Apply
// the same factors to linear color and smoothness before converting to GGX.
float3 RtLayerWeights(RtLayerSet layers, float3 mask, float detail) {
  const float2 zs = RtUnpackHalf2(layers.sharpZStrength);
  const float3 sharp = float3(RtUnpackHalf2(layers.sharpXY), zs.x);
  const float offset = layers.mask.handle ? zs.y * detail : 1.0f - detail;
  return saturate(1.0f - 1.4f * sharp * (2.0f * (1.0f - mask) - offset));
}

float3 RtUnpackTint(uint2 tint) {
  return float3(RtUnpackHalf2(tint.x), f16tof32(tint.y & 0xFFFFu));
}

float3 RtFarTint(RtLayerSet layers, float3 mask) {
  const float3 sharp = float3(RtUnpackHalf2(layers.sharpXY), RtUnpackHalf2(layers.sharpZStrength).x);
  const float3 w = saturate(1.0f - 1.4f * sharp * (1.0f - 2.0f * mask));
  float3 tint = RtUnpackTint(layers.palette[0]);
  [unroll] for (uint i = 0; i < 3; ++i) tint = lerp(tint, RtUnpackTint(layers.palette[i + 1]), w[i]);
  return tint;
}

float3 RtOverlayColor(float3 base, float3 overlay, float amount, bool masked) {
  if (masked) return base * (4.55f * overlay);
  // Two successive lerps with opposite factors in the Ov_AN shader.
  const float3 f = (pow(saturate(overlay), 0.454f) - 0.5f) * amount;
  return lerp(base, overlay, f * f);
}

// Verified AMSN variants write zero metalness. The two cheap LODs pack
// color into BA and have constant smoothness. Other variants use surface.b.
RtMaterial RtDecodePropMaterial(RtMaterialBinding b, float4 color, float4 surface) {
  const float3 tint = RtUnpackTint(uint2(b.tintRG, b.tintBAndUv));
  float3 variant = RtUnpackTint(uint2(b.variantRG, b.variantBAndShader));
  const uint shader = b.variantBAndShader >> 16u;
  const bool cheap = shader == 2u || shader == 12u;
  float3 rgb = color.rgb;
  if (shader == 2u) rgb = color.bba;
  if (shader == 12u) {
    const float2 params = RtUnpackHalf2(b.surfaceScale);
    rgb = float3(color.a, lerp(color.b, color.a, params.y), color.b);
    if (color.a < params.x) variant = 1.0f;
  }
  const float3 base = saturate(rgb * variant) * tint;
  if (!cheap && !b.surface) return RtDiffuseOnly(base);
  return DecodeRtMaterial(base, float2(0, cheap ? 0.03f : surface.b));
}

float3 RtDiffuse(RtMaterial m) { return m.baseColor * (1.0f - m.metalness); }
float3 RtF0(RtMaterial m) { return lerp(0.04f, m.baseColor, m.metalness); }

#endif
