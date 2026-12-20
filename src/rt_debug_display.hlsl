// Full-screen, point-sampled RT debug view display pass for Texture2D sources.
// SPDX-License-Identifier: MIT

Texture2D<float4> g_src : register(t0);

cbuffer Display : register(b0) {
  uint2 sourceSize;
  uint2 targetSize;
  uint colorSpace;   // ReShade color_space: 1 sRGB, 2 scRGB linear, 3 HDR10 PQ, 4 HLG
  uint mode;         // 0 = RGB, 1 = red, 2 = alpha, 3 = ER mask, 4 = alpha overlay, 5 = HDR Reinhard, 6 = refl hit source
  float exposure;    // Live scene exposure for mode 5 (default 12.0)
};

float4 VSMain(uint id : SV_VertexID) : SV_Position {
  const float2 uv = float2((id << 1) & 2, id & 2);
  return float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
}

float4 PSMain(float4 pos : SV_Position) : SV_Target {
  const uint2 p = min(uint2(pos.xy * float2(sourceSize) / float2(targetSize)), sourceSize - 1u);
  const float4 v = g_src.Load(int3(p, 0));
  if (mode == 4u && v.a <= 0.0f) discard;
  float3 rgb;
  if (mode == 1u) {
    rgb = v.xxx;
  } else if (mode == 2u) {
    rgb = v.www;
  } else if (mode == 3u) {
    // ER final shadow mask: red = ambient occlusion, alpha = sun visibility.
    // White = lit & unoccluded, red = sun shadowed, green = AO occluded, black = both.
    rgb = float3(v.r, v.a, min(v.r, v.a));
  } else if (mode == 5u) {
    // Scene-linear HDR buffer -> live-exposed Reinhard tone map + sRGB encoding (consistent with SDR & HDR10 paths).
    const float expScale = (exposure > 0.01f) ? exposure : 12.0f;
    const float3 hdr = max(v.rgb, 0.0f) * expScale;
    const float3 lin = hdr / (1.0f + hdr);
    rgb = pow(saturate(lin), 1.0f / 2.2f);
  } else if (mode == 6u) {
    // Reflection hit source tag in v.a:
    //   0.00 = sky background (black), 0.25 = sky reflection (blue), 0.50 = Layer 1 screen history (green),
    //   0.75 = off-screen shaded hit (cyan), 1.00 = dark/unlit hit (orange).
    if (v.a < 0.125f) rgb = float3(0.03f, 0.03f, 0.04f);
    else if (v.a < 0.375f) rgb = float3(0.15f, 0.40f, 0.95f);
    else if (v.a < 0.625f) rgb = float3(0.15f, 0.88f, 0.28f);
    else if (v.a < 0.875f) rgb = float3(0.10f, 0.88f, 0.92f);
    else rgb = float3(0.98f, 0.48f, 0.08f);
  } else {
    rgb = v.rgb;
  }
  rgb = saturate(rgb);
  if (colorSpace >= 2u) {
    rgb = float3(rgb.r <= 0.04045 ? rgb.r / 12.92 : pow((rgb.r + 0.055) / 1.055, 2.4),
                 rgb.g <= 0.04045 ? rgb.g / 12.92 : pow((rgb.g + 0.055) / 1.055, 2.4),
                 rgb.b <= 0.04045 ? rgb.b / 12.92 : pow((rgb.b + 0.055) / 1.055, 2.4));
    if (colorSpace >= 3u) {
      rgb = mul(float3x3(0.6274, 0.3293, 0.0433, 0.0691, 0.9195, 0.0114, 0.0164, 0.0880, 0.8956), rgb);
      if (colorSpace == 3u) {
        const float nitsScale = (mode == 4u) ? 0.025 : 0.008;  // 250-nit highlight for overlay, 80-nit for full views
        const float3 y = pow(saturate(rgb) * nitsScale, 2610.0 / 16384.0);
        rgb = pow((3424.0 / 4096.0 + (2413.0 / 128.0) * y) / (1.0 + (2392.0 / 128.0) * y), 2523.0 / 32.0);
      } else {
        rgb = sqrt(saturate(rgb)) * 0.5;
      }
    }
  }
  return float4(rgb, mode == 4u ? saturate(v.a) : 1.0f);
}
