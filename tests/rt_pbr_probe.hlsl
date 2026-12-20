// Reference samples for the production BRDFs. Never dispatched by the add-on.
// SPDX-License-Identifier: MIT
#include "../src/rt_pbr.hlsli"
#include "../src/rt_light_sampling.hlsli"

RWStructuredBuffer<float4> results : register(u0);

[RootSignature("UAV(u0)")]
[numthreads(64, 1, 1)]
void main(uint idx : SV_GroupIndex) {
  if (idx >= 33u) return;
  if (idx >= 30u) {
    // Tags equal weights, so the estimated sum must equal 36 for every draw.
    const uint budget = idx == 30u ? 1u : (idx == 31u ? 3u : 8u);
    DirectLightSelection lights = (DirectLightSelection)0;
    uint rng = idx;
    SelectDirectLight(lights, budget, 99u, 0.0f, rng);
    for (uint i = 0u; i < 8u; ++i) {
      const uint tag = 1u + ((i * 3u) & 7u);  // Exercise both eviction and direct entry into the tail.
      SelectDirectLight(lights, budget, tag, float(tag), rng);
    }
    const float scale = FinishDirectLights(lights, rng);
    float total = 0.0f;
    uint mask = 0u;
    for (uint j = 0u; j < lights.count; ++j) {
      const bool last = j + 1u == lights.count;
      total += float(lights.tags[j]) * (last ? scale : 1.0f);
      if (!last || budget == 8u) mask |= 1u << lights.tags[j];
    }
    results[idx] = float4(lights.count, total, mask, lights.tail.tag);
    return;
  }

  static const float roughnesses[] = {0.05f, 0.1f, 0.2f, 0.3f, 0.5f, 1.0f};
  static const float angles[] = {1.0f, 0.5f, 0.2f, 0.1f, 0.025f};

  const float rough = roughnesses[idx / 5u];
  const float nv = angles[idx % 5u];
  const float3 V = float3(sqrt(1.0f - nv * nv), 0.0f, nv);
  const float alpha = rough * rough;
  float2 sum = 0.0f;
  float peak = 0.0f;
  const uint count = 16384u;
  [loop]
  for (uint i = 0u; i < count; ++i) {
    const float2 u = float2((float(i) + 0.5f) / count, float(reversebits(i)) * 2.3283064365e-10f);
    float3 L;
    const float spec = PbrSampleGgx(V, alpha, u, 0.04f, L).r;
    const float budget = saturate(1.0f - spec);
    sum += float2(spec, spec + 0.8f * budget);
    // White dielectric, saturated partially metallic material and perfect conductor.
    const RtMaterial mixed = DecodeRtMaterial(float3(1.0f, 0.1f, 0.0f), float2(0.5f, 0.0f));
    const float3 color = budget * RtDiffuse(mixed) + PbrSampleGgx(V, alpha, u, RtF0(mixed), L);
    const float conductor = PbrSampleGgx(V, alpha, u, 1.0f, L).r;
    peak = max(peak, max(max(spec + budget, conductor), max(color.r, max(color.g, color.b))));
  }

  results[idx] = float4(sum / count, peak, 0.0f);
}
