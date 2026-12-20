// Shared weighted RIS direct-light sampling for primary local lights and secondary hits.
// SPDX-License-Identifier: MIT
#ifndef ERDLSS_RT_LIGHT_SAMPLING_HLSLI
#define ERDLSS_RT_LIGHT_SAMPLING_HLSLI

#include "rt_sampling.hlsli"

float Luma(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }

// A secondary hit uses just this reservoir. Primary passes keep the brightest
// lights directly and use the same estimator for the remaining lights.
struct LightReservoir {
  float sum;
  float weight;
  uint tag;
};

bool OfferLight(inout LightReservoir r, uint tag, float weight, inout uint rng) {
  if (!(weight > 1e-6f)) return false;
  r.sum += weight;
  const float draw = RtNextFloat(rng);
  if (r.weight > 0.0f && draw * r.sum >= weight) return false;
  r.weight = weight;
  r.tag = tag;
  return true;
}

static const uint kMaxShadowLights = 8u;
struct DirectLightSelection {
  uint tags[kMaxShadowLights];
  float weights[kMaxShadowLights];
  uint count;
  LightReservoir tail;
};

uint WeakestLight(DirectLightSelection lights) {
  uint weakest = 0u;
  for (uint i = 1u; i < lights.count; ++i) {
    if (lights.weights[i] < lights.weights[weakest]) weakest = i;
  }
  return weakest;
}

void SelectDirectLight(inout DirectLightSelection lights, uint budget, uint tag, float weight, inout uint rng) {
  if (!(weight > 1e-6f)) return;
  if (lights.count < budget) {
    lights.tags[lights.count] = tag;
    lights.weights[lights.count] = weight;
    ++lights.count;
    return;
  }

  const uint slot = WeakestLight(lights);
  if (weight > lights.weights[slot]) {
    OfferLight(lights.tail, lights.tags[slot], lights.weights[slot], rng);
    lights.tags[slot] = tag;
    lights.weights[slot] = weight;
  } else {
    OfferLight(lights.tail, tag, weight, rng);
  }
}

// When the budget overflows, move the weakest retained light into the tail.
// The last slot then represents the whole tail with weight sum / selected weight.
float FinishDirectLights(inout DirectLightSelection lights, inout uint rng) {
  if (lights.tail.sum == 0.0f) return 1.0f;
  const uint slot = WeakestLight(lights);
  OfferLight(lights.tail, lights.tags[slot], lights.weights[slot], rng);
  const uint last = lights.count - 1u;
  lights.tags[slot] = lights.tags[last];
  lights.tags[last] = lights.tail.tag;
  return lights.tail.sum / lights.tail.weight;
}

#endif
