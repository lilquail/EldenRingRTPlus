// Minimal DXR 1.1 RayQuery probe for BLAS refit batching GPU regressions.
// Traces orthographic +Z rays at (i * 4.0, 0, 0) against the TLAS and writes 1 if hit, 0 if missed.
// SPDX-License-Identifier: MIT

RaytracingAccelerationStructure g_tlas : register(t0);
RWStructuredBuffer<uint> g_hits : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
  RayDesc ray;
  ray.Origin = float3(float(tid.x) * 4.0, 0.0, 0.0);
  ray.Direction = float3(0.0, 0.0, 1.0);
  ray.TMin = 0.01;
  ray.TMax = 50.0;

  RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE> q;
  q.TraceRayInline(g_tlas, RAY_FLAG_NONE, 0xFF, ray);
  q.Proceed();
  g_hits[tid.x] = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 1u : 0u;
}
