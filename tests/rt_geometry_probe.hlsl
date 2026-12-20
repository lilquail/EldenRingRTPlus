// Exercise the scene without depending on any lighting pass.
#include "../src/rt_hit_geometry.hlsli"

RWStructuredBuffer<float4> result : register(u0);

[RootSignature("SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t5), UAV(u0), "
               "DescriptorTable(SRV(t4)), "
               "DescriptorTable(SRV(t0, space=1, numDescriptors=8192, flags=DESCRIPTORS_VOLATILE)), "
               "DescriptorTable(SRV(t0, space=2, numDescriptors=6144, flags=DESCRIPTORS_VOLATILE)), "
               "SRV(t17), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR)")]
[numthreads(2, 1, 1)]
void main(uint lane : SV_GroupIndex) {
  RayDesc ray = {float3(lane ? 12.5f : -12.5f, 0, 2), 0.01f, float3(0, 1, 0), 10.0f};
  RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
  TraceClosestHitAlpha(q, ray, 0, 255, true, 8, 4, 10.0f, 0, 0);
  result[lane] = result[lane + 2] = 0;
  if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return;
  if (g_instToGeom[0] == 4u) {
    result[lane].w = q.CommittedRayT();
    return;
  }
  float3 n;
  RtHitMaterial hit;
  RtMaterial mat;
  bool isStatic;
  if (!ReconstructHitGeometry(q.CommittedInstanceIndex(), q.CommittedGeometryIndex(), q.CommittedPrimitiveIndex(),
                              q.CommittedTriangleBarycentrics(), q.CommittedObjectToWorld3x4(), ray.Direction,
                              8, 4, 0, n, hit, isStatic)) {
    result[lane].w = 2;
  } else if (RtSampleHitMaterial(hit, mat)) {
    result[lane] = float4(mat.baseColor, n.y);
    result[lane + 2] = float4(hit.uv, mat.roughness, mat.metalness);
  } else {
    result[lane].w = 3;
  }
}
