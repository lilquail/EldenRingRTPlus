// Minimal lib_6_3 DXIL library mimicking Elden Ring's GXRayGen exports for standalone rt_pipeline + RtExtraPass tests.
// SPDX-License-Identifier: MIT

cbuffer g_sceneCB : register(b0) { float4 g_dummyScene; };
RaytracingAccelerationStructure g_scene : register(t64);
RWTexture2D<float4> g_output : register(u0);

cbuffer l_rayGenCB : register(b16) { uint4 l_dummyLocal; };
Texture2D<float4> l_normal : register(t67);
Texture2D<float> l_depth : register(t68);

struct ShadowPayload {
  int blocked;
};

[shader("raygeneration")]
void GXRayGen_dirLightShadow() {
  g_output[DispatchRaysIndex().xy] = float4(1.0f, 0.0f, 0.0f, 0.0f);
}

[shader("raygeneration")]
void GXRayGen_ao() {
  g_output[DispatchRaysIndex().xy] = float4(0.0f, 1.0f, 0.0f, 1.0f);
}

[shader("miss")]
void TestShadowMiss(inout ShadowPayload payload) {
  payload.blocked = 0;
}
