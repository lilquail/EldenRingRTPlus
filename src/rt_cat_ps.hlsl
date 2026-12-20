// Minimal zero-input pixel shaders writing a per-draw RT missing-geometry category ID into R8_UNORM.
// Compatible with any game vertex shader and root signature (consumes zero inputs and zero bindings).
// Category IDs must match erdlss::RtDrawCategory in rt_category_map.hpp.
// SPDX-License-Identifier: MIT

float4 PSCat0() : SV_Target { return float4(0.0f / 255.0f, 0.0f, 0.0f, 1.0f); }
float4 PSCat1() : SV_Target { return float4(1.0f / 255.0f, 0.0f, 0.0f, 1.0f); }
float4 PSCat2() : SV_Target { return float4(2.0f / 255.0f, 0.0f, 0.0f, 1.0f); }
float4 PSCat3() : SV_Target { return float4(3.0f / 255.0f, 0.0f, 0.0f, 1.0f); }
float4 PSCat4() : SV_Target { return float4(4.0f / 255.0f, 0.0f, 0.0f, 1.0f); }
float4 PSCat5() : SV_Target { return float4(5.0f / 255.0f, 0.0f, 0.0f, 1.0f); }
