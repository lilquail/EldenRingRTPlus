// Pass classification, scene constant readback, and material name identification.
// SPDX-License-Identifier: MIT

#include "addon_state.hpp"

#include <cmath>
#include <cstdio>

namespace erdlss::addon {

// --- Pass detection ----------------------------------------------------------------------------------------

bool Contains(const shader_desc* shader, std::string_view needle) {
  if (shader == nullptr || shader->code == nullptr || shader->code_size < needle.size()) return false;
  const std::string_view code(static_cast<const char*>(shader->code), shader->code_size);
  return code.find(needle) != std::string_view::npos;
}

Pass Classify(uint32_t count, const pipeline_subobject* subobjects) {
  const shader_desc* vs = nullptr;
  const shader_desc* ps = nullptr;
  for (uint32_t i = 0; i < count; ++i) {
    if (subobjects[i].type == pipeline_subobject_type::vertex_shader)
      vs = static_cast<const shader_desc*>(subobjects[i].data);
    else if (subobjects[i].type == pipeline_subobject_type::pixel_shader)
      ps = static_cast<const shader_desc*>(subobjects[i].data);
  }
  if (Contains(ps, "\\PostProcess\\TempAA")) return Pass::kTaa;
  if (Contains(ps, "\\PostProcess\\StencilAndMotionVectorPreprocess")) return Pass::kMotionPrep;
  if (Contains(ps, "\\PostProcess\\SharpenFilter")) return Pass::kSharpen;
  if (Contains(ps, "\\PostProcess\\ToneMap_")) return Pass::kToneMap;
  if (Contains(ps, "GXSimple_BlendUI")) return Pass::kBlendUi;  // final composite: the UI over the finished scene
  if (Contains(ps, "EmissiveToGlowPS")) return Pass::kEmissiveGlow;
  if (Contains(ps, "LensSimu2_ComputeCoC")) return Pass::kDofCoc;
  if (Contains(ps, "GXEnvMapRegion[") && !Contains(ps, "[Stencil]"))
    return Contains(ps, "[Lerp]") ? Pass::kEnvMapLerp : Pass::kEnvMap;
  if (Contains(ps, "GXLightDeferredAO")) return Pass::kDeferredAo;
  if (Contains(ps, "GXLightAcc_DDirLightShadowed1")) return Pass::kLightDir1;
  if (Contains(ps, "GXLightAcc_DDirLightShadowed")) return Pass::kLightDir;
  if (Contains(ps, "GXRend_TileBasedLighting")) return Pass::kTileLighting;
  if (Contains(ps, "GXLightAcc_DPointLightShadowed1")) return Pass::kHeroPointLight1;
  if (Contains(ps, "GXLightAcc_DSpotLightShadowed1")) return Pass::kHeroSpotLight1;
  if (Contains(ps, "GXLightComposite")) return Pass::kLightComposite;
  if (Contains(ps, "ScreenSpaceAO2_BilateralUpScale")) return Pass::kAoUpscale;
  if (Contains(ps, "MotionBlurWriteCMBVelocity")) return Pass::kCameraMotion;
  if (Contains(ps, "MotionBlur_WriteVelocityAndDepthPack_DownScale")) return Pass::kMotionBlur;
  if (Contains(ps, "DepthScale2x2OutputDepth")) return Pass::kDepthHalf;
  if (Contains(ps, "GXSsrConvertDepth")) return Pass::kSsrConvert;
  if (Contains(ps, "GXSsrTexDownScale")) return Pass::kSsrDown;
  if (Contains(ps, "GXSsrTexBlur2")) return Pass::kSsrBlur;
  if (Contains(ps, "_FwdSsr")) return Pass::kSsrWater;
  if (Contains(vs, "_Velo")) return Pass::kScene;
  if (Contains(ps, "_Fwd")) return Pass::kForward;
  return Pass::kOther;
}

bool ReadSceneParams(command_list* cmd_list, SceneParams* out) {
  device* const dev = cmd_list->get_device();
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr || state->gfx_layout == 0 || state->gfx_table_count == 0)
    return false;
  descriptor_heap heap = {0};
  uint32_t offset = 0;
  if (!descriptors->Find(dev, state->gfx_layout, state->gfx_tables, state->gfx_table_count, shader_stage::vertex,
                         RegisterKind::kConstantBuffer, kSceneParamRegister, 0, &heap, &offset))
    return false;
  const buffer_range range = descriptors->Buffer(heap, offset);
  if (range.buffer == 0 || range.size < kSceneParamBytes) return false;

  void* mapped = nullptr;
  if (!dev->map_buffer_region(range.buffer, range.offset, kSceneParamBytes, map_access::read_only, &mapped))
    return false;
  float f[kSceneParamBytes / 4];
  std::memcpy(f, mapped, sizeof(f));
  dev->unmap_buffer_region(range.buffer);

  // A perspective projection stored column-major ends in the column (0, 0, 1, 0); the jitter lives in the
  // z row of the first two columns and is a fraction of a pixel.
  const float* proj = f + kMatrixProj;
  if (!(proj[0] > 0 && proj[5] > 0 && proj[12] == 0 && proj[13] == 0 && proj[14] == 1 && proj[15] == 0 &&
        std::fabs(proj[2]) < 0.01f && std::fabs(proj[6]) < 0.01f && f[kScreenSize] >= 64 &&
        f[kScreenSize + 1] >= 64))
    return false;
  out->width = f[kScreenSize];
  out->height = f[kScreenSize + 1];
  out->jitter_ndc_x = proj[2];
  out->jitter_ndc_y = proj[6];
  out->exposure = f[kSceneExposure];
  out->pre_exposure = f[kPreExposure];
  out->screen_percentage = f[kScreenPercentage];
  std::memcpy(out->percentages, f + kScreenPercentage, sizeof(out->percentages));
  out->velocity_scale = f[kVelocityEncode];
  out->velocity_bias = f[kVelocityEncode + 1];
  std::memcpy(out->camera, f + kCameraPos, sizeof(out->camera));
  out->depth_scale = proj[10];
  out->depth_bias = proj[11];
  std::memcpy(out->fg.proj, proj, sizeof(out->fg.proj));
  std::memcpy(out->fg.view_proj, f + kMatrixViewProj, sizeof(out->fg.view_proj));
  std::memcpy(out->fg.prev_view_proj, f + kPrevMatrixViewProj, sizeof(out->fg.prev_view_proj));
  std::memcpy(out->fg.position, f + kCameraPos, sizeof(out->fg.position));
  std::memcpy(out->fg.prev_position, f + kPrevCameraPos, sizeof(out->fg.prev_position));
  return true;
}

const char* FormatName(format f) {
  switch (f) {
    case format::r11g11b10_float: return "R11G11B10_FLOAT";
    case format::r16g16_float: return "R16G16_FLOAT";
    case format::r16g16b16a16_float: return "R16G16B16A16_FLOAT";
    case format::r32_g8_typeless: return "R32G8X24_TYPELESS";
    case format::d32_float_s8_uint: return "D32_FLOAT_S8X24_UINT";
    case format::r32_typeless: return "R32_TYPELESS";
    case format::r8g8b8a8_unorm: return "R8G8B8A8_UNORM";
    case format::r10g10b10a2_unorm: return "R10G10B10A2_UNORM";
    default: return "other";
  }
}

std::string Describe(device* dev, resource res) {
  if (res == 0) return "none";
  const resource_desc d = dev->get_resource_desc(res);
  char text[96];
  std::snprintf(text, sizeof(text), "%ux%u %s (%d)", d.texture.width, d.texture.height,
                FormatName(d.texture.format), static_cast<int>(d.texture.format));
  return text;
}

// VS names are shared across several pixel-material variants. Only opt in PS layouts
// whose resource assignments and channel packing have been checked against the DXIL.
erdlss::RtPropShader PropShader(const shader_desc* ps) {
  using S = erdlss::RtPropShader;
  if (!ps || !ps->code) return S::kUnknown;
  const std::string_view code(static_cast<const char*>(ps->code), ps->code_size);
  const size_t end = code.find(".ppo.pdb");
  if (end == std::string_view::npos) return S::kUnknown;
  const size_t start = code.rfind('\\', end) + 1;
  const auto name = code.substr(start, end - start);
  if (name == "M[AMSN_V]_Gbuf" || name == "M[AMSN_V]_Gbuf_[A]") return S::kAmsn;
  if (name == "M[AMSN_V][cheap_A]_Gbuf" || name == "M[AMSN_V][cheap_A]_Gbuf_[A]") return S::kCheapA;
  if (name == "M[AMSN_V][cheap_C]_Gbuf_[A]") return S::kCheapC;
  if (name == "M[AMSN_V][Ov_N]_Gbuf" || name == "M[AMSN_V][Ov_N]_Gbuf_[A]") return S::kOverlayN;
  if (name == "M[AMSN_V][Ov_AN]_Gbuf") return S::kOverlayAN;
  if (name == "M[AMSN_V][Mb2][Ov_N]_Gbuf") return S::kMb2N;
  if (name == "M[AMSN_V][Mb2][Ov_AN]_Gbuf" || name == "M[AMSN_V][Mb2][Ov_AN]_Gbuf_[A]") return S::kMb2AN;
  if (name == "M[AMSN_V][Mb3]_Gbuf") return S::kMb3;
  if (name == "M[AMSN_V][Mb3][3Mask][Ov_N2]_Gbuf" || name == "M[AMSN_V][Mb3][3Mask][Ov_N2]_Gbuf_[A]")
    return S::kMb3MaskN2;
  if (name == "M[AMSN_V][Mb4][3Mask][Ov_N2]_Gbuf") return S::kMb4MaskN2;
  if (name == "M[AMSN_V][Mb4][3Mask][Far_AN][cheap_A]_Gbuf") return S::kMb4FarAN;
  if (name == "M[AMSN_V][Mb4][3Mask][Ov_AN]_Gbuf") return S::kMb4MaskAN;
  if (name == "M[AMSN_V][Mb4_Ch2][3Mask][Ov_AN]_Gbuf" || name == "M[AMSN_V][Mb4_Ch2][3Mask][Ov_AN]_Gbuf_[A]")
    return S::kMb4Ch2MaskAN;
  return S::kUnknown;
}

// The material name from a vertex shader's debug path, or empty for shaders outside the material library.
std::string MaterialName(const shader_desc* vs) {
  if (vs == nullptr || vs->code == nullptr) return {};
  const std::string_view code(static_cast<const char*>(vs->code), vs->code_size);
  const size_t end = code.find(".vpo.pdb");
  if (end == std::string_view::npos || code.rfind("\\rasterize\\", end) == std::string_view::npos) return {};
  const size_t start = code.rfind('\\', end);
  return std::string(code.substr(start + 1, end - start - 1));
}

// G-buffer shaders of the materials the game sways in the wind (grass, bushes, SpeedTree trees, Erdtree leaves).
bool IsWindMaterial(const std::string& name) {
  if (name.find("_Gbuf@") == std::string::npos) return false;
  for (const char* key : {"Grass", "Vesitation", "SpeedTree", "WorldTree_Leaves", "[Sway]"})
    if (name.find(key) != std::string::npos) return true;
  return false;
}

// Skinned characters drawn in the forward pass, after the lighting: see-through ones such as ghosts, hair, fur fringes
// and glowing parts. Each material comes as an alpha-tested prepass that writes depth and the stencil class, and a
// shading pass that blends over it where the depth is equal.
bool IsForwardSkinMaterial(const std::string& name) { return name.find("_Fwd_Skin@") != std::string::npos; }

// Skinned shaders of the G-buffer (characters, and skinned map objects such as banners) and of the forward pass. The
// game draws velocity only for the player's; the others get theirs from the stream-output path with last frame's
// bones (skin_motion.hpp).
bool IsSkinMaterial(const std::string& name) {
  return name.find("_Gbuf_Skin@") != std::string::npos || name.find("_Skin_Gbuf@") != std::string::npos ||
         IsForwardSkinMaterial(name);
}

// A mesh part across frames: its index buffer view's address, first index and index count.
uint32_t PartKey(uint64_t index_va, uint32_t first_index, uint32_t index_count) {
  uint64_t h = index_va * 0x9E3779B97F4A7C15ull;
  h ^= ((static_cast<uint64_t>(first_index) << 32) | index_count) * 0xC2B2AE3D27D4EB4Full;
  h ^= h >> 31;
  return static_cast<uint32_t>(h ^ (h >> 32)) | 1;
}

// SpeedTree G-buffer shaders whose trees sway (billboards are flat far-away stand-ins without wind).
bool IsTreeMaterial(const std::string& name) {
  return name.rfind("SpeedTree_", 0) == 0 && name.find("_Gbuf@") != std::string::npos &&
         name.find("billboard") == std::string::npos;
}

// Whether a remembered pipeline gets stream-output copies once that path runs: all animated vegetation with the
// stream-output path for everything (wind mode 0), else SpeedTree; characters while NPC motion is on.
bool WantsStreamCopies(const std::string& name) {
  if (IsSkinMaterial(name)) return g_config.npc_motion;
  return g_config.wind_mode == 0 || IsTreeMaterial(name);
}

// Logs the scene's render size whenever it changes (dynamic resolution experiments).
void LogSceneResolution(command_list* cmd_list, const SceneParams& scene) {
  static float last_percentage = -1;
  static float last_width = -1, last_height = -1;
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  const float vp_w = state != nullptr && state->viewport_count > 0 ? state->viewports[0].width : 0;
  const float vp_h = state != nullptr && state->viewport_count > 0 ? state->viewports[0].height : 0;
  if (scene.screen_percentage == last_percentage && vp_w == last_width && vp_h == last_height) return;
  last_percentage = scene.screen_percentage;
  last_width = vp_w;
  last_height = vp_h;
  char text[160];
  std::snprintf(text, sizeof(text), "Scene: screen percentage %.3f, geometry viewport %.0fx%.0f, screen size %.0fx%.0f",
                scene.screen_percentage, vp_w, vp_h, scene.width, scene.height);
  Log(reshade::log::level::info, text);
}

// CB_AA's screen percentages (pixel b0, byte 240). `screen` receives g_vScreenPercentage, the share of the targets
// the scene was rendered into; it stays 1 when unreadable.
void ObserveTaaResolution(command_list* cmd_list, float screen[2]) {
  float aa[2];
  if (!ReadBoundConstants(cmd_list, shader_stage::pixel, 0, 240, aa, sizeof(aa))) return;
  screen[0] = aa[0];
  screen[1] = aa[1];
}

}  // namespace erdlss::addon
