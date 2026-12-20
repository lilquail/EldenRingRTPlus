// SPDX-License-Identifier: MIT

#include "dlss.hpp"

#include "d3d12_util.hpp"

#include <reshade.hpp>

#include <nvsdk_ngx.h>
#include <nvsdk_ngx_helpers.h>
#include <nvsdk_ngx_helpers_dlssd_d3d.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace erdlss {
namespace {

// Identifies this integration to NGX (any stable GUID).
constexpr char kProjectId[] = "5b9d6c1e-3f2a-4e8b-a7d4-0c6e2f19b384";

std::string Hex(NVSDK_NGX_Result result) {
  char text[16];
  std::snprintf(text, sizeof(text), "0x%08X", static_cast<unsigned>(result));
  return text;
}

// DLSS's quality modes with their nominal render / output ratios and preset hints.
struct Mode {
  NVSDK_NGX_PerfQuality_Value value;
  float scale;
  const char* name;
  const char* preset_hint;
};
// DLSS's supported quality modes with their nominal render / output ratios and preset hints.
// UltraQuality is reserved/unsupported in NVIDIA NGX (fails feature creation in DLSS SR/RR),
// so render scales between 67% and 99% map to Quality (which accepts render sizes up to 100%).
constexpr Mode kModes[] = {
    {NVSDK_NGX_PerfQuality_Value_DLAA, 1.0f, "DLAA", NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_DLAA},
    {NVSDK_NGX_PerfQuality_Value_MaxQuality, 0.667f, "Quality", NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality},
    {NVSDK_NGX_PerfQuality_Value_Balanced, 0.58f, "Balanced", NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced},
    {NVSDK_NGX_PerfQuality_Value_MaxPerf, 0.5f, "Performance", NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance},
    {NVSDK_NGX_PerfQuality_Value_UltraPerformance, 0.333f, "Ultra Performance",
     NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance},
};

// DLAA at full size, otherwise the mode whose ratio is closest.
const Mode& PickMode(float scale) {
  if (scale >= 0.999f) return kModes[0];
  const Mode* best = &kModes[1];
  for (const Mode& mode : kModes)
    if (mode.value != NVSDK_NGX_PerfQuality_Value_DLAA &&
        std::fabs(mode.scale - scale) < std::fabs(best->scale - scale))
      best = &mode;
  return *best;
}

void NVSDK_CONV OnNgxLog(const char* message, NVSDK_NGX_Logging_Level, NVSDK_NGX_Feature) {
  std::string line = message;
  while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
  // NGX is chatty; only pass on problems.
  if (line.find("error") != std::string::npos || line.find("Error") != std::string::npos ||
      line.find("warning") != std::string::npos || line.find("Warning") != std::string::npos)
    reshade::log::message(reshade::log::level::warning, ("[ERDLSS] NGX: " + line).c_str());
}

}  // namespace

// The SDK's defaults (nvsdk_ngx_defs.h, 310.x): M for Performance, L for Ultra Performance, K for the other modes.
const char* DefaultPresetLetter(float scale) {
  switch (PickMode(scale).value) {
    case NVSDK_NGX_PerfQuality_Value_MaxPerf: return "M";
    case NVSDK_NGX_PerfQuality_Value_UltraPerformance: return "L";
    default: return "K";
  }
}

bool BuildDlssRrCameraMatrices(const float inv_proj[16], const float view_mat[12], const float cam_mat[12],
                               const float origin_accum[3], float out_world_to_view[16], float out_view_to_clip[16]) {
  if (inv_proj == nullptr || view_mat == nullptr || cam_mat == nullptr || out_world_to_view == nullptr ||
      out_view_to_clip == nullptr)
    return false;
  for (int i = 0; i < 16; ++i)
    if (!std::isfinite(inv_proj[i])) return false;
  for (int i = 0; i < 12; ++i)
    if (!std::isfinite(view_mat[i]) || !std::isfinite(cam_mat[i])) return false;

  // Invert ER's column-vector inv_proj (view = inv_proj * clip) to recover P (clip = P * view).
  double p[4][4];
  if (!InvertProj4x4(inv_proj, p)) return false;
  // Perspective reversed-Z check: positive x/y focal scales, w_clip = +z_view (p[3][2] == 1, p[3][3] == 0).
  if (!(p[0][0] > 0.0 && p[1][1] > 0.0 && std::fabs(p[3][2] - 1.0) < 1e-3 && std::fabs(p[3][3]) < 1e-3)) return false;

  // Remove sub-pixel TAA jitter (lives in p[0][2], p[1][2] in column-vector form); NGX expects unjittered matrices.
  p[0][2] = 0.0;
  p[1][2] = 0.0;

  // Verify view_mat's upper-left 3x3 rotation is orthonormal and non-degenerate.
  for (int r = 0; r < 3; ++r) {
    const double vx = view_mat[r * 4 + 0], vy = view_mat[r * 4 + 1], vz = view_mat[r * 4 + 2];
    const double len2 = vx * vx + vy * vy + vz * vz;
    if (!(len2 > 0.98 && len2 < 1.02)) return false;
  }

  // Transpose column-vector P into NVIDIA row-major row-vector ViewToClip (v_clip = v_view * M).
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) out_view_to_clip[r * 4 + c] = static_cast<float>(p[c][r]);

  // Floating-origin-continuous camera position (stableCam = camPos - origin_accum) so ER's 8/16/32/256 m
  // world snaps do not appear as camera teleports to DLSS-RR's temporal virtual reflection reprojection.
  const double ox = origin_accum != nullptr && std::isfinite(origin_accum[0]) ? static_cast<double>(origin_accum[0]) : 0.0;
  const double oy = origin_accum != nullptr && std::isfinite(origin_accum[1]) ? static_cast<double>(origin_accum[1]) : 0.0;
  const double oz = origin_accum != nullptr && std::isfinite(origin_accum[2]) ? static_cast<double>(origin_accum[2]) : 0.0;
  const double cx = static_cast<double>(cam_mat[3]) - ox;
  const double cy = static_cast<double>(cam_mat[7]) - oy;
  const double cz = static_cast<double>(cam_mat[11]) - oz;

  // Row-major row-vector WorldToView (v_view = [P_stable, 1] * M): upper 3x3 = R_view^T, row 3 = -R_view * stableCam.
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) out_world_to_view[r * 4 + c] = view_mat[c * 4 + r];
    out_world_to_view[r * 4 + 3] = 0.0f;
  }
  for (int c = 0; c < 3; ++c) {
    out_world_to_view[12 + c] =
        static_cast<float>(-(cx * static_cast<double>(view_mat[c * 4 + 0]) +
                             cy * static_cast<double>(view_mat[c * 4 + 1]) +
                             cz * static_cast<double>(view_mat[c * 4 + 2])));
  }
  out_world_to_view[15] = 1.0f;

  for (int i = 0; i < 16; ++i)
    if (!std::isfinite(out_world_to_view[i]) || !std::isfinite(out_view_to_clip[i])) return false;
  return true;
}

bool Dlss::Init(ID3D12Device* device, const std::wstring& dll_dir, const std::wstring& log_dir) {
  device_ = device;
  const wchar_t* paths[] = {dll_dir.c_str()};
  NVSDK_NGX_FeatureCommonInfo info = {};
  info.PathListInfo.Path = paths;
  info.PathListInfo.Length = 1;
  info.LoggingInfo.LoggingCallback = OnNgxLog;
  info.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_ON;

  NVSDK_NGX_Result result = NVSDK_NGX_D3D12_Init_with_ProjectID(kProjectId, NVSDK_NGX_ENGINE_TYPE_CUSTOM, "1.0",
                                                                log_dir.c_str(), device, &info);
  if (NVSDK_NGX_FAILED(result)) {
    status_ = "NGX init failed " + Hex(result);
    return false;
  }
  initialized_ = true;
  reshade::log::message(reshade::log::level::info, "[ERDLSS] NGX started; reading DLSS's capabilities ...");

  NVSDK_NGX_Parameter* caps = nullptr;
  result = NVSDK_NGX_D3D12_GetCapabilityParameters(&caps);
  if (NVSDK_NGX_FAILED(result) || caps == nullptr) {
    status_ = "NGX capability query failed " + Hex(result);
    return false;
  }
  int dlss_available = 0, needs_driver = 0, rr_available = 0;
  NVSDK_NGX_Parameter_GetI(caps, NVSDK_NGX_Parameter_SuperSampling_Available, &dlss_available);
  NVSDK_NGX_Parameter_GetI(caps, NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver, &needs_driver);
  NVSDK_NGX_Parameter_GetI(caps, NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &rr_available);
  rr_available_ = rr_available != 0;
  NVSDK_NGX_D3D12_DestroyParameters(caps);
  if (needs_driver) {
    status_ = "DLSS needs a newer NVIDIA driver";
    return false;
  }
  if (!dlss_available) {
    status_ = "DLSS is not available on this GPU (or nvngx_dlss.dll was not found)";
    return false;
  }

  result = NVSDK_NGX_D3D12_AllocateParameters(&params_);
  if (NVSDK_NGX_FAILED(result)) {
    status_ = "NGX parameter allocation failed " + Hex(result);
    return false;
  }
  available_ = true;
  status_ = "ready";
  return true;
}

void Dlss::Shutdown() {
  ReleaseFeature();
  if (params_ != nullptr) NVSDK_NGX_D3D12_DestroyParameters(params_);
  params_ = nullptr;
  if (initialized_) NVSDK_NGX_D3D12_Shutdown1(device_);
  initialized_ = false;
  available_ = false;
  device_ = nullptr;
  status_ = "shut down";
}

bool Dlss::Create(ID3D12GraphicsCommandList* cmd, uint32_t width, uint32_t height, uint32_t render_width,
                  uint32_t render_height, float scale, int preset, bool hdr, bool auto_exposure,
                  bool ray_reconstruction) {
  if (!available_ || (ray_reconstruction && !rr_available_)) return false;
  ReleaseFeature();
  for (const Mode& m : kModes) NVSDK_NGX_Parameter_SetUI(params_, m.preset_hint, static_cast<unsigned>(preset));
  // Ray Reconstruction's presets (0 default, 4 D, 5 E, 6 F) have their own hints.
  static const char* const kRrHints[] = {
      NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA,
      NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality,
      NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced,
      NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance,
      NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance};
  if (ray_reconstruction)
    for (const char* hint : kRrHints) NVSDK_NGX_Parameter_SetUI(params_, hint, static_cast<unsigned>(preset));

  // The smallest render size the mode accepts; the feature is created for the size the game renders at, not the
  // mode's largest (that would make presets L and M cost a full-size input).
  const Mode& mode = PickMode(scale);
  uint32_t optimal_w = 0, optimal_h = 0, max_w = 0, max_h = 0, min_w = 0, min_h = 0;
  float sharpness = 0;
  NVSDK_NGX_Parameter* caps = nullptr;
  if (NVSDK_NGX_SUCCEED(NVSDK_NGX_D3D12_GetCapabilityParameters(&caps)) && caps != nullptr) {
    if (NVSDK_NGX_FAILED(NGX_DLSS_GET_OPTIMAL_SETTINGS(caps, width, height, mode.value, &optimal_w, &optimal_h,
                                                       &max_w, &max_h, &min_w, &min_h, &sharpness)))
      max_w = 0;
    NVSDK_NGX_D3D12_DestroyParameters(caps);
  }
  if (max_w == 0 || max_h == 0 || min_w > max_w || min_h > max_h) min_w = min_h = 1;  // no usable answer
  max_w = (std::clamp)(render_width, (std::min)(min_w, width), width);
  max_h = (std::clamp)(render_height, (std::min)(min_h, height), height);
  min_w = (std::min)(min_w, max_w);
  min_h = (std::min)(min_h, max_h);

  // Motion vectors at render resolution without jitter, reverse-Z depth; HDR: linear color.
  int flags = NVSDK_NGX_DLSS_Feature_Flags_MVLowRes | NVSDK_NGX_DLSS_Feature_Flags_DepthInverted;
  if (hdr) flags |= NVSDK_NGX_DLSS_Feature_Flags_IsHDR;
  NVSDK_NGX_Result result;
  if (ray_reconstruction) {
    NVSDK_NGX_DLSSD_Create_Params create = {};
    create.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
    create.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Packed;  // roughness in the normals' alpha
    create.InUseHWDepth = NVSDK_NGX_DLSS_Depth_Type_HW;
    create.InWidth = max_w;
    create.InHeight = max_h;
    create.InTargetWidth = width;
    create.InTargetHeight = height;
    create.InPerfQualityValue = mode.value;
    create.InFeatureCreateFlags = flags;
    result = NGX_D3D12_CREATE_DLSSD_EXT(cmd, 1, 1, &feature_, params_, &create);
  } else {
    NVSDK_NGX_DLSS_Create_Params create = {};
    create.Feature.InWidth = max_w;
    create.Feature.InHeight = max_h;
    create.Feature.InTargetWidth = width;
    create.Feature.InTargetHeight = height;
    create.Feature.InPerfQualityValue = mode.value;
    create.InFeatureCreateFlags = flags;
    if (hdr && auto_exposure) create.InFeatureCreateFlags |= NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;
    result = NGX_D3D12_CREATE_DLSS_EXT(cmd, 1, 1, &feature_, params_, &create);
  }
  if (NVSDK_NGX_FAILED(result)) {
    feature_ = nullptr;
    status_ = "DLSS feature creation failed " + Hex(result);
    return false;
  }
  width_ = width;
  height_ = height;
  scale_ = scale;
  min_width_ = min_w;
  min_height_ = min_h;
  max_width_ = max_w;
  max_height_ = max_h;
  hdr_ = hdr;
  auto_exposure_ = auto_exposure;
  rr_ = ray_reconstruction;
  char text[192];
  std::snprintf(text, sizeof(text), "running %s%s (preset %d), render %ux%u to %ux%u, output %ux%u (%s)",
                ray_reconstruction ? "Ray Reconstruction " : "", mode.name, preset, min_w, min_h, max_w, max_h, width,
                height,
                ray_reconstruction ? "no exposure"
                : !hdr             ? "after tonemapping"
                : auto_exposure    ? "auto-exposure"
                                   : "game exposure");
  status_ = text;
  return true;
}

void Dlss::ReleaseFeature() {
  if (feature_ != nullptr) NVSDK_NGX_D3D12_ReleaseFeature(feature_);
  feature_ = nullptr;
  rr_ = false;
  width_ = height_ = 0;
  min_width_ = min_height_ = max_width_ = max_height_ = 0;
}

bool Dlss::Evaluate(ID3D12GraphicsCommandList* cmd, const DlssInputs& in) {
  if (feature_ == nullptr) return false;
  if (rr_) {
    if (in.normal_roughness == nullptr || in.diffuse_albedo == nullptr || in.specular_albedo == nullptr) return false;
    NVSDK_NGX_D3D12_DLSSD_Eval_Params eval = {};
    eval.pInColor = in.color;
    eval.pInOutput = in.output;
    eval.pInDepth = in.depth;
    eval.pInMotionVectors = in.motion;
    eval.pInDiffuseAlbedo = in.diffuse_albedo;
    eval.pInSpecularAlbedo = in.specular_albedo;
    eval.pInNormals = in.normal_roughness;
    eval.pInRoughness = in.normal_roughness;  // packed: read from the normals' alpha
    eval.pInSpecularHitDistance = in.specular_hit_distance;
    if (in.has_camera_matrices) {
      std::memcpy(world_to_view_, in.world_to_view, sizeof(world_to_view_));
      std::memcpy(view_to_clip_, in.view_to_clip, sizeof(view_to_clip_));
      eval.pInWorldToViewMatrix = world_to_view_;
      eval.pInViewToClipMatrix = view_to_clip_;
    }
    eval.InJitterOffsetX = in.jitter_x;
    eval.InJitterOffsetY = in.jitter_y;
    eval.InRenderSubrectDimensions = {in.width, in.height};
    eval.InReset = in.reset ? 1 : 0;
    eval.InMVScaleX = in.mv_scale_x;
    eval.InMVScaleY = in.mv_scale_y;
    eval.InFrameTimeDeltaInMsec = in.frame_time_ms;
    const NVSDK_NGX_Result result = NGX_D3D12_EVALUATE_DLSSD_EXT(cmd, feature_, params_, &eval);
    if (NVSDK_NGX_FAILED(result)) {
      status_ = "Ray Reconstruction evaluation failed " + Hex(result);
      return false;
    }
    return true;
  }
  NVSDK_NGX_D3D12_DLSS_Eval_Params eval = {};
  eval.Feature.pInColor = in.color;
  eval.Feature.pInOutput = in.output;
  eval.pInDepth = in.depth;
  eval.pInMotionVectors = in.motion;
  eval.InJitterOffsetX = in.jitter_x;
  eval.InJitterOffsetY = in.jitter_y;
  eval.InRenderSubrectDimensions = {in.width, in.height};
  eval.InReset = in.reset ? 1 : 0;
  eval.InMVScaleX = in.mv_scale_x;
  eval.InMVScaleY = in.mv_scale_y;
  eval.pInExposureTexture = in.exposure;
  eval.pInBiasCurrentColorMask = in.bias_mask;
  eval.InPreExposure = 1.0f;
  eval.InExposureScale = 1.0f;
  eval.InFrameTimeDeltaInMsec = in.frame_time_ms;
  const NVSDK_NGX_Result result = NGX_D3D12_EVALUATE_DLSS_EXT(cmd, feature_, params_, &eval);
  if (NVSDK_NGX_FAILED(result)) {
    status_ = "DLSS evaluation failed " + Hex(result);
    return false;
  }
  return true;
}

}  // namespace erdlss
