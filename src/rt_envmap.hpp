// Directional Environment Radiance capture & mip/calibration pipeline.
// Captures Elden Ring's active camera-containing GXEnvMapRegion cubemap(s) into an owned 128x128x6
// R16G16B16A16_FLOAT TextureCube (5 mips) with exact time-of-day lerp, SC_EnvColorConvert, g_envMapColorScale,
// and smoothstep region cross-fading. Zero resource-state transitions on ER's textures.
// Zero GPU cost when disabled.
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>

namespace erdlss {

struct RtEnvRegionInputs {
  ID3D12Resource* cube0 = nullptr;  // t25 g_IBLTexture (TextureCube: 6 array slices)
  ID3D12Resource* cube1 = nullptr;  // optional t26 g_IBLTexture2 for 2-cube [Lerp] draws
  float env_conv[12] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
  float interp_ratio = 0.0f;       // g_envMapInterpRatio (0..1)
  float color_scale = 1.0f;        // g_envMapColorScale in scene units, shared across camera exposures
  float blend_alpha = 1.0f;        // ER smoothstep region alpha at SC_CameraPos (0..1)
  float sh_lum[4] = {};            // time-lerped g_ivShLuminance (w <= 0 => diffScale = 1.0)
  uint64_t frame = 0;
};

struct RtEnvMapView {
  ID3D12Resource* env_cube = nullptr;   // 128x128x6 R16G16B16A16_FLOAT (5 mips, ALL_SHADER_RESOURCE)
  ID3D12Resource* env_calib = nullptr;  // 32-byte ByteAddressBuffer (offset 0 = float diffScale)
  uint64_t frame = 0;
  bool valid = false;
};

class RtEnvMap {
 public:
  static constexpr uint32_t kFaceSize = 128;
  static constexpr uint32_t kMipCount = 5;  // 128, 64, 32, 16, 8
  static constexpr uint32_t kRingSlots = 256;
  static constexpr uint32_t kDescriptorsPerSlot = 4;  // t0, t1, u0, u1

  bool Init(ID3D12Device* device);
  void Shutdown();
  bool ready() const { return ready_.load(std::memory_order_acquire); }

  // Bakes one camera-containing GXEnvMapRegion draw directly into mip 0 of env_cube_ (PS pass: zero transitions on ER's cubes).
  // First draw on a frame replaces env_cube_; subsequent overlapping regions alpha-blend with blend_alpha.
  // Always leaves env_cube_ in D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE on return.
  bool RecordRegion(ID3D12GraphicsCommandList* cmd, const RtEnvRegionInputs& in);

  // Downsamples mips 1..4 on env_cube_ and updates env_calib_. Leaves all resources in ALL_SHADER_RESOURCE.
  bool Finalize(ID3D12GraphicsCommandList* cmd, uint64_t frame);

  // Returns the finalized view if current (or previous frame when a frame had no EnvMap draws).
  bool TryGetView(uint64_t frame, RtEnvMapView* out) const;

  std::string Status() const;

  std::atomic<uint64_t> region_bakes{0};
  std::atomic<uint32_t> last_frame_regions{0};

 private:
  uint32_t AllocRingSlotLocked();

  mutable std::mutex mutex_;
  ID3D12Device* device_ = nullptr;
  ID3D12RootSignature* bake_rs_ = nullptr;
  ID3D12PipelineState* bake_replace_pso_ = nullptr;
  ID3D12PipelineState* bake_blend_pso_ = nullptr;
  ID3D12RootSignature* final_rs_ = nullptr;
  ID3D12PipelineState* downsample_pso_ = nullptr;
  ID3D12PipelineState* calibrate_pso_ = nullptr;

  ID3D12Resource* env_cube_ = nullptr;  // 128x128x6 5 mips: ER GXEnvMapRegion directional cube
  ID3D12Resource* env_calib_ = nullptr;
  ID3D12DescriptorHeap* rtv_heap_ = nullptr;
  uint32_t rtv_inc_ = 0;
  ID3D12DescriptorHeap* srv_ring_ = nullptr;
  uint32_t srv_inc_ = 0;
  ID3D12Resource* cb_ring_ = nullptr;
  uint8_t* cb_mapped_ = nullptr;
  uint32_t ring_next_ = 0;

  uint64_t baked_frame_ = 0;
  uint32_t baked_regions_this_frame_ = 0;
  uint64_t finalized_frame_ = 0;
  float accum_sh_lum_[4] = {};

  std::atomic<bool> ready_{false};
  std::string init_error_;
};

}  // namespace erdlss
