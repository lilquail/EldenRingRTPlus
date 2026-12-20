// Full-screen RT debug view display pass (draws a chosen texture onto the swap-chain back buffer before the overlay).
// Zero GPU/CPU overhead when off (lazily initialized on first active view).
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace erdlss {

enum class RtDebugView : int {
  kOff = 0,
  kSunRaw = 1,
  kAoRaw = 2,
  kMask = 3,
  kInstances = 4,
  kHitDist = 5,
  kAlpha = 6,
  kMissing = 7,
};

enum class RtDebugChannelMode : uint32_t {
  kRgb = 0,
  kRedGray = 1,
  kAlphaGray = 2,
  kMask = 3,
  kAlphaOverlay = 4,
  kHdrReinhard = 5,
  kGiHitSource = 6,
};

class RtDebugDisplay {
 public:
  bool Init(ID3D12Device* device);
  void Shutdown();
  bool Ready() const { return rs_ != nullptr && srv_heap_ != nullptr && rtv_heap_ != nullptr; }

  // Draws `src` (active sub-region `src_w x src_h`, already in SHADER_RESOURCE state) full screen onto `back_buffer`
  // (in PRESENT state). Transitions `back_buffer` to RENDER_TARGET and leaves it in RENDER_TARGET so the caller can
  // issue the final RENDER_TARGET -> PRESENT barrier through ReShade before flushing its immediate command list.
  bool Draw(ID3D12GraphicsCommandList* cmd, ID3D12Resource* back_buffer, ID3D12Resource* src, DXGI_FORMAT src_fmt,
            uint32_t src_w, uint32_t src_h, uint32_t color_space, RtDebugChannelMode mode, float exposure = 12.0f);

  static const char* ViewName(RtDebugView view);
  static bool ParseView(const std::string& text, RtDebugView* out);
  const std::string& Status() const { return status_; }

 private:
  static constexpr uint32_t kSlots = 8;

  struct PsoKey {
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    bool alpha_blend = false;
  };

  ID3D12PipelineState* GetOrCreatePso(DXGI_FORMAT rtv_format, bool alpha_blend);
  static DXGI_FORMAT TypelessToRtvFormat(DXGI_FORMAT fmt);

  ID3D12Device* device_ = nullptr;
  ID3D12RootSignature* rs_ = nullptr;
  std::vector<std::pair<PsoKey, ID3D12PipelineState*>> psos_;
  ID3D12DescriptorHeap* srv_heap_ = nullptr;
  ID3D12DescriptorHeap* rtv_heap_ = nullptr;
  uint32_t srv_increment_ = 0;
  uint32_t rtv_increment_ = 0;
  uint32_t next_ = 0;
  std::string status_ = "not initialized";
};

}  // namespace erdlss
