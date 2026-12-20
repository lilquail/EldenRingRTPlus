// Small helpers for the add-on's native D3D12 code.
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>
#include <smmintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace erdlss {

// Use streaming loads for aligned blocks of write-combined upload memory.
inline void StreamCopyFromWc(void* dst, const void* src, size_t bytes) {
  auto* d = static_cast<uint8_t*>(dst);
  const auto* s = static_cast<const uint8_t*>(src);
  size_t i = 0;
  const uintptr_t mis = reinterpret_cast<uintptr_t>(s) & 15u;
  if (mis != 0) {
    const size_t lead = (std::min)(bytes, static_cast<size_t>(16u - mis));
    std::memcpy(d, s, lead);
    i += lead;
  }
  while (i + 16u <= bytes) {
    const __m128i v = _mm_stream_load_si128(reinterpret_cast<const __m128i*>(s + i));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i), v);
    i += 16u;
  }
  if (i < bytes) std::memcpy(d + i, s + i, bytes - i);
}

struct VaRange {
  uint64_t start = 0;
  uint64_t end = 0;  // exclusive
};

// Sorted, coalesced non-overlapping VA interval set with O(1) bounding-box reject and O(log N) exact overlap query.
struct VaRangeSet {
  std::vector<VaRange> ranges;
  bool empty() const noexcept { return ranges.empty(); }
  void clear() noexcept { ranges.clear(); }

  auto first_after(uint64_t start) const {
    return std::upper_bound(ranges.begin(), ranges.end(), start,
                            [](uint64_t va, VaRange r) { return va < r.end; });
  }

  bool overlaps(uint64_t start, uint64_t end) const noexcept {
    if (start >= end || empty() || end <= ranges.front().start || start >= ranges.back().end) return false;
    const auto it = first_after(start);
    return it != ranges.end() && it->start < end;
  }

  bool contains(uint64_t start, uint64_t end) const {
    const auto it = first_after(start);
    return it != ranges.end() && it->start <= start && end <= it->end;
  }

  // Subtract only the freed bytes. Adjacent resources can share one merged interval.
  void remove(uint64_t start, uint64_t end) {
    if (start >= end) return;
    auto first = first_after(start);
    auto last = first;
    while (last != ranges.end() && last->start < end) ++last;
    if (first == last) return;
    const auto left = first->start;
    const auto right = (last - 1)->end;
    auto pos = ranges.erase(first, last);
    if (left < start) pos = ranges.insert(pos, VaRange{left, start}) + 1;
    if (end < right) ranges.insert(pos, VaRange{end, right});
  }

  void add(uint64_t start, uint64_t end) {
    if (start >= end) return;
    if (empty() || ranges.back().end < start) {
      ranges.push_back({start, end});
      return;
    }
    auto first = std::lower_bound(ranges.begin(), ranges.end(), start,
                                  [](VaRange r, uint64_t va) { return r.end < va; });
    if (end < first->start) {
      ranges.insert(first, VaRange{start, end});
      return;
    }
    auto next = first + 1;
    while (next != ranges.end() && next->start <= end) ++next;
    first->start = (std::min)(start, first->start);
    first->end = (std::max)(end, (next - 1)->end);
    if (next != first + 1) ranges.erase(first + 1, next);
  }

  void merge_from(const VaRangeSet& other) {
    for (const VaRange& r : other.ranges) add(r.start, r.end);
  }
};

// A root parameter of the game's layout in D3D12 terms (tables, root constants or root descriptors).
struct RootParam {
  D3D12_ROOT_PARAMETER_TYPE type = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  D3D12_SHADER_VISIBILITY visibility = D3D12_SHADER_VISIBILITY_ALL;
  std::vector<D3D12_DESCRIPTOR_RANGE> ranges;  // tables
  uint32_t reg = 0, space = 0, count = 0;      // root constants (count = 32-bit values) and root descriptors
};

template <typename T>
void Release(T*& p) {
  if (p != nullptr) p->Release();
  p = nullptr;
}

inline uint32_t AlignUp32(uint32_t v, uint32_t a) { return (v + a - 1u) & ~(a - 1u); }
inline uint64_t AlignUp64(uint64_t v, uint64_t a) { return (v + a - 1ull) & ~(a - 1ull); }
inline uint64_t AlignUp256(uint64_t v) { return (v + 255ull) & ~255ull; }
inline uint64_t AlignUp64K(uint64_t v) { return (v + 65535ull) & ~65535ull; }

inline D3D12_RESOURCE_BARRIER Transition(ID3D12Resource* res, D3D12_RESOURCE_STATES before,
                                         D3D12_RESOURCE_STATES after) {
  D3D12_RESOURCE_BARRIER b = {};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Transition.pResource = res;
  b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  b.Transition.StateBefore = before;
  b.Transition.StateAfter = after;
  return b;
}

inline D3D12_RESOURCE_BARRIER UavBarrier(ID3D12Resource* res) {
  D3D12_RESOURCE_BARRIER b = {};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  b.UAV.pResource = res;
  return b;
}

inline DXGI_FORMAT DepthSrvFormat(DXGI_FORMAT fmt) {
  switch (fmt) {
    case DXGI_FORMAT_R32G8X24_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
    case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
      return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    case DXGI_FORMAT_R32_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT:
    case DXGI_FORMAT_R32_FLOAT:
      return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R24G8_TYPELESS:
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
    case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
      return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    default:
      return DXGI_FORMAT_UNKNOWN;
  }
}

inline DXGI_FORMAT ColorSrvFormat(DXGI_FORMAT fmt) {
  switch (fmt) {
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R16G16_TYPELESS: return DXGI_FORMAT_R16G16_FLOAT;
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R8_TYPELESS: return DXGI_FORMAT_R8_UNORM;
    default: return fmt;
  }
}

inline DXGI_FORMAT SrgbColorSrvFormat(DXGI_FORMAT fmt) {
  switch (fmt) {
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
      return DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_UNORM:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
      return DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
    default:
      return ColorSrvFormat(fmt);
  }
}

inline void WriteTex2DSrv(ID3D12Device* dev, ID3D12Resource* res, DXGI_FORMAT fmt, D3D12_CPU_DESCRIPTOR_HANDLE dst,
                          UINT first_mip = 0, UINT mip_count = 1) {
  D3D12_SHADER_RESOURCE_VIEW_DESC sv = {};
  sv.Format = fmt;
  sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sv.Texture2D.MostDetailedMip = first_mip;
  sv.Texture2D.MipLevels = mip_count;
  dev->CreateShaderResourceView(res, &sv, dst);
}

inline void WriteNullSrv(ID3D12Device* dev, D3D12_CPU_DESCRIPTOR_HANDLE dst,
                         DXGI_FORMAT fmt = DXGI_FORMAT_R16G16B16A16_FLOAT) {
  WriteTex2DSrv(dev, nullptr, fmt, dst);
}

inline void WriteCubeSrv(ID3D12Device* dev, ID3D12Resource* res, DXGI_FORMAT fmt, D3D12_CPU_DESCRIPTOR_HANDLE dst) {
  D3D12_SHADER_RESOURCE_VIEW_DESC sv = {};
  sv.Format = fmt;
  sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
  sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sv.TextureCube.MostDetailedMip = 0;
  sv.TextureCube.MipLevels = (res != nullptr) ? res->GetDesc().MipLevels : 1u;
  dev->CreateShaderResourceView(res, &sv, dst);
}

inline void WriteCubeSrv(ID3D12Device* dev, ID3D12Resource* res, D3D12_CPU_DESCRIPTOR_HANDLE dst) {
  WriteCubeSrv(dev, res, DXGI_FORMAT_R16G16B16A16_FLOAT, dst);
}

inline void WriteTex2DUav(ID3D12Device* dev, ID3D12Resource* res, DXGI_FORMAT fmt, D3D12_CPU_DESCRIPTOR_HANDLE dst) {
  D3D12_UNORDERED_ACCESS_VIEW_DESC uv = {};
  uv.Format = fmt;
  uv.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
  dev->CreateUnorderedAccessView(res, nullptr, &uv, dst);
}

inline void WriteRawBufSrv(ID3D12Device* dev, ID3D12Resource* res, uint32_t num_u32,
                           D3D12_CPU_DESCRIPTOR_HANDLE dst, uint64_t first_u32 = 0) {
  D3D12_SHADER_RESOURCE_VIEW_DESC sv = {};
  sv.Format = DXGI_FORMAT_R32_TYPELESS;
  sv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
  sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sv.Buffer.FirstElement = first_u32;
  sv.Buffer.NumElements = num_u32;
  sv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
  dev->CreateShaderResourceView(res, &sv, dst);
}

inline void WriteRawBufUav(ID3D12Device* dev, ID3D12Resource* res, uint32_t num_u32,
                           D3D12_CPU_DESCRIPTOR_HANDLE dst) {
  D3D12_UNORDERED_ACCESS_VIEW_DESC uv = {};
  uv.Format = DXGI_FORMAT_R32_TYPELESS;
  uv.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
  uv.Buffer.FirstElement = 0;
  uv.Buffer.NumElements = num_u32;
  uv.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
  dev->CreateUnorderedAccessView(res, nullptr, &uv, dst);
}

inline void WriteStructBufSrv(ID3D12Device* dev, ID3D12Resource* res, uint32_t count, uint32_t stride,
                              D3D12_CPU_DESCRIPTOR_HANDLE dst, uint32_t first_element = 0) {
  D3D12_SHADER_RESOURCE_VIEW_DESC sv = {};
  sv.Format = DXGI_FORMAT_UNKNOWN;
  sv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
  sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sv.Buffer.FirstElement = first_element;
  sv.Buffer.NumElements = (std::max)(count, 1u);
  sv.Buffer.StructureByteStride = stride;
  dev->CreateShaderResourceView(res, &sv, dst);
}

inline void WriteTlasSrv(ID3D12Device* dev, D3D12_GPU_VIRTUAL_ADDRESS tlas_va, D3D12_CPU_DESCRIPTOR_HANDLE dst) {
  D3D12_SHADER_RESOURCE_VIEW_DESC sv = {};
  sv.Format = DXGI_FORMAT_UNKNOWN;
  sv.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
  sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sv.RaytracingAccelerationStructure.Location = tlas_va;
  dev->CreateShaderResourceView(nullptr, &sv, dst);
}

inline D3D12_STATIC_SAMPLER_DESC MakeStaticSampler(uint32_t reg, D3D12_TEXTURE_ADDRESS_MODE mode,
                                                   D3D12_SHADER_VISIBILITY vis) {
  D3D12_STATIC_SAMPLER_DESC s = {};
  s.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
  s.AddressU = mode;
  s.AddressV = mode;
  s.AddressW = mode;
  s.MaxAnisotropy = 1;
  s.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
  s.MaxLOD = D3D12_FLOAT32_MAX;
  s.ShaderRegister = reg;
  s.RegisterSpace = 0;
  s.ShaderVisibility = vis;
  return s;
}

inline void WriteStructBufUav(ID3D12Device* dev, ID3D12Resource* res, uint32_t count, uint32_t stride,
                              D3D12_CPU_DESCRIPTOR_HANDLE dst) {
  D3D12_UNORDERED_ACCESS_VIEW_DESC uv = {};
  uv.Format = DXGI_FORMAT_UNKNOWN;
  uv.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
  uv.Buffer.FirstElement = 0;
  uv.Buffer.NumElements = (std::max)(count, 1u);
  uv.Buffer.StructureByteStride = stride;
  dev->CreateUnorderedAccessView(res, nullptr, &uv, dst);
}

inline ID3D12Resource* CreateBuffer(ID3D12Device* device, uint64_t size, D3D12_HEAP_TYPE heap_type,
                                    D3D12_RESOURCE_STATES state,
                                    D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE,
                                    const wchar_t* name = nullptr) {
  D3D12_HEAP_PROPERTIES heap = {};
  heap.Type = heap_type;
  D3D12_RESOURCE_DESC desc = {};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = size;
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  desc.Flags = flags;
  ID3D12Resource* res = nullptr;
  if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                             IID_PPV_ARGS(&res))) ||
      res == nullptr)
    return nullptr;
  if (name != nullptr) res->SetName(name);
  return res;
}

inline ID3D12Resource* CreateTex2D(ID3D12Device* device, uint32_t width, uint32_t height, DXGI_FORMAT format,
                                   D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state,
                                   const wchar_t* name = nullptr) {
  D3D12_HEAP_PROPERTIES heap = {};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC desc = {};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  desc.Width = width;
  desc.Height = height;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.Format = format;
  desc.SampleDesc.Count = 1;
  desc.Flags = flags;
  ID3D12Resource* res = nullptr;
  if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&res))) ||
      res == nullptr)
    return nullptr;
  if (name != nullptr) res->SetName(name);
  return res;
}

// A 2D render target that starts in the RENDER_TARGET state, cleared to zero.
inline ID3D12Resource* CreateRenderTarget(ID3D12Device* device, uint32_t width, uint32_t height, DXGI_FORMAT format) {
  D3D12_HEAP_PROPERTIES heap = {};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC desc = {};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  desc.Width = width;
  desc.Height = height;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.Format = format;
  desc.SampleDesc.Count = 1;
  desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
  D3D12_CLEAR_VALUE clear = {};
  clear.Format = format;
  ID3D12Resource* res = nullptr;
  if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                             &clear, IID_PPV_ARGS(&res))))
    return nullptr;
  return res;
}

inline ID3D12PipelineState* CreateComputePso(ID3D12Device* dev, ID3D12RootSignature* rs, const void* code,
                                             size_t bytes) {
  D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
  pd.pRootSignature = rs;
  pd.CS = {code, bytes};
  ID3D12PipelineState* pso = nullptr;
  if (FAILED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)))) return nullptr;
  return pso;
}

// Inverts a 4x4 row-major projection matrix (inv_proj -> proj) in float64 via Gauss-Jordan elimination.
inline bool InvertProj4x4(const float inv_proj[16], double out_proj[4][4]) {
  double a[4][8];
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) a[r][c] = static_cast<double>(inv_proj[r * 4 + c]);
    for (int c = 0; c < 4; ++c) a[r][c + 4] = (r == c) ? 1.0 : 0.0;
  }
  for (int col = 0; col < 4; ++col) {
    int pivot = col;
    for (int r = col + 1; r < 4; ++r) {
      if (std::fabs(a[r][col]) > std::fabs(a[pivot][col])) pivot = r;
    }
    if (std::fabs(a[pivot][col]) < 1e-12) return false;
    if (pivot != col) {
      for (int k = 0; k < 8; ++k) std::swap(a[pivot][k], a[col][k]);
    }
    const double inv_piv = 1.0 / a[col][col];
    for (int k = 0; k < 8; ++k) a[col][k] *= inv_piv;
    for (int r = 0; r < 4; ++r) {
      if (r == col || a[r][col] == 0.0) continue;
      const double f = a[r][col];
      for (int k = 0; k < 8; ++k) a[r][k] -= f * a[col][k];
    }
  }
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) out_proj[r][c] = a[r][c + 4];
  }
  return true;
}

// Computes camera-relative view-projection VP_rel = P * R_view in ER's VC_MatrixViewProj 4-row-dot layout.
inline void MulProjViewRel(const double proj[4][4], const float view_mat[12], float out_vp[16]) {
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 3; ++c) {
      double s = 0.0;
      for (int k = 0; k < 3; ++k) s += proj[r][k] * static_cast<double>(view_mat[k * 4 + c]);
      out_vp[r * 4 + c] = static_cast<float>(s);
    }
    out_vp[r * 4 + 3] = static_cast<float>(proj[r][3]);
  }
}

inline ID3D12RootSignature* CreateRootSignature(ID3D12Device* device, const D3D12_ROOT_SIGNATURE_DESC& desc) {
  ID3DBlob* blob = nullptr;
  ID3DBlob* error = nullptr;
  ID3D12RootSignature* rs = nullptr;
  if (SUCCEEDED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &blob, &error)))
    device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&rs));
  Release(blob);
  Release(error);
  return rs;
}

inline ID3D12RootSignature* CreateRootSignature11(ID3D12Device* device, const D3D12_ROOT_SIGNATURE_DESC1& desc) {
  D3D12_VERSIONED_ROOT_SIGNATURE_DESC versioned = {};
  versioned.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
  versioned.Desc_1_1 = desc;
  ID3DBlob* blob = nullptr;
  ID3DBlob* error = nullptr;
  ID3D12RootSignature* rs = nullptr;
  if (SUCCEEDED(D3D12SerializeVersionedRootSignature(&versioned, &blob, &error)))
    device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&rs));
  Release(blob);
  Release(error);
  return rs;
}

inline D3D12_DESCRIPTOR_RANGE Range(D3D12_DESCRIPTOR_RANGE_TYPE type, uint32_t count, uint32_t base,
                                    uint32_t offset) {
  return {type, count, base, 0, offset};
}

// Declare before resource locks. Release can re-enter the add-on via ReShade destruction callbacks.
struct DeferredReleaseList {
  std::vector<IUnknown*> items;
  DeferredReleaseList() = default;
  DeferredReleaseList(const DeferredReleaseList&) = delete;
  DeferredReleaseList& operator=(const DeferredReleaseList&) = delete;
  ~DeferredReleaseList() {
    for (IUnknown* p : items) {
      if (p) p->Release();
    }
  }
  template <typename T>
  void Take(T*& p) {
    if (p) items.push_back(std::exchange(p, nullptr));
  }
};

// Frame-delayed COM release queue (keeps replaced GPU resources alive until in-flight frames finish).
class DeferredRetireQueue {
 public:
  void Push(uint64_t frame, IUnknown* obj) {
    if (obj != nullptr) items_.emplace_back(frame, obj);
  }

  void Collect(uint64_t frame, uint64_t delay_frames) {
    size_t write = 0;
    for (size_t i = 0; i < items_.size(); ++i) {
      if (frame >= items_[i].first + delay_frames) {
        items_[i].second->Release();
      } else {
        items_[write++] = items_[i];
      }
    }
    items_.resize(write);
  }

  // Moves expired items into `out` so the caller can call Release() after dropping a mutex.
  void CollectInto(uint64_t frame, uint64_t delay_frames, std::vector<IUnknown*>* out) {
    size_t write = 0;
    for (size_t i = 0; i < items_.size(); ++i) {
      if (frame >= items_[i].first + delay_frames) {
        out->push_back(items_[i].second);
      } else {
        items_[write++] = items_[i];
      }
    }
    items_.resize(write);
  }

  void Clear() {
    for (auto& [f, obj] : items_) Release(obj);
    items_.clear();
  }

  void DrainInto(std::vector<IUnknown*>* out) {
    for (auto& [f, obj] : items_) {
      if (obj != nullptr) out->push_back(obj);
    }
    items_.clear();
  }

 private:
  std::vector<std::pair<uint64_t, IUnknown*>> items_;
};

// Checks SM 6.6 + Int64 + Native 16-bit + 64-bit descriptor-heap atomics (required by SM 6.6 RT caches & passes).
inline bool CheckSm66ComputeSupport(ID3D12Device* device, std::string* reason = nullptr) {
  if (device == nullptr) {
    if (reason != nullptr) *reason = "null D3D12 device";
    return false;
  }
  D3D12_FEATURE_DATA_SHADER_MODEL sm = {};
  sm.HighestShaderModel = D3D_SHADER_MODEL_6_6;
  if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) ||
      sm.HighestShaderModel < D3D_SHADER_MODEL_6_6) {
    if (reason != nullptr) *reason = "Shader Model 6.6 unsupported";
    return false;
  }
  D3D12_FEATURE_DATA_D3D12_OPTIONS1 opts1 = {};
  if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &opts1, sizeof(opts1))) ||
      !opts1.Int64ShaderOps) {
    if (reason != nullptr) *reason = "Int64ShaderOps unsupported";
    return false;
  }
  D3D12_FEATURE_DATA_D3D12_OPTIONS4 opts4 = {};
  if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &opts4, sizeof(opts4))) ||
      !opts4.Native16BitShaderOpsSupported) {
    if (reason != nullptr) *reason = "Native16BitShaderOps unsupported";
    return false;
  }
  D3D12_FEATURE_DATA_D3D12_OPTIONS11 opts11 = {};
  if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS11, &opts11, sizeof(opts11))) ||
      !opts11.AtomicInt64OnDescriptorHeapResourceSupported) {
    if (reason != nullptr) *reason = "AtomicInt64OnDescriptorHeapResource unsupported";
    return false;
  }
  return true;
}

}  // namespace erdlss
