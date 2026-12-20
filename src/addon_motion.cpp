// Wind (grass/SpeedTree) and skinned NPC motion-vector pipeline & draw hooks.
// SPDX-License-Identifier: MIT

#include "addon_state.hpp"

#include <algorithm>
#include <cstdio>

namespace erdlss::addon {

void SetWindError(const std::string& error) {
  ++g_wind_errors;
  if (g_wind_error.empty()) {
    g_wind_error = error;
    Log(reshade::log::level::warning, "Wind motion: " + error);
  }
}

D3D12_SHADER_VISIBILITY ToVisibility(shader_stage stage) {
  switch (stage) {
    case shader_stage::vertex: return D3D12_SHADER_VISIBILITY_VERTEX;
    case shader_stage::hull: return D3D12_SHADER_VISIBILITY_HULL;
    case shader_stage::domain: return D3D12_SHADER_VISIBILITY_DOMAIN;
    case shader_stage::geometry: return D3D12_SHADER_VISIBILITY_GEOMETRY;
    case shader_stage::pixel: return D3D12_SHADER_VISIBILITY_PIXEL;
    default: return D3D12_SHADER_VISIBILITY_ALL;
  }
}

// The game's root layout in D3D12 terms. Only descriptor tables are supported: the state tracking can restore them
// after the stream passes switch root signatures, but not root constants or root descriptors.
bool ToRootParams(const std::vector<erdlss::Descriptors::ParamInfo>& params,
                  std::vector<erdlss::WindMotion::RootParam>* out) {
  for (const erdlss::Descriptors::ParamInfo& param : params) {
    if ((param.type != pipeline_layout_param_type::descriptor_table &&
         param.type != pipeline_layout_param_type::descriptor_table_with_flags) ||
        param.ranges.empty())
      return false;
    erdlss::WindMotion::RootParam root;
    root.visibility = ToVisibility(param.ranges[0].visibility);
    for (const descriptor_range& r : param.ranges) {
      D3D12_DESCRIPTOR_RANGE_TYPE type;
      switch (r.type) {
        case descriptor_type::sampler: type = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER; break;
        case descriptor_type::constant_buffer: type = D3D12_DESCRIPTOR_RANGE_TYPE_CBV; break;
        case descriptor_type::shader_resource_view:
        case descriptor_type::buffer_shader_resource_view:
        case descriptor_type::acceleration_structure: type = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; break;
        case descriptor_type::unordered_access_view:
        case descriptor_type::buffer_unordered_access_view: type = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; break;
        default: return false;
      }
      root.ranges.push_back({type, r.count, r.dx_register_index, r.dx_register_space, r.binding});
    }
    out->push_back(std::move(root));
  }
  return true;
}

// The game's pipeline in D3D12 terms (ReShade's enums are Vulkan-ordered). `input_layout` receives the elements the
// description points to.
D3D12_GRAPHICS_PIPELINE_STATE_DESC ToPipelineDesc(const WindSource& source,
                                                  std::vector<D3D12_INPUT_ELEMENT_DESC>* input_layout) {
  static const D3D12_BLEND kBlend[] = {
      D3D12_BLEND_ZERO,           D3D12_BLEND_ONE,           D3D12_BLEND_SRC_COLOR,      D3D12_BLEND_INV_SRC_COLOR,
      D3D12_BLEND_DEST_COLOR,     D3D12_BLEND_INV_DEST_COLOR, D3D12_BLEND_SRC_ALPHA,     D3D12_BLEND_INV_SRC_ALPHA,
      D3D12_BLEND_DEST_ALPHA,     D3D12_BLEND_INV_DEST_ALPHA, D3D12_BLEND_BLEND_FACTOR,  D3D12_BLEND_INV_BLEND_FACTOR,
      D3D12_BLEND_BLEND_FACTOR,   D3D12_BLEND_INV_BLEND_FACTOR, D3D12_BLEND_SRC_ALPHA_SAT, D3D12_BLEND_SRC1_COLOR,
      D3D12_BLEND_INV_SRC1_COLOR, D3D12_BLEND_SRC1_ALPHA,    D3D12_BLEND_INV_SRC1_ALPHA,
  };
  static const D3D12_LOGIC_OP kLogic[] = {
      D3D12_LOGIC_OP_CLEAR,  D3D12_LOGIC_OP_AND,   D3D12_LOGIC_OP_AND_REVERSE,   D3D12_LOGIC_OP_COPY,
      D3D12_LOGIC_OP_AND_INVERTED, D3D12_LOGIC_OP_NOOP, D3D12_LOGIC_OP_XOR,     D3D12_LOGIC_OP_OR,
      D3D12_LOGIC_OP_NOR,    D3D12_LOGIC_OP_EQUIV, D3D12_LOGIC_OP_INVERT,        D3D12_LOGIC_OP_OR_REVERSE,
      D3D12_LOGIC_OP_COPY_INVERTED, D3D12_LOGIC_OP_OR_INVERTED, D3D12_LOGIC_OP_NAND, D3D12_LOGIC_OP_SET,
  };
  auto blend = [](blend_factor f) { return kBlend[std::min<uint32_t>(static_cast<uint32_t>(f), 18)]; };
  auto op = [](auto value) { return static_cast<uint32_t>(value) + 1; };  // blend, compare and stencil ops

  input_layout->resize(source.elements.size());
  for (size_t i = 0; i < source.elements.size(); ++i) {
    const input_element& e = source.elements[i];
    (*input_layout)[i] = {source.semantics[i].c_str(), e.semantic_index, static_cast<DXGI_FORMAT>(e.format),
                          e.buffer_binding, e.offset,
                          e.instance_step_rate != 0 ? D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA
                                                    : D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                          e.instance_step_rate};
  }
  D3D12_GRAPHICS_PIPELINE_STATE_DESC d = {};
  d.VS = {source.vs.data(), source.vs.size()};
  if (!source.ps.empty() && !source.other_stages && source.topology == primitive_topology::triangle_list)
    d.PS = {source.ps.data(), source.ps.size()};
  const blend_desc& b = source.blend;
  d.BlendState.AlphaToCoverageEnable = b.alpha_to_coverage_enable;
  d.BlendState.IndependentBlendEnable = TRUE;
  for (int i = 0; i < 8; ++i) {
    D3D12_RENDER_TARGET_BLEND_DESC& rt = d.BlendState.RenderTarget[i];
    rt.BlendEnable = b.blend_enable[i];
    rt.LogicOpEnable = b.logic_op_enable[i];
    rt.SrcBlend = blend(b.source_color_blend_factor[i]);
    rt.DestBlend = blend(b.dest_color_blend_factor[i]);
    rt.BlendOp = static_cast<D3D12_BLEND_OP>(op(b.color_blend_op[i]));
    rt.SrcBlendAlpha = blend(b.source_alpha_blend_factor[i]);
    rt.DestBlendAlpha = blend(b.dest_alpha_blend_factor[i]);
    rt.BlendOpAlpha = static_cast<D3D12_BLEND_OP>(op(b.alpha_blend_op[i]));
    rt.LogicOp = kLogic[std::min<uint32_t>(static_cast<uint32_t>(b.logic_op[i]), 15)];
    rt.RenderTargetWriteMask = b.render_target_write_mask[i];
  }
  d.SampleMask = source.sample_mask;
  const rasterizer_desc& r = source.rasterizer;
  d.RasterizerState.FillMode = r.fill_mode == fill_mode::wireframe ? D3D12_FILL_MODE_WIREFRAME : D3D12_FILL_MODE_SOLID;
  d.RasterizerState.CullMode = r.cull_mode == cull_mode::front  ? D3D12_CULL_MODE_FRONT
                               : r.cull_mode == cull_mode::back ? D3D12_CULL_MODE_BACK
                                                                : D3D12_CULL_MODE_NONE;
  d.RasterizerState.FrontCounterClockwise = r.front_counter_clockwise;
  d.RasterizerState.DepthBias = static_cast<INT>(r.depth_bias);
  d.RasterizerState.DepthBiasClamp = r.depth_bias_clamp;
  d.RasterizerState.SlopeScaledDepthBias = r.slope_scaled_depth_bias;
  d.RasterizerState.DepthClipEnable = r.depth_clip_enable;
  d.RasterizerState.MultisampleEnable = r.multisample_enable;
  d.RasterizerState.AntialiasedLineEnable = r.antialiased_line_enable;
  d.RasterizerState.ConservativeRaster = r.conservative_rasterization != 0 ? D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON
                                                                           : D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF;
  const depth_stencil_desc& ds = source.depth_stencil;
  d.DepthStencilState.DepthEnable = ds.depth_enable;
  d.DepthStencilState.DepthWriteMask = ds.depth_write_mask ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
  d.DepthStencilState.DepthFunc = static_cast<D3D12_COMPARISON_FUNC>(op(ds.depth_func));
  d.DepthStencilState.StencilEnable = ds.stencil_enable;
  d.DepthStencilState.StencilReadMask = ds.front_stencil_read_mask;
  d.DepthStencilState.StencilWriteMask = ds.front_stencil_write_mask;
  d.DepthStencilState.FrontFace = {static_cast<D3D12_STENCIL_OP>(op(ds.front_stencil_fail_op)),
                                   static_cast<D3D12_STENCIL_OP>(op(ds.front_stencil_depth_fail_op)),
                                   static_cast<D3D12_STENCIL_OP>(op(ds.front_stencil_pass_op)),
                                   static_cast<D3D12_COMPARISON_FUNC>(op(ds.front_stencil_func))};
  d.DepthStencilState.BackFace = {static_cast<D3D12_STENCIL_OP>(op(ds.back_stencil_fail_op)),
                                  static_cast<D3D12_STENCIL_OP>(op(ds.back_stencil_depth_fail_op)),
                                  static_cast<D3D12_STENCIL_OP>(op(ds.back_stencil_pass_op)),
                                  static_cast<D3D12_COMPARISON_FUNC>(op(ds.back_stencil_func))};
  d.InputLayout = {input_layout->data(), static_cast<UINT>(input_layout->size())};
  d.IBStripCutValue = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED;
  d.PrimitiveTopologyType = source.topology == primitive_topology::point_list ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT
                            : source.topology == primitive_topology::line_list ||
                                    source.topology == primitive_topology::line_strip
                                ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE
                                : D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  d.NumRenderTargets = static_cast<UINT>(std::min<size_t>(source.render_targets.size(), 8));
  for (UINT i = 0; i < d.NumRenderTargets; ++i) d.RTVFormats[i] = static_cast<DXGI_FORMAT>(source.render_targets[i]);
  d.DSVFormat = static_cast<DXGI_FORMAT>(source.depth_format);
  d.SampleDesc.Count = std::max<uint32_t>(1, source.sample_count);
  return d;
}

// The ported shader variant for a material's pipeline, if it gets one. Every grass-family G-buffer draw that writes
// depth gets the velocity pass: the depth prepasses of Grass2 and Vesitation and the standalone draws (Vesitation's
// usual draw, LOD1). Their shading draws after a prepass test depth for equality without writing it and are skipped
// (the batch was handled at its prepass). The alpha tests of all of these are ported.
bool PortVariant(const WindSource& source, erdlss::WindPort::Variant* variant) {
  if (!source.depth_stencil.depth_enable || !source.depth_stencil.depth_write_mask) return false;
  if (source.name.rfind("M[AMSN_V]_Grass2_Gbuf@", 0) == 0) {
    *variant = erdlss::WindPort::Variant::kGrass2;
    return true;
  }
  if (source.name.rfind("M[AMSN_V]_Vesitation_Gbuf@", 0) == 0) {
    *variant = erdlss::WindPort::Variant::kVesitation;
    return true;
  }
  if (source.name.rfind("M[AMSN_V]_Grass2_LOD1_Gbuf@", 0) == 0) {
    *variant = erdlss::WindPort::Variant::kGrass2Lod1;
    return true;
  }
  return false;
}

// True for the depth prepass of a Grass2 or Vesitation batch (pixel shader M[AMSN_V]_*_GBufDpt): the pipelines whose
// pixel shader the prepass replacement swaps.
bool IsPrepass(const WindSource& source, erdlss::WindPort::Variant variant) {
  if (variant == erdlss::WindPort::Variant::kGrass2Lod1 || source.ps.empty()) return false;
  const std::string_view code(reinterpret_cast<const char*>(source.ps.data()), source.ps.size());
  return code.find("_GBufDpt") != std::string_view::npos;
}

// Builds the ported velocity pipeline of a remembered pipeline, and for a depth prepass its replacement.
// Safe to call without g_wind_mutex held (records any error string into `out_err`).
void AddPortPipeline(uint64_t pipeline, const WindSource& source, std::string* out_err = nullptr) {
  auto report_err = [&](const std::string& msg) {
    if (out_err != nullptr) {
      if (out_err->empty()) *out_err = msg;
    } else {
      SetWindError(msg);
    }
  };
  erdlss::WindPort::Variant variant;
  if (!PortVariant(source, &variant)) return;
  std::vector<D3D12_INPUT_ELEMENT_DESC> input_layout;
  const D3D12_GRAPHICS_PIPELINE_STATE_DESC desc = ToPipelineDesc(source, &input_layout);
  if (!g_wind_port.AddPipeline(pipeline, source.name, variant,
                               reinterpret_cast<ID3D12RootSignature*>(source.layout.handle), desc))
    report_err(g_wind_port.status());
  else
    g_pipeline_meta_gen.fetch_add(1, std::memory_order_acq_rel);
  if (!IsPrepass(source, variant)) return;
  auto* const descriptors = g_device != nullptr ? g_device->get_private_data<erdlss::Descriptors>() : nullptr;
  std::vector<erdlss::RootParam> layout;
  if (descriptors == nullptr || !ToRootParams(descriptors->Params(source.layout), &layout)) {
    report_err("unsupported root layout for the prepass of " + source.name);
    return;
  }
  if (!g_wind_port.AddReplacement(pipeline, source.name, variant, source.layout.handle, layout, desc))
    report_err(g_wind_port.status());
  else
    g_pipeline_meta_gen.fetch_add(1, std::memory_order_acq_rel);
}

// A pipeline of the forward pass that writes no depth: a shading pass over its prepass, or an effect mesh drawn
// see-through without one (S[AMSN]_di_*). Neither gets stream copies: the prepass already streams the shading pass's
// triangles, and an effect's motion would move the background seen through it with the character.
bool ForwardWithoutDepth(const WindSource& source) {
  return IsForwardSkinMaterial(source.name) &&
         !(source.depth_stencil.depth_enable && source.depth_stencil.depth_write_mask);
}

// Builds the stream-output copies of a remembered pipeline. Safe to call without g_wind_mutex held.
void AddWindPipeline(uint64_t pipeline, const WindSource& source, std::string* out_err = nullptr) {
  auto report_err = [&](const std::string& msg) {
    if (out_err != nullptr) {
      if (out_err->empty()) *out_err = msg;
    } else {
      SetWindError(msg);
    }
  };
  // The vertex-only copies drop hull, domain and geometry stages and assume triangle lists, which the game's draw
  // must match; characters drawn otherwise keep the game's draw (vegetation never is).
  if (IsSkinMaterial(source.name) &&
      (source.other_stages || source.topology != primitive_topology::triangle_list))
    return;
  if (ForwardWithoutDepth(source)) return;
  auto* const descriptors = g_device != nullptr ? g_device->get_private_data<erdlss::Descriptors>() : nullptr;
  std::vector<erdlss::WindMotion::RootParam> layout;
  if (descriptors == nullptr || !ToRootParams(descriptors->Params(source.layout), &layout)) {
    report_err("unsupported root layout for " + source.name);
    return;
  }
  std::vector<D3D12_INPUT_ELEMENT_DESC> input_layout;
  D3D12_GRAPHICS_PIPELINE_STATE_DESC desc = ToPipelineDesc(source, &input_layout);
  // A forward prepass is the visible surface where its depth is the scene's, as in the G-buffer, and keeps the game's
  // draw: vertex-only copies.
  if (IsForwardSkinMaterial(source.name)) desc.PS = {};
  if (!g_wind.AddPipeline(pipeline, source.name, source.layout.handle, layout, desc, IsSkinMaterial(source.name)))
    report_err(g_wind.status());
  else
    g_pipeline_meta_gen.fetch_add(1, std::memory_order_acq_rel);
}

void RememberWindPipeline(device* dev, pipeline_layout layout, uint32_t count, const pipeline_subobject* subobjects,
                          pipeline p, const shader_desc* vs, const std::string& name) {
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (descriptors == nullptr || !descriptors->HasMaterialVertexTables(layout)) {
    std::lock_guard lock(g_wind_mutex);
    SetWindError("unexpected root layout for " + name);
    return;
  }
  WindSource source;
  source.name = name;
  source.layout = layout;
  source.vs.assign(static_cast<const uint8_t*>(vs->code), static_cast<const uint8_t*>(vs->code) + vs->code_size);
  for (uint32_t i = 0; i < count; ++i) {
    const pipeline_subobject& sub = subobjects[i];
    if (sub.count == 0 || sub.data == nullptr) continue;
    switch (sub.type) {
      case pipeline_subobject_type::pixel_shader: {
        const auto* ps = static_cast<const shader_desc*>(sub.data);
        const auto* code = static_cast<const uint8_t*>(ps->code);
        if (code != nullptr) source.ps.assign(code, code + ps->code_size);
        break;
      }
      case pipeline_subobject_type::hull_shader:
      case pipeline_subobject_type::domain_shader:
      case pipeline_subobject_type::geometry_shader:
        if (static_cast<const shader_desc*>(sub.data)->code != nullptr) source.other_stages = true;
        break;
      case pipeline_subobject_type::input_layout: {
        const auto* elements = static_cast<const input_element*>(sub.data);
        for (uint32_t k = 0; k < sub.count; ++k) {
          source.semantics.emplace_back(elements[k].semantic != nullptr ? elements[k].semantic : "");
          source.elements.push_back(elements[k]);
        }
        break;
      }
      case pipeline_subobject_type::blend_state: source.blend = *static_cast<const blend_desc*>(sub.data); break;
      case pipeline_subobject_type::rasterizer_state:
        source.rasterizer = *static_cast<const rasterizer_desc*>(sub.data);
        break;
      case pipeline_subobject_type::depth_stencil_state:
        source.depth_stencil = *static_cast<const depth_stencil_desc*>(sub.data);
        break;
      case pipeline_subobject_type::primitive_topology:
        source.topology = *static_cast<const primitive_topology*>(sub.data);
        break;
      case pipeline_subobject_type::render_target_formats: {
        const auto* formats = static_cast<const format*>(sub.data);
        source.render_targets.assign(formats, formats + sub.count);
        break;
      }
      case pipeline_subobject_type::depth_stencil_format:
        source.depth_format = *static_cast<const format*>(sub.data);
        break;
      case pipeline_subobject_type::sample_mask: source.sample_mask = *static_cast<const uint32_t*>(sub.data); break;
      case pipeline_subobject_type::sample_count: source.sample_count = *static_cast<const uint32_t*>(sub.data); break;
      default: break;
    }
  }
  bool need_wind = false;
  bool need_port = false;
  WindSource build_copy;
  {
    std::lock_guard lock(g_wind_mutex);
    // One log line per material: how its G-buffer pass tests depth (a depth prepass shows as no depth writes); for the
    // forward pass's, one for the prepass and one for the shading pass.
    static std::vector<std::string> logged;
    const std::string material = name.substr(0, name.find('@'));
    const std::string log_key = material + (ForwardWithoutDepth(source) ? " without depth writes" : "");
    if (std::find(logged.begin(), logged.end(), log_key) == logged.end()) {
      logged.push_back(log_key);
      char text[256];
      std::snprintf(text, sizeof(text),
                    "%s material %s: depth test %d, write %d, func %u, stencil %d, cull %u, PS %zu B, topology %u%s",
                    IsSkinMaterial(name) ? "Skinned" : "Wind", material.c_str(), source.depth_stencil.depth_enable, source.depth_stencil.depth_write_mask,
                    static_cast<uint32_t>(source.depth_stencil.depth_func), source.depth_stencil.stencil_enable,
                    static_cast<uint32_t>(source.rasterizer.cull_mode), source.ps.size(),
                    static_cast<uint32_t>(source.topology), source.other_stages ? ", other stages" : "");
      Log(reshade::log::level::info, text);
    }
    const depth_stencil_desc& ds = source.depth_stencil;
    if (IsSkinMaterial(name) && ds.stencil_enable && (ds.front_stencil_write_mask & 0xC0) == 0xC0 &&
        ds.front_stencil_pass_op == stencil_op::replace) {
      std::unique_lock writers_lock(g_stencil_writers_mutex);
      g_stencil_writers[p.handle] = material;
    }
    WindSource& stored = g_wind_sources[p.handle];
    stored = std::move(source);
    need_wind = g_wind_ready.load() && WantsStreamCopies(stored.name);
    need_port = g_port_ready.load();
    if (need_wind || need_port) build_copy = stored;
  }
  // Compile D3D12 PSOs outside g_wind_mutex so ER's parallel streaming threads never serialize on one lock.
  std::string err;
  if (need_wind) AddWindPipeline(p.handle, build_copy, &err);
  if (need_port) AddPortPipeline(p.handle, build_copy, &err);
  if (!err.empty()) {
    std::lock_guard lock(g_wind_mutex);
    SetWindError(err);
  }
}

// GPU addresses and sizes (bytes) of the views bound to four registers at the current draw (constant buffers and
// buffer SRVs; constant buffers at most 64 KB).
struct InputSource {
  shader_stage stage;
  RegisterKind kind;
  uint32_t reg;
};
bool FindInputs(device* dev, pipeline_layout layout, const descriptor_table* tables, uint32_t table_count,
                const InputSource (&sources)[4], D3D12_GPU_VIRTUAL_ADDRESS (&va)[4], uint64_t (&sizes)[4]) {
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (descriptors == nullptr) return false;
  for (int i = 0; i < 4; ++i) {
    descriptor_heap heap = {0};
    uint32_t offset = 0;
    if (!descriptors->Find(dev, layout, tables, table_count, sources[i].stage, sources[i].kind, sources[i].reg, 0,
                           &heap, &offset))
      return false;
    if (sources[i].kind == RegisterKind::kConstantBuffer) {
      const buffer_range range = descriptors->Buffer(heap, offset);
      if (range.buffer == 0) return false;
      va[i] = reinterpret_cast<ID3D12Resource*>(range.buffer.handle)->GetGPUVirtualAddress() + range.offset;
      sizes[i] = std::min<uint64_t>(range.size, 65536);
    } else {
      const resource_view view = descriptors->View(heap, offset);
      const resource buffer = view != 0 ? dev->get_resource_from_view(view) : resource{0};
      // A texture left in the slot has no GPU address to read through a root view.
      if (buffer == 0) return false;
      auto* const native_buf = reinterpret_cast<ID3D12Resource*>(buffer.handle);
      const D3D12_RESOURCE_DESC rd = native_buf->GetDesc();
      if (rd.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) return false;
      const resource_view_desc desc = dev->get_resource_view_desc(view);
      const uint64_t total = rd.Width;
      if (desc.buffer.offset >= total) return false;
      va[i] = native_buf->GetGPUVirtualAddress() + desc.buffer.offset;
      sizes[i] = std::min(desc.buffer.size, total - desc.buffer.offset);
    }
  }
  return true;
}

// GPU addresses of a SpeedTree draw's wind inputs: cbSpeedTreeWind (vertex b13), cbInstanceData (pixel b4),
// cbInstanceIdxParam (vertex b10) and g_InstanceIndexBuffer (vertex t25), with the sizes of their views.
struct TreeInputs {
  D3D12_GPU_VIRTUAL_ADDRESS wind = 0, instances = 0, idx_param = 0, index_buffer = 0;
  uint32_t wind_size = 0, instances_size = 0;
  uint64_t index_size = 0;
};
bool FindTreeInputs(device* dev, pipeline_layout layout, const descriptor_table* tables, uint32_t table_count,
                    TreeInputs* out) {
  static const InputSource kSources[4] = {{shader_stage::vertex, RegisterKind::kConstantBuffer, 13},
                                          {shader_stage::pixel, RegisterKind::kConstantBuffer, 4},
                                          {shader_stage::vertex, RegisterKind::kConstantBuffer, 10},
                                          {shader_stage::vertex, RegisterKind::kShaderResource, 25}};
  D3D12_GPU_VIRTUAL_ADDRESS va[4] = {};
  uint64_t sizes[4] = {};
  if (!FindInputs(dev, layout, tables, table_count, kSources, va, sizes)) return false;
  out->wind_size = static_cast<uint32_t>(sizes[0]);
  out->instances_size = static_cast<uint32_t>(sizes[1]);
  out->index_size = sizes[3];
  out->wind = va[0];
  out->instances = va[1];
  out->idx_param = va[2];
  out->index_buffer = va[3];
  return true;
}

// GPU addresses of a skinned draw's bone inputs: cbObjMatrix (vertex b5, and its size), cbInstanceData (vertex b4),
// cbInstanceIdxParam (vertex b10) and g_InstanceIndexBuffer (vertex t25).
struct SkinInputs {
  D3D12_GPU_VIRTUAL_ADDRESS bones = 0, instances = 0, idx_param = 0, index_buffer = 0;
  uint32_t bones_size = 0, instances_size = 0;
  uint64_t index_size = 0;
};
bool FindSkinInputs(device* dev, pipeline_layout layout, const descriptor_table* tables, uint32_t table_count,
                    SkinInputs* out) {
  static const InputSource kSources[4] = {{shader_stage::vertex, RegisterKind::kConstantBuffer, 5},
                                          {shader_stage::vertex, RegisterKind::kConstantBuffer, 4},
                                          {shader_stage::vertex, RegisterKind::kConstantBuffer, 10},
                                          {shader_stage::vertex, RegisterKind::kShaderResource, 25}};
  D3D12_GPU_VIRTUAL_ADDRESS va[4] = {};
  uint64_t sizes[4] = {};
  if (!FindInputs(dev, layout, tables, table_count, kSources, va, sizes)) return false;
  out->bones_size = static_cast<uint32_t>(sizes[0]);
  out->instances_size = static_cast<uint32_t>(sizes[1]);
  out->index_size = sizes[3];
  out->bones = va[0];
  out->instances = va[1];
  out->idx_param = va[2];
  out->index_buffer = va[3];
  return true;
}

// The vertex stage's cbSpeedTreeWind (b13) of the current draw, if it has one.
D3D12_GPU_VIRTUAL_ADDRESS FindWind(device* dev, pipeline_layout layout, const descriptor_table* tables,
                                   uint32_t table_count) {
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  descriptor_heap heap = {0};
  uint32_t offset = 0;
  buffer_range range = {};
  if (descriptors == nullptr ||
      !descriptors->Find(dev, layout, tables, table_count, shader_stage::vertex, RegisterKind::kConstantBuffer, 13, 0,
                         &heap, &offset) ||
      (range = descriptors->Buffer(heap, offset)).buffer == 0)
    return 0;
  return reinterpret_cast<ID3D12Resource*>(range.buffer.handle)->GetGPUVirtualAddress() + range.offset;
}

// What both stream-output paths (vegetation and characters) need at a main-camera G-buffer draw (or a characters'
// forward prepass): its root layout and tables, the root signature of its pipeline's copies, and its cbSceneParam and
// cbPerFrame with the previous frame's copies (patched once per command list and pair of buffers).
struct StreamDraw {
  pipeline_layout layout = {0};
  const descriptor_table* tables = nullptr;
  uint32_t table_count = 0;
  ID3D12RootSignature* stream_rs = nullptr;
  D3D12_GPU_VIRTUAL_ADDRESS scene = 0, frame = 0, prev_scene = 0, prev_frame = 0;
  bool forward = false;  // a draw of the forward pass
};
bool PrepareStreamDraw(command_list* cmd_list, CmdData& data, const char* what, StreamDraw* out) {
  device* const dev = cmd_list->get_device();
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr) return false;
  // The main camera's G-buffer pass draws into five targets of the render width. Its forward pass draws into the lit
  // image (two targets, none for a depth-only prepass) with the main depth buffer, which other cameras do not use.
  out->forward = data.bound_rt_count != 5;
  if (out->forward) {
    const uint64_t main_depth = g_depth.load(std::memory_order_relaxed);
    if (main_depth == 0 || data.bound_dsv_res != main_depth) return false;
  } else {
    const uint32_t width = g_render_width.load(std::memory_order_relaxed);
    if (data.bound_rt0_width == 0 || (width != 0 && data.bound_rt0_width != width)) return false;
  }
  if (state->gfx_layout == 0 || state->gfx_table_count < 7) return false;
  out->stream_rs = data.stream_rs != nullptr ? data.stream_rs : g_wind.root_signature(data.current.handle);
  if (out->stream_rs == nullptr) return false;
  out->layout = state->gfx_layout;
  out->tables = state->gfx_tables;
  out->table_count = state->gfx_table_count;

  // cbSceneParam (b8) and cbPerFrame (b9) of this draw.
  D3D12_GPU_VIRTUAL_ADDRESS va[2];
  for (uint32_t i = 0; i < 2; ++i) {
    descriptor_heap heap = {0};
    uint32_t offset = 0;
    buffer_range range = {};
    if (!descriptors->Find(dev, out->layout, out->tables, out->table_count, shader_stage::vertex,
                           RegisterKind::kConstantBuffer, 8 + i, 0, &heap, &offset) ||
        (range = descriptors->Buffer(heap, offset)).buffer == 0 || range.size < (i == 0 ? 2016u : 448u)) {
      std::lock_guard lock(g_wind_mutex);
      SetWindError(std::string("no usable ") + (i == 0 ? "cbSceneParam" : "cbPerFrame") + " at a " + what + " draw");
      return false;
    }
    va[i] = reinterpret_cast<ID3D12Resource*>(range.buffer.handle)->GetGPUVirtualAddress() + range.offset;
  }
  if (data.wind_scene != va[0] || data.wind_frame != va[1] || data.wind_prev == 0) {
    data.wind_prev = g_wind.RecordPrevious(reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native()),
                                           va[0], va[1]);
    data.wind_scene = va[0];
    data.wind_frame = va[1];
    RestoreCompute(cmd_list);  // the patch replaced the compute root signature and its arguments
  }
  out->scene = va[0];
  out->frame = va[1];
  out->prev_scene = data.wind_prev;
  out->prev_frame = data.wind_prev + erdlss::WindMotion::kPrevFrameOffset;
  return true;
}

// Records the previous-pose pass and the draw with its stream-output copies. Returns true when the game's draw was
// recorded here, so the caller skips the original.
bool RecordStreamDraw(command_list* cmd_list, CmdData& data, const StreamDraw& draw, D3D12_GPU_VIRTUAL_ADDRESS wind,
                      D3D12_GPU_VIRTUAL_ADDRESS prev_wind, D3D12_GPU_VIRTUAL_ADDRESS bones,
                      D3D12_GPU_VIRTUAL_ADDRESS prev_bones, uint32_t index_count, uint32_t instance_count,
                      uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
  erdlss::ScopedCpuProf rec_prof(erdlss::CpuBucket::kWindRec);
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  // The copies' root signature has the game's parameters at the same indices (b8/b9/b13, for characters b5, come as
  // root CBVs on top).
  native->SetGraphicsRootSignature(draw.stream_rs);
  for (uint32_t i = 0; i < draw.table_count; ++i)
    if (draw.tables[i] != 0) native->SetGraphicsRootDescriptorTable(i, {draw.tables[i].handle});
  if (!data.wind_streams_bound) {
    g_wind.BindStreams(native);
    data.wind_streams_bound = true;
  }
  const bool replaced = g_wind.RecordStreams(native, data.current.handle, draw.scene, draw.frame, draw.prev_scene,
                                             draw.prev_frame, wind, prev_wind, index_count, instance_count,
                                             first_index, vertex_offset, first_instance, bones, prev_bones);
  // Changing the root signature dropped every root argument; put the game's back, then its pipeline.
  native->SetGraphicsRootSignature(reinterpret_cast<ID3D12RootSignature*>(draw.layout.handle));
  for (uint32_t i = 0; i < draw.table_count; ++i)
    if (draw.tables[i] != 0) native->SetGraphicsRootDescriptorTable(i, {draw.tables[i].handle});
  if (data.current != 0) native->SetPipelineState(reinterpret_cast<ID3D12PipelineState*>(data.current.handle));
  return replaced;
}

// Returns true when the game's draw was recorded here (with the stream-output copy of its pipeline), so the caller
// skips the original.
bool StreamWindDraw(command_list* cmd_list, CmdData& data, uint32_t index_count, uint32_t instance_count,
                    uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
  StreamDraw draw;
  if (!PrepareStreamDraw(cmd_list, data, "vegetation", &draw)) return false;
  device* const dev = cmd_list->get_device();
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());

  // SpeedTree: a copy of the draw's wind with every tree's wind from the previous frame, for the previous pose.
  D3D12_GPU_VIRTUAL_ADDRESS wind = 0, prev_wind = 0;
  TreeInputs tree;
  if (data.mat_is_tree && FindTreeInputs(dev, draw.layout, draw.tables, draw.table_count, &tree)) {
    wind = tree.wind;
    prev_wind = tree.wind;  // without a patch: no wind motion, but the camera's
    erdlss::WindMotion::TreeJob job;
    if (g_wind.PrepareTreeJob(tree.wind, tree.wind_size, tree.instances, tree.instances_size, tree.idx_param,
                              tree.index_buffer, tree.index_size, instance_count, data.mat_name_hash, &job)) {
      prev_wind = job.copy;
      if (data.tree_batch < 0) {
        const int mode = g_tree_mode.load();
        data.tree_batch = mode == 3 ? static_cast<int>(g_frame.load() & 1) : mode;
      }
      if (data.tree_batch != 0) {
        data.tree_jobs.push_back(job);  // runs when the list is executed (OnExecuteCommandList)
        ++g_tree_jobs_before;
        if (data.tree_batch == 2) {  // development: whether the copy is still right at the draw
          g_wind.RecordTreeWind(native, job, !data.tree_wind_patched, true);
          data.tree_wind_patched = true;
          RestoreCompute(cmd_list);
        }
      } else {
        g_wind.RecordTreeWind(native, job, !data.tree_wind_patched);
        data.tree_wind_patched = true;
        RestoreCompute(cmd_list);
        ++g_tree_jobs_inline;
      }
    }
  } else {
    // Other shaders may still read b13, which the copies take out of the table.
    wind = FindWind(dev, draw.layout, draw.tables, draw.table_count);
  }
  return RecordStreamDraw(cmd_list, data, draw, wind, prev_wind, 0, 0, index_count, instance_count, first_index,
                          vertex_offset, first_instance);
}

// The game draws velocity for these mesh parts itself (the player's), seen at its velocity pass.
void NoteVelocityPart(uint32_t part) {
  const uint64_t frame = g_frame.load();
  {
    std::shared_lock lock(g_velocity_mutex);
    const auto it = g_velocity_parts.find(part);
    if (it != g_velocity_parts.end() && it->second == frame) return;
  }
  std::unique_lock lock(g_velocity_mutex);
  if (g_velocity_parts.size() > 4096)
    std::erase_if(g_velocity_parts, [frame](const auto& entry) { return entry.second + 120 < frame; });
  g_velocity_parts[part] = frame;
}

// True when the game drew velocity for `part` in one of the last frames (its velocity pass comes after the G-buffer,
// so this frame's is not known yet).
bool GameDrawsVelocity(uint32_t part) {
  std::shared_lock lock(g_velocity_mutex);
  const auto it = g_velocity_parts.find(part);
  return it != g_velocity_parts.end() && it->second + 2 >= g_frame.load();
}

// The object class a skinned draw writes into the stencil's top two bits, which the TAA's stencil copy turns into its
// classes ("Stencil classes" in docs/recon.md). G-buffer references: 0x50 for the player (0x58 for skin), 0x90 for the
// other characters (0xB8 for fur), 0x10 for skinned map objects (tools/rdc_stencilref.py); the player's forward
// prepasses write 0x44 (hair) and 0x28 (body hair, class 0). -1 when the pipeline writes no class (the reference value
// is then left over from another draw).
int StencilClass(command_list* cmd_list, pipeline pipe, std::string* material) {
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  if (state == nullptr) return -1;
  std::shared_lock lock(g_stencil_writers_mutex);
  const auto it = g_stencil_writers.find(pipe.handle);
  if (it == g_stencil_writers.end()) return -1;
  *material = it->second;
  return static_cast<int>((state->stencil_ref >> 6) & 3);
}

// An enemy's or animal's G-buffer or forward-pass draw: its previous pose from last frame's bones (skin_motion.hpp)
// and camera. Returns true when the game's draw was recorded here, so the caller skips the original (never for the
// forward pass, whose draws only stream their positions).
bool StreamSkinDraw(command_list* cmd_list, CmdData& data, uint32_t index_count, uint32_t instance_count,
                    uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
  ++g_npc_counts.seen;
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  const uint64_t index_va = state != nullptr ? state->index_va : 0;
  if (index_va == 0) {
    ++g_npc_counts.inputs;
    return false;
  }
  const uint32_t part = PartKey(index_va, first_index, index_count);
  // Only the player's parts keep the game's velocity. A part can have the game's velocity draws without being the
  // player's: a creature's while the game's motion blur is on, and a human NPC's mesh shared with the player's
  // equipment or body (the same index buffer). Those drawn with the other characters' class in the stencil are drawn
  // here.
  bool not_player = false;
  if (GameDrawsVelocity(part)) {
    std::string material;
    if (StencilClass(cmd_list, data.current, &material) != 2) {
      ++g_npc_counts.velocity;
      return false;
    }
    not_player = true;
    static std::mutex logged_mutex;
    static std::vector<std::string> logged;
    std::lock_guard lock(logged_mutex);
    if (logged.size() < 32 && std::find(logged.begin(), logged.end(), material) == logged.end()) {
      logged.push_back(material);
      Log(reshade::log::level::info, "NPC motion: " + material +
                                         " has velocity draws of the game's but another character's stencil class: "
                                         "drawn here");
    }
  }
  StreamDraw draw;
  if (!PrepareStreamDraw(cmd_list, data, "character", &draw)) {
    ++g_npc_counts.prepare;  // includes draws of other cameras (shadows, reflections)
    return false;
  }
  device* const dev = cmd_list->get_device();
  SkinInputs skin;
  if (!FindSkinInputs(dev, draw.layout, draw.tables, draw.table_count, &skin)) {
    ++g_npc_counts.inputs;
    return false;
  }
  // Development stages (remote "npcstage"): 1 streams both poses with the current bones (no patch), 2 also runs
  // the patch but still streams the current bones, 3 uses the patched bones.
  const int stage = g_npc_stage.load();
  D3D12_GPU_VIRTUAL_ADDRESS prev_bones = skin.bones;
  if (stage >= 2) {
    erdlss::SkinMotion::Job job;
    if (data.skin_scope == 0) data.skin_scope = g_skin.BeginList();
    if (!g_skin.PrepareJob(skin.bones, skin.bones_size, skin.instances, skin.instances_size, skin.idx_param,
                           skin.index_buffer, skin.index_size, instance_count, part, g_frame.load(), data.skin_scope,
                           &job)) {
      ++g_npc_counts.patch;
      return false;
    }
    data.skin_jobs.push_back(job);  // runs when the list is executed (OnExecuteCommandList)
    if (stage >= 3) prev_bones = job.prev;
  }
  ++g_npc_counts.streamed;
  if (not_player) ++g_npc_counts.not_player;
  if (draw.forward) ++g_npc_counts.forward;
  const bool replaced = RecordStreamDraw(cmd_list, data, draw, FindWind(dev, draw.layout, draw.tables, draw.table_count),
                                         0, skin.bones, prev_bones, index_count, instance_count, first_index,
                                         vertex_offset, first_instance);
  if (replaced) ++g_npc_counts.replaced;
  return replaced;
}

// Development: the draw counts per frame since the last call, and the skinned pipelines without stream copies.
std::string NpcDrawStats() {
  static uint64_t last_frame = 0, last[9] = {};
  const uint64_t frame = g_frame.load();
  const uint64_t now[9] = {g_npc_counts.seen.load(),  g_npc_counts.velocity.load(), g_npc_counts.prepare.load(),
                           g_npc_counts.inputs.load(), g_npc_counts.patch.load(),  g_npc_counts.streamed.load(),
                           g_npc_counts.replaced.load(), g_npc_counts.not_player.load(), g_npc_counts.forward.load()};
  const double frames = static_cast<double>(std::max<uint64_t>(1, frame - last_frame));
  double d[9];
  for (int i = 0; i < 9; ++i) d[i] = (now[i] - last[i]) / frames;
  size_t without = 0;
  {
    std::lock_guard lock(g_wind_mutex);
    for (const auto& [pipeline, source] : g_wind_sources)
      if (IsSkinMaterial(source.name) && !ForwardWithoutDepth(source) && !g_wind.IsWindPipeline(pipeline)) ++without;
  }
  char text[448];
  std::snprintf(text, sizeof(text),
                "skinned draws per frame: %.1f seen, %.1f the game's (velocity), %.1f other cameras or no copy, %.1f "
                "without inputs, %.1f patch refused, %.1f streamed (%.1f replaced; %.1f with velocity draws of the "
                "game's but not the player's; %.1f of the forward pass); %zu skinned pipelines without copies",
                d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], without);
  last_frame = frame;
  std::copy(now, now + 9, last);
  return text;
}

// Draws an animated grass-family draw of the main camera's G-buffer pass and then its motion with the ported shader.
// Returns true when it did (the caller skips the original draw).
bool PortWindDraw(command_list* cmd_list, const CmdData& data, uint32_t index_count, uint32_t instance_count,
                  uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
  if (data.bound_rt_count != 5 || data.bound_rt0_width != g_wind_port.width() ||
      data.bound_rt0_height != g_wind_port.height())
    return false;
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  if (state == nullptr || state->depth_stencil == 0) return false;
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  const D3D12_CPU_DESCRIPTOR_HANDLE dsv = {static_cast<SIZE_T>(state->depth_stencil.handle)};
  erdlss::ScopedCpuProf rec_prof(erdlss::CpuBucket::kWindRec);
  const auto drawn = g_wind_port.RecordDraw(native, data.current.handle, dsv, index_count, instance_count, first_index,
                                            vertex_offset, first_instance);
  if (drawn == erdlss::WindPort::Drawn::kNo) return false;
  if (drawn == erdlss::WindPort::Drawn::kGameOnly) return true;
  D3D12_CPU_DESCRIPTOR_HANDLE rtvs[erdlss::CmdState::kMaxRtvs];
  for (uint32_t i = 0; i < state->rt_count; ++i) rtvs[i] = {static_cast<SIZE_T>(state->render_targets[i].handle)};
  native->OMSetRenderTargets(state->rt_count, state->rt_count > 0 ? rtvs : nullptr, FALSE, &dsv);
  if (data.current != 0) native->SetPipelineState(reinterpret_cast<ID3D12PipelineState*>(data.current.handle));
  return true;
}

// Draws a Grass2 or Vesitation depth prepass with its replacement pipeline, which also writes the batch's motion.
// Returns true when it did (the caller skips the original draw).
bool ReplaceWindDraw(command_list* cmd_list, const CmdData& data, uint32_t index_count, uint32_t instance_count,
                     uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
  if (data.bound_rt_count != 5 || data.bound_rt0_width != g_wind_port.width() ||
      data.bound_rt0_height != g_wind_port.height())
    return false;
  device* const dev = cmd_list->get_device();
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr || state->depth_stencil == 0 || state->gfx_layout == 0) return false;
  ID3D12RootSignature* const root = g_wind_port.replacement_root(data.current.handle);
  if (root == nullptr) return false;
  const pipeline_layout layout = state->gfx_layout;

  // The vertex stage's cbPerFrame (b9) and g_forceParam (t26), which the replacement gets as root descriptors.
  descriptor_heap heap = {0};
  uint32_t offset = 0;
  buffer_range frame = {};
  if (!descriptors->Find(dev, layout, state->gfx_tables, state->gfx_table_count, shader_stage::vertex,
                         RegisterKind::kConstantBuffer, 9, 0, &heap, &offset) ||
      (frame = descriptors->Buffer(heap, offset)).buffer == 0 || frame.size < 448) {
    std::lock_guard lock(g_wind_mutex);
    SetWindError("no usable cbPerFrame at a grass prepass");
    return false;
  }
  resource_view forces = {0};
  if (!descriptors->Find(dev, layout, state->gfx_tables, state->gfx_table_count, shader_stage::vertex,
                         RegisterKind::kShaderResource, 26, 0, &heap, &offset) ||
      (forces = descriptors->View(heap, offset)) == 0) {
    std::lock_guard lock(g_wind_mutex);
    SetWindError("no usable g_forceParam at a grass prepass");
    return false;
  }
  const resource forces_buffer = dev->get_resource_from_view(forces);
  const resource_view_desc forces_view = dev->get_resource_view_desc(forces);
  if (forces_buffer == 0 || forces_view.type != resource_view_type::buffer) {
    std::lock_guard lock(g_wind_mutex);
    SetWindError("g_forceParam at a grass prepass is not a buffer view");
    return false;
  }
  const D3D12_GPU_VIRTUAL_ADDRESS frame_va =
      reinterpret_cast<ID3D12Resource*>(frame.buffer.handle)->GetGPUVirtualAddress() + frame.offset;
  const D3D12_GPU_VIRTUAL_ADDRESS forces_va =
      reinterpret_cast<ID3D12Resource*>(forces_buffer.handle)->GetGPUVirtualAddress() + forces_view.buffer.offset;

  // The replacement's root signature has the game's parameters at the same indices.
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  native->SetGraphicsRootSignature(root);
  for (uint32_t i = 0; i < state->gfx_table_count; ++i)
    if (state->gfx_tables[i] != 0) native->SetGraphicsRootDescriptorTable(i, {state->gfx_tables[i].handle});
  const D3D12_CPU_DESCRIPTOR_HANDLE dsv = {static_cast<SIZE_T>(state->depth_stencil.handle)};
  const bool drawn = g_wind_port.RecordReplacedDraw(native, data.current.handle, frame_va, forces_va, dsv, index_count,
                                                    instance_count, first_index, vertex_offset, first_instance);
  // Changing the root signature dropped every root argument; put the game's back, then its targets and pipeline.
  native->SetGraphicsRootSignature(reinterpret_cast<ID3D12RootSignature*>(layout.handle));
  for (uint32_t i = 0; i < state->gfx_table_count; ++i)
    if (state->gfx_tables[i] != 0) native->SetGraphicsRootDescriptorTable(i, {state->gfx_tables[i].handle});
  D3D12_CPU_DESCRIPTOR_HANDLE rtvs[erdlss::CmdState::kMaxRtvs];
  for (uint32_t i = 0; i < state->rt_count; ++i) rtvs[i] = {static_cast<SIZE_T>(state->render_targets[i].handle)};
  native->OMSetRenderTargets(state->rt_count, state->rt_count > 0 ? rtvs : nullptr, FALSE, &dsv);
  if (data.current != 0) native->SetPipelineState(reinterpret_cast<ID3D12PipelineState*>(data.current.handle));
  return drawn;
}

// Merges the ported pass's motion into the TAA's motion texture.
void MergeWind(command_list* cmd_list, const CmdData& data) {
  std::unique_lock resource_lock(g_resource_cache_mutex);
  device* const dev = cmd_list->get_device();
  if (erdlss::GetCmdState(cmd_list) == nullptr) return;
  const resource motion = BoundResource(cmd_list, shader_stage::pixel, 3);  // g_MoveTex
  const resource depth = data.depth != 0 ? data.depth : resource{g_depth.load()};
  if (motion == 0 || depth == 0 || dev->get_resource_desc(motion).texture.format != format::r16g16_float) return;
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  bool merged = false;
  {
    erdlss::ScopedRtSpan span(&g_rt_timer, native, erdlss::RtStage::kMotionVecs);
    merged = g_wind_port.Merge(native, reinterpret_cast<ID3D12Resource*>(motion.handle),
                               reinterpret_cast<ID3D12Resource*>(depth.handle));
  }
  if (!merged) {
    resource_lock.unlock();
    std::lock_guard lock(g_wind_mutex);
    SetWindError("could not merge (depth format or size)");
    return;
  }
  RestoreTaaState(cmd_list, data);
}

// Writes the streamed vegetation's motion into the TAA's motion texture, then puts the TAA draw's state back.
void ResolveWind(command_list* cmd_list, const CmdData& data) {
  std::unique_lock resource_lock(g_resource_cache_mutex);
  device* const dev = cmd_list->get_device();
  if (erdlss::GetCmdState(cmd_list) == nullptr) return;
  const resource motion = BoundResource(cmd_list, shader_stage::pixel, 3);  // g_MoveTex
  const resource depth = data.depth != 0 ? data.depth : resource{g_depth.load()};
  if (motion == 0 || depth == 0) return;
  const resource_desc md = dev->get_resource_desc(motion);
  if (md.texture.format != format::r16g16_float) return;
  SceneParams scene;
  if (data.scene_valid) {
    scene = data.scene;
  } else {
    std::lock_guard lock(g_scene_mutex);
    scene = g_scene;
  }
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  {  // the frame's tree patches by placement, for the TAA dump
    static uint64_t last_before = 0, last_inline = 0;
    const uint64_t before = g_tree_jobs_before.load(), inlined = g_tree_jobs_inline.load();
    g_tree_frame_before = before - last_before;
    g_tree_frame_inline = inlined - last_inline;
    last_before = before;
    last_inline = inlined;
  }
  {
    erdlss::ScopedRtSpan span(&g_rt_timer, native, erdlss::RtStage::kMotionVecs);
    g_wind.RecordFrameEnd(native);  // the tree wind table counts frames here, whether or not trees are drawn
    if (g_skin.ready()) g_skin.RecordFrameEnd(native);  // so does the NPC table
    // Below full size the scene fills the top-left render-size part of the full-size motion and depth textures; the
    // streamed clip positions map onto that part, not the whole texture.
    uint32_t width = md.texture.width, height = md.texture.height;
    if (scene.width >= 1.0f && scene.height >= 1.0f) {
      width = std::min(width, static_cast<uint32_t>(scene.width));
      height = std::min(height, static_cast<uint32_t>(scene.height));
    }
    if ((g_config.wind_motion && (g_config.wind_mode == 0 || g_config.wind_trees)) || g_config.npc_motion) {
      if (g_wind.Resolve(native, reinterpret_cast<ID3D12Resource*>(motion.handle),
                         reinterpret_cast<ID3D12Resource*>(depth.handle), width, height, scene.velocity_scale,
                         scene.velocity_bias)) {
        ++g_wind_resolves;
      } else {
        span.End();
        resource_lock.unlock();
        std::lock_guard lock(g_wind_mutex);
        SetWindError("unexpected depth format at the TAA");
      }
    }
  }
  RestoreTaaState(cmd_list, data);  // also the compute state and pipeline the frame count replaced
}

// Creates the wind resources on first use (they take video memory) and builds the stream-output pipelines.
void StartWind(effect_runtime* runtime) {
  std::lock_guard lock(g_wind_mutex);
  if (g_device == nullptr) return;
  if (g_config.wind_mode == 1) {
    const uint32_t width = g_render_width.load(), height = g_render_height.load();
    if (width == 0 || height == 0) return;  // the TAA size is not known yet; try again next frame
    if (!g_wind_port.Init(reinterpret_cast<ID3D12Device*>(g_device->get_native()), width, height)) {
      Log(reshade::log::level::error, "Wind motion vectors unavailable: " + g_wind_port.status());
      g_wind_port.Shutdown();
      g_wind_failed = true;
      return;
    }
    command_queue* const queue = runtime->get_command_queue();
    g_wind_port.RecordSetup(
        reinterpret_cast<ID3D12GraphicsCommandList*>(queue->get_immediate_command_list()->get_native()));
    queue->flush_immediate_command_list();
    queue->wait_idle();
    for (auto& [pipeline, source] : g_wind_sources) AddPortPipeline(pipeline, source);
    g_wind_port.MarkReady();
    g_port_ready = true;
    g_pipeline_meta_gen.fetch_add(1, std::memory_order_acq_rel);
    Log(reshade::log::level::info, "Wind motion vectors on (ported shader): " +
                                       std::to_string(g_wind_port.pipeline_count()) + " grass-family pipelines, " +
                                       std::to_string(g_wind_port.replacement_count()) + " prepass replacements.");
    return;
  }
  const uint32_t capacity = static_cast<uint32_t>(g_config.wind_capacity) * 1000000u;
  if (!g_wind.Init(reinterpret_cast<ID3D12Device*>(g_device->get_native()), capacity)) {
    Log(reshade::log::level::error, "Wind motion vectors unavailable: " + g_wind.status());
    g_wind.Shutdown();
    g_wind_failed = true;
    return;
  }
  command_queue* const queue = runtime->get_command_queue();
  g_wind.RecordSetup(reinterpret_cast<ID3D12GraphicsCommandList*>(queue->get_immediate_command_list()->get_native()));
  queue->flush_immediate_command_list();
  queue->wait_idle();
  for (auto& [pipeline, source] : g_wind_sources)
    if (WantsStreamCopies(source.name)) AddWindPipeline(pipeline, source);
  g_wind.MarkReady();
  g_wind_ready = true;
  g_pipeline_meta_gen.fetch_add(1, std::memory_order_acq_rel);
  Log(reshade::log::level::info, "Wind motion vectors on: " + std::to_string(g_wind.pipeline_count()) + " of " +
                                     std::to_string(g_wind_sources.size()) + " vegetation pipelines, room for " +
                                     std::to_string(capacity) + " vertices per frame.");
}

// Trees next to the ported grass path, and enemies and animals: the stream-output path for SpeedTree and skinned
// characters only, started the first time trees or NPC motion are on (so it takes no video memory while they are off).
void StartTrees(effect_runtime* runtime) {
  std::lock_guard lock(g_wind_mutex);
  if (g_device == nullptr) return;
  const uint32_t capacity = static_cast<uint32_t>(g_config.wind_tree_capacity) * 1000000u;
  if (!g_wind.Init(reinterpret_cast<ID3D12Device*>(g_device->get_native()), capacity)) {
    Log(reshade::log::level::error, "Tree motion vectors unavailable: " + g_wind.status());
    g_wind.Shutdown();
    g_trees_failed = true;
    return;
  }
  command_queue* const queue = runtime->get_command_queue();
  g_wind.RecordSetup(reinterpret_cast<ID3D12GraphicsCommandList*>(queue->get_immediate_command_list()->get_native()));
  queue->flush_immediate_command_list();
  queue->wait_idle();
  for (auto& [pipeline, source] : g_wind_sources)
    if (WantsStreamCopies(source.name)) AddWindPipeline(pipeline, source);
  g_wind.MarkReady();
  g_wind_ready = true;
  g_pipeline_meta_gen.fetch_add(1, std::memory_order_acq_rel);
  Log(reshade::log::level::info, "Stream-output motion vectors on: " +
                                     std::to_string(g_wind.pipeline_count() - g_wind.skin_pipeline_count()) +
                                     " SpeedTree and " + std::to_string(g_wind.skin_pipeline_count()) +
                                     " character pipelines, room for " + std::to_string(capacity) +
                                     " vertices per frame.");
}

// NPC motion vectors on top of the stream-output path: the previous-pose tables and rings (about 64 MB).
void StartSkin() {
  std::lock_guard lock(g_wind_mutex);
  if (g_device == nullptr) return;
  if (!g_skin.Init(reinterpret_cast<ID3D12Device*>(g_device->get_native()))) {
    Log(reshade::log::level::error, "NPC motion vectors unavailable: " + g_skin.status());
    g_skin_failed = true;
    return;
  }
  // Characters' pipelines get their stream-output copies only while NPC motion is on.
  for (auto& [pipeline, source] : g_wind_sources)
    if (IsSkinMaterial(source.name) && !g_wind.IsWindPipeline(pipeline)) AddWindPipeline(pipeline, source);
  Log(reshade::log::level::info, "NPC motion vectors on: " + std::to_string(g_wind.skin_pipeline_count()) +
                                     " character pipelines.");
}

std::string PortStats() {
  static uint64_t last_frame = 0, last_draws = 0, last_merges = 0, last_replaced = 0;
  const uint64_t frame = g_frame.load(), draws = g_wind_port.draws(), merges = g_wind_port.merges();
  const uint64_t replaced = g_wind_port.replaced_draws();
  const double frames = static_cast<double>(std::max<uint64_t>(1, frame - last_frame));
  char text[256];
  std::snprintf(text, sizeof(text),
                "wind (ported): %zu pipelines (%zu prepass replacements, %s), %.0f velocity draws, %.0f replaced "
                "prepasses and %.2f merges per frame, %llu errors",
                g_wind_port.pipeline_count(), g_wind_port.replacement_count(), g_config.wind_prepass ? "on" : "off",
                (draws - last_draws) / frames, (replaced - last_replaced) / frames, (merges - last_merges) / frames,
                static_cast<unsigned long long>(g_wind_errors.load()));
  last_frame = frame;
  last_draws = draws;
  last_merges = merges;
  last_replaced = replaced;
  return text;
}

std::string TreeStats() {
  static uint64_t last_frame = 0, last_draws = 0, last_patches = 0, last_vertices = 0, last_ring = 0;
  static uint32_t last_counts[7] = {};
  static const char* const kModes[] = {"inline", "before their lists", "before their lists, checked", "alternating"};
  const uint64_t frame = g_frame.load(), draws = g_wind.streamed_draws(), patches = g_wind.tree_patches();
  const uint64_t vertices = g_wind.streamed_vertices(), ring = g_wind.tree_ring_bytes();
  const double frames = static_cast<double>(std::max<uint64_t>(1, frame - last_frame));
  char text[320];
  std::snprintf(text, sizeof(text), "; trees (%s): %zu pipelines, %.0f draws, %.0f wind patches (%s, %.2f MB of "
                "copies) and %.2f M vertices streamed per frame", g_config.wind_trees ? "on" : "off",
                g_wind.pipeline_count(), (draws - last_draws) / frames, (patches - last_patches) / frames,
                kModes[std::clamp(g_tree_mode.load(), 0, 3)], (ring - last_ring) / frames / 1048576.0,
                (vertices - last_vertices) / frames / 1e6);
  std::string out = text;
  uint32_t counts[7];
  if (g_wind.tree_verify() && g_wind.TreeVerifyCounts(counts)) {
    const auto delta = [&](int i) { return counts[i] - last_counts[i]; };
    std::snprintf(text, sizeof(text), "; check over %u frames: %u trees, %u with last frame's entry, %u copies "
                  "differ (%u with an entry), %u entries differ from the draw's wind, %u trees not in the table",
                  delta(0), delta(1), delta(2), delta(3), delta(4), delta(5), delta(6));
    out += text;
    std::copy(counts, counts + 7, last_counts);
  }
  last_frame = frame;
  last_draws = draws;
  last_patches = patches;
  last_vertices = vertices;
  last_ring = ring;
  return out;
}

std::string WindStats() {
  if (g_port_ready.load()) return PortStats() + (g_wind_ready.load() ? TreeStats() : std::string());
  static uint64_t last_frame = 0, last_draws = 0, last_vertices = 0, last_resolves = 0, last_patches = 0,
                  last_replaced = 0;
  const uint64_t frame = g_frame.load(), draws = g_wind.streamed_draws(), vertices = g_wind.streamed_vertices();
  const uint64_t resolves = g_wind_resolves.load();
  const double frames = static_cast<double>(std::max<uint64_t>(1, frame - last_frame));
  char text[256];
  std::snprintf(text, sizeof(text),
                "wind: %zu pipelines (%zu full copies), %.0f draws (%.0f replaced) and %.2f M vertices streamed per "
                "frame, %.1f constant patches and %.2f resolves per frame, %llu errors",
                g_wind.pipeline_count(), g_wind.full_pipeline_count(), (draws - last_draws) / frames,
                (g_wind.replaced_draws() - last_replaced) / frames, (vertices - last_vertices) / frames / 1e6,
                (g_wind.patches() - last_patches) / frames, (resolves - last_resolves) / frames,
                static_cast<unsigned long long>(g_wind_errors.load()));
  last_patches = g_wind.patches();
  last_replaced = g_wind.replaced_draws();
  last_frame = frame;
  last_draws = draws;
  last_vertices = vertices;
  last_resolves = resolves;
  return text;
}

}  // namespace erdlss::addon
