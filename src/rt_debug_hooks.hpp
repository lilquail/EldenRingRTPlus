// ReShade glue for RT debug views (`rtview` modes): category-map pipeline translation & draw tagging,
// shadow-mask capture for `rtview mask`, and full-screen back-buffer debug display blitting.
// SPDX-License-Identifier: MIT
#pragma once

#include <reshade.hpp>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>

#include "rt_debug_display.hpp"

namespace erdlss {

class RtCategoryMap;
class RtExtraPass;
class RtIndirect;
class RtLocal;
class RtRayGenRoute;
class RtSun;

class RtDebugHooks {
 public:
  void Shutdown(reshade::api::device* dev);

  static void RememberCategoryPipeline(RtCategoryMap& cat_map, reshade::api::pipeline_layout layout, uint32_t count,
                                       const reshade::api::pipeline_subobject* subobjects, reshade::api::pipeline p,
                                       const reshade::api::shader_desc* vs, const std::string& name);

  static bool MaybeTagCategoryDraw(reshade::api::command_list* cmd_list, RtCategoryMap& cat_map, RtDebugView view,
                                   bool rt_active, uint64_t main_depth, uint64_t pipeline, uint64_t frame,
                                   uint32_t index_count, uint32_t instance_count, uint32_t first_index,
                                   int32_t vertex_offset, uint32_t first_instance, bool emit_game_draw_first,
                                   void (*restore_targets)(reshade::api::command_list*));

  void CaptureShadowMask(reshade::api::command_list* cmd_list, reshade::api::resource src, uint64_t frame,
                         void (*retire_resource)(reshade::api::resource, uint64_t));

  void DrawDebugView(reshade::api::command_queue* queue, reshade::api::swapchain* sc, uint64_t frame, RtDebugView view,
                     RtDebugDisplay& display, RtRayGenRoute& raygen_route, RtExtraPass& extra_pass,
                     const RtIndirect& rt_indirect, int ao_debug_mode, int refl_debug_mode, const RtSun& rt_sun,
                     int sun_debug_mode, const RtLocal& rt_local, int local_debug_mode, float scene_exposure,
                     void (*log_error)(const std::string&));

 private:
  bool display_failed_ = false;
  std::mutex mask_mutex_;
  reshade::api::resource mask_copy_ = {0};
  uint32_t mask_w_ = 0;
  uint32_t mask_h_ = 0;
  std::atomic<uint64_t> mask_frame_{0};
};

}  // namespace erdlss
