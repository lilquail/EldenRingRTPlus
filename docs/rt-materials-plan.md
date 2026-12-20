# Shared ray tracing materials

The goal is to recover the material at a ray hit even if the camera has never seen that texel. Keep the existing reflection work paused while building this layer. Start with indirect lighting and SHaRC. A change to a material decoder should benefit every consumer of that material.

## Course of action

| Step | Work | Evidence needed |
| --- | --- | --- |
| 1. Identify a material family | Inspect the archived G-buffer draws. Match input semantics, UV packing, texture registers, color space and tiling to the shaders. | Record the layouts actually observed. Reject unsupported layouts. |
| 2. Capture and retain materials | Separate texture identity from per-draw parameters. Carry the material reference and UV stream through single props and merged geometry. Keep texture reads legal on D3D12 and bound GPU memory use. | Shared textures can have different tiling. Streaming and slot reuse cannot make an old mesh sample a different material. |
| 3. Evaluate a hit | Use the committed triangle and barycentric coordinates to interpolate UVs. Sample the material in linear space. Keep geometric normals for visibility and ray origins. | Two rays into different parts of a patterned mesh return distinct expected colors without camera history. Invalid data cannot read outside a buffer. |
| 4. Use it for lighting | Share one resolver between cache training and secondary lighting. Keep valid surface observations, including emission, separate from incoming light. | Check cold and warm caches, indexed geometry, and the full DXR regression suite. Measure cost and coverage in game. |
| 5. Expand the decoder | Add verified metalness, smoothness, tangent-space normals and emissive channels. Compare each against the original G-buffer or emission output. | Metal has no diffuse bounce. Normal maps affect shading without changing the triangle used for bias. Emission survives in darkness and is counted once. |
| 6. Extend coverage | Work through layered terrain and masonry, cutouts, native meshes and animated characters. Verify each texture arrangement and vertex stream independently. | Keep a list of supported families. Check streaming, level changes, origin snaps, memory and GPU time before expanding further. |

## Validation

Use the existing hit-scene GPU fixture and indirect-lighting regressions. Run both regression modes with the D3D12 debug layer for GPU tests. For the live check, use a colored wall or sign beside neutral ground, then move the source out of view. Check bounce color after clearing history and moving the light. The game must be closed for builds and the user runs the in-game check.

## First implementation

Steps 1–4 now have a working path for two opaque static prop variants in the expanded TLAS. In the archived RenderDoc frame `20261127-191851/A-capture/scene.rdc`, event 119201 uses `M[AMSN_V]_Gbuf`. The interleaved stream has float3 position at byte 0 and signed short2 TEXCOORD0 at byte 24. Decode UV as signed values divided by 2048. The implementation uses the offsets from the input layout and requires both attributes in the same stream.

| Pixel shader family | Color | Surface |
| --- | --- | --- |
| `M[AMSN_V]_Gbuf` and `_Gbuf_[A]` | t1 RGB, sRGB decoded, tiling b1[1], multiplier b2[17] | t0 linear, tiling b1[0], smoothness in B, metalness 0 |
| `M[AMSN_V][cheap_A]_Gbuf` and `_Gbuf_[A]` | t0 linear BBA, tiling b1[0], multiplier b3[9] | Constant smoothness 0.03, metalness 0 |

The original t0-only palette could interpret a normal map as color. The two decoders follow the archived `ridge-acne-audit/lod-actual-*.dxil` shaders. Both clamp the multiplied texel before applying b3[0] and the instance tint selected by b2[0].w. At this stage unavailable upload constants left transforms at identity. The expanded decoder below checks the required constants before publishing a binding. The two variants share the same roughness conversion used by the G-buffer. Tangent-space normal shading is still pending.

### Data flow

1. Capture material bindings at eligible G-buffer draws. Carry them separately from mesh identity so instance tints and texture replacements never require another geometry build. In merged chunks, preserve the material for each DXR geometry index.
2. Copy up to 64 new maps per bake through a pixel shader into private 128 × 128 RGBA8 textures. This bounds the payload at 4,095 maps, about 256 MiB at capacity before allocation overhead. Slots allocate on demand. Lower detail and 8-bit linear precision are tradeoffs to measure. A source must have a supported pixel-readable 2D format. Changes to texels within an existing resource are not tracked.
3. Publish only baked handles into the next geometry table. Check generations on every table build, even for cached geometry. Wait eight table builds before reusing a freed slot. Stale handles remain invalid after reuse.
4. On a committed triangle hit, reconstruct UVs from its vertex and index buffers. Keep a valid 5 cm surface observation first, sample the captured maps on a material miss, and retain independently observed emission. Cutout foliage keeps its coverage palette. Unknown layouts use the observed surface or the neutral diffuse default.
5. GI and SHaRC consume diffuse reflectance through this shared resolver. The shader can also return roughness. Dedicated reflection work stays paused. This layer cannot restore missing geometry, invent lighting or reconstruct a material that was never captured.

### Validation record

On 2026-12-16, with the water experiment stashed, both build targets were up to date. The CPU run passed 383 checks. The `--rt` run passed 15,597 checks with the D3D12 debug layer enabled.

- CPU checks cover recognition of standard and cheap_A pixel shaders and rejection of unsupported variants such as the plain `cheap_C_Gbuf` variant.
- The DXR probe uses a rotated indexed mesh, a split-color sRGB map, and an independent linear surface map. It checks UVs, linear color, smoothness, wrapping, tint order, malformed inputs, streaming, and reuse of a slot with an old binding still cached. It has no history or G-buffer input.
- Prop tests cover two tints sharing a BLAS, a material replacement inside a compacted ten-member chunk, and preservation of geometry order across an origin snap. The indirect-lighting suite exercises cold and warm cache paths.
- The fixture supplies known bindings directly. Only an in-game check can confirm the entire route from real draw interception to a visible bounce. Live coverage, memory cost and image quality remain unverified.

## Layered cliffs, masonry and rocks

The first live screenshot on 2026-12-16 showed 1,173 of 1,173 instances and 8,898 of 8,956 geometry records resolved, with 5,549 textured records and 290 registered maps. This is the baseline before layered materials. Screen history was enabled. The counters establish that the scene populated, but they cannot measure ray coverage or off-screen color accuracy.

### Layouts checked against the archived outdoor frame

The event IDs below refer to `build/rt-ao/rain-coverage/capture/scene.rdc`. All rows use the `M[AMSN_V]` prefix. Register numbers in each texture column are in blend order. Color and overlay textures use sRGB decoding. Surface B, mask and BC4 detail use linear views.

| Shader | Example events | Color | Surface | Blend inputs |
| --- | --- | --- | --- | --- |
| `[Ov_N]` | 53698, 52552 | t2 | t1 | One base layer |
| `[Ov_AN]` | 53227 | t3 | t2 | t1 overlay |
| `[Mb2][Ov_N]` and `[Mb2][Ov_AN]` | 51064, 52176, 51837 | t2, t3 | t0, t1 | Vertex R, detail t4, AN overlay t6 |
| `[Mb3]` | 53218 | t6, t4, t0 | t2, t1, t5 | Vertex RG, detail t3 |
| `[Mb3][3Mask][Ov_N2]` | 52635, 52300 | t1, t3, t9 | t6, t7, t2 | Mask t0, detail t4 |
| `[Mb4][3Mask][Ov_N2]` | 53567 | t1, t5, t11, t2 | t8, t9, t3, t4 | Mask t0, detail t6 |
| `[Mb4][3Mask][Ov_AN]` and `[Mb4_Ch2][3Mask][Ov_AN]` | 50938, 52094, 51811 | t1, t6, t11, t2 | t8, t9, t4, t5 | Mask t0, detail t7, overlay t3 |
| `[Mb4][3Mask][Far_AN][cheap_A]` | 53766 | t1 | t2 | Mask t0 blends four tints from b3 rows 12, 10, 9, 11 |
| `[cheap_C]_Gbuf_[A]` | 52658 | Linear t0 BA | Constant 0.03 | Threshold tint and green mix from b3 rows 9 and 10 |

- Apply VS b11 scroll before PS b1 tiling, using the row for each texture register. Ch2 reads a second signed short2 for color and smoothness. The mask, detail and overlay keep the first UV. Vertex weights use normalized bytes following the primary UV. Reject a mismatched vertex layout or a truncated stream.
- G-buffer draws can reuse a vertex shader named `_Fwd`. Events 52635 and 53567 both write depth and five render targets. The verified pixel shader identifies the pass. The existing rigid geometry, depth and terrain checks still apply.
- Mix linear base color and smoothness in the original sequential order. Apply the overlay before saturation and the instance tint. Each verified layout writes zero metalness. New bindings require the pixel constants. An absent scroll binding uses identity.
- Share extra maps across placements. Deduplicate up to 4,096 layer sets per frame, with 152 bytes each in the geometry buffer and in each upload slot. Only the active span is copied. Losing a required layer, mask, detail or overlay invalidates that material until a complete set is available.
- In the archived draw list, pixel shader names recognized by the decoder increased from 40 to 189 of 277 `M[AMSN_V]` G-buffer draws. Weighted by submitted indices times instance count, this is 2,341,734 to 7,598,673 of 10,302,036. This counts candidate draws before geometry, streaming and distance checks. It does not measure screen area or rays.

### Verification and next checkpoint

The expanded build passed 390 CPU checks and 15,711 checks with `--rt` and the D3D12 debug layer. The history-free DXR fixture checks vertex weights, successive mask blends, Ch2, overlays, far tints, cheap_C, per-layer roughness and stale control maps. The chunk fixture changes only a mask and checks ordering after an origin snap.

For the next live run, keep **Add missing static props to TLAS**, **Include blended cliffs & towers** and **Keep off-screen props** enabled. At a cliff or masonry wall, watch the hit-scene line after streaming settles. `maps` counts source views including queued copies. `textured` counts geometry records with resolved buffers and a published color map. `layered` is the subset with extra layers, overlays or a far tint palette. Compare the same camera and time of day. Turn off screen history, move the source out of view and clear the irradiance cache. A previous 5 cm surface observation can still contribute. Record GPU time and look for changes in bounce color and abrupt LOD transitions.

### Native mesh investigation

The same archived frame contains 53 bottom-level acceleration structure builds with 179 triangle geometry entries. All 179 use a 12-byte position stride. Their 65 distinct index ranges share no index buffer resource IDs with the 365 named G-buffer draws in that capture. This comparison only covers builds recorded in the frame. It says nothing about static BLASes already resident at capture start. Do not equate an index count, draw order or a nearby transform with material identity.

### Native rigid meshes, first implementation

The last live run of the layered build showed 1,096 of 1,096 instances and 4,049 of 4,108 geometry records resolved, with 367 textured and 57 layered. These counts describe that camera and scene. They predate native material recovery.

The new path reuses the existing model-load hook. The relevant functions in the inspected executable are `CreateFromFlver` at `0x141aa1410`, LOD grouping at `0x141aa2cf0`, RT sections at `0x141a9eb40`, geometry at `0x141c41480`, and the raster buffer table at `0x141b0d240`. The loader can reverse winding and packs an independent index buffer. Triangle interpolation therefore follows the actual DXR indices and barycentrics.

- `rt_native_material.cpp` links the RT index range to the authored FLVER vertex stream while the model records are available. It verifies the LOD, face counts, material slot, stride, vertex bounds and both live D3D12 resources. A buffer destruction revokes its links. BLAS copies carry the stream identity, and a rebuild or late registration refreshes the metadata.
- `RtPropBlas` looks up a stable draw using the stream address, stride and instance transform. Conflicting bindings are rejected. The existing placement cache can retain a matched draw off screen without adding a second copy of the native mesh.
- `ReconstructHitGeometry` takes the geometric normal from the native position buffer and reads UVs and optional weights from the bounded raster stream. The shared material decoder supplies GI, SHaRC and opaque reflections. Water remains paused.

This covers rigid, single-stream, little-endian FLVER `0x2001a` with a supported material. A matching draw still has to be captured for that placement. Once captured, rays can sample texels the camera never saw. A separate LOD with a different stream needs its own matching draw. Skinned meshes, split streams and never-observed placements remain open.

### Evidence and live check

The archived `AEG004_110` mesh has five LODs. LODs 0 and 1 share a 36-byte vertex stream. The other three use separate 28-byte streams. The LOD 1 index and position hashes matched the native capture for six placements, covering 7,113 indices and 1,228 positions. This verifies the vertex numbering for that asset. The live run on 2026-12-16 confirmed 2,288 links and 520 textured native records out of 1,280 matched streams. Overall 820/820 instances and 2,792/2,821 geometry records resolved, with 770 textured and 153 layered. The 760 remaining matched streams need investigation. Counts alone cannot identify the cause or confirm the lighting.

Both targets built without warnings. The CPU suite passed 390 checks and the D3D12 debug-layer run passed 15,788. The DXR fixture uses synthetic loader records and real GPU buffers. It exercises a partial LOD load, motion face exclusion, reversed raster winding, buffer offsets, two tints, late registration, culling, invalid material and stream IDs, buffer destruction, and the metadata callbacks for compaction and rebuilds.

For the next run, leave static prop capture, terrain and off-screen retention enabled. After streaming settles, check **Hit scene** near static masonry. Turn away and back, then cross a LOD boundary.

| Counter | Meaning |
| --- | --- |
| `links` | Registered native index ranges across loaded models and LODs. A persistent zero points to the loader or resource registry. |
| `native=A/B` | B counts current native geometry records with a matched stream. A counts those with a published color binding and resolved geometry. A persistent zero numerator with a positive denominator points to draw matching or map publication. |
| `textured` and `layered` | Totals across native and added geometry. These count records, so changes in camera or loaded geometry affect them. |

### Next steps

1. Confirm live coverage and cost at a fixed camera, across origin changes and after revisiting a streamed area. Check that the same object keeps its tint when leaving view.
2. Recover texture and variant bindings directly from the game material records for placements that never drew. Validate split streams, cutouts and posed characters separately.
3. Finish cover, snow, metalness, tangent-space normals and emission. Compare each against the original G-buffer and emission outputs, then measure lighting and fog on off-screen hits before resuming water.
