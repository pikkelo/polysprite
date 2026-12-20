//! Plugin kernel declarations. The host expands the same entries into its dispatch.
//!
//! Each entry declares its name, wire fields, result shape, and implementation in one place.
//! A question mark marks an optional field and an ellipsis represents additional options.
//! Blob and tensor validation belongs to the host adapter.

pub struct OperationSchema {
    pub name: &'static str,
    pub arguments: &'static str,
    pub result: &'static str,
}

#[macro_export]
macro_rules! with_kernel_operations {
    ($emit:ident, $args:ident, $buffers:ident, $blobs:ident, $out_buffers:ident, $tensors:ident) => {
        $emit! {
            "hash_sha256", "{data: bytes|array<bytes>}", "{sha256,bytes}" => op_hash_sha256($args, $buffers, $blobs);
            "zip_create", "{entries: array<object>}", "{blob,bytes}" => op_zip_create($args, $buffers, $blobs);
            "zip_list", "{data: bytes}", "{entries}" => op_zip_list($args, $buffers, $blobs);
            "zip_read", "{data: bytes, name: string}", "{blob,bytes}" => op_zip_read($args, $buffers, $blobs);
            "npz_read", "{data: bytes, only: array?, json: array?, convert: object?, flatten: object?}", "map<tensor|dtype info|value>" => op_npz_read($args, $buffers, $blobs, $out_buffers);
            "npz_write", "{arrays: map<tensor|string>, compressed: bool?, json: object?, json_floats: object?, float16: object?}", "{blob,bytes}" => op_npz_write($args, $buffers, $blobs, $tensors);
            "image_info", "{image: bytes, white_scale: bool?}", "{width,height,has_alpha,pixel_scale}" => op_image_info($args, $buffers, $blobs);
            "image_probe", "{image: bytes}", "{width,height,has_alpha}" => op_image_probe($args, $buffers, $blobs);
            "image_resize", "{image: bytes, width: uint, height: uint, filter: string}", "{blob,width,height}" => op_image_resize($args, $buffers, $blobs);
            "image_crop", "{image: bytes, x: int, y: int, width: uint, height: uint}", "{blob,width,height}" => op_image_crop($args, $buffers, $blobs);
            "image_to_white_rgb", "{image: bytes}", "{blob,width,height}" => op_image_to_white_rgb($args, $buffers, $blobs);
            "image_composite", "{bg: bytes, fg: bytes, x: int, y: int}", "{blob,width,height}" => op_image_composite($args, $buffers, $blobs);
            "image_contact_sheet", "{tiles: array, title: string, cols: uint}", "{blob,width,height}" => op_image_contact_sheet($args, $buffers, $blobs);
            "image_remove_bg", "{image: bytes, punch_pockets: bool, decontaminate_edges: bool}", "{blob,width,height,stats}" => op_image_remove_bg($args, $buffers, $blobs);
            "image_decontaminate", "{image: bytes, alpha_cutoff: uint, strip_cast_shadows: bool}", "{blob,width,height}" => op_image_decontaminate($args, $buffers, $blobs);
            "image_rgba_pixels", "{image: bytes, decontaminate_alpha: uint?, bounds_alpha: uint?}", "{blob,width,height,transparent,bounds}" => op_image_rgba_pixels($args, $buffers, $blobs);
            "image_render_white_rgb", "{rgba: bytes, source_width: uint, source_height: uint, crop: array, x: uint, y: uint, width: uint, height: uint, scale: uint}", "{blob,width,height}" => op_image_render_white_rgb($args, $buffers, $blobs);
            "image_mode_downscale", "{image: bytes, size: uint}", "{blob,width,height}" => op_image_mode_downscale($args, $buffers, $blobs);
            "image_apply_outline", "{image: bytes, outline: \"inner\"|\"outer\"|\"none\", line_color?: \"darker\"|\"solid\", darken?: number, solid_hex?: string}", "{blob,width,height}" => op_image_apply_outline($args, $buffers, $blobs);
            "image_pixel_grid", "{image: bytes, cutout: value, settings: value, grid: value?, manual_cutout: bool, strip_cast_shadows: bool, palette: value?, anchors: value?}", "{blob,width,height}" => op_image_pixel_grid($args, $buffers, $blobs);
            "image_count_figures", "{image: bytes}", "{figures,head_blobs,components,ok,reason}" => op_image_count_figures($args, $buffers, $blobs);
            "image_tone_match", "{views: array, reference: bytes, strength: number, depths: value?}", "{blobs}" => op_image_tone_match($args, $buffers, $blobs);
            "image_decode_rgba_nd", "{image: bytes}", "tensor" => op_image_decode_rgba_nd($args, $buffers, $blobs, $out_buffers);
            "image_encode_rgba_nd", "{tensor: tensor}", "{blob,width,height}" => op_image_encode_rgba_nd($args, $buffers, $blobs, $tensors);
            "image_quantize_median_cut", "{tensor: tensor, colors: uint}", "{indices,palette}" => op_image_quantize_median_cut($args, $buffers, $out_buffers, $tensors);
            "palette_extract", "{image: bytes, colors: uint, opaque_only: bool}", "{colors,hex}" => op_palette_extract($args, $buffers, $blobs);
            "palette_remap", "{image: bytes, palette: value, out_palette: value, perceptual: bool, dither: string, dither_amount: number}", "{blob,width,height}" => op_palette_remap($args, $buffers, $blobs);
            "palette_read_strip", "{image: bytes}", "{colors,hex,meta}" => op_palette_read_strip($args, $buffers, $blobs);
            "palette_encode_strip", "{colors: value, meta: object}", "{blob,count}" => op_palette_encode_strip($args, $blobs);
            "palette_ramps", "{colors: value, ramps_meta: value?, anchors: value?}", "JSON" => op_palette_ramps($args);
            "palette_tune", "{atlas: bytes, seeds: value, recipe: value, preset: value, dither: string, dither_amount: number}", "{blob,info}" => op_palette_tune($args, $buffers, $blobs);
            "tex_post", "{mesh: bytes, cfg: value, preset_colors: value}", "{blob,bytes}" => op_tex_post($args, $buffers, $blobs);
            "mesh_info", "{mesh: bytes}", "{vertices,triangles,has_normals,has_uvs,has_texture,alpha_cutout,atlas}" => op_mesh_info($args, $buffers, $blobs);
            "mesh_base_texture", "{mesh: bytes, raw: bool?}", "{blob}" => op_mesh_base_texture($args, $buffers, $blobs);
            "mesh_positions", "{mesh: bytes}", "tensor<float32>[vertices,3]" => {
                    let bytes = read_bytes_field($args, "mesh", $buffers, $blobs)?;
                    let surface = pk::glb_patch::read_surface(&bytes).map_err(KernelError::bad_request)?;
                    let data = surface.positions.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
                    let nd = NdBuffer::new(NdDtype::Float32, vec![surface.positions.len(), 3], data)
                        .map_err(KernelError::internal)?;
                    Ok(nd.into_wire_json($out_buffers))
                };
            "mesh_clean", "{mesh: bytes}", "{blob,vertices,triangles}" => op_mesh_clean($args, $buffers, $blobs);
            "mesh_decimate", "{mesh: bytes, target_faces: uint, planar_weight: number}", "{blob,vertices,triangles}" => op_mesh_decimate($args, $buffers, $blobs);
            "mesh_retopo", "{mesh: bytes, vertex_weights: array<number>?}", "{blob,vertices,triangles}" => op_mesh_retopo($args, $buffers, $blobs);
            "mesh_unwrap_uv", "{mesh: bytes, mode: string, charts: array?, face_weights: array<number>?}", "{blob,vertices,uvs,charts}" => op_mesh_unwrap_uv($args, $buffers, $blobs);
            "mesh_compact", "{mesh: bytes}", "{blob,stats}" => op_mesh_compact($args, $buffers, $blobs);
            "mesh_merge", "{meshes: array, names: array}", "{blob}" => op_mesh_merge($args, $buffers, $blobs);
            "mesh_double_sided", "{mesh: bytes, enabled: bool}", "{blob}" => op_mesh_double_sided($args, $buffers, $blobs);
            "mesh_transform", "{mesh: bytes, matrix: array<number>}", "{blob}" => op_mesh_transform($args, $buffers, $blobs);
            "mesh_split_uv_rect", "{mesh: bytes, texture: bytes, name: string, rect: array<number>}", "{blob}" => op_mesh_split_uv_rect($args, $buffers, $blobs);
            "mesh_outline_hull", "{mesh: bytes, mode: string, width: number, color: string}", "{blob}" => op_mesh_outline_hull($args, $buffers, $blobs);
            "mesh_render_views", "{mesh: bytes, views: array, size: uint, shading: string, wireframe: bool, clip: string, clip_frac: number, pitch_deg: number, supersample: uint, texture_override: value}", "{views,faces,textured,clip,clips}" => op_mesh_render_views($args, $buffers, $blobs);
            "mesh_render_icons", "{mesh: bytes, sizes: value, palette: value|null, yaw_deg: number, pitch_deg: number, frame_turn: bool?, shading: string, outline: string, outline_color: string, outline_darken: number, outline_hex: string}", "{icons}" => op_mesh_render_icons($args, $buffers, $blobs);
            "mesh_ray_pick", "{mesh: bytes, width: uint, height: uint, x: value, u: value, y: value, v: value, yaw_deg: number, pitch_deg: number}", "{hit,position,normal,face_index,uv}" => op_mesh_ray_pick($args, $buffers, $blobs);
            "mesh_align_canonical", "{mesh: bytes, target_height: number}", "{matrix,info}" => op_mesh_align_canonical($args, $buffers, $blobs);
            "mesh_align_object", "{mesh: bytes, size_dim: string, target_size: number, quarter_turns: int, flip: bool, auto_forward: bool, long_axis: string, tip_forward: bool}", "{matrix,info}" => op_mesh_align_object($args, $buffers, $blobs);
            "mesh_suggest_cuts", "{mesh: bytes, category: string, band_frac: number, tiny_frac: number}", "JSON" => op_mesh_suggest_cuts($args, $buffers, $blobs);
            "mesh_sdf_carve", "{mesh: bytes, res: uint, pad: number, raw: bool, space: string, cuts: value}", "{blob,mesh,carved,bounds,to_aligned}" => op_mesh_sdf_carve($args, $buffers, $blobs);
            "mesh_marching_cubes", "{grid: tensor, res: uint, bounds: array?}", "{blob,triangles}" => op_mesh_marching_cubes($args, $buffers, $blobs, $tensors);
            "mesh_bake_views", "{mesh: bytes, views: array<bytes>, weights: array<number>, painted_orig: array<bytes>?, depths: array<bytes>?, cameras: array, ...}", "{blob,bake_seen,tex_width,tex_height,view_palette}" => op_mesh_bake_views($args, $buffers, $blobs);
            "mesh_render_mv_layouts", "{mesh: bytes, cameras: array, res: uint}", "{pos_blobs,nrm_blobs,depth_blobs,frame,center,scale,camera_info,views}" => op_mesh_render_mv_layouts($args, $buffers, $blobs, false);
            "mesh_render_textured_views", "{mesh: bytes, cameras: array, res: uint}", "{pos_blobs,nrm_blobs,depth_blobs,frame,center,scale,camera_info,views,textured_blobs}" => op_mesh_render_mv_layouts($args, $buffers, $blobs, true);
            "mesh_relayout_uv", "{mesh: bytes, uv_layout: string, atlas_px: uint, old_bake: value?, texel_stamps: array?, charts: array?}", "{blob,stats}" => op_mesh_relayout_uv($args, $buffers, $blobs);
            "mesh_remap_bake", "{old_bake: bytes, new_mesh: bytes}", "{blob}" => op_mesh_remap_bake($args, $buffers, $blobs);
            "mesh_surface_matches", "{source: bytes, target: bytes, fraction: number}", "{matches}" => op_mesh_surface_matches($args, $buffers, $blobs);
            "mesh_rig_prepare", "{mesh: bytes}", "{blob}" => op_mesh_rig_prepare($args, $buffers, $blobs);
            "mesh_rig_read", "{mesh: bytes, weights: bool}", "object" => op_mesh_rig_read($args, $buffers, $blobs);
            "mesh_rig_wiggle", "{mesh: bytes, intensity: number, joint_overrides: value|null}", "{blob,info}" => op_mesh_rig_wiggle($args, $buffers, $blobs);
            "mesh_anim_retarget", "{data: bytes, filename: string, hips_y: number}", "{clips}" => op_mesh_anim_retarget($args, $buffers, $blobs);
            "mesh_anim_embed", "{mesh: bytes, clips: value, replace: bool}", "{blob,clips}" => op_mesh_anim_embed($args, $buffers, $blobs);
            "geometry_capture_displacement", "{before: bytes, after: bytes, reference: bytes?}", "{pos,disp,nrm,mismatch}" => op_geometry_capture_displacement($args, $buffers, $blobs, $out_buffers);
            "geometry_sample_displacement", "{mesh: bytes, reference: bytes}", "{pos,disp,nrm,cur_base,cur_disp,changed}" => op_geometry_sample_displacement($args, $buffers, $blobs, $out_buffers);
            "mesh_parts_detect", "{prev: value|null, name: string}", "{doc}" => op_mesh_parts_detect($args, $buffers, $blobs);
            "geometry_project_texture", "{mesh: bytes, image: bytes, samples: bytes?}", "{blob}" => op_geometry_project_texture($args, $buffers, $blobs);
            "mesh_edit", "{mesh: bytes, texture: bytes?, texture_mask: bytes?, texture_sampler: string?, positions: bytes?, wiggle: bytes?, match_surface: bytes?}", "{blob}" => op_mesh_edit($args, $buffers, $blobs);
            "image_prepare_alpha", "{image: bytes, fill: bytes?, alpha_cutoff: uint, strict_fill: bool}", "{blob,width,height,fill_width,fill_height}" => op_image_prepare_alpha($args, $buffers, $blobs);
            "geometry_compare_texture", "{mesh: bytes, texture: bytes, base: bytes, previous: bytes?}", "{blob}" => op_geometry_compare_texture($args, $buffers, $blobs);
            "mesh_layers_follow", "{before: bytes, after: bytes}", "object" => op_mesh_layers_follow($args, $buffers, $blobs);
            "mesh_hidden_texture", "{mesh: bytes, seen: value?, mirrored: bool, color: value}", "{texture,estimate,count,source}" => op_mesh_hidden_texture($args, $buffers, $blobs);
            "mesh_fill_knife_caps", "{mesh: bytes, seen: bytes, cuts: array}", "{blob}" => op_mesh_fill_knife_caps($args, $buffers, $blobs);
            "mesh_hidden_mask", "{mesh: bytes, w: uint, h: uint, seen: bytes?, estimate: bool, mirrored: bool}", "{mask,estimate,count,source}" => op_mesh_hidden_mask($args, $buffers, $blobs);
            "mesh_sort_json_keys", "{mesh: bytes}", "{blob}" => op_mesh_sort_json_keys($args, $buffers, $blobs);
            "palette_normalize_recipe", "{recipe: value}", "{ramps,global}" => op_palette_normalize_recipe($args);
            "geometry_project_selection", "{mesh: bytes, resolution: uint, atlas: tensor, cameras: bytes?}", "{mask,bounds}" => op_geometry_project_selection($args, $buffers, $blobs, $tensors);
            "image_render_selection", "{image: bytes, mask: bytes, box: array, output_side: uint}", "{init,noise_mask_png,noise_mask}" => op_image_render_selection($args, $buffers, $blobs);
            "image_apply_offsets", "{image: bytes, size: uint, indices: tensor, offsets: tensor}", "{blob}" => op_image_apply_offsets($args, $buffers, $blobs, $tensors);
            "image_changed_pixels", "{base: bytes, edited: bytes, size: uint, threshold: number, downscale: string}", "{blob}" => op_image_changed_pixels($args, $buffers, $blobs);
            "mesh_expr_project", "{mesh: bytes, views: array<bytes>, box: value, noise_mask: bytes, generated: bytes, raw_size: uint, object_kind: bool, ...}", "{delta_npz}" => op_mesh_expr_project($args, $buffers, $blobs);
            "mesh_mv_guides", "{pos_images: array, nrm_images: array, res: uint}", "{guides}" => op_mesh_mv_guides($args, $buffers, $blobs);
            "mesh_build_low_poly", "{mesh: bytes, layout: string, detail_stamps: array?, texel_stamps: array?, charts: array?}", "{blob,vertices,triangles,charts}" => op_mesh_build_low_poly($args, $buffers, $blobs);
            "mesh_align_to_base", "{mesh: bytes, base: bytes}", "{matrix,info}" => op_mesh_align_to_base($args, $buffers, $blobs);
            "mesh_active_views", "{}", "{cameras,weights}" => op_mesh_active_views();
            "mesh_camera_info", "{cameras: array}", "{camera_info}" => op_mesh_camera_info($args);
            "image_silhouette_rgb", "{image: bytes, size: uint, rim: uint, luma_threshold: number}", "{blob}" => op_image_silhouette_rgb($args, $buffers, $blobs);
            "image_transfer_slice_colors", "{views: array<bytes>, positions: array<bytes>, depths: array<bytes>, reference: array<uint>, targets: array<uint>, slices: uint, erode: number, soft_erode: number, distance: number, blend: number}", "{blobs}" => op_image_transfer_slice_colors($args, $buffers, $blobs);
            "image_luma_levels", "{image: bytes, levels: array, tag: string}", "{mask,width,height,tag}" => op_image_luma_levels($args, $buffers, $blobs);
            "geometry_uv_transfer_mask", "{mask: bytes, old_mesh: bytes, new_mesh: bytes, tag: string, default_tag: string}", "{blob}" => op_geometry_uv_transfer_mask($args, $buffers, $blobs);
            "geometry_uv_sample_mask", "{mesh: bytes, width: uint, height: uint, mirrored: bool, mask: bytes?, tag: string?, estimate_side: uint?, fit_tolerance: number?}", "{problem,blob,tag}" => op_geometry_uv_sample_mask($args, $buffers, $blobs);
            "image_sample_rgb_alpha", "{image: bytes, size: uint, use_mode: bool}", "{atlas,mask,width,height}" => op_image_sample_rgb_alpha($args, $buffers, $blobs);
            "texture_atlas_tune", "{atlas: bytes, seeds: value, recipe: value, preset: value, preset_ramps: value?, preset_anchors: value?, preset_name: string, dither: string, dither_amount: number, dither_band: uint, want_labels: bool}", "{blob,info,labels}" => op_texture_atlas_tune($args, $buffers, $blobs);
            "mesh_clear_body", "{mesh: bytes, base: bytes, clearance_m: number, smooth_iters: uint, mask: value?}", "{blob,report}" => op_mesh_clear_body($args, $buffers, $blobs);
            "geometry_sample_scalar_field", "{mesh: bytes, resolution: uint, padding: number}", "{grid,bounds,matrix,info}" => op_geometry_sample_scalar_field($args, $buffers, $blobs, $out_buffers);
            "geometry_extract_scalar_field", "{field: tensor, resolution: uint, bounds: number, regions: array}", "{mesh,carved}" => op_geometry_extract_scalar_field($args, $buffers, $blobs, $tensors);
            "geometry_prepare_regions", "{regions: array, transform: array?}", "{items,text}" => op_geometry_prepare_regions($args);
            "geometry_regions_to_local", "{regions: array, matrix: array}", "{regions}" => op_geometry_regions_to_local($args);
            "geometry_region_components", "{mesh: bytes, regions: array}", "{separated}" => op_geometry_region_components($args, $buffers, $blobs);
            "image_sample_window", "{image: bytes, target: uint, res: uint, filter: string, depth: bytes?, window: object?, control: object?}", "{base,init,crop,noise,control,depth}" => op_image_sample_window($args, $buffers, $blobs);
            "image_composite_window", "{base: bytes, generated: bytes, filter: string, crop: value?, restore_mask: bytes?}", "{blob}" => op_image_composite_window($args, $buffers, $blobs);
            "geometry_surface_vectors", "{mesh: bytes, attribute: string, skip_invalid: bool?}", "{positions,vectors}|null" => op_geometry_surface_vectors($args, $buffers, $blobs, $out_buffers);
            "geometry_nearest_rows", "{source: tensor, samples: tensor}", "tensor<int32>[samples]" => op_geometry_nearest_rows($args, $buffers, $tensors, $out_buffers);
            "geometry_write_vectors", "{mesh: bytes, attribute: string, vectors: tensor, unit_interval: bool}", "{blob}" => op_geometry_write_vectors($args, $buffers, $blobs, $tensors);
            "geometry_prune_components", "{mesh: bytes, points: tensor, radius_fraction: number, weld_fraction: number, coverage: number, scale_floor: number, patch_weld: number}", "{blob,dropped}" => op_geometry_prune_components($args, $buffers, $blobs, $tensors);
            "geometry_prune_triangles", "{mesh: bytes, vertices: bytes, weld: number}", "{blob,dropped}" => op_geometry_prune_triangles($args, $buffers, $blobs);
            "mesh_plain", "{mesh: bytes}", "{blob}" => {
                    let raw = read_bytes_field($args, "mesh", $buffers, $blobs)?;
                    let mut mesh = pk::glb_io::read_glb_bytes(&raw).map_err(KernelError::bad_request)?;
                    mesh.texture_png = None;
                    mesh.alpha_cutout = false;
                    let out = pk::glb_io::write_glb_bytes(&mesh).map_err(KernelError::bad_request)?;
                    Ok(json!({ "blob": store_blob($blobs, out)? }))
                };
            "geometry_component_document", "{doc: value, serialize: bool?}", "{doc}|{blob}" => op_geometry_component_document($args, $blobs);
            "geometry_component_layout", "{mesh: bytes, doc: value, band_frac: number, tiny_frac: number, ungrouped: bool?}", "{components,model}" => op_geometry_component_layout($args, $buffers, $blobs);
            "geometry_component_membership", "{mesh: bytes, doc: value, band_frac: number, tiny_frac: number}", "{indices,groups,count}" => op_geometry_component_membership($args, $buffers, $blobs, $out_buffers);
            "mesh_parts_bake", "{clips: array<string>|null, mode: string, name: string}", "{blob,info}" => op_mesh_parts_bake($args, $buffers, $blobs);
            "geometry_component_bounds", "{mesh: bytes, doc: value, band_frac: number, tiny_frac: number}", "{min,max,parts}" => op_geometry_component_bounds($args, $buffers, $blobs);
            "geometry_component_motion_tracks", "{mesh: bytes, doc: value, preset: string, band_frac: number, tiny_frac: number}", "{name,fps,joints,root?}" => op_geometry_component_motion_tracks($args, $buffers, $blobs);
            "mesh_parts_icon_pixels", "{size: uint, mesh: bytes, yaw_deg: number, pitch_deg: number}", "{pixels}" => op_mesh_parts_icon_pixels($args, $buffers, $blobs);
            "image_optimize_png", "{image: bytes, level: uint}", "{blob}" => op_image_optimize_png($args, $buffers, $blobs);
            "mesh_anim_meta", "{clips: value}", "{clips}" => op_mesh_anim_meta($args, $buffers, $blobs);
            "skeleton_preset_tracks", "{id: string, joints: array, origin: array}", "{clip}" => op_skeleton_preset_tracks($args);
            "mesh_parts_merge", "{ids: value, into: value|null}", "{doc,kept}" => op_mesh_parts_merge($args, $buffers, $blobs);
            "mesh_parts_recompute", "{id: string, only_pivot_axis: bool}", "{doc}" => op_mesh_parts_recompute($args, $buffers, $blobs);
            "mesh_parts_reconcile", "{name: string}", "{doc,changed}" => op_mesh_parts_reconcile($args, $buffers, $blobs);
            "mesh_parts_split", "{id: string, name: string}", "{doc,ids}" => op_mesh_parts_split($args, $buffers, $blobs);
            "geometry_scene_arrays", "{mesh: bytes, positions_only: bool?, count_only: bool?}", "{positions?,vertex_count,triangles?,triangle_count?,primitive_layout?}" => op_geometry_scene_arrays($args, $buffers, $blobs);
            "geometry_read_binding", "{mesh: bytes}", "{bones,parents,joint_positions,indices,weights}" => op_geometry_read_binding($args, $buffers, $blobs);
            "geometry_bind_skeleton", "{mesh: bytes, bones: array, parents: array, joint_positions: array, indices: bytes, weights: bytes, preset: string, include_test_anims: bool, selected_clips: array|null, imported: array, joint_overrides: value|null, auto_seed_wiggle: bool}", "{blob,info}" => op_geometry_bind_skeleton($args, $buffers, $blobs);
            "geometry_apply_weight_edits", "{mesh: bytes, edits: bytes}", "{blob,report}|{error,count}|null" => op_geometry_apply_weight_edits($args, $buffers, $blobs);
            "mesh_rig_transfer", "{mesh: bytes, base: bytes, rigid_loose_parts: bool, smooth_iters: uint, preset: string, auto_seed_wiggle: bool}", "{blob}" => op_mesh_rig_transfer($args, $buffers, $blobs);
            "geometry_weight_structure", "{mesh: bytes, fixes: bytes|null}", "{names,parents,vertex_count,fixes}" => op_geometry_weight_structure($args, $buffers, $blobs);
            "geometry_prepare_weight_rows", "{mesh: bytes, fixes: bytes|null, bones: array, vidx: bytes, joints: bytes, weights: bytes, vertex_count: uint}", "{edits,carried,blob?,report?}" => op_geometry_prepare_weight_rows($args, $buffers, $blobs);
            "geometry_edit_weight_rows", "{mesh: bytes, fixes: bytes|null, op: string, bone: string|null, center: array|null, radius: number|null, whole_parts: bool, iterations: uint, strength: number}", "{edits,changed,carried,blob?,report?}" => op_geometry_edit_weight_rows($args, $buffers, $blobs);
            "geometry_relocate_weight_rows", "{mesh: bytes, fixes: bytes|null}", "{edits,before,blob?,report?}" => op_geometry_relocate_weight_rows($args, $buffers, $blobs);
            "geometry_weight_positions", "{edits: bytes, positions: tensor?}", "{positions}|{blob}|null" => op_geometry_weight_positions($args, $buffers, $blobs, $tensors, $out_buffers);
        }
    };
}

macro_rules! describe_operations {
    ($($name:literal, $arguments:literal, $result:literal => $handler:expr;)*) => {
        pub const OPERATIONS: &[OperationSchema] = &[
            $(OperationSchema { name: $name, arguments: $arguments, result: $result },)*
        ];
    };
}

with_kernel_operations!(describe_operations, args, buffers, blobs, out_buffers, tensors);
