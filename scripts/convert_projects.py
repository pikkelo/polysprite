#!/usr/bin/env python3
"""Convert Polysprite projects (meta.json + outfits/ + portraits/ + scenes/)
to Studio Kernel v1 projects (project.json + data/{concept,sprite}/ + variants/<vid>/lowpoly/).

Examples:
  # Safely copy and convert into a separate output directory (never modifies --src):
  python scripts/convert_projects.py --src projects --dst .work/tmp/converted

  # Dry-run summary without writing files:
  python scripts/convert_projects.py --src projects --dst .work/tmp/converted --dry-run

  # Convert in place (writes a backup copy first when --backup-dir is given):
  python scripts/convert_projects.py --in-place projects --backup-dir .work/projects-legacy-backup
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import struct
import sys
from typing import Any

LEGACY_MESHES = {
    "hp.glb": "hp_mesh.glb",
    "lp.glb": "uv_mesh.glb",
    "final.glb": "textured_mesh.glb",
    "rigged.glb": "rigged_mesh.glb",
}

VARIANT_PATH_KEYS = {
    "hp_mesh_path": "hp_mesh.glb",
    "lp_mesh_path": "uv_mesh.glb",
    "baked_raw_path": "baked_raw.glb",
    "final_mesh_path": "textured_mesh.glb",
    "rigged_mesh_path": "rigged_mesh.glb",
}

CONCEPT_ROOT_FILES = ("concept.png", "concept_raw.png", "cutout.png", "cutout_auto.png")
VALID_VARIANT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
VALID_HEX_RE = re.compile(r"^#?[0-9a-f]{6}$", re.IGNORECASE)
VALID_ORIGIN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$")


def _iso_from_mtime(path: Path) -> str:
    try:
        ts = path.stat().st_mtime
    except OSError:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _png_size(path: Path) -> tuple[int, int]:
    try:
        with path.open("rb") as f:
            head = f.read(24)
        if len(head) >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
            w, h = struct.unpack(">II", head[16:24])
            return int(w), int(h)
    except OSError:
        pass
    return 0, 0


def _sanitize_id(raw: str, fallback: str = "item", limit: int = 80) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "_", str(raw or "").strip().lower()).strip("_-")
    if not slug or not slug[0].isalnum():
        slug = f"{fallback}_{slug}" if slug else fallback
    return slug[:limit].rstrip("_-") or fallback


def _is_valid_palette(pal: Any) -> bool:
    if pal is None:
        return True
    if not isinstance(pal, dict):
        return False
    source = pal.get("source")
    if source == "none":
        return True
    if source not in ("concept", "saved"):
        return False
    ramps = pal.get("ramps")
    if not isinstance(ramps, list) or not ramps:
        return False
    has_color = False
    for r in ramps:
        if not isinstance(r, dict):
            continue
        colors = r.get("colors")
        if not isinstance(colors, list):
            continue
        for c in colors:
            if not isinstance(c, str) or not VALID_HEX_RE.match(c.strip()):
                return False
            has_color = True
        anchors = r.get("anchors")
        if anchors is not None:
            if not isinstance(anchors, list):
                return False
            for a in anchors:
                if a is not None and (not isinstance(a, str) or not VALID_HEX_RE.match(a.strip())):
                    return False
    if not has_color:
        return False
    if source == "saved":
        origin = pal.get("origin")
        if not isinstance(origin, dict):
            return False
        if origin.get("kind") not in ("classic", "mine"):
            return False
        oid = origin.get("id")
        if not isinstance(oid, str) or not VALID_ORIGIN_RE.match(oid):
            return False
    return True


def _clean_palette(pal: Any) -> dict[str, Any]:
    return pal if _is_valid_palette(pal) and isinstance(pal, dict) else {"source": "none"}


def _copy_file(src: Path, dst: Path) -> None:
    if src.is_symlink() or not src.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _copy_tree(src: Path, dst: Path) -> int:
    count = 0
    if not src.is_dir() or src.is_symlink():
        return 0
    for item in src.rglob("*"):
        if item.is_symlink() or not item.is_file():
            continue
        rel = item.relative_to(src)
        _copy_file(item, dst / rel)
        count += 1
    return count


def _build_mv_views_index(variant_lowpoly_dir: Path) -> int:
    mv_path = variant_lowpoly_dir / "mv_views.json"
    if mv_path.is_file():
        return 0
    painted_dir = variant_lowpoly_dir / "views" / "painted"
    if not painted_dir.is_dir():
        return 0
    groups = {
        "file": "painted",
        "refined": "refined",
        "depth": "layouts/depth",
        "normal": "layouts/normals",
        "position": "layouts/positions",
    }
    manifest = []
    for painted in sorted(painted_dir.glob("view_*.png")):
        entry = {}
        for key, subdir in groups.items():
            rel = f"views/{subdir}/{painted.name}"
            if (variant_lowpoly_dir / rel).is_file():
                entry[key] = rel
        if entry:
            manifest.append(entry)
    if manifest:
        mv_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return len(manifest)


def _convert_sprite_post_cfg(raw: Any, mode: str) -> dict[str, Any]:
    is_scene = mode == "scenes"
    base: dict[str, Any] = {
        "enabled": True,
        "remove_bg": not is_scene,
        "alpha_threshold": 0.6,
        "grid_mode": "div4",
        "target_px": 256,
        "outline": "none",
        "outline_color": "darker",
        "outline_darken": 0.5,
        "outline_hex": "#141013",
        "dither": "none",
        "dither_amount": 0.1,
        "dither_band": 1,
        "extra_colors": 0,
    }
    if isinstance(raw, dict):
        for k in list(base.keys()):
            if k in raw and raw[k] is not None:
                base[k] = raw[k]
    return base


def _convert_sprites(src_dir: Path, dst_dir: Path, meta: dict[str, Any], kind: str, stamp: str) -> tuple[dict[str, Any] | None, dict[str, int]]:
    raw_portraits = meta.get("portraits")
    raw_scenes = meta.get("scenes")
    portrait_rows: list[dict[str, Any]] = []
    if isinstance(raw_portraits, dict):
        for key, row in raw_portraits.items():
            if isinstance(row, dict):
                merged = dict(row)
                merged.setdefault("id", str(key))
                portrait_rows.append(merged)
    elif isinstance(raw_portraits, list):
        portrait_rows = [dict(row) for row in raw_portraits if isinstance(row, dict)]

    scene_rows: list[dict[str, Any]] = []
    if isinstance(raw_scenes, list):
        scene_rows = [dict(row) for row in raw_scenes if isinstance(row, dict)]
    elif isinstance(raw_scenes, dict):
        for key, row in raw_scenes.items():
            if isinstance(row, dict):
                merged = dict(row)
                merged.setdefault("id", str(key))
                scene_rows.append(merged)

    if not portrait_rows and not scene_rows:
        return None, {"portraits": 0, "scenes": 0}

    sprite_data_dir = dst_dir / "data" / "sprite"
    used_ids: set[str] = set()

    def alloc_id(raw_id: str, prefix: str) -> str:
        base = _sanitize_id(raw_id, fallback=prefix)
        cand = base
        idx = 2
        while cand in used_ids:
            cand = f"{base}_{idx}"
            idx += 1
        used_ids.add(cand)
        return cand

    def copy_item_image(rel_or_name: Any, fallback_dir: str, dst_rel: str) -> str | None:
        if not isinstance(rel_or_name, str) or not rel_or_name.strip():
            return None
        cand = src_dir / rel_or_name
        if not cand.is_file():
            cand = src_dir / fallback_dir / Path(rel_or_name).name
        if not cand.is_file() or cand.is_symlink():
            return None
        _copy_file(cand, sprite_data_dir / dst_rel)
        return dst_rel

    portrait_items: list[dict[str, Any]] = []
    portrait_id_map: dict[str, str] = {}
    for row in portrait_rows:
        orig_id = str(row.get("id") or row.get("expr") or "portrait")
        iid = alloc_id(orig_id, "portrait")
        portrait_id_map[orig_id] = iid
        p_path = copy_item_image(row.get("path") or f"portraits/{orig_id}.png", "portraits", f"items/{iid}.png")
        if not p_path:
            continue
        raw_path = copy_item_image(row.get("raw_path") or f"portraits/{orig_id}_raw.png", "portraits", f"items/{iid}_raw.png")
        cutout_path = copy_item_image(row.get("cutout_path") or f"portraits/{orig_id}_cutout.png", "portraits", f"items/{iid}_cutout.png")
        auto_path = copy_item_image(row.get("auto_cutout_path") or f"portraits/{orig_id}_auto_cutout.png", "portraits", f"items/{iid}_auto_cutout.png")
        w, h = int(row.get("width") or 0), int(row.get("height") or 0)
        if not w or not h:
            w, h = _png_size(sprite_data_dir / p_path)
        expr = str(row.get("expr") or orig_id.split("-")[0]).strip().lower() or "neutral"
        portrait_items.append({
            "id": iid,
            "label": str(row.get("label") or expr.title()),
            "expr": expr,
            "framing": str(row.get("framing") or "bust"),
            "prompt": str(row.get("prompt") or ""),
            "negative": str(row.get("negative") or ""),
            "seed": row.get("seed") if isinstance(row.get("seed"), int) else 0,
            "width": w,
            "height": h,
            "path": p_path,
            "raw_path": raw_path,
            "cutout_path": cutout_path,
            "auto_cutout_path": auto_path,
            "cutout_manual": bool(row.get("cutout_manual")),
            "raw_is_1x": bool(row.get("raw_is_1x")),
            "post_cfg": _convert_sprite_post_cfg(row.get("post_cfg"), "portraits"),
            "created_at": str(row.get("created_at") or row.get("updated_at") or stamp),
            "updated_at": str(row.get("updated_at") or row.get("created_at") or stamp),
        })

    crowned: dict[str, str] = {}
    raw_crown = meta.get("portrait_crown")
    if isinstance(raw_crown, dict):
        for expr_key, orig_pid in raw_crown.items():
            mapped = portrait_id_map.get(str(orig_pid))
            if mapped:
                crowned[str(expr_key)] = mapped

    scene_items: list[dict[str, Any]] = []
    for row in scene_rows:
        orig_id = str(row.get("id") or "scene")
        iid = alloc_id(orig_id, "scene")
        p_path = copy_item_image(row.get("path") or f"scenes/{orig_id}.png", "scenes", f"items/{iid}.png")
        if not p_path:
            continue
        raw_path = copy_item_image(row.get("raw_path") or f"scenes/{orig_id}_raw.png", "scenes", f"items/{iid}_raw.png")
        w, h = int(row.get("width") or 0), int(row.get("height") or 0)
        if not w or not h:
            w, h = _png_size(sprite_data_dir / p_path)
        scene_items.append({
            "id": iid,
            "label": str(row.get("title") or row.get("label") or orig_id),
            "prompt": str(row.get("prompt") or ""),
            "negative": str(row.get("negative") or ""),
            "aspect": str(row.get("aspect") or "16:9"),
            "seed": row.get("seed") if isinstance(row.get("seed"), int) else 0,
            "width": w,
            "height": h,
            "path": p_path,
            "raw_path": raw_path,
            "cutout_path": None,
            "auto_cutout_path": None,
            "cutout_manual": False,
            "raw_is_1x": bool(row.get("raw_is_1x")),
            "post_cfg": _convert_sprite_post_cfg(row.get("post_cfg"), "scenes"),
            "created_at": str(row.get("created_at") or stamp),
            "updated_at": str(row.get("updated_at") or row.get("created_at") or stamp),
        })

    if not portrait_items and not scene_items:
        return None, {"portraits": 0, "scenes": 0}

    custom_exprs = [e for e in (meta.get("custom_expressions") or []) if isinstance(e, dict)]

    def group_record(gid: str, name: str, mode: str, items: list[dict[str, Any]],
                     crown_map: dict[str, str] | None = None,
                     custom_e: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        return {
            "id": gid,
            "name": name,
            "mode": mode,
            "source_concept_id": None,
            "base_source": None,
            "settings": {
                "megapixels": 1.0 if mode == "scenes" else 0.5,
                "aspect": "16:9" if mode == "scenes" else "1:1",
                "remove_bg": mode != "scenes",
                "transparent_mode": "solid_white" if mode == "scenes" else "anima_rgba",
                "framing": "bust",
                "extra_colors": 0,
                "denoise": 0.72 if mode == "layers" else 0.7,
                "steps": 10 if mode == "scenes" else 8,
                "cfg": 1.0,
                "seed": -1,
                "lora_name": "",
                "lora_strength": 1.0,
                "use_pixel_lora": True,
                "negative": "score_1, score_2, score_3, chromatic aberration",
                "post_cfg": _convert_sprite_post_cfg(None, mode),
                "palette": None,
            },
            "items": items,
            "crowned": crown_map or {},
            "custom_expressions": custom_e or [],
            "created_at": stamp,
        }

    if kind == "prop":
        groups = [
            group_record("states_layers", "States & Layers", "layers", []),
            group_record("scenes", "Scenes", "scenes", scene_items),
        ]
        if portrait_items:
            groups.insert(0, group_record("portraits", "Portraits", "portraits", portrait_items, crowned, custom_exprs))
    else:
        groups = [
            group_record("portraits", "Portraits", "portraits", portrait_items, crowned, custom_exprs),
            group_record("outfits", "Outfits", "layers", []),
            group_record("scenes", "Scenes", "scenes", scene_items),
        ]

    next_seq = max(1, len(portrait_items) + len(scene_items) + 1)
    return {"groups": groups, "sources": [], "next_seq": next_seq}, {
        "portraits": len(portrait_items),
        "scenes": len(scene_items),
    }


def convert_one_project(src_dir: Path, dst_dir: Path, *, dry_run: bool = False, overwrite: bool = False) -> dict[str, Any]:
    meta_path = src_dir / "meta.json"
    if not meta_path.is_file():
        return {"project": src_dir.name, "status": "skip", "reason": "no meta.json"}
    if (dst_dir / "project.json").is_file() and not overwrite:
        return {"project": src_dir.name, "status": "skip", "reason": "project.json already exists"}

    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(raw_meta, dict):
        raise ValueError(f"{meta_path} is not a JSON object")

    kind = "prop" if raw_meta.get("kind") == "prop" else "character"
    char_name = str((raw_meta.get("character") or {}).get("character_name") or "").strip()
    title = str(raw_meta.get("project_title") or "").strip() or char_name or src_dir.name
    stamp = _iso_from_mtime(meta_path)

    data = dict(raw_meta)
    data.pop("kind", None)
    data.pop("project_title", None)
    data.pop("version", None)
    data.pop("palette", None)
    data.pop("tex_post_cfg", None)

    raw_outfits = data.pop("outfits", data.get("variants") or {})
    if not isinstance(raw_outfits, dict) or not raw_outfits:
        raw_outfits = {"default": {"id": "default", "name": "Default Variant" if kind == "prop" else "Default Outfit"}}
    active_variant = data.pop("active_outfit", None) or next(iter(raw_outfits), "default")
    if active_variant not in raw_outfits:
        active_variant = next(iter(raw_outfits), "default")

    # Sanitize top-level palettes so hydrateConceptData / hydrateLowpolyData always succeed.
    if isinstance(data.get("meta"), dict) and "palette" in data["meta"]:
        data["meta"] = dict(data["meta"])
        data["meta"]["palette"] = _clean_palette(data["meta"].get("palette"))
    if isinstance(data.get("post_cfg"), dict) and "palette_swap" in data["post_cfg"]:
        data["post_cfg"] = dict(data["post_cfg"])
        data["post_cfg"]["palette_swap"] = _clean_palette(data["post_cfg"].get("palette_swap"))

    # Sanitize variant records.
    variants: dict[str, Any] = {}
    for vid, vrow in raw_outfits.items():
        if not VALID_VARIANT_RE.match(str(vid)) or not isinstance(vrow, dict):
            continue
        cleaned = dict(vrow)
        cleaned["id"] = vid
        cleaned.pop("view_palette_sig", None)
        if "max_faces" in cleaned:
            mf = cleaned["max_faces"]
            if not isinstance(mf, int) or isinstance(mf, bool) or mf < 0:
                cleaned["max_faces"] = 1500 if kind == "prop" else 3000
        cleaned["paint_palette"] = _clean_palette(cleaned.get("paint_palette"))
        if isinstance(cleaned.get("tex_cfg"), dict) and "palette_swap" in cleaned["tex_cfg"]:
            cleaned["tex_cfg"] = dict(cleaned["tex_cfg"])
            cleaned["tex_cfg"]["palette_swap"] = _clean_palette(cleaned["tex_cfg"].get("palette_swap"))
        variants[vid] = cleaned
    if not variants:
        variants["default"] = {
            "id": "default",
            "name": "Default Variant" if kind == "prop" else "Default Outfit",
            "paint_palette": {"source": "none"},
        }
    if active_variant not in variants:
        active_variant = next(iter(variants))
    data["variants"] = variants

    # Clean concept gallery rows.
    raw_concepts = data.get("concepts") if isinstance(data.get("concepts"), list) else []
    concepts: list[dict[str, Any]] = []
    for row in raw_concepts:
        if not isinstance(row, dict) or not row.get("id"):
            continue
        crow = dict(row)
        if isinstance(crow.get("meta"), dict) and "palette" in crow["meta"]:
            crow["meta"] = dict(crow["meta"])
            crow["meta"]["palette"] = _clean_palette(crow["meta"].get("palette"))
        if isinstance(crow.get("post_cfg"), dict) and "palette_swap" in crow["post_cfg"]:
            crow["post_cfg"] = dict(crow["post_cfg"])
            crow["post_cfg"]["palette_swap"] = _clean_palette(crow["post_cfg"].get("palette_swap"))
        concepts.append(crow)

    synthesize_concept = not concepts and (
        (src_dir / "concept_raw.png").is_file() or (src_dir / "concept.png").is_file()
    )

    if dry_run:
        return {
            "project": src_dir.name,
            "status": "would-convert",
            "kind": kind,
            "title": title,
            "variants": len(variants),
            "concepts": 1 if synthesize_concept else len(concepts),
            "portraits": len(raw_meta.get("portraits") or []),
            "scenes": len(raw_meta.get("scenes") or []),
        }

    dst_dir.mkdir(parents=True, exist_ok=True)
    concept_dir = dst_dir / "data" / "concept"

    # 1. Copy concept root images & gallery entries.
    for fname in CONCEPT_ROOT_FILES:
        src_img = src_dir / fname
        if src_img.is_file():
            _copy_file(src_img, concept_dir / fname)

    legacy_concepts_dir = src_dir / "results" / "concepts"
    copied_concepts = 0
    if legacy_concepts_dir.is_dir():
        for entry in legacy_concepts_dir.iterdir():
            if entry.is_dir() and not entry.is_symlink():
                _copy_tree(entry, concept_dir / "concepts" / entry.name)
                copied_concepts += 1

    if synthesize_concept:
        cid = "legacy_main"
        c_dst = concept_dir / "concepts" / cid
        src_raw = src_dir / "concept_raw.png" if (src_dir / "concept_raw.png").is_file() else src_dir / "concept.png"
        src_img = src_dir / "concept.png" if (src_dir / "concept.png").is_file() else src_raw
        _copy_file(src_raw, c_dst / "raw.png")
        _copy_file(src_img, c_dst / "image.png")
        if (src_dir / "cutout.png").is_file():
            _copy_file(src_dir / "cutout.png", c_dst / "cutout.png")
        if (src_dir / "cutout_auto.png").is_file():
            _copy_file(src_dir / "cutout_auto.png", c_dst / "auto.png")
        w, h = _png_size(src_img)
        concepts = [{
            "id": cid,
            "seed": data.get("concept_seed"),
            "meta": dict(data.get("meta") or {}),
            "post_cfg": dict(data.get("post_cfg") or {}),
            "raw_is_1x": bool(data.get("raw_concept_is_1x")),
            "width": w,
            "height": h,
            "cutout_manual": bool(data.get("cutout_manual")),
            "revision": "legacy01",
        }]
        data["main_concept_id"] = cid
        copied_concepts = 1

    data["concepts"] = concepts

    # 2. Copy outfit/variant files into variants/<vid>/lowpoly/ with canonical mesh names.
    total_views = 0
    for vid, vrow in variants.items():
        v_src = src_dir / "outfits" / vid
        v_dst = dst_dir / "variants" / vid / "lowpoly"
        v_dst.mkdir(parents=True, exist_ok=True)
        if v_src.is_dir() and not v_src.is_symlink():
            for child in v_src.iterdir():
                if child.is_symlink():
                    continue
                target_name = LEGACY_MESHES.get(child.name, child.name)
                if child.is_dir():
                    _copy_tree(child, v_dst / target_name)
                elif child.is_file():
                    _copy_file(child, v_dst / target_name)
        total_views += _build_mv_views_index(v_dst)
        for pkey, canonical in VARIANT_PATH_KEYS.items():
            if vrow.get(pkey):
                if (v_dst / canonical).is_file():
                    vrow[pkey] = f"variants/{vid}/lowpoly/{canonical}"
                else:
                    vrow[pkey] = None

    # 3. Convert portraits & scenes into ext.sprite + data/sprite/items/.
    sprite_ext, sprite_counts = _convert_sprites(src_dir, dst_dir, raw_meta, kind, stamp)
    for legacy_key in ("portraits", "scenes", "portrait_crown", "custom_expressions", "next_scene_num"):
        data.pop(legacy_key, None)

    ext: dict[str, Any] = {}
    if sprite_ext is not None:
        ext["sprite"] = sprite_ext

    envelope = {
        "schema": 1,
        "kind": kind,
        "title": title,
        "untitled": False,
        "created": stamp,
        "updated": stamp,
        "active_variant": active_variant,
        "data": data,
        "ext": ext,
    }
    (dst_dir / "project.json").write_text(json.dumps(envelope, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "project": src_dir.name,
        "status": "converted",
        "kind": kind,
        "title": title,
        "variants": len(variants),
        "concepts": copied_concepts or len(concepts),
        "mv_views": total_views,
        "portraits": sprite_counts["portraits"],
        "scenes": sprite_counts["scenes"],
    }


def _find_legacy_projects(root: Path) -> list[Path]:
    if (root / "meta.json").is_file():
        return [root]
    found: list[Path] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.is_symlink() or child.name.startswith("."):
            continue
        if (child / "meta.json").is_file():
            found.append(child)
        else:
            # Recurse into user project folders (skip already-converted projects).
            if not (child / "project.json").is_file():
                found.extend(_find_legacy_projects(child))
    return found


def convert_in_place(project_dir: Path, *, backup_root: Path | None, base_root: Path, dry_run: bool) -> dict[str, Any]:
    if (project_dir / "project.json").is_file():
        return {"project": project_dir.name, "status": "skip", "reason": "project.json already exists"}
    if not (project_dir / "meta.json").is_file():
        return {"project": project_dir.name, "status": "skip", "reason": "no meta.json"}
    if dry_run:
        return convert_one_project(project_dir, project_dir, dry_run=True)

    rel = project_dir.relative_to(base_root) if project_dir != base_root else Path(project_dir.name)
    stage_dir = project_dir.parent / f".converting_{project_dir.name}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    try:
        result = convert_one_project(project_dir, stage_dir, dry_run=False, overwrite=True)
        if backup_root is not None:
            bak_dst = backup_root / rel
            if bak_dst.exists():
                shutil.rmtree(bak_dst)
            bak_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(project_dir), str(bak_dst))
        else:
            shutil.rmtree(project_dir)
        shutil.move(str(stage_dir), str(project_dir))
        return result
    except Exception:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert legacy Polysprite projects to Studio Kernel v1 format.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--src", type=Path, help="Legacy project or projects root folder (copied to --dst).")
    group.add_argument("--in-place", type=Path, help="Convert legacy projects in place inside this folder.")
    parser.add_argument("--dst", type=Path, help="Output folder (required with --src).")
    parser.add_argument("--backup-dir", type=Path, default=None, help="With --in-place, move originals here before replacing.")
    parser.add_argument("--overwrite", action="store_true", help="With --src/--dst, overwrite existing converted projects.")
    parser.add_argument("--dry-run", action="store_true", help="Report what would be converted without writing files.")
    args = parser.parse_args(argv)

    if args.src is not None:
        if args.dst is None:
            parser.error("--dst is required when using --src")
        src_root = args.src.resolve()
        dst_root = args.dst.resolve()
        if src_root == dst_root or dst_root.is_relative_to(src_root):
            parser.error("--dst must not be the same as or inside --src (use --in-place instead)")
        projects = _find_legacy_projects(src_root)
        if not projects:
            print(f"No legacy meta.json projects found under {src_root}")
            return 0
        single = len(projects) == 1 and projects[0] == src_root
        results = []
        for proj in projects:
            target = dst_root if single else dst_root / proj.relative_to(src_root)
            if args.overwrite and not args.dry_run and target.exists():
                shutil.rmtree(target)
            res = convert_one_project(proj, target, dry_run=args.dry_run, overwrite=args.overwrite)
            results.append(res)
    else:
        base_root = args.in_place.resolve()
        backup_root = args.backup_dir.resolve() if args.backup_dir else None
        projects = _find_legacy_projects(base_root)
        if not projects:
            print(f"No legacy meta.json projects found under {base_root}")
            return 0
        results = [
            convert_in_place(proj, backup_root=backup_root, base_root=base_root, dry_run=args.dry_run)
            for proj in projects
        ]

    converted = sum(1 for r in results if r["status"] in ("converted", "would-convert"))
    skipped = sum(1 for r in results if r["status"] == "skip")
    for r in results:
        if r["status"] == "skip":
            print(f"  [skip] {r['project']}: {r['reason']}")
        else:
            print(
                f"  [{r['status']}] {r['project']} ({r['kind']}, title={r['title']!r}): "
                f"{r['variants']} variant(s), {r['concepts']} concept(s), "
                f"{r.get('portraits', 0)} portrait(s), {r.get('scenes', 0)} scene(s)"
            )
    print(f"Done: {converted} converted, {skipped} skipped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
