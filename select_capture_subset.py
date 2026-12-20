"""Select a balanced 24-view 360-degree subset from the COLMAP South Building
dataset for Lab 1 (Poin 2) and export lightweight previews, a COLMAP-derived
manifest with coverage & provenance metadata, and a contact sheet.

Source dataset (kept locally in `dataset/south-building/`, ignored by Git):
  COLMAP South Building (128 images, UNC Chapel Hill, Christopher Zach;
  Schoenberger & Frahm, CVPR 2016 — https://colmap.github.io/datasets.html).

Run:
  python select_capture_subset.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import ExifTags, Image, ImageOps

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "dataset" / "south-building"
OUT_DIR = HERE / "data" / "south_building_subset"
OUT_IMG_DIR = OUT_DIR / "images"

N_VIEWS = 24
PREVIEW_WIDTH = 640
JPEG_QUALITY = 85


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert COLMAP Hamilton quaternion (qw, qx, qy, qz) to 3x3 rotation R (world->cam)."""
    w, x, y, z = qvec
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=float)


def parse_cameras(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            cam_id = int(parts[0])
            model = parts[1]
            width = int(parts[2])
            height = int(parts[3])
            params = [float(p) for p in parts[4:]]
            return {
                "camera_id": cam_id,
                "model": model,
                "width": width,
                "height": height,
                "params": params,
                "fx": params[0],
                "fy": params[0],
                "cx": params[1],
                "cy": params[2],
                "k1": params[3] if len(params) > 3 else 0.0,
            }
    raise RuntimeError(f"No camera entry found in {path}")


def parse_images(path: Path) -> list[dict]:
    lines = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                lines.append(s)

    frames = []
    for i in range(0, len(lines), 2):
        parts = lines[i].split()
        img_id = int(parts[0])
        qvec = np.array([float(x) for x in parts[1:5]], dtype=float)
        tvec = np.array([float(x) for x in parts[5:8]], dtype=float)
        cam_id = int(parts[8])
        name = parts[9]
        R_w2c = qvec_to_rotmat(qvec)
        c2w = R_w2c.T
        center = -c2w @ tvec
        frames.append({
            "image_id": img_id,
            "camera_id": cam_id,
            "file": name,
            "qvec": qvec,
            "tvec": tvec,
            "center": center,
            "c2w": c2w,
        })
    return frames


def extract_exif_summary(image_path: Path) -> dict:
    with Image.open(image_path) as img:
        w, h = img.size
        exif = img.getexif()
        summary = {"width": w, "height": h}
        for tag_id, val in exif.items():
            tag = ExifTags.TAGS.get(tag_id, str(tag_id))
            if tag in ("Make", "Model", "DateTime"):
                summary[tag] = str(val).strip()
        ifd = exif.get_ifd(0x8769)
        for tag_id, val in ifd.items():
            tag = ExifTags.TAGS.get(tag_id, str(tag_id))
            if tag in ("FocalLength", "FocalLengthIn35mmFilm", "FNumber", "ExposureTime", "DateTimeOriginal"):
                summary[tag] = float(val) if hasattr(val, "numerator") else str(val).strip()
        return summary


def angular_distance_deg(a: float, b: float) -> float:
    diff = (a - b + 180.0) % 360.0 - 180.0
    return abs(diff)


def select_evenly_spaced_views(frames: list[dict], n_views: int):
    centers = np.array([fr["center"] for fr in frames])
    centroid = centers.mean(axis=0)

    for fr in frames:
        rel = fr["center"] - centroid
        az = float((np.degrees(np.arctan2(rel[2], rel[0])) + 360.0) % 360.0)
        radius_xz = float(np.hypot(rel[0], rel[2]))
        fr["azimuth_deg"] = az
        fr["radius_xz"] = radius_xz
        fr["height_y"] = float(fr["center"][1])

    targets = np.linspace(0.0, 360.0, n_views, endpoint=False)
    used_ids = set()
    selected = []
    for target_az in targets:
        candidates = [fr for fr in frames if fr["image_id"] not in used_ids]
        best = min(candidates, key=lambda fr: angular_distance_deg(fr["azimuth_deg"], float(target_az)))
        used_ids.add(best["image_id"])
        best_copy = dict(best)
        best_copy["target_azimuth_deg"] = float(target_az)
        selected.append(best_copy)

    selected.sort(key=lambda fr: fr["azimuth_deg"])
    return selected, centroid


def compute_coverage_stats(selected: list[dict]) -> dict:
    az = np.array([fr["azimuth_deg"] for fr in selected])
    radii = np.array([fr["radius_xz"] for fr in selected])
    heights = np.array([fr["height_y"] for fr in selected])
    gaps = np.diff(np.append(az, az[0] + 360.0))
    return {
        "n_selected_views": len(selected),
        "azimuth_min_deg": round(float(az.min()), 2),
        "azimuth_max_deg": round(float(az.max()), 2),
        "azimuth_span_deg": round(float(360.0 - gaps.max()), 2),
        "angular_gap_min_deg": round(float(gaps.min()), 2),
        "angular_gap_mean_deg": round(float(gaps.mean()), 2),
        "angular_gap_max_deg": round(float(gaps.max()), 2),
        "radius_xz_min": round(float(radii.min()), 3),
        "radius_xz_mean": round(float(radii.mean()), 3),
        "radius_xz_max": round(float(radii.max()), 3),
        "height_y_min": round(float(heights.min()), 3),
        "height_y_mean": round(float(heights.mean()), 3),
        "height_y_max": round(float(heights.max()), 3),
    }


def export_previews(selected: list[dict]) -> tuple[int, int, float]:
    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    out_w, out_h = 0, 0
    for idx, fr in enumerate(selected, start=1):
        src = RAW_DIR / "images" / fr["file"]
        dst_name = f"view_{idx:02d}_{fr['file']}"
        dst = OUT_IMG_DIR / dst_name
        with Image.open(src) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            w, h = img.size
            scale = PREVIEW_WIDTH / float(w)
            new_h = int(round(h * scale))
            resized = img.resize((PREVIEW_WIDTH, new_h), Image.Resampling.LANCZOS)
            resized.save(dst, format="JPEG", quality=JPEG_QUALITY, optimize=True)
            out_w, out_h = resized.size
        total_bytes += dst.stat().st_size
        fr["preview_file"] = f"images/{dst_name}"
    return out_w, out_h, total_bytes / (1024.0 * 1024.0)


def save_contact_sheet(all_frames: list[dict], selected: list[dict], centroid: np.ndarray, out_path: Path):
    fig = plt.figure(figsize=(17.5, 10.2), dpi=130)
    outer = fig.add_gridspec(1, 2, width_ratios=[3.1, 1.35], wspace=0.14)
    gs_left = outer[0].subgridspec(4, 6, wspace=0.10, hspace=0.28)
    gs_right = outer[1].subgridspec(2, 1, hspace=0.34)

    # Left 4x6 grid: 24 selected views
    for idx, fr in enumerate(selected):
        r, c = divmod(idx, 6)
        ax = fig.add_subplot(gs_left[r, c])
        img_path = OUT_DIR / fr["preview_file"]
        with Image.open(img_path) as im:
            ax.imshow(im)
        ax.set_title(f"#{idx+1:02d} {fr['azimuth_deg']:.0f}°\n{fr['file']}", fontsize=7.5, pad=2)
        ax.axis("off")

    # Right top: top-down XZ camera ring plot
    ax_ring = fig.add_subplot(gs_right[0, 0])
    all_c = np.array([fr["center"] for fr in all_frames])
    sel_c = np.array([fr["center"] for fr in selected])
    ax_ring.scatter(all_c[:, 0], all_c[:, 2], s=14, c="#b0bec5", label=f"All COLMAP ({len(all_frames)})")
    sel_loop = np.vstack([sel_c, sel_c[:1]])
    ax_ring.plot(sel_loop[:, 0], sel_loop[:, 2], color="#e65100", lw=1.1, alpha=0.7)
    ax_ring.scatter(sel_c[:, 0], sel_c[:, 2], s=36, c="#ff6d00", edgecolor="black", lw=0.5,
                    zorder=4, label=f"Selected ({len(selected)})")
    ax_ring.scatter([centroid[0]], [centroid[2]], s=70, marker="x", c="#003366", lw=2, label="Ring centroid")
    for idx in range(0, len(selected), 3):
        ax_ring.annotate(f"#{idx+1}", (sel_c[idx, 0], sel_c[idx, 2]),
                         textcoords="offset points", xytext=(4, 4), fontsize=7.5, color="#14213d")
    ax_ring.set_title("Top-Down Camera Ring (XZ Plane)", fontsize=9.8, fontweight="bold", pad=6)
    ax_ring.set_xlabel("X (COLMAP units)", fontsize=8.5)
    ax_ring.set_ylabel("Z (COLMAP units)", fontsize=8.5)
    ax_ring.set_aspect("equal", adjustable="datalim")
    ax_ring.grid(True, linestyle="--", alpha=0.35)
    ax_ring.legend(fontsize=7.5, loc="upper right")

    # Right bottom: distance & height profile vs azimuth
    ax_alt = fig.add_subplot(gs_right[1, 0])
    az_sel = [fr["azimuth_deg"] for fr in selected]
    y_sel = [fr["height_y"] for fr in selected]
    r_sel = [fr["radius_xz"] for fr in selected]
    ax_alt.plot(az_sel, r_sel, "o-", color="#003366", markersize=4, label="Horizontal radius (XZ)")
    ax_alt.plot(az_sel, y_sel, "s--", color="#2d6a4f", markersize=4, label="Camera height (Y)")
    ax_alt.set_title("View Coverage: Distance & Height vs Azimuth", fontsize=9.8, fontweight="bold", pad=6)
    ax_alt.set_xlabel("Azimuth (deg)", fontsize=8.5)
    ax_alt.set_ylabel("COLMAP world units", fontsize=8.5)
    ax_alt.set_xlim(-5, 365)
    ax_alt.set_xticks([0, 90, 180, 270, 360])
    ax_alt.grid(True, linestyle="--", alpha=0.35)
    ax_alt.legend(fontsize=7.5, loc="best")

    fig.suptitle(
        "Lab 1.2 Multi-View Capture Subset — COLMAP South Building (24 / 128 views, full 360° coverage)",
        fontsize=12.5, fontweight="bold", y=0.97,
    )
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def main():
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Expected raw dataset at {RAW_DIR}")

    cam = parse_cameras(RAW_DIR / "sparse" / "cameras.txt")
    all_frames = parse_images(RAW_DIR / "sparse" / "images.txt")
    selected, centroid = select_evenly_spaced_views(all_frames, N_VIEWS)
    coverage = compute_coverage_stats(selected)
    out_w, out_h, preview_mb = export_previews(selected)
    exif_summary = extract_exif_summary(RAW_DIR / "images" / selected[0]["file"])

    scale = out_w / float(cam["width"])
    scaled_cam = {
        "model": cam["model"],
        "width": out_w,
        "height": out_h,
        "scale_from_original": round(scale, 6),
        "fx": round(cam["fx"] * scale, 4),
        "fy": round(cam["fy"] * scale, 4),
        "cx": round(cam["cx"] * scale, 4),
        "cy": round(cam["cy"] * scale, 4),
        "k1": cam["k1"],
    }

    manifest = {
        "dataset_name": "COLMAP South Building (24-view balanced subset)",
        "provenance": {
            "source_dataset": "South Building (128 images, UNC Chapel Hill)",
            "author_credit": "Christopher Zach; distributed as an official COLMAP sample dataset (Schoenberger & Frahm, 'Structure-from-Motion Revisited', CVPR 2016)",
            "source_url": "https://colmap.github.io/datasets.html",
            "usage_note": "Curated 24-view 360-degree subset used for Module 5 Lab 1.2 multi-view building capture documentation alongside capture.py's deterministic 8-view synthetic fallback; raw 466 MB dataset is kept locally in dataset/ (git-ignored).",
        },
        "exif_sample": exif_summary,
        "colmap_camera_original": cam,
        "colmap_camera_preview": scaled_cam,
        "coverage_summary": {
            "total_source_views": len(all_frames),
            **coverage,
        },
        "ring_centroid_world": [round(float(v), 5) for v in centroid],
        "frames": [
            {
                "index": idx,
                "source_file": fr["file"],
                "preview_file": fr["preview_file"],
                "image_id": fr["image_id"],
                "target_azimuth_deg": round(fr["target_azimuth_deg"], 2),
                "azimuth_deg": round(fr["azimuth_deg"], 2),
                "radius_xz": round(fr["radius_xz"], 4),
                "height_y": round(fr["height_y"], 4),
                "position_world": [round(float(v), 5) for v in fr["center"]],
                "camera_to_world_rotation": [[round(float(x), 6) for x in row] for row in fr["c2w"]],
            }
            for idx, fr in enumerate(selected, start=1)
        ],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_DIR / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    contact_sheet_path = OUT_DIR / "contact_sheet.png"
    save_contact_sheet(all_frames, selected, centroid, contact_sheet_path)
    sheet_kb = contact_sheet_path.stat().st_size / 1024.0

    print(f"Selected {len(selected)} / {len(all_frames)} views from {RAW_DIR}")
    print(f"Camera (COLMAP): {cam['model']} {cam['width']}x{cam['height']}, "
          f"f={cam['fx']:.2f} px, c=({cam['cx']:.1f}, {cam['cy']:.1f}), k1={cam['k1']}")
    print(f"EXIF sample: {exif_summary.get('Make')} {exif_summary.get('Model')}, "
          f"FocalLength={exif_summary.get('FocalLength')} mm (35mm eq: {exif_summary.get('FocalLengthIn35mmFilm')} mm)")
    print(f"Coverage: azimuth {coverage['azimuth_min_deg']}..{coverage['azimuth_max_deg']} deg, "
          f"max gap={coverage['angular_gap_max_deg']} deg, "
          f"radius={coverage['radius_xz_min']}..{coverage['radius_xz_max']}, "
          f"height={coverage['height_y_min']}..{coverage['height_y_max']}")
    print(f"Wrote {len(selected)} resized previews ({out_w}x{out_h}) to {OUT_IMG_DIR} ({preview_mb:.2f} MB total)")
    print(f"Wrote {manifest_path}")
    print(f"Wrote {contact_sheet_path} ({sheet_kb:.1f} KB)")


if __name__ == "__main__":
    main()
