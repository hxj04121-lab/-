import argparse
import csv
import datetime as _dt
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageOps
import imagehash

REPORT_DIR_NAME = "_分类报告"
DIR_REVIEW = "00待复核"
DIR_HOME = "01视频主页"
DIR_COMMENT = "02评论区"
DIR_PROFILE = "03发布者主页"


@dataclass(frozen=True)
class PrototypeHashes:
    full: imagehash.ImageHash
    right: imagehash.ImageHash
    bottom: imagehash.ImageHash


@dataclass(frozen=True)
class Thresholds:
    review_threshold_best: float
    review_threshold_margin: float


@dataclass(frozen=True)
class UIResult:
    pred: Optional[str]
    strength: str  # "strong" | "weak" | "none"
    reason: str


@dataclass(frozen=True)
class Prototype:
    path: Path
    source: str  # "global" | "local" | "iterationN" | "unknown"
    hashes: PrototypeHashes


def _iter_jpg_files_top_level(folder: Path) -> List[Path]:
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".jpg"])


def _iter_jpg_files_recursive(folder: Path) -> List[Path]:
    jpgs: List[Path] = []
    for p in folder.rglob("*.jpg"):
        if not p.is_file():
            continue
        if REPORT_DIR_NAME in p.parts:
            continue
        jpgs.append(p)
    return sorted(jpgs)


def _open_image(path: Path) -> Image.Image:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def _roi(img: Image.Image, kind: str) -> Image.Image:
    w, h = img.size
    if kind == "full":
        return img
    if kind == "right":
        x0 = int(w * 0.85)
        return img.crop((x0, 0, w, h))
    if kind == "bottom":
        y0 = int(h * 0.55)
        return img.crop((0, y0, w, h))
    raise ValueError(f"unknown roi kind: {kind}")


def _phash(img: Image.Image) -> imagehash.ImageHash:
    return imagehash.phash(img)


def _compute_hashes(img: Image.Image) -> PrototypeHashes:
    return PrototypeHashes(
        full=_phash(_roi(img, "full")),
        right=_phash(_roi(img, "right")),
        bottom=_phash(_roi(img, "bottom")),
    )


def _weighted_distance(a: PrototypeHashes, b: PrototypeHashes) -> float:
    # weights: full=1, right=2, bottom=2
    d_full = a.full - b.full
    d_right = a.right - b.right
    d_bottom = a.bottom - b.bottom
    return (1 * d_full + 2 * d_right + 2 * d_bottom) / 5.0


def _to_gray_array(img: Image.Image) -> np.ndarray:
    return np.array(img.convert("L"), dtype=np.uint8)


def _connected_components_props(binary: np.ndarray, min_size: int = 15, max_size: int = 2000) -> List[Tuple[int, float]]:
    """
    Returns list of (size, y_center_norm) for connected components in a binary mask.
    4-neighborhood connectivity.
    """
    h, w = binary.shape
    visited = np.zeros((h, w), dtype=bool)
    props: List[Tuple[int, float]] = []

    for y in range(h):
        for x in range(w):
            if not binary[y, x] or visited[y, x]:
                continue
            stack = [(y, x)]
            visited[y, x] = True
            size = 0
            sum_y = 0
            min_y = y
            max_y = y
            while stack:
                cy, cx = stack.pop()
                size += 1
                sum_y += cy
                if cy < min_y:
                    min_y = cy
                if cy > max_y:
                    max_y = cy
                if cy > 0 and binary[cy - 1, cx] and not visited[cy - 1, cx]:
                    visited[cy - 1, cx] = True
                    stack.append((cy - 1, cx))
                if cy + 1 < h and binary[cy + 1, cx] and not visited[cy + 1, cx]:
                    visited[cy + 1, cx] = True
                    stack.append((cy + 1, cx))
                if cx > 0 and binary[cy, cx - 1] and not visited[cy, cx - 1]:
                    visited[cy, cx - 1] = True
                    stack.append((cy, cx - 1))
                if cx + 1 < w and binary[cy, cx + 1] and not visited[cy, cx + 1]:
                    visited[cy, cx + 1] = True
                    stack.append((cy, cx + 1))

            if min_size <= size <= max_size:
                y_center = (sum_y / size) / max(1.0, (h - 1))
                props.append((size, float(y_center)))
    return props


def _edge_density(gray: np.ndarray, threshold: float = 20.0) -> float:
    g = gray.astype(np.float32)
    dy = np.abs(g[1:, :] - g[:-1, :])
    dx = np.abs(g[:, 1:] - g[:, :-1])
    mag = np.zeros_like(g)
    mag[1:, :] += dy
    mag[:, 1:] += dx
    return float(np.mean(mag > threshold))


def _connected_components_boxes(binary: np.ndarray, min_size: int = 100) -> List[Tuple[int, int, int, int, int]]:
    """
    Returns list of components as (size, x0, y0, x1, y1). 4-neighborhood.
    Intended for coarse UI element detection.
    """
    h, w = binary.shape
    visited = np.zeros((h, w), dtype=bool)
    boxes: List[Tuple[int, int, int, int, int]] = []

    for y in range(h):
        for x in range(w):
            if not binary[y, x] or visited[y, x]:
                continue
            stack = [(y, x)]
            visited[y, x] = True
            size = 0
            x0 = x1 = x
            y0 = y1 = y
            while stack:
                cy, cx = stack.pop()
                size += 1
                if cx < x0:
                    x0 = cx
                if cx > x1:
                    x1 = cx
                if cy < y0:
                    y0 = cy
                if cy > y1:
                    y1 = cy
                if cy > 0 and binary[cy - 1, cx] and not visited[cy - 1, cx]:
                    visited[cy - 1, cx] = True
                    stack.append((cy - 1, cx))
                if cy + 1 < h and binary[cy + 1, cx] and not visited[cy + 1, cx]:
                    visited[cy + 1, cx] = True
                    stack.append((cy + 1, cx))
                if cx > 0 and binary[cy, cx - 1] and not visited[cy, cx - 1]:
                    visited[cy, cx - 1] = True
                    stack.append((cy, cx - 1))
                if cx + 1 < w and binary[cy, cx + 1] and not visited[cy, cx + 1]:
                    visited[cy, cx + 1] = True
                    stack.append((cy, cx + 1))

            if size >= min_size:
                boxes.append((size, x0, y0, x1, y1))
    return boxes


def _downscale(img: Image.Image, target_w: int = 540) -> Image.Image:
    w, h = img.size
    if w <= target_w:
        return img
    new_h = int(h * (target_w / w))
    return img.resize((target_w, new_h), Image.Resampling.BILINEAR)


def _detect_follow_button_profile(img: Image.Image) -> Tuple[bool, str]:
    """
    Detects the primary action button on profile header.
    Covers both red "关注" and grey "已关注/编辑资料" style buttons.
    High precision heuristic: find a sufficiently large pill-like rectangle in the upper half.
    """
    img = _downscale(img, target_w=540)
    arr = np.array(img, dtype=np.uint8)
    h, w, _ = arr.shape
    upper = arr[: int(h * 0.5), :, :]
    r = upper[:, :, 0].astype(np.int16)
    g = upper[:, :, 1].astype(np.int16)
    b = upper[:, :, 2].astype(np.int16)
    red = (r > 185) & (g < 120) & (b < 120) & ((r - g) > 70) & ((r - b) > 70)
    # "already followed" / "edit profile" buttons often appear as light grey
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    gray = (maxc >= 155) & (maxc <= 245) & ((maxc - minc) <= 20)

    mask = red | gray
    boxes = _connected_components_boxes(mask, min_size=int((h * w) * 0.001))
    if not boxes:
        return False, "no_button_color_component"

    # Score boxes by area and rectangle-ness
    best = None
    best_score = 0.0
    for size, x0, y0, x1, y1 in boxes:
        bw = x1 - x0 + 1
        bh = y1 - y0 + 1
        area = bw * bh
        if bh <= 0 or bw <= 0:
            continue
        fill = size / area
        aspect = bw / max(1, bh)
        # Buttons can be smaller on some devices; keep this permissive but still high precision
        if area < (w * h) * 0.006:
            continue
        if bw < w * 0.18:
            continue
        if bw > w * 0.60:
            continue
        if bh > h * 0.22:
            continue
        # Some headers place the button lower (still within top half)
        if y0 > h * 0.50:
            continue
        if x0 < w * 0.30:
            continue
        if fill < 0.45:
            continue
        if not (2.0 <= aspect <= 8.5):
            continue
        score = area * fill
        if score > best_score:
            best_score = score
            best = (size, x0, y0, x1, y1, fill, aspect, area)

    if best is None:
        return False, f"red_components={len(boxes)} none_match_button_shape"
    _, x0, y0, x1, y1, fill, aspect, area = best
    # Determine whether the chosen box is predominantly red or grey for debugging
    patch = upper[y0 : y1 + 1, x0 : x1 + 1, :]
    pr = patch[:, :, 0].astype(np.int16)
    pg = patch[:, :, 1].astype(np.int16)
    pb = patch[:, :, 2].astype(np.int16)
    is_red = float(np.mean((pr > 185) & (pg < 120) & (pb < 120) & ((pr - pg) > 70) & ((pr - pb) > 70))) > 0.15
    kind = "red" if is_red else "gray"
    return True, f"{kind}_button_box=({x0},{y0})-({x1},{y1}) area={area} fill={fill:.2f} aspect={aspect:.2f}"


def _count_avatar_rows_in_comment_panel(img: Image.Image) -> Tuple[int, str]:
    """
    Heuristic for "multiple users" in comment view: detect multiple dark blobs on left side
    of a mostly-white comment panel region.
    """
    img = _downscale(img, target_w=540)
    gray = _to_gray_array(img)
    h, w = gray.shape
    panel = gray[int(h * 0.30) : int(h * 0.95), : int(w * 0.55)]
    if panel.size == 0:
        return 0, "panel_empty"

    white_ratio = float(np.mean(panel > 240))
    if white_ratio < 0.35:
        return 0, f"panel_white_ratio={white_ratio:.3f}<0.35"

    # find rows with enough dark pixels in left-most band where avatars usually sit
    left_band = panel[:, : int(panel.shape[1] * 0.35)]
    dark = left_band < 200
    row_strength = np.mean(dark, axis=1)

    # Count peaks separated by at least ~28px
    thresh = 0.06
    peaks: List[int] = []
    last = -10_000
    for y, v in enumerate(row_strength):
        if v > thresh and (y - last) >= 28:
            peaks.append(y)
            last = y
    # Remove near-duplicates by merging consecutive high rows into one peak
    merged: List[int] = []
    for p in peaks:
        if not merged or p - merged[-1] > 40:
            merged.append(p)
    return len(merged), f"panel_white_ratio={white_ratio:.3f} avatar_row_peaks={len(merged)}"


def ui_rule_classify(img: Image.Image) -> UIResult:
    # Strong: profile header follow button
    is_profile, prof_reason = _detect_follow_button_profile(img)
    if is_profile:
        return UIResult(pred="profile", strength="strong", reason=f"profile_follow_button:{prof_reason}")

    gray = _to_gray_array(img)
    h, w = gray.shape
    bottom = gray[int(h * 0.55) :, :]
    right = gray[:, int(w * 0.90) :]
    bottom_deep = gray[int(h * 0.70) :, :]
    bottom_mean = float(np.mean(bottom_deep)) if bottom_deep.size else float(np.mean(gray))

    bottom_white_ratio = float(np.mean(bottom > 240))
    if bottom_white_ratio > 0.55:
        avatar_rows, ar_reason = _count_avatar_rows_in_comment_panel(img)
        if avatar_rows >= 2:
            return UIResult(
                pred="comment",
                strength="strong",
                reason=f"bottom_white_ratio={bottom_white_ratio:.3f}>0.55 {ar_reason}",
            )
        # still likely comment, but weaker
        return UIResult(
            pred="comment",
            strength="weak",
            reason=f"bottom_white_ratio={bottom_white_ratio:.3f}>0.55 {ar_reason}",
        )

    right_white = right > 240
    right_white_ratio = float(np.mean(right_white))
    right_mean = float(np.mean(right))
    comps = _connected_components_props(right_white, min_size=12, max_size=2500)
    # toolbar icons on 视频主页 are typically clustered in mid/lower part on a darker background
    comp_count = len(comps)
    comp_count_mid = sum(1 for _, yc in comps if 0.25 <= yc <= 0.95)
    # Video home is typically dark at the bottom; profile grids are bright.
    if right_mean < 120 and bottom_mean < 120 and comp_count_mid >= 4 and right_white_ratio > 0.006:
        return UIResult(
            pred="home",
            strength="strong",
            reason=(
                f"right_mean={right_mean:.1f} bottom_mean={bottom_mean:.1f} "
                f"right_components_mid={comp_count_mid} right_white_ratio={right_white_ratio:.4f}"
            ),
        )

    mean_brightness = float(np.mean(gray))
    bottom_edge_density = _edge_density(bottom, threshold=22.0)
    if mean_brightness > 155 and bottom_edge_density > 0.06:
        return UIResult(
            pred="profile",
            strength="weak",
            reason=f"mean_brightness={mean_brightness:.1f} bottom_edge_density={bottom_edge_density:.3f}",
        )

    return UIResult(
        pred=None,
        strength="none",
        reason=(
            "no_rule_match "
            f"(bottom_white_ratio={bottom_white_ratio:.3f}, bottom_mean={bottom_mean:.1f}, right_mean={right_mean:.1f}, "
            f"right_components={comp_count}, mean_brightness={mean_brightness:.1f}, bottom_edge_density={bottom_edge_density:.3f})"
        ),
    )


def _label_to_dirname(label: str) -> str:
    mapping = {
        "home": DIR_HOME,
        "comment": DIR_COMMENT,
        "profile": DIR_PROFILE,
        "review": DIR_REVIEW,
    }
    return mapping[label]


def _as_path_list(v: Union[Path, Sequence[Path]]) -> List[Path]:
    if isinstance(v, Path):
        return [v]
    return list(v)


def _load_prototypes(
    proto_paths: Dict[str, Union[Path, Sequence[Path]]],
    proto_sources: Optional[Dict[str, str]] = None,
) -> Dict[str, List[Prototype]]:
    proto_sources = proto_sources or {}

    def load_one(p: Path) -> Prototype:
        img = _open_image(p)
        src = proto_sources.get(str(p.resolve()), "unknown")
        return Prototype(path=p, source=src, hashes=_compute_hashes(img))

    return {
        "home": [load_one(p) for p in _as_path_list(proto_paths["home"])],
        "comment": [load_one(p) for p in _as_path_list(proto_paths["comment"])],
        "profile": [load_one(p) for p in _as_path_list(proto_paths["profile"])],
    }


def _quantiles(values: Sequence[float], qs: Sequence[float]) -> Dict[float, float]:
    if not values:
        return {q: float("nan") for q in qs}
    arr = np.array(values, dtype=np.float32)
    return {q: float(np.quantile(arr, q)) for q in qs}


def _suggest_thresholds(best_values: List[float], margin_values: List[float]) -> Thresholds:
    # Conservative: include most images as "confident" but keep margin requirement meaningful.
    q_best = _quantiles(best_values, [0.75, 0.85])
    q_margin = _quantiles(margin_values, [0.25, 0.35, 0.5])
    best_thr = max(40.0, round(q_best[0.85], 1))
    margin_thr = min(8.0, round(q_margin[0.25], 1)) if not np.isnan(q_margin[0.25]) else 8.0
    margin_thr = max(4.0, float(margin_thr))
    return Thresholds(review_threshold_best=best_thr, review_threshold_margin=margin_thr)


def _min_distance_to_class(hashes: PrototypeHashes, prototypes: List[Prototype]) -> Tuple[float, Optional[Prototype]]:
    if not prototypes:
        return float("inf"), None
    best_d = float("inf")
    best_p: Optional[Prototype] = None
    for p in prototypes:
        d = _weighted_distance(hashes, p.hashes)
        if d < best_d:
            best_d = float(d)
            best_p = p
    return best_d, best_p


def run(
    folder: Path,
    proto_paths: Dict[str, Union[Path, Sequence[Path]]],
    thresholds: Thresholds,
    apply: bool,
    keep_prototypes: bool,
    recursive: bool,
    no_review_bucket: bool,
    ui_override: bool,
    enabled_labels: Sequence[str] = ("home", "comment", "profile"),
    overrides: Optional[Dict[str, str]] = None,
    proto_sources: Optional[Dict[str, str]] = None,
    only_review: bool = False,
    move_only_from_review: bool = False,
) -> int:
    folder = folder.resolve()
    if not folder.exists() or not folder.is_dir():
        raise SystemExit(f"--dir must be an existing folder: {folder}")

    allowed_labels = {"home", "comment", "profile"}
    enabled = tuple([x for x in enabled_labels if x])
    if any(x not in allowed_labels for x in enabled):
        bad = [x for x in enabled if x not in allowed_labels]
        raise SystemExit(f"enabled_labels contains invalid labels: {bad} (allowed: {sorted(allowed_labels)})")
    if not enabled:
        raise SystemExit("enabled_labels must contain at least one label")

    for k in ("home", "comment", "profile"):
        for p in _as_path_list(proto_paths[k]):
            if not Path(p).exists():
                raise SystemExit(f"prototype not found: {p}")

    if only_review:
        review_dir = folder / DIR_REVIEW
        jpgs = _iter_jpg_files_recursive(review_dir) if review_dir.exists() else []
    else:
        jpgs = _iter_jpg_files_recursive(folder) if recursive else _iter_jpg_files_top_level(folder)
    if not jpgs:
        raise SystemExit(f"no .jpg files found in: {folder}")

    protos = _load_prototypes(proto_paths, proto_sources=proto_sources)

    report_dir = folder / REPORT_DIR_NAME
    report_dir.mkdir(parents=True, exist_ok=True)
    out_all = report_dir / "classification.csv"
    out_review = report_dir / "needs_review.csv"
    out_summary = report_dir / "summary.txt"

    rows: List[Dict[str, str]] = []
    best_values: List[float] = []
    margin_values: List[float] = []
    read_errors: List[str] = []

    overrides = overrides or {}

    for path in jpgs:
        try:
            img = _open_image(path)
        except Exception as e:  # noqa: BLE001
            read_errors.append(f"{path.name}: {e}")
            rows.append(
                {
                    "Name": path.name,
                    "Path": str(path),
                    "pred": "review",
                    "destination": _label_to_dirname("review"),
                    "needs_review": "1",
                    "review_reasons": "read_error",
                    "ui_pred": "",
                    "ui_reason": "",
                    "d_home": "",
                    "d_comment": "",
                    "d_profile": "",
                    "best": "",
                    "second": "",
                    "margin": "",
                }
            )
            continue

        hashes = _compute_hashes(img)
        d_home, p_home = _min_distance_to_class(hashes, protos["home"])
        d_comment, p_comment = _min_distance_to_class(hashes, protos["comment"])
        d_profile, p_profile = _min_distance_to_class(hashes, protos["profile"])
        all_dists = {"home": d_home, "comment": d_comment, "profile": d_profile}
        dists = {k: all_dists[k] for k in enabled}
        best_label = min(dists, key=lambda k: dists[k])
        ordered = sorted(dists.items(), key=lambda kv: kv[1])
        best = float(ordered[0][1])
        if len(ordered) >= 2:
            second = float(ordered[1][1])
            margin = float(second - best)
        else:
            second = float("inf")
            margin = float("inf")
        best_values.append(best)
        margin_values.append(margin)

        ui_res = ui_rule_classify(img)
        ui_pred = ui_res.pred
        ui_reason = ui_res.reason

        preliminary_reasons: List[str] = []
        preliminary_needs_review = False
        if best > thresholds.review_threshold_best:
            preliminary_needs_review = True
            preliminary_reasons.append(f"best>{thresholds.review_threshold_best}")
        if margin < thresholds.review_threshold_margin:
            preliminary_needs_review = True
            preliminary_reasons.append(f"margin<{thresholds.review_threshold_margin}")
        if ui_pred is not None and ui_pred not in enabled:
            preliminary_needs_review = True
            preliminary_reasons.append(f"ui_pred_not_enabled:{ui_pred}")
        elif ui_pred is not None and ui_pred != best_label:
            preliminary_needs_review = True
            preliminary_reasons.append(f"ui_conflict:{ui_pred}!={best_label}")

        if no_review_bucket:
            final_label = best_label
        else:
            final_label = best_label if not preliminary_needs_review else "review"

        if ui_override and ui_res.strength == "strong" and ui_pred is not None:
            if ui_pred in enabled:
                final_label = ui_pred
            else:
                if not no_review_bucket:
                    final_label = "review"

        needs_review = False
        reasons: List[str] = []
        if path.name in overrides:
            ov = overrides[path.name]
            if ov in enabled:
                final_label = ov
                needs_review = False
                reasons = [f"override:{final_label}"]
            else:
                if not no_review_bucket:
                    final_label = "review"
                    needs_review = True
                    reasons = [f"override_not_enabled:{ov}"]
        else:
            if no_review_bucket:
                # In "no review bucket" mode, avoid noisy flags; only flag strong UI disagreements.
                if ui_pred is not None and ui_res.strength == "strong" and ui_pred != best_label:
                    needs_review = True
                    reasons = [f"strong_ui_conflict:{ui_pred}!={best_label}"]
            else:
                # With review bucket enabled, needs_review should match being placed into DIR_REVIEW.
                needs_review = final_label == "review"
                reasons = preliminary_reasons if needs_review else []
        destination = _label_to_dirname(final_label)

        # Iteration mode: only move files out of 00待复核. Freeze everything else in-place
        # so reports match actual filesystem state.
        if move_only_from_review and path.parent.name != DIR_REVIEW:
            current_dir = path.parent.name
            if current_dir in {DIR_HOME, DIR_COMMENT, DIR_PROFILE, DIR_REVIEW}:
                destination = current_dir
                needs_review = False
                reasons = []

        best_proto: Optional[Prototype] = None
        if best_label == "home":
            best_proto = p_home
        elif best_label == "comment":
            best_proto = p_comment
        elif best_label == "profile":
            best_proto = p_profile

        rows.append(
            {
                "Name": path.name,
                "Path": str(path),
                "pred": best_label,
                "destination": destination,
                "needs_review": "1" if needs_review else "0",
                "review_reasons": "|".join(reasons),
                "ui_pred": ui_pred or "",
                "ui_strength": ui_res.strength,
                "ui_reason": ui_reason,
                "d_home": f"{d_home:.3f}",
                "d_comment": f"{d_comment:.3f}",
                "d_profile": f"{d_profile:.3f}",
                "best": f"{best:.3f}",
                "best_class_min_dist": f"{best:.3f}",
                "proto_source": (best_proto.source if best_proto else ""),
                "proto_path": (best_proto.path.name if best_proto else ""),
                "second": f"{second:.3f}",
                "margin": f"{margin:.3f}",
            }
        )

    fieldnames = [
        "Name",
        "Path",
        "pred",
        "d_home",
        "d_comment",
        "d_profile",
        "best",
        "best_class_min_dist",
        "proto_source",
        "proto_path",
        "second",
        "margin",
        "ui_pred",
        "ui_strength",
        "ui_reason",
        "needs_review",
        "review_reasons",
        "destination",
    ]

    with out_all.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    review_rows = [r for r in rows if r.get("needs_review") == "1"]
    with out_review.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(review_rows)

    # Summary & threshold suggestions
    dest_counts: Dict[str, int] = {}
    reason_counts: Dict[str, int] = {}
    for r in review_rows:
        dest_counts[r["destination"]] = dest_counts.get(r["destination"], 0) + 1
        for reason in (r.get("review_reasons") or "").split("|"):
            if not reason:
                continue
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

    for r in rows:
        if r["needs_review"] == "0":
            dest_counts[r["destination"]] = dest_counts.get(r["destination"], 0) + 1

    q_best = _quantiles(best_values, [0.1, 0.5, 0.75, 0.85, 0.9])
    q_margin = _quantiles(margin_values, [0.1, 0.25, 0.5, 0.75, 0.9])
    suggested = _suggest_thresholds(best_values, margin_values)

    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total = len(rows)
    confident = total - len(review_rows)

    with out_summary.open("w", encoding="utf-8") as f:
        f.write(f"Generated: {now}\n")
        f.write(f"Folder: {folder}\n")
        f.write(f"Total JPG: {total}\n")
        if no_review_bucket:
            f.write(f"Assigned to 01/02/03 (if --apply): {total}\n")
            f.write(f"Flagged (strong UI disagrees with pHash): {len(review_rows)}\n")
        else:
            f.write(f"Confident (moved to 01/02/03 if --apply): {confident}\n")
            f.write(f"Needs review (00待复核): {len(review_rows)}\n")
        f.write("\nThresholds in use:\n")
        f.write(f"  review_threshold_best = {thresholds.review_threshold_best}\n")
        f.write(f"  review_threshold_margin = {thresholds.review_threshold_margin}\n")
        f.write("\nDistance quantiles (best):\n")
        for q in [0.1, 0.5, 0.75, 0.85, 0.9]:
            f.write(f"  q{int(q*100):02d} = {q_best[q]:.3f}\n")
        f.write("\nDistance quantiles (margin):\n")
        for q in [0.1, 0.25, 0.5, 0.75, 0.9]:
            f.write(f"  q{int(q*100):02d} = {q_margin[q]:.3f}\n")
        f.write("\nSuggested thresholds (if current is too strict/loose):\n")
        f.write(f"  --review-threshold-best {suggested.review_threshold_best}\n")
        f.write(f"  --review-threshold-margin {suggested.review_threshold_margin}\n")
        f.write("\nDestination counts (if --apply):\n")
        for k in sorted(dest_counts.keys()):
            f.write(f"  {k}: {dest_counts[k]}\n")
        if reason_counts:
            f.write("\nReview reason counts:\n")
            for k in sorted(reason_counts.keys(), key=lambda x: (-reason_counts[x], x)):
                f.write(f"  {k}: {reason_counts[k]}\n")
        if read_errors:
            f.write("\nRead errors:\n")
            for e in read_errors[:200]:
                f.write(f"  {e}\n")
            if len(read_errors) > 200:
                f.write(f"  ... ({len(read_errors)-200} more)\n")

    if not apply:
        return 0

    # Create destination directories
    dest_dirs = {
        "home": folder / DIR_HOME,
        "comment": folder / DIR_COMMENT,
        "profile": folder / DIR_PROFILE,
        "review": folder / DIR_REVIEW,
    }
    for d in dest_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    prototype_set: set[str] = set()
    for k in ("home", "comment", "profile"):
        for p in _as_path_list(proto_paths[k]):
            prototype_set.add(str(Path(p).resolve()))

    moved = 0
    for r in rows:
        src = Path(r["Path"])
        if not src.exists():
            continue
        if keep_prototypes and str(src.resolve()) in prototype_set:
            continue
        if move_only_from_review and src.parent.name != DIR_REVIEW:
            continue

        dest_folder = dest_dirs["review"]
        if r["destination"] == DIR_HOME:
            dest_folder = dest_dirs["home"]
        elif r["destination"] == DIR_COMMENT:
            dest_folder = dest_dirs["comment"]
        elif r["destination"] == DIR_PROFILE:
            dest_folder = dest_dirs["profile"]

        dst = dest_folder / src.name
        if src.resolve() == dst.resolve():
            continue
        if dst.exists():
            # avoid overwrite: add suffix
            stem, suf = src.stem, src.suffix
            i = 1
            while True:
                candidate = dest_folder / f"{stem}__dup{i}{suf}"
                if not candidate.exists():
                    dst = candidate
                    break
                i += 1
        src.replace(dst)
        moved += 1

    # Append conservation check
    def _count_jpgs(p: Path) -> int:
        return len([x for x in p.iterdir() if x.is_file() and x.suffix.lower() == ".jpg"])

    after_counts = {k: _count_jpgs(v) for k, v in dest_dirs.items()}
    after_total = sum(after_counts.values())
    with out_summary.open("a", encoding="utf-8") as f:
        f.write("\nAfter --apply:\n")
        f.write(f"  moved_files = {moved}\n")
        f.write(f"  total_in_dest_dirs = {after_total}\n")
        for k in ("home", "comment", "profile", "review"):
            f.write(f"  {dest_dirs[k].name}: {after_counts[k]}\n")

    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Sort XHS screenshots into 3 classes + review bucket.")
    parser.add_argument("--dir", required=True, help="Folder containing screenshots (.jpg) to process.")
    parser.add_argument("--home", required=True, help="Prototype image for 视频主页.")
    parser.add_argument("--comment", required=True, help="Prototype image for 评论区.")
    parser.add_argument("--profile", required=True, help="Prototype image for 发布者主页.")
    parser.add_argument(
        "--overrides",
        help="Optional CSV mapping Name->label (home/comment/profile) that overrides classification.",
    )
    parser.add_argument("--apply", action="store_true", help="Move files into subfolders.")
    parser.add_argument(
        "--keep-prototypes",
        action="store_true",
        help="Do not move the three prototype images (only meaningful with --apply).",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Process .jpg recursively under --dir (useful after files already moved into subfolders).",
    )
    parser.add_argument(
        "--only-review",
        action="store_true",
        help="Only process images currently in 00待复核 (implies scanning that subfolder recursively).",
    )
    parser.add_argument(
        "--move-only-from-review",
        action="store_true",
        help="When used with --apply, only move files that currently reside in 00待复核.",
    )
    parser.add_argument(
        "--no-review-bucket",
        action="store_true",
        help="Do not place any images into 00待复核; still mark needs_review=1 in reports.",
    )
    parser.add_argument(
        "--ui-override",
        action="store_true",
        help="When UI rules are strong, override pHash classification and move by UI result.",
    )
    parser.add_argument("--review-threshold-best", type=float, default=40.0)
    parser.add_argument("--review-threshold-margin", type=float, default=4.0)
    args = parser.parse_args(argv)

    folder = Path(args.dir)
    thresholds = Thresholds(
        review_threshold_best=float(args.review_threshold_best),
        review_threshold_margin=float(args.review_threshold_margin),
    )
    proto_paths = {"home": Path(args.home), "comment": Path(args.comment), "profile": Path(args.profile)}
    overrides: Dict[str, str] = {}
    if args.overrides:
        op = Path(args.overrides)
        if not op.exists():
            raise SystemExit(f"--overrides not found: {op}")
        with op.open("r", encoding="utf-8-sig", newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                name = (row.get("Name") or "").strip()
                label = (row.get("label") or "").strip()
                if not name or not label:
                    continue
                if label not in ("home", "comment", "profile"):
                    raise SystemExit(f"Invalid override label for {name}: {label} (must be home/comment/profile)")
                overrides[name] = label

    return run(
        folder=folder,
        proto_paths=proto_paths,
        thresholds=thresholds,
        apply=bool(args.apply),
        keep_prototypes=bool(args.keep_prototypes),
        recursive=bool(args.recursive),
        no_review_bucket=bool(args.no_review_bucket),
        ui_override=bool(args.ui_override),
        overrides=overrides,
        proto_sources=None,
        only_review=bool(args.only_review),
        move_only_from_review=bool(args.move_only_from_review),
    )


if __name__ == "__main__":
    raise SystemExit(main())
