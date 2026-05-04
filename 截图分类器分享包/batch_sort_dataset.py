import argparse
import csv
import datetime as _dt
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from sort_xhs_screenshots import (
    DIR_COMMENT,
    DIR_HOME,
    DIR_PROFILE,
    DIR_REVIEW,
    REPORT_DIR_NAME,
    Thresholds,
    _open_image,
    run,
    ui_rule_classify,
)


@dataclass(frozen=True)
class DirResult:
    folder: Path
    jpg_total: int
    home_count: int
    comment_count: int
    profile_count: int
    review_count: int
    iterations: int
    moved_from_review: int
    strong_ui_mismatch: int
    flagged_rows: int
    note: str


def _iter_dataset_dirs(root: Path) -> List[Path]:
    out: List[Path] = []
    for p in root.iterdir():
        if not p.is_dir():
            continue
        if p.name in {"__pycache__", "_分类总报告"}:
            continue
        out.append(p)
    return sorted(out, key=lambda x: x.name)


def _iter_jpgs(folder: Path) -> Iterable[Path]:
    for p in folder.rglob("*.jpg"):
        if not p.is_file():
            continue
        if REPORT_DIR_NAME in p.parts:
            continue
        yield p


def _count_jpg(folder: Path) -> int:
    return sum(1 for _ in _iter_jpgs(folder))


def _count_dir_jpg(folder: Path, name: str) -> int:
    d = folder / name
    if not d.exists():
        return 0
    return len([p for p in d.iterdir() if p.is_file() and p.suffix.lower() == ".jpg"])


def _ensure_class_dirs(folder: Path) -> None:
    for d in (DIR_HOME, DIR_COMMENT, DIR_PROFILE, DIR_REVIEW, REPORT_DIR_NAME):
        (folder / d).mkdir(parents=True, exist_ok=True)


def _load_overrides(folder: Path) -> Dict[str, str]:
    path = folder / REPORT_DIR_NAME / "overrides.csv"
    if not path.exists():
        return {}
    out: Dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            name = (row.get("Name") or "").strip()
            label = (row.get("label") or "").strip()
            if name and label:
                out[name] = label
    return out


def _default_global_prototypes(root: Path) -> Dict[str, Path]:
    base = root / "20251120-截图-1"
    return {
        "home": base / DIR_HOME / "Screenshot_20251120_095801_com.xingin.xhs.jpg",
        "comment": base / DIR_COMMENT / "Screenshot_20251120_095803_com.xingin.xhs.jpg",
        "profile": base / DIR_PROFILE / "Screenshot_20251120_095805_com.xingin.xhs.jpg",
    }


def _prototype_sources_for_list(paths: Sequence[Path], source: str) -> Dict[str, str]:
    return {str(p.resolve()): source for p in paths}


def _pick_strong_ui_prototypes_from_folder(folder: Path, limit_per_class: int) -> Dict[str, List[Path]]:
    picked: Dict[str, List[Path]] = {"home": [], "comment": [], "profile": []}
    seen: Set[str] = set()
    for p in _iter_jpgs(folder):
        rp = str(p.resolve())
        if rp in seen:
            continue
        seen.add(rp)
        try:
            ui = ui_rule_classify(_open_image(p))
        except Exception:
            continue
        if ui.pred in picked and ui.strength == "strong" and len(picked[ui.pred]) < limit_per_class:
            picked[ui.pred].append(p)
        if all(len(picked[k]) >= limit_per_class for k in picked.keys()):
            break
    return picked


def _read_classification_rows(csv_path: Path) -> List[Dict[str, str]]:
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _float(row: Dict[str, str], key: str, default: float = 1e9) -> float:
    try:
        return float((row.get(key) or "").strip())
    except Exception:
        return float(default)


def _select_iteration_prototypes(
    folder: Path,
    label: str,
    class_dir: str,
    rows: List[Dict[str, str]],
    limit: int,
) -> List[Path]:
    # 1) strong UI in this class dir
    strong: List[Path] = []
    for p in (folder / class_dir).glob("*.jpg"):
        try:
            ui = ui_rule_classify(_open_image(p))
        except Exception:
            continue
        if ui.strength == "strong" and ui.pred == label:
            strong.append(p)
        if len(strong) >= limit:
            break

    if len(strong) >= limit:
        return strong[:limit]

    # 2) fill with most-typical by best_class_min_dist (lower is better)
    want_dir = class_dir
    candidates: List[Tuple[float, Path]] = []
    for r in rows:
        if (r.get("review_reasons") or "").startswith("override:"):
            continue
        if (r.get("needs_review") or "").strip() == "1":
            continue
        if (r.get("destination") or "").strip() != want_dir:
            continue
        p = Path(r.get("Path") or "")
        if not p.exists():
            continue
        candidates.append((_float(r, "best_class_min_dist", default=_float(r, "best", 1e9)), p))

    candidates.sort(key=lambda x: x[0])
    out = strong[:]
    for _, p in candidates:
        if len(out) >= limit:
            break
        if p in out:
            continue
        out.append(p)
    return out


def _write_iteration_log(
    folder: Path,
    iteration: int,
    review_before: int,
    review_after: int,
    moved: int,
    proto_paths: Dict[str, List[Path]],
    proto_sources: Dict[str, str],
    note: str = "",
) -> None:
    log_path = folder / REPORT_DIR_NAME / "iteration_log.txt"
    ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"[{ts}] iteration={iteration} review_before={review_before} review_after={review_after} moved={moved}")
        if note:
            f.write(f" note={note}")
        f.write("\n")
        for label in ("home", "comment", "profile"):
            f.write(f"  prototypes[{label}]={len(proto_paths[label])}\n")
            for p in proto_paths[label]:
                src = proto_sources.get(str(p.resolve()), "unknown")
                f.write(f"    - {p.name} ({src})\n")


def _label_from_destination(dest: str) -> Optional[str]:
    if dest == DIR_HOME:
        return "home"
    if dest == DIR_COMMENT:
        return "comment"
    if dest == DIR_PROFILE:
        return "profile"
    return None


def _strong_ui_mismatch_and_flagged(classification_csv: Path) -> Tuple[int, int, List[Dict[str, str]]]:
    if not classification_csv.exists():
        return 0, 0, []
    strong_bad = 0
    flagged = 0
    bad_rows: List[Dict[str, str]] = []
    with classification_csv.open("r", encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            if (row.get("needs_review") or "").strip() == "1":
                flagged += 1
            review_reasons = (row.get("review_reasons") or "").strip()
            if review_reasons.startswith("override:"):
                continue
            ui_strength = (row.get("ui_strength") or "").strip()
            ui_pred = (row.get("ui_pred") or "").strip()
            dest = (row.get("destination") or "").strip()
            dest_label = _label_from_destination(dest)
            if ui_strength == "strong" and ui_pred and dest_label and ui_pred != dest_label:
                strong_bad += 1
                bad_rows.append(
                    {
                        "Name": row.get("Name", ""),
                        "Path": row.get("Path", ""),
                        "destination": dest,
                        "ui_pred": ui_pred,
                        "ui_strength": ui_strength,
                        "ui_reason": row.get("ui_reason", ""),
                        "pred": row.get("pred", ""),
                        "review_reasons": row.get("review_reasons", ""),
                    }
                )
    return strong_bad, flagged, bad_rows


def _iterate_one_folder(
    root: Path,
    folder: Path,
    thresholds: Thresholds,
    max_iterations: int,
    prototypes_per_class: int,
    stop_if_no_move: bool,
    apply: bool,
    ui_override: bool,
    use_review_bucket: bool,
    enabled_labels: Sequence[str] = ("home", "comment", "profile"),
) -> Tuple[int, int]:
    """
    Returns (iterations_executed, moved_from_review_total).
    """
    _ensure_class_dirs(folder)
    overrides = _load_overrides(folder)
    global_protos = _default_global_prototypes(root)
    for k, p in global_protos.items():
        if not p.exists():
            raise SystemExit(f"Global prototype missing: {k} -> {p}")

    # Iteration 1: create baseline split using only global prototypes.
    proto_paths: Dict[str, List[Path]] = {
        "home": [global_protos["home"]],
        "comment": [global_protos["comment"]],
        "profile": [global_protos["profile"]],
    }
    proto_sources: Dict[str, str] = {
        str(global_protos["home"].resolve()): "global",
        str(global_protos["comment"].resolve()): "global",
        str(global_protos["profile"].resolve()): "global",
    }

    classification_csv = folder / REPORT_DIR_NAME / "classification.csv"

    moved_total = 0
    iterations_executed = 0
    for it in range(1, max_iterations + 1):
        iterations_executed = it
        review_before = _count_dir_jpg(folder, DIR_REVIEW)

        run(
            folder=folder,
            proto_paths=proto_paths,
            thresholds=thresholds,
            apply=apply,
            keep_prototypes=(it > 1),
            recursive=True,
            no_review_bucket=(not use_review_bucket),
            ui_override=ui_override,
            enabled_labels=enabled_labels,
            overrides=overrides,
            proto_sources=proto_sources,
            only_review=False,
            move_only_from_review=(it > 1),
        )

        review_after = _count_dir_jpg(folder, DIR_REVIEW)
        moved = (review_before - review_after) if it > 1 else 0
        moved_total += max(0, moved)
        _write_iteration_log(
            folder=folder,
            iteration=it,
            review_before=review_before,
            review_after=review_after,
            moved=max(0, moved),
            proto_paths=proto_paths,
            proto_sources=proto_sources,
        )

        if not use_review_bucket:
            break

        if review_after == 0:
            break

        if it > 1 and stop_if_no_move and moved <= 0:
            break

        # Prepare next iteration prototypes from current classification dirs.
        rows = _read_classification_rows(classification_csv)
        it_src = f"iteration{it}"
        for label, class_dir in (("home", DIR_HOME), ("comment", DIR_COMMENT), ("profile", DIR_PROFILE)):
            selected = _select_iteration_prototypes(
                folder=folder,
                label=label,
                class_dir=class_dir,
                rows=rows,
                limit=prototypes_per_class,
            )
            for p in selected:
                rp = str(p.resolve())
                if rp not in proto_sources:
                    proto_sources[rp] = it_src
                if p not in proto_paths[label]:
                    proto_paths[label].append(p)

        # Keep prototype list sizes bounded (global + local + iteration); enforce per-class cap.
        for label in ("home", "comment", "profile"):
            # always keep first element (global)
            head = proto_paths[label][:1]
            tail = proto_paths[label][1:]
            # Dedup preserve order
            seen: Set[str] = set()
            new_tail: List[Path] = []
            for p in tail:
                rp = str(p.resolve())
                if rp in seen:
                    continue
                seen.add(rp)
                new_tail.append(p)
            proto_paths[label] = head + new_tail[: (prototypes_per_class * 2)]

    return iterations_executed, moved_total


def main() -> int:
    parser = argparse.ArgumentParser(description="Iteratively sort dataset screenshot folders into 4 buckets + QA.")
    parser.add_argument("--root", default=".", help="Dataset root folder.")
    parser.add_argument("--apply", action="store_true", help="Move files into 01/02/03/00.")
    parser.add_argument("--report-only", action="store_true", help="Only generate _分类总报告 from existing reports.")
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument("--prototypes-per-class", type=int, default=8)
    parser.add_argument("--stop-if-no-move", action="store_true", default=True)
    parser.add_argument("--no-stop-if-no-move", action="store_false", dest="stop_if_no_move")
    parser.add_argument("--review-threshold-best", type=float, default=40.0)
    parser.add_argument("--review-threshold-margin", type=float, default=4.0)
    parser.add_argument("--no-review-bucket", action="store_true", help="Do not use 00待复核; force assign to 01/02/03.")
    parser.add_argument("--no-ui-override", action="store_true", help="Disable strong UI override.")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    report_root = root / "_分类总报告"
    report_root.mkdir(parents=True, exist_ok=True)

    thresholds = Thresholds(
        review_threshold_best=float(args.review_threshold_best),
        review_threshold_margin=float(args.review_threshold_margin),
    )
    max_iterations = max(1, int(args.max_iterations))
    prototypes_per_class = max(1, int(args.prototypes_per_class))
    ui_override = not bool(args.no_ui_override)
    use_review_bucket = not bool(args.no_review_bucket)

    results: List[DirResult] = []
    strong_mismatch_rows: List[Dict[str, str]] = []

    for folder in _iter_dataset_dirs(root):
        total = _count_jpg(folder)
        if total == 0:
            continue

        note = ""
        iters = 0
        moved_from_review = 0
        if not args.report_only:
            iters, moved_from_review = _iterate_one_folder(
                root=root,
                folder=folder,
                thresholds=thresholds,
                max_iterations=max_iterations,
                prototypes_per_class=prototypes_per_class,
                stop_if_no_move=bool(args.stop_if_no_move),
                apply=bool(args.apply),
                ui_override=ui_override,
                use_review_bucket=use_review_bucket,
            )
        else:
            iters = 0

        home_c = _count_dir_jpg(folder, DIR_HOME)
        comment_c = _count_dir_jpg(folder, DIR_COMMENT)
        profile_c = _count_dir_jpg(folder, DIR_PROFILE)
        review_c = _count_dir_jpg(folder, DIR_REVIEW)
        if use_review_bucket and review_c == 0:
            note = ""

        cls_csv = folder / REPORT_DIR_NAME / "classification.csv"
        strong_bad, flagged, bad_rows = _strong_ui_mismatch_and_flagged(cls_csv)
        for r in bad_rows:
            r["Folder"] = folder.name
            strong_mismatch_rows.append(r)

        # Conservation check
        post_total = _count_jpg(folder)
        if post_total != total:
            note = (note + "|" if note else "") + f"jpg_count_changed:{total}->{post_total}"

        results.append(
            DirResult(
                folder=folder,
                jpg_total=post_total,
                home_count=home_c,
                comment_count=comment_c,
                profile_count=profile_c,
                review_count=review_c,
                iterations=iters,
                moved_from_review=moved_from_review,
                strong_ui_mismatch=strong_bad,
                flagged_rows=flagged,
                note=note,
            )
        )

    out_summary = report_root / "dataset_summary.csv"
    with out_summary.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "Folder",
                "JPG_total",
                DIR_HOME,
                DIR_COMMENT,
                DIR_PROFILE,
                DIR_REVIEW,
                "iterations",
                "moved_from_review",
                "strong_ui_mismatch",
                "flagged_rows",
                "note",
            ],
        )
        w.writeheader()
        for r in results:
            w.writerow(
                {
                    "Folder": r.folder.name,
                    "JPG_total": r.jpg_total,
                    DIR_HOME: r.home_count,
                    DIR_COMMENT: r.comment_count,
                    DIR_PROFILE: r.profile_count,
                    DIR_REVIEW: r.review_count,
                    "iterations": r.iterations,
                    "moved_from_review": r.moved_from_review,
                    "strong_ui_mismatch": r.strong_ui_mismatch,
                    "flagged_rows": r.flagged_rows,
                    "note": r.note,
                }
            )

    out_errors = report_root / "strong_ui_mismatches.csv"
    with out_errors.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "Folder",
                "Name",
                "Path",
                "destination",
                "ui_pred",
                "ui_strength",
                "ui_reason",
                "pred",
                "review_reasons",
            ],
        )
        w.writeheader()
        w.writerows(strong_mismatch_rows)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
