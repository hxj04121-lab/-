import argparse
from pathlib import Path

from sort_xhs_screenshots import Thresholds
from batch_sort_dataset import _iterate_one_folder, _default_global_prototypes


def main() -> int:
    parser = argparse.ArgumentParser(description="Iteratively sort a single dataset directory (debug helper).")
    parser.add_argument("--root", default=".", help="Dataset root.")
    parser.add_argument("--dir", required=True, help="Directory name under root (e.g. 20251120-截图-1).")
    parser.add_argument("--apply", action="store_true", help="Move files.")
    parser.add_argument(
        "--labels",
        default="",
        help="Comma-separated labels to enable (home,comment,profile). Overrides --two-class when provided.",
    )
    parser.add_argument(
        "--two-class",
        action="store_true",
        help="Only classify into home/profile (+ review). Do not use the comment class for best/second/margin.",
    )
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument("--prototypes-per-class", type=int, default=8)
    parser.add_argument("--review-threshold-best", type=float, default=40.0)
    parser.add_argument("--review-threshold-margin", type=float, default=4.0)
    parser.add_argument("--no-review-bucket", action="store_true")
    parser.add_argument("--no-ui-override", action="store_true")
    parser.add_argument("--no-stop-if-no-move", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    folder = (root / args.dir).resolve()
    if not folder.exists():
        raise SystemExit(f"Folder not found: {folder}")

    # Ensure global prototypes exist early
    _ = _default_global_prototypes(root)

    thresholds = Thresholds(
        review_threshold_best=float(args.review_threshold_best),
        review_threshold_margin=float(args.review_threshold_margin),
    )

    labels_raw = (args.labels or "").strip()
    if labels_raw:
        enabled_labels = tuple([x.strip() for x in labels_raw.split(",") if x.strip()])
    else:
        enabled_labels = ("home", "profile") if args.two_class else ("home", "comment", "profile")

    allowed = {"home", "comment", "profile"}
    bad = [x for x in enabled_labels if x not in allowed]
    if bad:
        raise SystemExit(f"--labels contains invalid labels: {bad} (allowed: {sorted(allowed)})")
    if not enabled_labels:
        raise SystemExit("--labels must contain at least one label")
    iters, moved = _iterate_one_folder(
        root=root,
        folder=folder,
        thresholds=thresholds,
        max_iterations=max(1, int(args.max_iterations)),
        prototypes_per_class=max(1, int(args.prototypes_per_class)),
        stop_if_no_move=(not args.no_stop_if_no_move),
        apply=bool(args.apply),
        ui_override=(not args.no_ui_override),
        use_review_bucket=(not args.no_review_bucket),
        enabled_labels=enabled_labels,
    )

    print("iterations", iters)
    print("moved_from_review", moved)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
