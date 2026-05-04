import argparse
import datetime as _dt
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import unquote

from extract_xhs_comment_md_to_xlsx import norm_name
from extract_xhs_profile_md_to_xlsx import extract_username_and_xhs_id, parse_profile_md
from extract_xhs_video_home_md_to_csv import extract_video_home_fields_from_lines, parse_video_home_md


_TS_IN_NAME_RE = re.compile(r"_(?P<ymd>\d{8})_(?P<hm>\d{4,6})(?=\.md$)")


def _parse_ts_from_name(name: str) -> int:
    m = _TS_IN_NAME_RE.search(name or "")
    if not m:
        return 0
    ymd = m.group("ymd")
    hm = (m.group("hm") or "").strip()
    if len(hm) == 4:
        hm = hm + "00"
    return int(f"{ymd}{hm[:6]}")


def _decode_source_dir(source_dir: str) -> str:
    # OCR markdown links may contain %20 for spaces; unquote is safe even if already decoded.
    return unquote((source_dir or "").strip())


def _derive_source_dir_from_href(href: str) -> str:
    s = (href or "").replace("\\", "/")
    s = s.strip().strip("\"'")
    s = unquote(s)
    while s.startswith("../"):
        s = s[3:]
    if s.startswith("./"):
        s = s[2:]
    s = s.lstrip("/")
    parts = [p for p in s.split("/") if p]
    return parts[0] if parts else ""


def _write_sheet(ws, headers: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    ws.append(list(headers))
    for row in rows:
        ws.append([row.get(h, "") for h in headers])
    ws.freeze_panes = "A2"


def _screenshot_date(name: str) -> Optional[_dt.date]:
    m = re.match(r"^Screenshot_?(\d{4})(\d{2})(\d{2})_", name or "")
    if m:
        try:
            return _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except Exception:
            return None
    m2 = re.match(r"^Screenshot_?(\d{4})-(\d{2})-(\d{2})-", name or "")
    if m2:
        try:
            return _dt.date(int(m2.group(1)), int(m2.group(2)), int(m2.group(3)))
        except Exception:
            return None
    return None


def _normalize_publish_date(
    publish_date_raw: str,
    *,
    screenshot_name: str,
    assume_year: int,
) -> Tuple[str, List[str]]:
    """
    Convert a raw publish_date into ISO yyyy-mm-dd when possible.

    Handles:
      - MM-DD -> yyyy-MM-DD (assume_year)
      - 今天/昨天/前天 HH:MM -> infer date from screenshot filename date
    """
    warns: List[str] = []
    raw = (publish_date_raw or "").strip()
    if not raw:
        return "", warns

    m = re.fullmatch(r"(?P<mm>\d{1,2})-(?P<dd>\d{1,2})", raw)
    if m:
        mm = m.group("mm").zfill(2)
        dd = m.group("dd").zfill(2)
        return f"{assume_year}-{mm}-{dd}", warns

    base = _screenshot_date(screenshot_name)
    if base is None:
        warns.append("publish_date_relative_no_screenshot_date")
        return "", warns

    if raw.startswith("今天"):
        return base.strftime("%Y-%m-%d"), warns
    if raw.startswith("昨天"):
        return (base - _dt.timedelta(days=1)).strftime("%Y-%m-%d"), warns
    if raw.startswith("前天"):
        return (base - _dt.timedelta(days=2)).strftime("%Y-%m-%d"), warns

    warns.append("publish_date_unparsed")
    return "", warns


@dataclass(frozen=True)
class ProfileRecord:
    source_dir: str
    screenshot_name: str
    username: str
    xhs_id: str
    ocr_md_file: str
    parse_warnings: str
    ocr_text: str


@dataclass(frozen=True)
class VideoRecord:
    source_dir: str
    screenshot_name: str
    author_name: str
    video_title: str
    publish_date_raw: str
    publish_date_iso: str
    author_xhs_id: str
    match_status: str
    ocr_md_file: str
    parse_warnings: str
    ocr_text: str


def _collect_profile_md_files(md_dir: Path) -> List[Path]:
    out: List[Path] = []
    for p in md_dir.iterdir():
        if not (p.is_file() and p.suffix.lower() == ".md"):
            continue
        if not p.name.startswith("[OCR]_03"):
            continue
        if ("发布者主页" in p.name) or ("鍙戝竷鑰呬富椤" in p.name) or ("閸欐垵绔烽懓鍛瘜妞" in p.name):
            out.append(p)
    out.sort(key=lambda x: (_parse_ts_from_name(x.name), x.name))
    return out


def _collect_video_md_files(md_dir: Path) -> List[Path]:
    out: List[Path] = []
    for p in md_dir.iterdir():
        if not (p.is_file() and p.suffix.lower() == ".md"):
            continue
        if not p.name.startswith("[OCR]_01"):
            continue
        if ("视频主页" in p.name) or ("瑙嗛涓婚〉" in p.name) or ("鐟欏棝顣舵稉濠氥€" in p.name):
            out.append(p)
    out.sort(key=lambda x: (_parse_ts_from_name(x.name), x.name))
    return out


def _dedup_latest_blocks(
    blocks: Iterable[object],
    *,
    key_fn,
    ts_fn,
) -> Dict[Tuple[str, str], object]:
    latest: Dict[Tuple[str, str], object] = {}
    for b in blocks:
        key = key_fn(b)
        prev = latest.get(key)
        if prev is None or ts_fn(b) >= ts_fn(prev):
            latest[key] = b
    return latest


def _build_profile_map(
    profile_rows: Sequence[Dict[str, object]],
    *,
    needs_review: List[Dict[str, object]],
) -> Dict[str, Dict[str, object]]:
    acc: Dict[str, Dict[str, object]] = {}
    for r in profile_rows:
        username = str(r.get("username") or "").strip()
        xhs_id = str(r.get("xhs_id") or "").strip()
        source_dir = str(r.get("source_dir") or "").strip()
        if not username or not xhs_id:
            continue
        key = norm_name(username)
        if not key:
            continue
        entry = acc.setdefault(key, {"xhs_ids": {}, "examples": {}})
        entry["xhs_ids"][xhs_id] = entry["xhs_ids"].get(xhs_id, 0) + 1
        entry["examples"].setdefault(xhs_id, {"username": username, "source_dirs": set()})
        entry["examples"][xhs_id]["source_dirs"].add(source_dir)

    for key, entry in acc.items():
        if len(entry.get("xhs_ids") or {}) > 1:
            needs_review.append(
                {
                    "kind": "join",
                    "screenshot_name": "",
                    "ocr_md_file": "",
                    "reason": f"ambiguous_username_in_profiles:{key}",
                    "source_dir": "",
                    "text_excerpt": "",
                }
            )
    return acc


def _join_videos_with_profiles(
    video_rows: List[Dict[str, object]],
    profile_map: Dict[str, Dict[str, object]],
    *,
    needs_review: List[Dict[str, object]],
) -> List[Dict[str, object]]:
    matches: List[Dict[str, object]] = []
    for r in video_rows:
        author = str(r.get("author_name") or "")
        key = norm_name(author)
        r["author_norm"] = key
        if not key:
            r["match_status"] = "unmatched"
            continue

        entry = profile_map.get(key)
        if not entry:
            r["match_status"] = "unmatched"
            continue

        xhs_ids: Dict[str, int] = entry.get("xhs_ids", {})
        if len(xhs_ids) == 1:
            xhs_id = next(iter(xhs_ids.keys()))
            r["author_xhs_id"] = xhs_id
            r["match_status"] = "exact"
            ex = entry.get("examples", {}).get(xhs_id, {})
            matches.append(
                {
                    "author_name": author,
                    "author_norm": key,
                    "xhs_id": xhs_id,
                    "profile_username": ex.get("username", ""),
                    "match_method": "exact",
                }
            )
            continue

        source_dir = str(r.get("source_dir") or "").strip()
        candidates: List[Tuple[str, int]] = []
        for xhs_id, cnt in xhs_ids.items():
            ex = entry.get("examples", {}).get(xhs_id, {})
            if source_dir and source_dir in (ex.get("source_dirs") or set()):
                candidates.append((xhs_id, int(cnt)))

        if len(candidates) == 1:
            xhs_id = candidates[0][0]
            r["author_xhs_id"] = xhs_id
            r["match_status"] = "exact_source_dir"
            ex = entry.get("examples", {}).get(xhs_id, {})
            matches.append(
                {
                    "author_name": author,
                    "author_norm": key,
                    "xhs_id": xhs_id,
                    "profile_username": ex.get("username", ""),
                    "match_method": "exact_source_dir",
                }
            )
            continue

        r["match_status"] = "ambiguous"
        needs_review.append(
            {
                "kind": "join",
                "screenshot_name": str(r.get("screenshot_name") or ""),
                "ocr_md_file": str(r.get("ocr_md_file") or ""),
                "reason": f"ambiguous_author_multiple_xhs_id:{key}",
                "source_dir": str(r.get("source_dir") or ""),
                "text_excerpt": str(r.get("ocr_text") or "")[:300],
            }
        )
    return matches


def write_xlsx(
    out_path: Path,
    *,
    video_rows: Sequence[Dict[str, object]],
    profile_rows: Sequence[Dict[str, object]],
    match_rows: Sequence[Dict[str, object]],
    needs_review: Sequence[Dict[str, object]],
) -> Path:
    try:
        from openpyxl import Workbook
    except Exception as e:  # pragma: no cover
        raise SystemExit("Missing dependency: openpyxl. Install with: python -m pip install -r requirements.txt") from e

    wb = Workbook()
    wb.remove(wb.active)

    ws_video = wb.create_sheet("01视频主页")
    _write_sheet(
        ws_video,
        headers=[
            "source_dir",
            "screenshot_name",
            "author_name",
            "author_norm",
            "author_xhs_id",
            "match_status",
            "video_title",
            "publish_date_raw",
            "publish_date_iso",
            "ocr_md_file",
            "parse_warnings",
            "ocr_text",
        ],
        rows=video_rows,
    )

    ws_profile = wb.create_sheet("03发布者主页")
    _write_sheet(
        ws_profile,
        headers=[
            "source_dir",
            "screenshot_name",
            "username",
            "username_norm",
            "xhs_id",
            "ocr_md_file",
            "parse_warnings",
            "ocr_text",
        ],
        rows=profile_rows,
    )

    ws_matches = wb.create_sheet("matches")
    _write_sheet(
        ws_matches,
        headers=["author_name", "author_norm", "xhs_id", "profile_username", "match_method"],
        rows=match_rows,
    )

    ws_review = wb.create_sheet("needs_review")
    _write_sheet(
        ws_review,
        headers=["kind", "screenshot_name", "ocr_md_file", "reason", "source_dir", "text_excerpt"],
        rows=needs_review,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        wb.save(out_path)
        return out_path
    except PermissionError:
        ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        alt = out_path.with_name(f"{out_path.stem}__{ts}{out_path.suffix}")
        wb.save(alt)
        return alt


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a per-folder XLSX report for XHS video-home + profile OCR data, with username->xhs_id join."
    )
    parser.add_argument("--root", default=".", help="Dataset root (contains ocr-md and the target folders).")
    parser.add_argument("--md-dir", default="ocr-md", help="Directory containing OCR markdown files.")
    parser.add_argument(
        "--source-dir",
        required=True,
        help="Target folder name (e.g. '2023-4-20 今日宜加油') or a path to that folder.",
    )
    parser.add_argument("--assume-year", type=int, default=2023, help="Year to prefix for MM-DD publish dates.")
    parser.add_argument("--out", help="Output .xlsx path. Default: <source-dir>/_分类报告/ocr_extracted.xlsx")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    md_dir = (root / args.md_dir).resolve()
    if not md_dir.exists():
        raise SystemExit(f"md dir not found: {md_dir}")

    source_dir_arg = str(args.source_dir or "").strip()
    source_dir_name = Path(source_dir_arg).name if (("\\" in source_dir_arg) or ("/" in source_dir_arg)) else source_dir_arg
    source_dir_name = _decode_source_dir(source_dir_name)
    if not source_dir_name:
        raise SystemExit("--source-dir must be non-empty")

    out_path = Path(args.out).resolve() if args.out else (root / source_dir_name / "_分类报告" / "ocr_extracted.xlsx")

    # -------- profiles --------
    profile_md_files = _collect_profile_md_files(md_dir)
    profile_blocks: List[object] = []
    for md in profile_md_files:
        profile_blocks.extend(parse_profile_md(md))

    profile_latest = _dedup_latest_blocks(
        profile_blocks,
        key_fn=lambda b: (_derive_source_dir_from_href(getattr(b, "image_href", "")), getattr(b, "screenshot_name", "")),
        ts_fn=lambda b: _parse_ts_from_name(getattr(b, "md_file", Path("")).name),
    )

    profile_rows: List[Dict[str, object]] = []
    needs_review: List[Dict[str, object]] = []

    for (src, screenshot_name), b in sorted(profile_latest.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        src_decoded = _decode_source_dir(src)
        if src_decoded != source_dir_name:
            continue

        ocr_text = getattr(b, "ocr_text", "")
        username, xhs_id, warns = extract_username_and_xhs_id(ocr_text)
        if not xhs_id:
            needs_review.append(
                {
                    "kind": "profile",
                    "screenshot_name": screenshot_name,
                    "ocr_md_file": getattr(getattr(b, "md_file", Path("")), "name", ""),
                    "reason": ";".join(warns) if warns else "missing_xhs_id",
                    "source_dir": src_decoded,
                    "text_excerpt": str(ocr_text or "")[:300],
                }
            )
            continue

        if warns and ("missing_username" in warns):
            needs_review.append(
                {
                    "kind": "profile",
                    "screenshot_name": screenshot_name,
                    "ocr_md_file": getattr(getattr(b, "md_file", Path("")), "name", ""),
                    "reason": ";".join(warns),
                    "source_dir": src_decoded,
                    "text_excerpt": str(ocr_text or "")[:300],
                }
            )

        username_norm = norm_name(username or "")
        profile_rows.append(
            {
                "source_dir": src_decoded,
                "screenshot_name": screenshot_name,
                "username": username or "",
                "username_norm": username_norm,
                "xhs_id": xhs_id,
                "ocr_md_file": getattr(getattr(b, "md_file", Path("")), "name", ""),
                "parse_warnings": ";".join(warns),
                "ocr_text": ocr_text,
            }
        )

    # -------- videos --------
    video_md_files = _collect_video_md_files(md_dir)
    video_blocks: List[object] = []
    for md in video_md_files:
        video_blocks.extend(parse_video_home_md(md))

    video_latest = _dedup_latest_blocks(
        video_blocks,
        key_fn=lambda b: (_derive_source_dir_from_href(getattr(b, "image_href", "")), getattr(b, "screenshot_name", "")),
        ts_fn=lambda b: _parse_ts_from_name(getattr(b, "md_file", Path("")).name),
    )

    video_rows: List[Dict[str, object]] = []
    for (src, screenshot_name), b in sorted(video_latest.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        src_decoded = _decode_source_dir(src)
        if src_decoded != source_dir_name:
            continue

        ocr_lines = getattr(b, "ocr_lines", []) or []
        author, title, pub_raw, warns = extract_video_home_fields_from_lines(ocr_lines)
        ocr_text = " ".join([str(x).strip() for x in ocr_lines if str(x).strip()]).strip()
        pub_raw = pub_raw or ""
        pub_iso, w2 = _normalize_publish_date(pub_raw, screenshot_name=screenshot_name, assume_year=int(args.assume_year))
        warns2 = list(warns or []) + w2

        if not author or not title or not pub_raw:
            needs_review.append(
                {
                    "kind": "video",
                    "screenshot_name": screenshot_name,
                    "ocr_md_file": getattr(getattr(b, "md_file", Path("")), "name", ""),
                    "reason": ";".join(warns2) if warns2 else "missing_fields",
                    "source_dir": src_decoded,
                    "text_excerpt": ocr_text[:300],
                }
            )

        video_rows.append(
            {
                "source_dir": src_decoded,
                "screenshot_name": screenshot_name,
                "author_name": author or "",
                "author_norm": "",
                "author_xhs_id": "",
                "match_status": "",
                "video_title": title or "",
                "publish_date_raw": pub_raw,
                "publish_date_iso": pub_iso,
                "ocr_md_file": getattr(getattr(b, "md_file", Path("")), "name", ""),
                "parse_warnings": ";".join(warns2),
                "ocr_text": ocr_text,
            }
        )

    # -------- join --------
    profile_map = _build_profile_map(profile_rows, needs_review=needs_review)
    match_rows = _join_videos_with_profiles(video_rows, profile_map, needs_review=needs_review)

    saved = write_xlsx(
        out_path,
        video_rows=video_rows,
        profile_rows=profile_rows,
        match_rows=match_rows,
        needs_review=needs_review,
    )

    print("out", str(saved))
    print("source_dir", source_dir_name)
    print("profiles", len(profile_rows))
    print("videos", len(video_rows))
    matched = sum(1 for r in video_rows if str(r.get("author_xhs_id") or "").strip())
    print("videos_matched_xhs_id", matched)
    print("matches_rows", len(match_rows))
    print("needs_review", len(needs_review))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

