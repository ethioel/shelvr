"""Metadata-driven Media Librarian."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

try:  # optional rich tagging
    from mutagen import File as MutagenFile

    HAVE_MUTAGEN = True
except ImportError:
    HAVE_MUTAGEN = False

AUDIO = {".mp3", ".flac", ".m4a", ".aac", ".ogg", ".wav", ".opus", ".wma"}
VIDEO = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".wmv", ".mpg", ".mpeg"}
DOCS = {".pdf", ".epub", ".mobi", ".azw3"}
KIND_FOLDERS = {
    "audio": "Music",
    "video": "Videos",
    "document": "Books & Docs",
    "image": "Pictures",
}
CAT_TO_KIND = {"audio": "audio", "video": "video", "document": "document", "image": "image"}

SERIES_RE = re.compile(r"^(?P<show>.+?)[. _]+S(?P<s>\d{1,2})[. _]?E(?P<e>\d{1,3})", re.I)
ALT_SERIES_RE = re.compile(r"^(?P<show>.+?)[. _]+(?P<s>\d{1,2})x(?P<e>\d{2,3})", re.I)


@dataclass
class MediaMeta:
    kind: str
    title: str = ""
    artist: str = ""
    album: str = ""
    year: str = ""
    track: int | None = None
    source: str = "filename"


def _safe(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', "", name).strip().strip(".") or "Unknown"


def _to_int(v) -> int | None:
    try:
        return int(str(v).split("/")[0])
    except Exception:
        return None


# ── Zero-dependency tag parsers ─────────────────────────────


def _parse_id3v1(path: Path) -> dict:
    try:
        with open(path, "rb") as f:
            f.seek(-128, 2)
            tag = f.read(128)
        if tag[:3] != b"TAG":
            return {}
        dec = lambda b: b.decode("latin1").strip("\x00 ").strip()
        return {
            "title": dec(tag[3:33]),
            "artist": dec(tag[33:63]),
            "album": dec(tag[63:93]),
            "year": dec(tag[93:97]),
            "source": "tags",
        }
    except Exception:
        return {}


def _parse_id3v2(path: Path) -> dict:
    out: dict = {}
    try:
        with open(path, "rb") as f:
            head = f.read(10)
            if head[:3] != b"ID3":
                return {}
            size = (
                ((head[6] & 127) << 21)
                | ((head[7] & 127) << 14)
                | ((head[8] & 127) << 7)
                | (head[9] & 127)
            )
            ver = head[3]
            data = f.read(min(size, 256 * 1024))
        pos = 0
        hdr_len = 10 if ver >= 3 else 6
        names = {
            "TIT2": "title",
            "TPE1": "artist",
            "TALB": "album",
            "TYER": "year",
            "TDRC": "year",
            "TRCK": "track",
        }
        while pos + hdr_len <= len(data):
            if ver >= 3:
                fid = data[pos : pos + 4].decode("latin1")
                fsz = int.from_bytes(data[pos + 4 : pos + 8], "big")
                pos += 10
            else:
                fid = data[pos : pos + 3].decode("latin1")
                fsz = int.from_bytes(data[pos + 3 : pos + 6], "big")
                pos += 6
            if fsz <= 0 or pos + fsz > len(data):
                break
            val = data[pos : pos + fsz]
            pos += fsz
            if fid in names and val:
                enc = val[0]
                try:
                    text = val[1:].decode("utf-16" if enc in (1, 2) else "latin1").strip("\x00")
                except Exception:
                    text = val[1:].decode("latin1", "ignore").strip("\x00")
                if text and fid not in out:
                    out[fid] = text
    except Exception:
        pass
    if out:
        out = {names.get(k, k): v for k, v in out.items()}
        out["source"] = "tags"
    return out


def _parse_pdf(path: Path) -> dict:
    try:
        text = path.read_bytes()[:65536].decode("latin1", "ignore")
        out = {}
        m = re.search(r"/Title\s*\(([^)]*)\)", text)
        if m:
            out["title"] = m.group(1)
        m = re.search(r"/Author\s*\(([^)]*)\)", text)
        if m:
            out["artist"] = m.group(1)
        if out:
            out["source"] = "tags"
        return out
    except Exception:
        return {}


def _mutagen_meta(path: Path) -> dict:
    try:
        m = MutagenFile(str(path))
        if not m or not m.tags:
            return {}
        tags = m.tags

        def g(*keys):
            for k in keys:
                if k in tags:
                    v = tags.get(k)
                    return str(v[0]) if isinstance(v, list) else str(v)
            return ""

        return {
            "title": g("TIT2", "title", "©nam"),
            "artist": g("TPE1", "artist", "©ART"),
            "album": g("TALB", "album", "©alb"),
            "year": g("TDRC", "TYER", "date", "©day"),
            "track": g("TRCK", "tracknumber"),
            "source": "tags",
        }
    except Exception:
        return {}


def read_media_meta(path: Path) -> MediaMeta:
    ext = path.suffix.lower()
    kind = (
        "audio"
        if ext in AUDIO
        else "video"
        if ext in VIDEO
        else "document"
        if ext in DOCS
        else "other"
    )
    data: dict = {}
    if HAVE_MUTAGEN:
        data = _mutagen_meta(path)
    if not data and ext == ".mp3":
        data = _parse_id3v2(path) or _parse_id3v1(path)
    elif not data and ext == ".pdf":
        data = _parse_pdf(path)
    meta = MediaMeta(
        kind=kind,
        title=data.get("title", ""),
        artist=data.get("artist", ""),
        album=data.get("album", ""),
        year=str(data.get("year", ""))[:4],
        track=_to_int(data.get("track")),
        source=data.get("source", "filename"),
    )
    if not meta.title:
        meta.title = path.stem
    return meta


def _collection_key(kind: str, meta: MediaMeta, path: Path) -> str | None:
    if kind == "audio":
        if meta.album or meta.artist:
            if meta.artist and meta.album:
                return _safe(f"{meta.artist} - {meta.album}")
            return _safe(meta.album or meta.artist)
        return None
    if kind == "video":
        m = SERIES_RE.search(path.name) or ALT_SERIES_RE.search(path.name)
        if m:
            show = _safe(m.group("show").replace(".", " ").replace("_", " "))
            return f"{show} - Season {int(m.group('s'))}"
        return None
    if kind == "document":
        return _safe(meta.artist) if meta.artist else None
    if kind == "image":
        return None
    return None


def build_librarian_plans(files, base: Path, is_ignored, ml_engine=None) -> list[dict]:
    """Group scattered media into collections; ML fills metadata gaps."""
    use_ml = ml_engine is not None and getattr(ml_engine, "is_available", False)
    groups: dict[tuple[str, str, str], list[tuple]] = {}

    for f in files:
        if is_ignored(f.path):
            continue
        ext = f.extension.lower()
        kind = (
            "audio"
            if ext in AUDIO
            else "video"
            if ext in VIDEO
            else "document"
            if ext in DOCS
            else None
        )
        meta = read_media_meta(Path(f.path)) if kind else MediaMeta(kind="other")

        if kind is None and use_ml:
            kind = CAT_TO_KIND.get(getattr(f, "category", ""))
        if kind is None:
            continue
        meta.kind = kind

        key = _collection_key(kind, meta, Path(f.path))
        via = "metadata"

        if key is None and use_ml:
            try:
                cid = ml_engine.get_cluster(f.path)
            except Exception:
                cid = -1
            if cid >= 0:
                key = f"ML Cluster {cid}"
                via = "ml"

        if key is None:
            continue
        groups.setdefault((kind, key, via), []).append((f, meta))

    plans: list[dict] = []
    for (kind, coll, via), members in groups.items():
        min_size = 2 if via == "metadata" else 3
        if len(members) < min_size:
            continue
        dest_dir = base / "Media Library" / KIND_FOLDERS[kind] / coll
        for f, meta in sorted(members, key=lambda fm: (fm[1].track or 999, fm[0].name)):
            try:
                if Path(f.path).resolve().parent == dest_dir.resolve():
                    continue
            except Exception:
                pass
            plans.append(
                {
                    "action": "move",
                    "source": f.path,
                    "dest": str(dest_dir / f.name),
                    "dest_dir": dest_dir.name,
                    "dest_exists": dest_dir.exists(),
                    "via": via,
                }
            )
    return plans


# ── Folder Health Score ─────────────────────────────────────


def folder_health_score(files) -> tuple[int, dict[str, int]]:
    if not files:
        return 100, {}
    total = len(files)
    now = datetime.now()
    zero = sum(1 for f in files if f.size_bytes == 0)
    old = sum(1 for f in files if (now - f.modified).days > 365)
    long_names = sum(1 for f in files if len(f.name) > 40)
    hashes = [f.hash for f in files if f.hash]
    dup = sum(v - 1 for v in Counter(hashes).values() if v > 1)
    scatter = max(0, len(Counter(f.category for f in files)) - 4)

    penalties = {
        "duplicates": min(40, int(dup / total * 100)),
        "empty_files": min(20, int(zero / total * 100)),
        "stale_files": min(15, int(old / total * 60)),
        "name_chaos": min(10, int(long_names / total * 50)),
        "scatter": min(15, scatter * 2),
    }
    return max(0, 100 - sum(penalties.values())), penalties


# ── Habit Learning ("teach by doing") ───────────────────────


def mine_habits(history_entries, min_count: int = 2) -> list[dict]:
    buckets: dict[tuple[str, str], list] = {}
    for e in history_entries:
        if e.get("action") != "move" or e.get("undone"):
            continue
        for s, d in zip(e.get("sources", []), e.get("dests", [])):
            sp, dp = Path(s), Path(d)
            dest_folder = dp.parent.name
            tokens = [t for t in re.split(r"[^a-z0-9]+", sp.stem.lower()) if len(t) >= 3]
            for t in tokens:
                buckets.setdefault(("tok:" + t, dest_folder), []).append((s, d))
            if sp.suffix:
                buckets.setdefault(("ext:" + sp.suffix.lower(), dest_folder), []).append((s, d))

    habits = [
        {"pattern": k, "dest": dest, "count": len(items)}
        for (k, dest), items in buckets.items()
        if len(items) >= min_count
    ]
    habits.sort(key=lambda h: h["count"], reverse=True)
    return habits[:5]


def habit_to_rule(habit: dict) -> dict:
    kind, key = habit["pattern"].split(":", 1)
    if kind == "ext":
        return {"match": {"ext": key}, "dest": habit["dest"]}
    return {"match": {"token": key}, "dest": habit["dest"]}
