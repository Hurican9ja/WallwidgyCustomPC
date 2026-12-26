"""
WallwidgyCustomPC — High-speed, resumable PC wallpaper indexer compatible with
https://github.com/not-ayan/custom_index (and Wallwidgy_Android).

Optimizations for ~5,000 large desktop wallpapers:
- Read-only SOURCE_DIR (your originals in D:\\Wallpapers are never modified or deleted).
- 4K-capped WebP q85 for main/ (cuts ~14.36 GB -> ~2.3 GB, visually indistinguishable).
- Parallel ThreadPoolExecutor thumbnail prep & main/cache encoding.
- Multi-image batching (default: 12 images/request => ~403 calls for 4,836 unique images,
  fitting inside ONE free-tier Gemini Flash-Lite key's 500 RPD quota).
- Full SQLite resumability, 429/503/timeout retries, daily-quota detection, zero blank `{}`
  entries, accurate extensions, EXIF orientation fix, atomic index.json writes.
- Stateless GitHub Actions support via --sync-from-index and --delete-source.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import shutil
import socket
import sqlite3
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
import urllib3.util.connection as urllib3_cn
from dotenv import load_dotenv
from PIL import Image, ImageOps

# Avoid multi-minute IPv6 fallback stalls on Windows networks where IPv6 blackholes
if os.getenv("FORCE_IPV4", "1") == "1":
    urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

warnings.simplefilter("ignore", Image.DecompressionBombWarning)
warnings.filterwarnings("ignore", message="Corrupt EXIF data")
Image.MAX_IMAGE_PIXELS = None

try:
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
except Exception:
    pass

BASE_DIR = Path(__file__).parent.resolve()
load_dotenv(BASE_DIR / ".env")

MAIN_DIR = BASE_DIR / "main"
CACHE_DIR = BASE_DIR / "cache"
NEW_DIR = BASE_DIR / "new"
INDEX_FILE = BASE_DIR / "index.json"
DB_FILE = BASE_DIR / "processed_files.db"

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif", ".avif"}
API_BASE = "https://generativelanguage.googleapis.com/v1beta"

AI_TAG_GEN = "AI Gen"
AI_TAG_SUS = "AI Sus"
# High-confidence provenance / generator signatures in EXIF, XMP, PNG text chunks, or C2PA manifests
_AI_META_PATTERNS = (
    r"comfyui",
    r"automatic1111",
    r"stable[\s\-_]?diffusion",
    r"\bsdxl\b",
    r"\bmidjourney\b",
    r"dall[\s\-_]?e",
    r"adobe[\s\-_]?firefly",
    r"\bfirefly\b",
    r"\bnovelai\b",
    r"\binvokeai\b",
    r"\bfooocus\b",
    r"\bflux\.1\b",
    r"leonardo[\s\-_]?ai",
    r"\bideogram\b",
    r"\bimagen[\s\-_]?[0-9]\b",
    r"trainedalgorithmicmedia",
    r"compositewithtrainedalgorithmicmedia",
    r"digital[\s\-_]?source[\s\-_]?type.{0,40}algorithmic",
    r"negative prompt:",
    r"steps:\s*\d+,\s*sampler:",
    r"cfg scale:\s*\d+",
    r"made with ai",
    r"ai[\s\-_]?generated",
)
_AI_META_RE = re.compile("|".join(_AI_META_PATTERNS), re.IGNORECASE)
_AI_DUP_TAGS = {
    "ai gen", "ai-gen", "ai_gen", "aigen",
    "ai sus", "ai-sus", "ai_sus", "aisus",
    "ai-suspected", "ai suspected",
}

DEFAULT_CATEGORIES = "#nature,#anime,#art,#abstract,#cars,#architecture,#minimal,#tech,#amoled"
CATEGORIES = [
    c.strip()
    for c in os.getenv("CATEGORIES", DEFAULT_CATEGORIES).split(",")
    if c.strip()
]


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------


def get_api_keys() -> list[str]:
    raw = os.getenv("GEMINI_API_KEYS", "") or os.getenv("GEMINI_API_KEY", "")
    return [
        k.strip()
        for k in raw.split(",")
        if k.strip()
        and k.strip()
        not in {"PASTE_YOUR_KEY_HERE", "your_gemini_api_key_here", "key1", "key2", "key3"}
    ]


def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)).strip())
    except Exception:
        return default


def env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)).strip())
    except Exception:
        return default


def resolve_source_dir(cli_override: str | None) -> Path:
    if cli_override:
        return Path(cli_override).expanduser().resolve()
    configured = os.getenv("SOURCE_DIR", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return NEW_DIR


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------


def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_FILE)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS wallpapers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_path TEXT UNIQUE NOT NULL,
            sha256 TEXT,
            file_name TEXT UNIQUE NOT NULL,
            file_main_name TEXT NOT NULL,
            file_cache_name TEXT NOT NULL,
            width INTEGER NOT NULL DEFAULT 0,
            height INTEGER NOT NULL DEFAULT 0,
            resolution TEXT NOT NULL DEFAULT 'Unknown',
            orientation TEXT NOT NULL DEFAULT 'Unknown',
            timestamp TEXT NOT NULL DEFAULT '',
            category TEXT NOT NULL DEFAULT '#art',
            analysis_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'done',
            processed_at TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_wallpapers_sha256 ON wallpapers(sha256)")
    conn.commit()
    return conn


def get_processed_maps(conn: sqlite3.Connection) -> tuple[set[str], set[str], set[str]]:
    rows = conn.execute(
        "SELECT source_path, sha256, file_name FROM wallpapers WHERE status = 'done'"
    ).fetchall()
    return {r[0] for r in rows}, {r[1] for r in rows if r[1]}, {r[2] for r in rows if r[2]}


def seed_db_from_index(conn: sqlite3.Connection) -> int:
    if not INDEX_FILE.exists():
        return 0
    entries = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise RuntimeError(f"Expected JSON array in {INDEX_FILE}")

    seeded = 0
    now_iso = datetime.now(timezone.utc).isoformat()
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("file_name"):
            continue
        fname = str(entry["file_name"])
        if conn.execute("SELECT 1 FROM wallpapers WHERE file_name = ?", (fname,)).fetchone():
            continue
        conn.execute(
            """
            INSERT INTO wallpapers (
                source_path, sha256, file_name, file_main_name, file_cache_name,
                width, height, resolution, orientation, timestamp,
                category, analysis_json, status, processed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'done', ?)
            """,
            (
                f"indexed://{fname}",
                None,
                fname,
                str(entry.get("file_main_name", "")),
                str(entry.get("file_cache_name", "")),
                int(entry.get("width") or 0),
                int(entry.get("height") or 0),
                str(entry.get("resolution") or "Unknown"),
                str(entry.get("orientation") or "Unknown"),
                str(entry.get("timestamp") or ""),
                str(entry.get("category") or "#art"),
                json.dumps(entry.get("data") or {}, ensure_ascii=False),
                now_iso,
            ),
        )
        seeded += 1
    conn.commit()
    return seeded


def reserve_unique_name(base_slug: str, used_names: set[str]) -> str:
    slug = sanitize_slug(base_slug)
    candidate = slug
    counter = 1
    while (
        candidate in used_names
        or any((MAIN_DIR / f"{candidate}{ext}").exists() for ext in (".webp", ".jpg", ".jpeg", ".png"))
        or (CACHE_DIR / f"{candidate}.webp").exists()
    ):
        candidate = f"{slug}-{counter}"
        counter += 1
    used_names.add(candidate)
    return candidate


def rebuild_index(conn: sqlite3.Connection) -> int:
    rows = conn.execute(
        """
        SELECT file_name, file_cache_name, file_main_name,
               width, height, resolution, orientation,
               timestamp, category, analysis_json
        FROM wallpapers
        WHERE status = 'done'
        ORDER BY file_name ASC
        """
    ).fetchall()

    entries: list[dict[str, Any]] = []
    for (
        file_name,
        file_cache_name,
        file_main_name,
        width,
        height,
        resolution,
        orientation,
        timestamp,
        category,
        analysis_json,
    ) in rows:
        try:
            data = json.loads(analysis_json) if analysis_json else {}
        except Exception:
            data = {}
        entries.append(
            {
                "file_name": file_name,
                "file_cache_name": file_cache_name,
                "file_main_name": file_main_name,
                "width": width,
                "height": height,
                "resolution": resolution,
                "orientation": orientation,
                "timestamp": timestamp,
                "category": category,
                "data": data,
            }
        )

    tmp_path = INDEX_FILE.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, INDEX_FILE)
    return len(entries)


# ---------------------------------------------------------------------------
# Image utilities
# ---------------------------------------------------------------------------


def sanitize_slug(text: str, fallback: str = "wallpaper") -> str:
    slug = text.lower().strip()
    slug = re.sub(r"[^a-z0-9\-]+", "-", slug)
    slug = re.sub(r"-{2,}", "-", slug).strip("-")
    if not slug:
        slug = fallback
    return slug[:32].rstrip("-") or fallback


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_file_timestamp(path: Path) -> str:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
    except Exception:
        return datetime.now(timezone.utc).isoformat()


def classify_resolution(width: int, height: int) -> tuple[str, str]:
    orientation = "Mobile" if height > width else "Desktop"
    longest = max(width, height)
    if longest >= 7680:
        resolution = "8K"
    elif longest >= 3840:
        resolution = "4K"
    elif longest >= 2560:
        resolution = "2K"
    elif longest >= 1920:
        resolution = "1080p"
    elif longest >= 1280:
        resolution = "720p"
    else:
        resolution = "SD"
    return resolution, orientation


def has_alpha(img: Image.Image) -> bool:
    if img.mode in ("RGBA", "LA"):
        return True
    if img.mode == "P" and "transparency" in img.info:
        return True
    return False


def to_rgb(img: Image.Image, bg: tuple[int, int, int] = (0, 0, 0)) -> Image.Image:
    if img.mode == "RGB":
        return img
    if has_alpha(img):
        rgba = img.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, bg)
        canvas.paste(rgba, mask=rgba.split()[-1])
        return canvas
    return img.convert("RGB")


def detect_ai_metadata(path: Path) -> str | None:
    """
    Inspect image metadata (PNG text chunks, EXIF, XMP, and C2PA/JUMBF bytes)
    for high-confidence AI-generator provenance signatures.
    Returns matched marker string if confident AI origin is found, else None.
    """
    blobs: list[str] = []
    try:
        with Image.open(path) as img:
            info = getattr(img, "info", None) or {}
            for strong_key in ("parameters", "prompt", "workflow", "Software"):
                val = info.get(strong_key)
                if not val:
                    continue
                s = str(val)
                if strong_key == "parameters" and ("Steps:" in s or "Sampler:" in s or "Negative prompt:" in s):
                    return f"png:{strong_key}"
                if strong_key in ("prompt", "workflow") and ("class_type" in s or "KSampler" in s or "ckpt_name" in s):
                    return f"png:{strong_key}"
                blobs.append(s[:4000])
            for k, v in info.items():
                if k in ("icc_profile", "exif", "photoshop", "dpi", "jfif", "jfif_version", "jfif_unit", "jfif_density"):
                    continue
                if isinstance(v, (str, bytes)):
                    s = v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else v
                    blobs.append(f"{k}:{s[:4000]}")
            exif = img.getexif()
            if exif:
                for tag_id in (270, 305, 315, 33432, 37510):
                    val = exif.get(tag_id)
                    if val:
                        s = val.decode("utf-8", errors="ignore") if isinstance(val, bytes) else str(val)
                        blobs.append(s[:4000])
    except Exception:
        pass

    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            head = f.read(262144)
            tail = b""
            if size > 262144:
                f.seek(max(262144, size - 131072))
                tail = f.read(131072)
        for chunk in (head, tail):
            if b"c2pa" in chunk or b"xmp" in chunk.lower() or b"trainedAlgorithmic" in chunk or b"Midjourney" in chunk or b"ComfyUI" in chunk:
                blobs.append(chunk.decode("latin-1", errors="ignore"))
    except Exception:
        pass

    for blob in blobs:
        m = _AI_META_RE.search(blob)
        if m:
            return m.group(0)[:40]
    return None


def apply_ai_tag(analysis: dict[str, Any], meta_hit: str | None) -> str | None:
    """
    Combine metadata provenance + Gemini vision `ai_check` into exact tags:
    - "AI Gen": high-confidence metadata hit OR Gemini visual verdict == "gen"
    - "AI Sus": medium-confidence Gemini visual verdict == "sus"
    Returns applied tag ("AI Gen" | "AI Sus" | None).
    """
    raw_verdict = str(analysis.get("ai_check") or "").strip().lower()
    if raw_verdict not in ("gen", "sus", "human"):
        raw_verdict = "human"

    if meta_hit:
        verdict = "gen"
        source = "metadata"
    elif raw_verdict in ("gen", "sus"):
        verdict = raw_verdict
        source = "vision"
    else:
        verdict = "human"
        source = "none"

    analysis["ai_check"] = verdict
    analysis["ai_source"] = source

    raw_tags = analysis.get("tags") if isinstance(analysis.get("tags"), list) else []
    cleaned = [
        str(t).strip()
        for t in raw_tags
        if str(t).strip() and str(t).strip().lower() not in _AI_DUP_TAGS
    ]

    applied: str | None = None
    if verdict == "gen":
        applied = AI_TAG_GEN
        cleaned.insert(0, AI_TAG_GEN)
    elif verdict == "sus":
        applied = AI_TAG_SUS
        cleaned.insert(0, AI_TAG_SUS)

    analysis["tags"] = cleaned
    return applied


def prepare_analysis_jpeg_b64(path: Path, max_px: int, quality: int) -> str:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if max(img.width, img.height) > max_px:
            img.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
        rgb = to_rgb(img, bg=(0, 0, 0))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def encode_capped_webp(img: Image.Image, max_bytes: int, start_quality: int = 85) -> bytes:
    rgb = to_rgb(img, bg=(0, 0, 0))
    quality = start_quality
    buf = io.BytesIO()
    while quality >= 45:
        buf.seek(0)
        buf.truncate(0)
        rgb.save(buf, format="WEBP", quality=quality, method=4)
        if buf.tell() <= max_bytes:
            return buf.getvalue()
        quality -= 8
    return buf.getvalue()


def encode_capped_jpeg(img: Image.Image, max_bytes: int, start_quality: int = 92) -> bytes:
    rgb = to_rgb(img, bg=(0, 0, 0))
    quality = start_quality
    buf = io.BytesIO()
    while quality >= 45:
        buf.seek(0)
        buf.truncate(0)
        rgb.save(buf, format="JPEG", quality=quality, optimize=True, progressive=True)
        if buf.tell() <= max_bytes:
            return buf.getvalue()
        quality -= 8
    scale = 0.9
    while scale >= 0.25:
        w = max(1, int(rgb.width * scale))
        h = max(1, int(rgb.height * scale))
        resized = rgb.resize((w, h), Image.Resampling.LANCZOS)
        buf.seek(0)
        buf.truncate(0)
        resized.save(buf, format="JPEG", quality=80, optimize=True, progressive=True)
        if buf.tell() <= max_bytes:
            return buf.getvalue()
        scale -= 0.1
    return buf.getvalue()


def write_main_and_cache(
    source_path: Path,
    base_name: str,
    main_format: str,
    main_max_px: int,
    main_webp_quality: int,
    convert_large_png_mb: float,
    main_jpeg_quality: int,
    max_size_mb: float,
    cache_max_px: int,
    cache_webp_quality: int,
) -> tuple[str, str, int, int, str, str]:
    """
    Create optimized output copies in main/ and cache/ without ever modifying source_path.
    """
    MAIN_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    ext = source_path.suffix.lower()
    src_bytes = source_path.stat().st_size
    max_bytes = int(max_size_mb * 1024 * 1024)

    with Image.open(source_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        if main_max_px > 0 and max(img.width, img.height) > main_max_px:
            if img.width >= img.height:
                new_w = main_max_px
                new_h = max(1, math.floor(img.height * (main_max_px / img.width)))
            else:
                new_h = main_max_px
                new_w = max(1, math.floor(img.width * (main_max_px / img.height)))
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        width, height = img.size
        cache_filename = f"{base_name}.webp"
        cache_path = CACHE_DIR / cache_filename

        if main_format == "webp":
            main_filename = f"{base_name}.webp"
            main_path = MAIN_DIR / main_filename
            if ext == ".webp" and src_bytes <= max_bytes and (main_max_px <= 0 or max(raw_img.size) <= main_max_px):
                shutil.copy2(source_path, main_path)
            else:
                data = encode_capped_webp(img, max_bytes=max_bytes, start_quality=main_webp_quality)
                with open(main_path, "wb") as f:
                    f.write(data)
        else:
            png_convert_bytes = (
                convert_large_png_mb * 1024 * 1024 if convert_large_png_mb > 0 else float("inf")
            )
            should_convert = (
                ext in {".bmp", ".heic", ".heif", ".avif"}
                or (ext == ".png" and src_bytes > png_convert_bytes and not has_alpha(img))
                or src_bytes > max_bytes
                or (main_max_px > 0 and max(raw_img.size) > main_max_px)
            )
            main_ext = ".jpg" if (should_convert or ext == ".jpeg") else ext
            main_filename = f"{base_name}{main_ext}"
            main_path = MAIN_DIR / main_filename
            if not should_convert and src_bytes <= max_bytes:
                shutil.copy2(source_path, main_path)
            else:
                data = encode_capped_jpeg(img, max_bytes=max_bytes, start_quality=main_jpeg_quality)
                with open(main_path, "wb") as f:
                    f.write(data)
                with Image.open(io.BytesIO(data)) as check:
                    width, height = check.size

        # Build cache/ WebP preview
        preview = to_rgb(img, bg=(0, 0, 0))
        if max(preview.width, preview.height) > cache_max_px:
            if preview.width >= preview.height:
                new_w = cache_max_px
                new_h = max(1, math.floor(preview.height * (cache_max_px / preview.width)))
            else:
                new_h = cache_max_px
                new_w = max(1, math.floor(preview.width * (cache_max_px / preview.height)))
            preview = preview.resize((new_w, new_h), Image.Resampling.LANCZOS)
        preview.save(cache_path, format="WEBP", quality=cache_webp_quality, method=4)

    resolution, orientation = classify_resolution(width, height)
    return main_filename, cache_filename, width, height, resolution, orientation


# ---------------------------------------------------------------------------
# Gemini REST client
# ---------------------------------------------------------------------------


class QuotaExhaustedError(RuntimeError):
    """Raised when ALL configured API keys have hit their daily quota."""


class GeminiClient:
    def __init__(self, keys: list[str], model: str, rpm: float, timeout: int):
        self.keys = keys
        self.model = model
        self.timeout = timeout
        self.key_index = 0
        self.exhausted_keys: set[int] = set()
        self.min_interval = (60.0 / rpm) if rpm > 0 else 0.0
        self.last_call_at = 0.0
        self.session = requests.Session()
        self.total_requests = 0

    def _current_key(self) -> str:
        return self.keys[self.key_index]

    def _switch_to_next_key(self) -> bool:
        for offset in range(1, len(self.keys)):
            candidate = (self.key_index + offset) % len(self.keys)
            if candidate not in self.exhausted_keys:
                self.key_index = candidate
                print(f"\n  [Key Rotation] Switched to API key {candidate + 1}/{len(self.keys)}")
                return True
        return False

    def _pace(self) -> None:
        if self.min_interval <= 0:
            return
        elapsed = time.monotonic() - self.last_call_at
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)

    @staticmethod
    def _parse_retry_delay(resp: requests.Response) -> float | None:
        hdr = resp.headers.get("Retry-After")
        if hdr:
            try:
                return float(hdr)
            except Exception:
                pass
        try:
            body = resp.json()
            for detail in body.get("error", {}).get("details", []):
                if detail.get("@type", "").endswith("RetryInfo"):
                    delay = str(detail.get("retryDelay", "")).rstrip("s")
                    return float(delay)
        except Exception:
            pass
        return None

    @staticmethod
    def _is_daily_quota_error(body_text: str) -> bool:
        lower = body_text.lower()
        return any(
            token in lower
            for token in ("perday", "per day", "per_day", "daily limit", "requestsperday", "rpd")
        )

    def analyze_batch(self, items: list[tuple[int, str, str]]) -> dict[int, dict[str, Any]]:
        cat_list = ", ".join(CATEGORIES)
        prompt = f"""ANALYZE EACH IMAGE BELOW FOR ALGORITHMIC WALLPAPER CLASSIFICATION AND FILENAMING.

Return ONLY a valid JSON array with exactly {len(items)} objects, one for each IMAGE_ID provided.

For EVERY image:
1. "id": the exact integer IMAGE_ID given before that image.
2. "suggested_filename": short descriptive lowercase slug (letters, numbers, hyphens only, max 24 chars, no extension).
3. "category": EXACTLY ONE of: {cat_list}
   (Note: #amoled is for pure black backgrounds with vibrant highlights.)
4. Fill all metadata fields using these exact standardized terms:

{{
  "id": 0,
  "suggested_filename": "short-descriptive-slug",
  "category": "#category-name",
  "character_names": ["exact character names if known, else empty list"],
  "series": "exact franchise name or unknown",
  "art_style": "anime | realistic | cartoon | pixel-art | digital-painting | oil-painting | watercolor | sketch | vector-art | 3d-render | photography | cel-shading | line-art | minimalist | abstract | grunge | vintage",
  "primary_colors": ["3-5 from: red, crimson, scarlet, maroon, pink, rose, magenta, fuchsia, orange, coral, peach, yellow, gold, amber, green, emerald, lime, forest, cyan, teal, blue, azure, navy, purple, violet, lavender, brown, tan, beige, black, charcoal, gray, silver, white, cream"],
  "secondary_colors": ["2-4 from same color list"],
  "color_palette": "monochromatic | complementary | analogous | triadic | warm-tones | cool-tones | pastel | vibrant | muted | high-contrast | low-contrast | neon | earth-tones | jewel-tones",
  "mood": "cheerful | melancholic | energetic | calm | mysterious | romantic | dramatic | peaceful | intense | playful | serious | nostalgic | dreamy | dark | bright",
  "technique": "digital-painting | traditional-painting | photography | 3d-rendering | vector-graphics | pixel-art | mixed-media | pencil-drawing | ink-drawing | watercolor | oil-painting | acrylic-painting",
  "scene_description": "concise 1 sentence description",
  "character_details": {{
    "hair_color": "color or unknown",
    "eye_color": "color or unknown",
    "clothing_style": "casual | formal | fantasy | modern | traditional | futuristic | gothic | cute | elegant | sporty | military | school-uniform | unknown",
    "pose": "standing | sitting | lying | running | walking | dancing | fighting | flying | crouching | kneeling | portrait-pose | unknown",
    "facial_expression": "happy | sad | angry | surprised | neutral | smiling | serious | cute | determined | shy | confident | unknown"
  }},
  "environment": "indoor | outdoor | fantasy-world | urban | natural | space | underwater | sky | abstract-background | studio | bedroom | kitchen | park | forest | beach | mountain | city | desert | winter | summer | spring | autumn",
  "lighting": "natural-daylight | artificial-light | sunset | sunrise | golden-hour | blue-hour | night | neon | backlit | front-lit | side-lit | dramatic | soft | harsh | ambient | spotlight | candlelight",
  "composition": "portrait | landscape | close-up | wide-shot | medium-shot | centered | rule-of-thirds | symmetrical | asymmetrical | diagonal | vertical | horizontal",
  "art_quality": "professional | high-detail | medium-detail | sketch-quality | rough | polished | photorealistic | stylized | simple | complex",
  "style_influences": ["1-4 tags like anime, manga, ghibli, cyberpunk, steampunk, gothic, kawaii, realistic, impressionism, surrealism, minimalism"],
  "objects": ["prominent visible objects"],
  "textures": ["1-4 from: smooth, rough, metallic, fabric, glass, wood, stone, plastic, fur, skin, water, fire, clouds, grass, concrete, brick, leather"],
  "type": "character-portrait | full-body-character | multiple-characters | landscape | still-life | abstract-art | vehicle | animal | food | architecture | nature | technology | weapon | clothing | accessories",
  "ai_check": "gen | sus | human (Be conservative to avoid false accusations: use 'gen' ONLY for unmistakable AI-generated tells like extra/fused fingers, gibberish text, melted anatomy/geometry, or blatant Midjourney/Flux/SD glossy synthetic style; use 'sus' when lighting/smoothness/symmetry/details look plausibly AI-generated but uncertain; use 'human' for real photos, official anime/game/manga art, crisp hand-crafted illustrations, minimalist/vector graphics, or when unsure.)",
  "tags": ["10-15 specific searchable tags"]
}}

Return ONLY the raw JSON array. No markdown fences, no commentary."""

        parts: list[dict[str, Any]] = [{"text": prompt}]
        for local_id, _, b64_jpeg in items:
            parts.append({"text": f"IMAGE_ID: {local_id}"})
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64_jpeg}})

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        }

        url = f"{API_BASE}/models/{self.model}:generateContent"
        max_attempts = 5

        for attempt in range(1, max_attempts + 1):
            self._pace()
            self.last_call_at = time.monotonic()
            self.total_requests += 1

            try:
                resp = self.session.post(
                    url,
                    headers={
                        "x-goog-api-key": self._current_key(),
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                wait = min(60, 5 * (2 ** (attempt - 1)))
                print(f"  [Network Error] attempt {attempt}/{max_attempts}: {exc} — retrying in {wait}s")
                time.sleep(wait)
                continue

            if resp.status_code == 200:
                return self._parse_response(resp.json(), items)

            body_text = resp.text[:600]

            if resp.status_code == 429:
                if self._is_daily_quota_error(body_text):
                    self.exhausted_keys.add(self.key_index)
                    print(f"  [Daily Quota] API key {self.key_index + 1}/{len(self.keys)} exhausted for today.")
                    if self._switch_to_next_key():
                        continue
                    raise QuotaExhaustedError(
                        "All configured Gemini API keys hit their daily limit. "
                        "Progress is saved — run again after reset or add another project key."
                    )
                retry_delay = self._parse_retry_delay(resp)
                wait = max(retry_delay or 0, min(90, 12 * attempt))
                print(f"  [Rate Limit 429] Waiting {wait:.0f}s (attempt {attempt}/{max_attempts})...")
                time.sleep(wait)
                continue

            if resp.status_code in (500, 502, 503, 504):
                wait = min(60, 6 * (2 ** (attempt - 1)))
                print(f"  [Server {resp.status_code}] Waiting {wait}s (attempt {attempt}/{max_attempts})...")
                time.sleep(wait)
                continue

            if resp.status_code == 404:
                raise RuntimeError(
                    f"Model '{self.model}' not found (HTTP 404).\nDetails: {body_text}"
                )

            if resp.status_code in (400, 401, 403):
                raise RuntimeError(f"Gemini API error HTTP {resp.status_code}: {body_text}")

            print(f"  [HTTP {resp.status_code}] {body_text}")
            time.sleep(min(30, 5 * attempt))

        return {}

    @staticmethod
    def _parse_response(body: dict[str, Any], items: list[tuple[int, str, str]]) -> dict[int, dict[str, Any]]:
        candidates = body.get("candidates") or []
        if not candidates:
            return {}
        parts = candidates[0].get("content", {}).get("parts") or []
        raw_text = "".join(p.get("text", "") for p in parts).strip()
        if not raw_text:
            return {}

        raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
        raw_text = re.sub(r"\s*```$", "", raw_text).strip()

        parsed: Any = None
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            start = raw_text.find("[")
            end = raw_text.rfind("]")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(raw_text[start : end + 1])
                except json.JSONDecodeError:
                    return {}
            else:
                return {}

        if isinstance(parsed, dict):
            parsed = [parsed]
        if not isinstance(parsed, list):
            return {}

        valid_ids = {i[0]: i[1] for i in items}
        results: dict[int, dict[str, Any]] = {}

        for idx, obj in enumerate(parsed):
            if not isinstance(obj, dict):
                continue
            item_id = obj.get("id")
            if isinstance(item_id, str) and item_id.isdigit():
                item_id = int(item_id)
            if item_id not in valid_ids:
                if item_id is None and len(parsed) == len(items) and idx in valid_ids:
                    item_id = idx
                else:
                    continue

            obj.pop("id", None)
            obj["suggested_filename"] = sanitize_slug(
                str(obj.get("suggested_filename", "")), fallback=sanitize_slug(valid_ids[item_id])
            )

            cat = str(obj.get("category", "#art")).strip()
            if cat not in CATEGORIES:
                matched = next(
                    (c for c in CATEGORIES if c.lower() in cat.lower() or c.lstrip("#").lower() in cat.lower()),
                    None,
                )
                cat = matched if matched else ("#art" if "#art" in CATEGORIES else CATEGORIES[0])
            obj["category"] = cat

            if not isinstance(obj.get("tags"), list):
                obj["tags"] = []

            results[item_id] = obj

        return results


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def collect_images(source_dir: Path) -> list[Path]:
    if not source_dir.exists():
        raise FileNotFoundError(f"SOURCE_DIR does not exist: {source_dir}")
    return [
        p
        for p in sorted(source_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    ]


def run_pipeline(args: argparse.Namespace) -> None:
    source_dir = resolve_source_dir(args.source)
    images_per_request = args.batch_size or env_int("IMAGES_PER_REQUEST", 12)
    rpm = env_float("REQUESTS_PER_MINUTE", 10.0)
    timeout = env_int("REQUEST_TIMEOUT", 150)
    model = args.model or os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip()
    analysis_max_px = env_int("ANALYSIS_MAX_PX", 640)
    analysis_quality = env_int("ANALYSIS_JPEG_QUALITY", 78)
    main_format = os.getenv("MAIN_FORMAT", "webp").strip().lower()
    main_max_px = env_int("MAIN_MAX_PX", 3840)
    main_webp_quality = env_int("MAIN_WEBP_QUALITY", 85)
    convert_large_png_mb = env_float("MAIN_CONVERT_LARGE_PNG_MB", 1.0)
    main_jpeg_quality = env_int("MAIN_JPEG_QUALITY", 92)
    max_size_mb = env_float("MAX_SIZE_MB", 20.0)
    cache_max_px = env_int("CACHE_MAX_PX", 1920)
    cache_webp_quality = env_int("CACHE_WEBP_QUALITY", 35)
    workers = max(1, env_int("IMAGE_WORKERS", 6))

    conn = init_db()

    if args.sync_from_index:
        seeded = seed_db_from_index(conn)
        if seeded:
            print(f"Seeded {seeded} existing entries from {INDEX_FILE.name}.")

    if args.delete_source and source_dir.resolve() != NEW_DIR.resolve():
        raise RuntimeError(
            f"--delete-source is restricted to {NEW_DIR} for safety (got {source_dir})."
        )

    if args.rebuild_index:
        count = rebuild_index(conn)
        print(f"Rebuilt {INDEX_FILE} with {count} entries.")
        return

    keys = get_api_keys()
    if not keys:
        print("ERROR: No valid Gemini API key found in .env.")
        sys.exit(1)

    MAIN_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    NEW_DIR.mkdir(parents=True, exist_ok=True)

    done_paths, done_hashes, used_names = get_processed_maps(conn)
    all_images = collect_images(source_dir)

    # Fast resume: skip already-processed paths BEFORE hashing
    unprocessed_paths = [p for p in all_images if str(p) not in done_paths]

    # Parallel SHA-256 deduplication for remaining files
    pending: list[tuple[Path, str]] = []
    skipped_dups = 0
    if unprocessed_paths:
        print(f"Hashing {len(unprocessed_paths)} pending files ({workers} threads)...")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            digests = list(ex.map(file_sha256, unprocessed_paths))
        for p, digest in zip(unprocessed_paths, digests):
            if digest in done_hashes:
                skipped_dups += 1
                continue
            done_hashes.add(digest)
            pending.append((p, digest))

    if args.limit and args.limit > 0:
        pending = pending[: args.limit]

    est_reqs = math.ceil(len(pending) / max(1, images_per_request)) if pending else 0
    print("=" * 68)
    print(f"Source dir         : {source_dir} (read-only)")
    print(f"Main output preset : {main_format.upper()} q{main_webp_quality if main_format == 'webp' else main_jpeg_quality}, max {main_max_px}px")
    print(f"Model              : {model} | API keys: {len(keys)} | workers: {workers}")
    print(f"Already indexed    : {len(done_paths)} | Duplicates skipped: {skipped_dups}")
    print(f"Pending this run   : {len(pending)} ({est_reqs} batched API calls @ {images_per_request}/req, {rpm:g} RPM)")
    print("=" * 68)

    if not pending:
        count = rebuild_index(conn)
        print(f"Nothing new to process! index.json has {count} entries.")
        return

    client = GeminiClient(keys=keys, model=model, rpm=rpm, timeout=timeout)
    succeeded = 0
    failed = 0
    started = time.monotonic()

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start_idx in range(0, len(pending), images_per_request):
                chunk = pending[start_idx : start_idx + images_per_request]
                batch_no = (start_idx // images_per_request) + 1
                total_batches = math.ceil(len(pending) / images_per_request)

                # Parallel thumbnail prep for Gemini
                prep_futs = {
                    pool.submit(prepare_analysis_jpeg_b64, path, analysis_max_px, analysis_quality): (lid, path, digest)
                    for lid, (path, digest) in enumerate(chunk)
                }
                prepared_map: dict[int, tuple[str, str]] = {}
                valid_chunk: dict[int, tuple[Path, str]] = {}
                for fut in as_completed(prep_futs):
                    lid, path, digest = prep_futs[fut]
                    try:
                        b64 = fut.result()
                        prepared_map[lid] = (path.stem, b64)
                        valid_chunk[lid] = (path, digest)
                    except Exception as exc:
                        print(f"  [Skip Unreadable] {path.name}: {exc}")
                        failed += 1

                if not prepared_map:
                    continue

                prepared = [(lid, prepared_map[lid][0], prepared_map[lid][1]) for lid in sorted(prepared_map)]
                print(f"\n[Batch {batch_no}/{total_batches}] Analyzing {len(prepared)} images...")
                results = client.analyze_batch(prepared)

                # Retry any missing image individually (max 1 extra call per miss)
                missing_ids = [lid for lid in sorted(valid_chunk) if lid not in results]
                if missing_ids:
                    print(f"  [Retry] {len(missing_ids)} missing item(s) — retrying individually...")
                    for lid in missing_ids:
                        single_item = (lid, prepared_map[lid][0], prepared_map[lid][1])
                        single = client.analyze_batch([single_item])
                        if lid in single:
                            results[lid] = single[lid]

                # Reserve unique names sequentially, then encode main/ + cache/ in parallel
                write_jobs: list[tuple[Path, str, str, dict[str, Any]]] = []
                for lid in sorted(valid_chunk):
                    path, digest = valid_chunk[lid]
                    analysis = results.get(lid)
                    if not analysis:
                        print(f"  [Deferred] {path.name} (no valid AI JSON — will retry on next run)")
                        failed += 1
                        continue
                    base_candidate = path.stem if args.no_rename else analysis.get("suggested_filename", path.stem)
                    final_name = reserve_unique_name(base_candidate, used_names)
                    analysis["suggested_filename"] = final_name
                    meta_hit = detect_ai_metadata(path)
                    apply_ai_tag(analysis, meta_hit)
                    write_jobs.append((path, digest, final_name, analysis))

                def _encode(job: tuple[Path, str, str, dict[str, Any]]):
                    path, digest, final_name, analysis = job
                    meta = write_main_and_cache(
                        source_path=path,
                        base_name=final_name,
                        main_format=main_format,
                        main_max_px=main_max_px,
                        main_webp_quality=main_webp_quality,
                        convert_large_png_mb=convert_large_png_mb,
                        main_jpeg_quality=main_jpeg_quality,
                        max_size_mb=max_size_mb,
                        cache_max_px=cache_max_px,
                        cache_webp_quality=cache_webp_quality,
                    )
                    return path, digest, final_name, analysis, meta

                enc_futs = {pool.submit(_encode, job): job for job in write_jobs}
                for fut in as_completed(enc_futs):
                    job = enc_futs[fut]
                    try:
                        path, digest, final_name, analysis, (main_fn, cache_fn, w, h, res, orient) = fut.result()
                    except Exception as exc:
                        print(f"  [Write Error] {job[0].name}: {exc}")
                        failed += 1
                        continue

                    ts = get_file_timestamp(path)
                    cat = analysis.get("category", "#art")
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO wallpapers (
                            source_path, sha256, file_name, file_main_name, file_cache_name,
                            width, height, resolution, orientation, timestamp,
                            category, analysis_json, status, processed_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'done', ?)
                        """,
                        (
                            str(path),
                            digest,
                            final_name,
                            main_fn,
                            cache_fn,
                            w,
                            h,
                            res,
                            orient,
                            ts,
                            cat,
                            json.dumps(analysis, ensure_ascii=False),
                            datetime.now(timezone.utc).isoformat(),
                        ),
                    )
                    succeeded += 1
                    ai_tags = analysis.get("tags") or []
                    ai_note = f" [{ai_tags[0]}:{analysis.get('ai_source', 'vision')}]" if ai_tags and ai_tags[0] in (AI_TAG_GEN, AI_TAG_SUS) else ""
                    print(f"  + {final_name} ({cat}, {w}x{h} {res} {orient}){ai_note} <- {path.name}")

                    if args.delete_source:
                        try:
                            path.unlink()
                        except OSError as exc:
                            print(f"  [Warn] Could not remove processed upload {path.name}: {exc}")

                conn.commit()
                total_indexed = rebuild_index(conn)
                elapsed_m = (time.monotonic() - started) / 60.0
                print(
                    f"  Saved batch {batch_no}/{total_batches} | "
                    f"index.json={total_indexed} | ok={succeeded}, deferred={failed} | "
                    f"api_calls={client.total_requests} | {elapsed_m:.1f}m elapsed"
                )

    except KeyboardInterrupt:
        print("\nInterrupted by user — saving progress...")
    except QuotaExhaustedError as exc:
        print(f"\n{exc}")
    finally:
        conn.commit()
        total_indexed = rebuild_index(conn)
        conn.close()
        print(f"\nDone. index.json updated ({total_indexed} total entries). Run `python main.py` again anytime to resume.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="WallwidgyCustomPC wallpaper indexer")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild index.json from processed_files.db")
    parser.add_argument("--limit", type=int, default=0, help="Process at most N pending images")
    parser.add_argument("--batch-size", type=int, default=0, help="Override IMAGES_PER_REQUEST")
    parser.add_argument("--model", type=str, default=None, help="Override GEMINI_MODEL")
    parser.add_argument("--source", type=str, default=None, help="Override SOURCE_DIR")
    parser.add_argument("--no-rename", action="store_true", help="Keep sanitized original filenames")
    parser.add_argument("--sync-from-index", action="store_true", help="Seed SQLite from existing index.json")
    parser.add_argument("--delete-source", action="store_true", help="Remove processed uploads from new/")
    return parser


if __name__ == "__main__":
    run_pipeline(build_parser().parse_args())
