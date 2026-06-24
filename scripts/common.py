from __future__ import annotations

import json
import re
import shutil
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MP_ROOT = PROJECT_ROOT.parent
TASKS_DIR = PROJECT_ROOT / "tasks"
DEFAULT_SOUND_LIBRARY = PROJECT_ROOT / "sound_library"
EXP2_DIR = MP_ROOT / "exp2"
DEFAULT_HRTF_DIR = EXP2_DIR / "PKU-IOA HRTF database"

ANNOTATION_RE = re.compile(r"【([^】]+)】")
AUDIO_SUFFIXES = {".wav", ".flac", ".aiff", ".aif", ".ogg", ".mp3"}


@dataclass(frozen=True)
class EffectMarker:
    effect_id: str
    index: int
    description: str
    start: int
    end: int
    context_before: str
    context_after: str
    asset_id: Optional[str] = None
    raw_description: str = ""


@dataclass(frozen=True)
class SoundAsset:
    asset_id: str
    path: Path
    display_name: str
    tags: List[str]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, data: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def slugify(value: str, fallback: str = "task") -> str:
    normalized = unicodedata.normalize("NFKC", value).strip().lower()
    normalized = re.sub(r"\s+", "_", normalized)
    normalized = re.sub(r"[^\w\u4e00-\u9fff-]+", "", normalized)
    normalized = normalized.strip("_-")
    return normalized or fallback


def resolve_task_dir(task: str | Path) -> Path:
    task_path = Path(task)
    if (
        task_path.is_absolute()
        or task_path.parent != Path(".")
        or task_path.parts[:1] in ((".",), ("..",))
        or task_path.exists()
    ):
        return task_path.resolve()
    return (TASKS_DIR / task_path).resolve()


def init_task(task_name: str, origin_text: Optional[str] = None, overwrite_origin: bool = False) -> Path:
    task_dir = ensure_dir(TASKS_DIR / slugify(task_name))
    ensure_dir(task_dir / "jsons")
    ensure_dir(task_dir / "sounds")
    if origin_text is not None:
        origin_path = task_dir / "origin.txt"
        if overwrite_origin or not origin_path.exists():
            write_text(origin_path, origin_text)
    return task_dir


def parse_sfx_marker(raw: str) -> tuple[Optional[str], str]:
    text = raw.strip()
    match = re.match(r"^SFX\s*:\s*([A-Za-z0-9_\-.\u4e00-\u9fff]+)\s*(.*)$", text, flags=re.IGNORECASE)
    if not match:
        return None, text
    asset_id = match.group(1).strip()
    description = match.group(2).strip() or asset_id
    return asset_id, description


def extract_effect_markers(text: str, context_chars: int = 80) -> List[EffectMarker]:
    markers: List[EffectMarker] = []
    for idx, match in enumerate(ANNOTATION_RE.finditer(text), start=1):
        start, end = match.span()
        raw_description = match.group(1).strip()
        asset_id, description = parse_sfx_marker(raw_description)
        markers.append(
            EffectMarker(
                effect_id=f"effect_{idx:03d}",
                index=idx,
                description=description,
                start=start,
                end=end,
                context_before=text[max(0, start - context_chars) : start].strip(),
                context_after=text[end : end + context_chars].strip(),
                asset_id=asset_id,
                raw_description=raw_description,
            )
        )
    return markers


def split_annotated_text(text: str) -> List[Dict[str, Any]]:
    parts: List[Dict[str, Any]] = []
    cursor = 0
    effect_index = 1
    for match in ANNOTATION_RE.finditer(text):
        if match.start() > cursor:
            parts.append({"type": "narration", "text": text[cursor : match.start()]})
        asset_id, description = parse_sfx_marker(match.group(1).strip())
        parts.append(
            {
                "type": "effect",
                "effect_id": f"effect_{effect_index:03d}",
                "description": description,
                "asset_id": asset_id,
            }
        )
        effect_index += 1
        cursor = match.end()
    if cursor < len(text):
        parts.append({"type": "narration", "text": text[cursor:]})
    return parts


def find_audio_files(paths: Iterable[Path]) -> List[Path]:
    files: List[Path] = []
    for base in paths:
        if not base.exists():
            continue
        if base.is_file() and base.suffix.lower() in AUDIO_SUFFIXES:
            files.append(base)
            continue
        for path in base.rglob("*"):
            if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES:
                files.append(path)
    return sorted(files)


def sound_library_paths(extra: Optional[Path] = None) -> List[Path]:
    paths = []
    if extra is not None:
        paths.append(extra)
    paths.extend([DEFAULT_SOUND_LIBRARY, EXP2_DIR])
    return paths


def asset_tags_from_name(name: str) -> List[str]:
    normalized = unicodedata.normalize("NFKC", name).lower()
    tokens = [token for token in re.split(r"[^0-9a-zA-Z\u4e00-\u9fff]+", normalized) if token]
    tags = []
    skip = {"sound", "sounds", "audio", "effect", "effects", "mp3", "wav"}
    for token in tokens:
        if token.isdigit() or token in skip:
            continue
        if token not in tags:
            tags.append(token)
    return tags


def build_sound_asset_index(extra: Optional[Path] = None) -> List[SoundAsset]:
    assets: List[SoundAsset] = []
    used_ids: Dict[str, int] = {}
    for path in find_audio_files(sound_library_paths(extra)):
        base_id = slugify(path.stem, fallback="asset")
        count = used_ids.get(base_id, 0) + 1
        used_ids[base_id] = count
        asset_id = base_id if count == 1 else f"{base_id}_{count}"
        assets.append(
            SoundAsset(
                asset_id=asset_id,
                path=path.resolve(),
                display_name=path.stem,
                tags=asset_tags_from_name(path.stem),
            )
        )
    return assets


def sound_asset_map(extra: Optional[Path] = None) -> Dict[str, SoundAsset]:
    return {asset.asset_id: asset for asset in build_sound_asset_index(extra)}


def sound_assets_to_json(assets: List[SoundAsset]) -> List[Dict[str, Any]]:
    rows = []
    for asset in assets:
        try:
            rel_path = asset.path.relative_to(PROJECT_ROOT)
        except ValueError:
            rel_path = asset.path
        rows.append(
            {
                "asset_id": asset.asset_id,
                "display_name": asset.display_name,
                "path": str(rel_path),
                "tags": asset.tags,
            }
        )
    return rows


def summarize_sound_assets(extra: Optional[Path] = None, limit: int = 80) -> str:
    assets = build_sound_asset_index(extra)
    if not assets:
        return "当前没有找到本地音效文件；不要插入 SFX 标注。"
    rows = []
    for asset in assets[:limit]:
        try:
            rel = asset.path.relative_to(PROJECT_ROOT)
        except ValueError:
            rel = asset.path
        tags = ", ".join(asset.tags[:8]) or asset.display_name
        rows.append(f"- asset_id={asset.asset_id} | name={asset.display_name} | tags={tags} | path={rel}")
    if len(assets) > limit:
        rows.append(f"- ... 另有 {len(assets) - limit} 个音频素材")
    return "\n".join(rows)


def summarize_sound_library(extra: Optional[Path] = None, limit: int = 40) -> str:
    files = find_audio_files(sound_library_paths(extra))
    if not files:
        return "当前没有找到本地音效文件；可以先生成结构化编排，之后再补素材。"
    rows = []
    for path in files[:limit]:
        try:
            rel = path.relative_to(PROJECT_ROOT)
        except ValueError:
            rel = path
        rows.append(f"- {rel}")
    if len(files) > limit:
        rows.append(f"- ... 另有 {len(files) - limit} 个音频文件")
    return "\n".join(rows)


def load_effect_jsons(json_dir: Path) -> List[Dict[str, Any]]:
    json_paths = sorted(json_dir.glob("effect_*.json"))
    return [read_json(path) for path in json_paths]


def require_audio_deps():
    missing = []
    try:
        import numpy  # noqa: F401
    except ImportError:
        missing.append("numpy")
    try:
        import soundfile  # noqa: F401
    except ImportError:
        missing.append("soundfile")
    try:
        import scipy  # noqa: F401
    except ImportError:
        missing.append("scipy")
    if missing:
        raise RuntimeError(
            "缺少音频依赖："
            + ", ".join(missing)
            + "。请先安装 requirements.txt 中的依赖，例如：pip install -r mp/final_proj/requirements.txt"
        )


def which_tts_command() -> Optional[str]:
    return shutil.which("espeak-ng") or shutil.which("espeak")
