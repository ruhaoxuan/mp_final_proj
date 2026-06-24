from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Optional

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parent))

from common import (
    ANNOTATION_RE,
    build_sound_asset_index,
    ensure_dir,
    parse_sfx_marker,
    read_text,
    resolve_task_dir,
    sound_assets_to_json,
    summarize_sound_assets,
    summarize_sound_library,
    write_text,
)
from llm_client import chat_completion, have_api_key, messages
from prompts import ANNOTATION_SYSTEM_PROMPT, build_annotation_user_prompt


KEYWORD_EFFECTS = [
    ("雷", "远处雷声在前方滚动", ["thunder", "雷"]),
    ("雨", "细密雨声从四周包围", ["rain", "雨"]),
    ("风", "冷风从左侧掠过", ["wind", "风"]),
    ("门", "木门在右前方开合", ["door", "creak", "门"]),
    ("脚步", "脚步声从身后靠近", ["footstep", "steps", "脚步"]),
    ("马", "马蹄声从左到右掠过", ["horse", "马", "奔马"]),
    ("蜂", "嗡鸣声在右侧盘旋", ["bee", "buzz", "蜂"]),
    ("鸟", "鸟鸣声在远处回荡", ["bird", "chirp", "鸟"]),
    ("车", "车辆声从左侧驶过", ["vehicle", "car", "车"]),
    ("水", "水流声在前方持续", ["water", "flowing", "水"]),
]


def score_asset(asset, query_tokens: list[str]) -> int:
    haystack = " ".join([asset.asset_id, asset.display_name, *asset.tags]).lower()
    score = 0
    for token in query_tokens:
        token = token.lower()
        if token and token in haystack:
            score += 1
    return score


def best_asset_id(assets, query_tokens: list[str]) -> Optional[str]:
    if not assets:
        return None
    best = max(assets, key=lambda asset: score_asset(asset, query_tokens))
    return best.asset_id if score_asset(best, query_tokens) > 0 else None


def marker_for_effect(effect: str, query_tokens: list[str], marker_policy: str, assets) -> Optional[str]:
    if marker_policy == "open":
        return f"【{effect}】"
    asset_id = best_asset_id(assets, query_tokens)
    if asset_id:
        return f"【SFX:{asset_id} {effect}】"
    if marker_policy == "hybrid":
        return f"【MISSING:unknown {effect}】"
    return None


def mock_annotate_story(story: str, marker_policy: str = "open", assets=None) -> str:
    assets = assets or []
    paragraphs = story.splitlines(keepends=True)
    output = []
    used = set()
    for paragraph in paragraphs:
        new_paragraph = paragraph
        for keyword, effect, query_tokens in KEYWORD_EFFECTS:
            if keyword in new_paragraph and effect not in used and "【" not in new_paragraph:
                pos = new_paragraph.find(keyword)
                insert_at = pos + len(keyword)
                marker = marker_for_effect(effect, query_tokens, marker_policy, assets)
                if marker:
                    new_paragraph = new_paragraph[:insert_at] + marker + new_paragraph[insert_at:]
                    used.add(effect)
                break
        output.append(new_paragraph)
    annotated = "".join(output)
    if marker_policy == "open" and "【" not in annotated and story.strip():
        annotated = story.rstrip() + "【轻微环境声在前方铺底】\n"
    return annotated


def missing_category_and_description(raw: str) -> tuple[str, str]:
    text = raw.strip()
    match = re.match(r"^MISSING\s*:\s*([A-Za-z0-9_\-.\u4e00-\u9fff]+)\s*(.*)$", text, flags=re.IGNORECASE)
    if not match:
        return "unknown", text
    return match.group(1).strip() or "unknown", match.group(2).strip()


def filter_constrained_annotations(
    annotated: str,
    marker_policy: str,
    valid_asset_ids: set[str],
) -> tuple[str, list[dict]]:
    if marker_policy == "open":
        return annotated, []

    missing: list[dict] = []

    def replace(match: re.Match) -> str:
        raw = match.group(1).strip()
        if raw.upper().startswith("MISSING"):
            category, description = missing_category_and_description(raw)
            missing.append(
                {
                    "description": description,
                    "suggested_category": category,
                    "reason": "LLM judged the sound useful, but no matching local asset was available.",
                }
            )
            return ""

        asset_id, description = parse_sfx_marker(raw)
        if asset_id and asset_id in valid_asset_ids:
            return f"【SFX:{asset_id} {description}】"

        missing.append(
            {
                "description": description,
                "suggested_category": "unknown",
                "reason": "Removed because marker_policy requires a valid SFX asset_id from available_assets.json.",
                "raw_marker": raw,
            }
        )
        return ""

    return ANNOTATION_RE.sub(replace, annotated), missing


def preprocess_story(
    task_dir: Path,
    use_mock: bool = False,
    sound_library: Optional[Path] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    marker_policy: str = "open",
) -> Path:
    origin_path = task_dir / "origin.txt"
    expand_path = task_dir / "expand.txt"
    story = read_text(origin_path)
    library_summary = summarize_sound_library(sound_library)
    assets = build_sound_asset_index(sound_library)
    asset_summary = summarize_sound_assets(sound_library)
    valid_asset_ids = {asset.asset_id for asset in assets}

    (task_dir / "available_assets.json").write_text(
        json.dumps(sound_assets_to_json(assets), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if use_mock or not have_api_key():
        annotated = mock_annotate_story(story, marker_policy, assets)
    else:
        user_prompt = build_annotation_user_prompt(story, library_summary, marker_policy, asset_summary)
        annotated = chat_completion(
            messages(ANNOTATION_SYSTEM_PROMPT, user_prompt),
            model=model,
            base_url=base_url,
        )

    filtered, missing = filter_constrained_annotations(annotated, marker_policy, valid_asset_ids)
    if filtered != annotated:
        write_text(task_dir / "expand_raw.txt", annotated.strip() + "\n")
    (task_dir / "missing_effects.json").write_text(
        json.dumps(missing, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    annotated = filtered

    write_text(expand_path, annotated.strip() + "\n")
    return expand_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1: story -> expand.txt with 【sound effect】 markers.")
    parser.add_argument("--task", required=True, help="Task name under final_proj/tasks or an existing task directory.")
    parser.add_argument("--input", help="Optional story text file. When provided, it is copied to origin.txt.")
    parser.add_argument("--mock", action="store_true", help="Use offline keyword annotation instead of an LLM.")
    parser.add_argument("--sound-library", type=Path, help="Optional sound library directory.")
    parser.add_argument("--model", help="LLM model name. Defaults to DEEPSEEK_MODEL or deepseek-chat.")
    parser.add_argument("--base-url", help="OpenAI-compatible base URL. Defaults to DEEPSEEK_API_BASE.")
    parser.add_argument(
        "--marker-policy",
        choices=["open", "constrained", "hybrid"],
        default="open",
        help="open allows free markers; constrained/hybrid only keep markers tied to available SFX asset ids.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    task_dir = resolve_task_dir(args.task)
    ensure_dir(task_dir)
    ensure_dir(task_dir / "jsons")
    ensure_dir(task_dir / "sounds")
    if args.input:
        write_text(task_dir / "origin.txt", read_text(Path(args.input)))
    expand_path = preprocess_story(task_dir, args.mock, args.sound_library, args.model, args.base_url, args.marker_policy)
    print(f"wrote {expand_path}")


if __name__ == "__main__":
    main()
