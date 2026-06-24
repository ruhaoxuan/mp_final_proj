from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parent))

from common import (
    extract_effect_markers,
    read_text,
    resolve_task_dir,
    sound_asset_map,
    summarize_sound_library,
    write_json,
)
from llm_client import chat_completion, extract_json_object, have_api_key, messages
from prompts import (
    DIRECT_EFFECT_JSON_SYSTEM_PROMPT,
    SEMANTIC_EFFECT_JSON_SYSTEM_PROMPT,
    build_effect_json_user_prompt,
)


POSITION_TO_AZIMUTH = {
    "front": 0,
    "front_right": 45,
    "right": 90,
    "back_right": 135,
    "back": 180,
    "back_left": 225,
    "left": 270,
    "front_left": 315,
    "around": 0,
    "above": 0,
    "below": 0,
    "unknown": 0,
}

DISTANCE_TO_CM = {
    "near": 50,
    "medium": 80,
    "far": 130,
    "around": 100,
    "unknown": 80,
}

ELEVATION_TO_DEG = {
    "below": -30,
    "ear_level": 0,
    "above": 45,
    "unknown": 0,
}

CATEGORY_MIX_DEFAULTS = {
    "door": {"role": "foreground", "duration": "short", "intensity": "medium", "seconds": 1.2},
    "object": {"role": "foreground", "duration": "short", "intensity": "medium", "seconds": 1.0},
    "footstep": {"role": "transition", "duration": "medium", "intensity": "medium", "seconds": 2.0},
    "animal": {"role": "transition", "duration": "medium", "intensity": "medium", "seconds": 2.8},
    "vehicle": {"role": "transition", "duration": "long", "intensity": "medium", "seconds": 3.5},
    "thunder": {"role": "impact", "duration": "long", "intensity": "high", "seconds": 4.5},
    "rain": {"role": "background", "duration": "ambient", "intensity": "low", "seconds": 8.0},
    "wind": {"role": "background", "duration": "long", "intensity": "low", "seconds": 6.0},
    "ambient": {"role": "background", "duration": "ambient", "intensity": "low", "seconds": 8.0},
    "water": {"role": "background", "duration": "long", "intensity": "low", "seconds": 6.0},
    "other": {"role": "foreground", "duration": "medium", "intensity": "medium", "seconds": 2.0},
}

INTENSITY_GAIN_DB = {
    "low": -18.0,
    "medium": -12.0,
    "high": -8.0,
}

ROLE_DUCK_DB = {
    "background": 0.0,
    "transition": -1.5,
    "foreground": -2.0,
    "impact": -3.0,
}


def infer_category(text: str) -> str:
    rules = [
        ("rain", ["雨", "滴答", "暴雨"]),
        ("footstep", ["脚步", "步声", "走来", "跑"]),
        ("door", ["门", "开合", "敲门"]),
        ("vehicle", ["车", "引擎", "驶过"]),
        ("animal", ["马", "蹄", "蜂", "鸟", "狗", "猫"]),
        ("wind", ["风", "掠过"]),
        ("thunder", ["雷"]),
        ("water", ["水", "溪", "河", "浪"]),
        ("object", ["玻璃", "金属", "钥匙", "铃"]),
        ("ambient", ["环境", "氛围", "四周"]),
    ]
    for category, keywords in rules:
        if any(keyword in text for keyword in keywords):
            return category
    return "other"


def infer_spatial(text: str) -> Dict[str, Any]:
    az = 0
    if "右" in text:
        az = 90
    if "后" in text or "身后" in text:
        az = 180
    if "左" in text:
        az = 270
    if "前" in text:
        az = 0 if "左" not in text and "右" not in text else az

    dist = 80
    if "远" in text:
        dist = 130
    if "近" in text or "身边" in text:
        dist = 50
    if "四周" in text or "包围" in text:
        dist = 100

    if "从左到右" in text or ("左" in text and "右" in text and "掠过" in text):
        return {
            "mode": "dynamic",
            "azimuth_deg": 0,
            "elevation_deg": 0,
            "distance_cm": dist,
            "start": {"azimuth_deg": 270, "elevation_deg": 0, "distance_cm": dist},
            "end": {"azimuth_deg": 90, "elevation_deg": 0, "distance_cm": dist},
            "steps": 32,
        }
    if "靠近" in text:
        return {
            "mode": "dynamic",
            "azimuth_deg": az,
            "elevation_deg": 0,
            "distance_cm": 80,
            "start": {"azimuth_deg": az, "elevation_deg": 0, "distance_cm": 140},
            "end": {"azimuth_deg": az, "elevation_deg": 0, "distance_cm": 50},
            "steps": 32,
        }
    if "远去" in text or "离开" in text:
        return {
            "mode": "dynamic",
            "azimuth_deg": az,
            "elevation_deg": 0,
            "distance_cm": 90,
            "start": {"azimuth_deg": az, "elevation_deg": 0, "distance_cm": 50},
            "end": {"azimuth_deg": az, "elevation_deg": 0, "distance_cm": 150},
            "steps": 32,
        }
    return {
        "mode": "static",
        "azimuth_deg": az,
        "elevation_deg": 0,
        "distance_cm": dist,
        "start": None,
        "end": None,
        "steps": 1,
    }


def normalize_label(value: Any, allowed: set[str], fallback: str) -> str:
    label = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    return label if label in allowed else fallback


def semantic_spatial_to_numeric(semantic: Dict[str, Any]) -> Dict[str, Any]:
    position = normalize_label(semantic.get("position"), set(POSITION_TO_AZIMUTH), "unknown")
    distance = normalize_label(semantic.get("distance"), set(DISTANCE_TO_CM), "unknown")
    elevation = normalize_label(semantic.get("elevation"), set(ELEVATION_TO_DEG), "ear_level")
    movement = normalize_label(
        semantic.get("movement"),
        {
            "static",
            "left_to_right",
            "right_to_left",
            "front_to_back",
            "back_to_front",
            "approaching",
            "receding",
            "circling",
            "unknown",
        },
        "static",
    )

    az = POSITION_TO_AZIMUTH[position]
    el = ELEVATION_TO_DEG[elevation]
    dist = 100 if position == "around" else DISTANCE_TO_CM[distance]

    spatial = {
        "mode": "static",
        "azimuth_deg": az,
        "elevation_deg": el,
        "distance_cm": dist,
        "start": None,
        "end": None,
        "steps": 1,
        "source": "llm_semantic_rule_mapping",
    }

    def point(azimuth: int, distance_cm: int = dist) -> Dict[str, int]:
        return {"azimuth_deg": azimuth, "elevation_deg": el, "distance_cm": distance_cm}

    if position == "around" or movement == "circling":
        spatial.update(
            {
                "mode": "dynamic",
                "azimuth_deg": 0,
                "distance_cm": 100,
                "start": point(270, 100),
                "end": point(90, 100),
                "steps": 48,
            }
        )
    elif movement == "left_to_right":
        spatial.update({"mode": "dynamic", "start": point(270), "end": point(90), "steps": 32})
    elif movement == "right_to_left":
        spatial.update({"mode": "dynamic", "start": point(90), "end": point(270), "steps": 32})
    elif movement == "front_to_back":
        spatial.update({"mode": "dynamic", "start": point(0), "end": point(180), "steps": 32})
    elif movement == "back_to_front":
        spatial.update({"mode": "dynamic", "start": point(180), "end": point(0), "steps": 32})
    elif movement == "approaching":
        spatial.update({"mode": "dynamic", "start": point(az, 140), "end": point(az, 50), "steps": 32})
    elif movement == "receding":
        spatial.update({"mode": "dynamic", "start": point(az, 50), "end": point(az, 150), "steps": 32})

    return spatial


def dynamic_movement_bonus(spatial_semantic: Optional[Dict[str, Any]], spatial: Optional[Dict[str, Any]]) -> float:
    movement = ""
    if spatial_semantic:
        movement = normalize_label(
            spatial_semantic.get("movement"),
            {
                "static",
                "left_to_right",
                "right_to_left",
                "front_to_back",
                "back_to_front",
                "approaching",
                "receding",
                "circling",
                "unknown",
            },
            "static",
        )
    if movement in {"left_to_right", "right_to_left", "front_to_back", "back_to_front", "approaching", "receding"}:
        return 0.8
    if movement == "circling":
        return 1.5
    if spatial and spatial.get("mode") == "dynamic":
        return 0.8
    return 0.0


def infer_mix_semantic(category: str, spatial_semantic: Optional[Dict[str, Any]]) -> Dict[str, str]:
    defaults = CATEGORY_MIX_DEFAULTS.get(category, CATEGORY_MIX_DEFAULTS["other"])
    semantic = {
        "role": defaults["role"],
        "duration": defaults["duration"],
        "intensity": defaults["intensity"],
        "timing": "during",
    }
    if spatial_semantic and spatial_semantic.get("continuity") == "continuous":
        semantic["duration"] = "ambient"
        if semantic["role"] != "impact":
            semantic["role"] = "background"
            semantic["intensity"] = "low"
    return semantic


def mix_semantic_to_params(
    category: str,
    mix_semantic: Dict[str, Any],
    spatial_semantic: Optional[Dict[str, Any]],
    spatial: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    defaults = CATEGORY_MIX_DEFAULTS.get(category, CATEGORY_MIX_DEFAULTS["other"])
    role = normalize_label(
        mix_semantic.get("role"),
        {"foreground", "background", "transition", "impact"},
        defaults["role"],
    )
    intensity = normalize_label(mix_semantic.get("intensity"), {"low", "medium", "high"}, defaults["intensity"])
    duration = normalize_label(
        mix_semantic.get("duration"),
        {"short", "medium", "long", "ambient"},
        defaults["duration"],
    )
    seconds_by_duration = {
        "short": min(defaults["seconds"], 1.5),
        "medium": defaults["seconds"],
        "long": max(defaults["seconds"], 3.5),
        "ambient": max(defaults["seconds"], 6.0),
    }
    target_seconds = seconds_by_duration[duration] + dynamic_movement_bonus(spatial_semantic, spatial)
    if role == "background":
        fade_in_ms, fade_out_ms = 300, 600
    elif role == "impact":
        fade_in_ms, fade_out_ms = 30, 500
    else:
        fade_in_ms, fade_out_ms = 80, 350
    return {
        "gain_db": INTENSITY_GAIN_DB[intensity],
        "target_duration_sec": round(float(target_seconds), 2),
        "max_duration_sec": round(float(target_seconds), 2),
        "fade_in_ms": fade_in_ms,
        "fade_out_ms": fade_out_ms,
        "overlay": True,
        "duck_narration_db": ROLE_DUCK_DB[role],
    }


def apply_mix_defaults(data: Dict[str, Any]) -> Dict[str, Any]:
    category = data.get("category", "other")
    spatial_semantic = data.get("spatial_semantic")
    mix_semantic = data.get("mix_semantic") or infer_mix_semantic(category, spatial_semantic)
    data["mix_semantic"] = mix_semantic
    data["mix"] = mix_semantic_to_params(category, mix_semantic, spatial_semantic, data.get("spatial"))
    data["mix_generation"] = "rule_base_from_category_and_semantics"
    return data


def apply_defaults(data: Dict[str, Any], marker, assets_by_id: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data.setdefault("effect_id", marker.effect_id)
    data.setdefault("description", marker.description)
    data.setdefault("category", infer_category(marker.description))
    data.setdefault("source_query", marker.description)
    if marker.asset_id:
        data["asset_id"] = marker.asset_id
        asset = (assets_by_id or {}).get(marker.asset_id)
        if asset:
            data["source_path"] = str(asset.path)
            data["source_asset"] = {
                "asset_id": asset.asset_id,
                "display_name": asset.display_name,
                "tags": asset.tags,
            }
            if data.get("source_query") == marker.description:
                data["source_query"] = " ".join([marker.description, asset.display_name, *asset.tags[:8]]).strip()
    data.setdefault(
        "placement",
        {
            "context_before": marker.context_before,
            "context_after": marker.context_after,
            "offset_sec": 0.0,
        },
    )
    data.setdefault(
        "mix",
        {
            "target_duration_sec": 2.0,
            "max_duration_sec": 2.0,
            "gain_db": -12.0,
            "fade_in_ms": 20,
            "fade_out_ms": 80,
            "overlay": True,
            "duck_narration_db": -1.5,
        },
    )
    return apply_mix_defaults(data)


def semantic_effect_json(raw_data: Dict[str, Any], marker, assets_by_id: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = apply_defaults(raw_data, marker, assets_by_id)
    semantic = data.get("spatial_semantic") or {
        "position": "unknown",
        "distance": "unknown",
        "elevation": "ear_level",
        "movement": "static",
        "continuity": "one_shot",
    }
    data["spatial_semantic"] = semantic
    data["spatial"] = semantic_spatial_to_numeric(semantic)
    data["spatial_generation"] = "llm_semantic_then_rule_mapping"
    return apply_mix_defaults(data)


def mock_effect_json(effect_id: str, description: str, context_before: str, context_after: str) -> Dict[str, Any]:
    data = {
        "effect_id": effect_id,
        "description": description,
        "category": infer_category(description),
        "source_query": description,
        "placement": {
            "context_before": context_before,
            "context_after": context_after,
            "offset_sec": 0.0,
        },
        "spatial": infer_spatial(description),
        "spatial_generation": "offline_rule_mock",
        "notes": "offline heuristic draft; adjust after listening",
    }
    return apply_mix_defaults(data)


def generate_effect_jsons(
    task_dir: Path,
    use_mock: bool = False,
    sound_library: Optional[Path] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    spatial_strategy: str = "semantic",
) -> Path:
    expand_text = read_text(task_dir / "expand.txt")
    markers = extract_effect_markers(expand_text)
    json_dir = task_dir / "jsons"
    json_dir.mkdir(parents=True, exist_ok=True)
    library_summary = summarize_sound_library(sound_library)
    assets_by_id = sound_asset_map(sound_library)

    for old_json in json_dir.glob("effect_*.json"):
        old_json.unlink()

    for marker in markers:
        if use_mock or not have_api_key():
            data = mock_effect_json(
                marker.effect_id,
                marker.description,
                marker.context_before,
                marker.context_after,
            )
        else:
            prompt = build_effect_json_user_prompt(
                marker.effect_id,
                marker.description,
                marker.context_before,
                marker.context_after,
                library_summary,
            )
            system_prompt = (
                DIRECT_EFFECT_JSON_SYSTEM_PROMPT
                if spatial_strategy == "direct"
                else SEMANTIC_EFFECT_JSON_SYSTEM_PROMPT
            )
            raw = chat_completion(
                messages(system_prompt, prompt),
                model=model,
                base_url=base_url,
                temperature=0.2,
            )
            data = extract_json_object(raw)
            if spatial_strategy == "direct":
                data = apply_defaults(data, marker, assets_by_id)
                data["spatial_generation"] = "llm_direct_numeric"
            else:
                data = semantic_effect_json(data, marker, assets_by_id)
        if use_mock or not have_api_key():
            data = apply_defaults(data, marker, assets_by_id)
        write_json(json_dir / f"{marker.effect_id}.json", data)
    return json_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1b: extract 【】 markers and write one JSON per sound effect.")
    parser.add_argument("--task", required=True, help="Task name or task directory.")
    parser.add_argument("--mock", action="store_true", help="Use offline heuristics instead of an LLM.")
    parser.add_argument("--sound-library", type=Path, help="Optional sound library directory.")
    parser.add_argument("--model", help="LLM model name.")
    parser.add_argument("--base-url", help="OpenAI-compatible base URL.")
    parser.add_argument(
        "--spatial-strategy",
        choices=["semantic", "direct"],
        default="semantic",
        help="LLM spatial mode: semantic labels plus rule mapping, or direct numeric coordinates.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    json_dir = generate_effect_jsons(
        resolve_task_dir(args.task),
        args.mock,
        args.sound_library,
        args.model,
        args.base_url,
        args.spatial_strategy,
    )
    print(f"wrote JSON files under {json_dir}")


if __name__ == "__main__":
    main()
