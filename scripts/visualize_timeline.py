from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parent))

from common import read_json, resolve_task_dir


ROLE_COLORS = {
    "foreground": "#d95f02",
    "transition": "#1b9e77",
    "background": "#4c78a8",
    "impact": "#b2182b",
    "unknown": "#777777",
}

CJK_FONT_PATHS = [
    Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
    Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
]


def require_matplotlib():
    mpl_config_dir = Path(tempfile.gettempdir()) / "matplotlib-cache"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_config_dir))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        from matplotlib.patches import Patch
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for timeline visualization. Install it in the mp environment first."
        ) from exc
    return plt, Patch, font_manager


def configure_fonts(plt: Any, font_manager: Any) -> None:
    font_names: List[str] = []
    for font_path in CJK_FONT_PATHS:
        if font_path.exists():
            try:
                font_manager.fontManager.addfont(str(font_path))
                font_names.append(font_manager.FontProperties(fname=str(font_path)).get_name())
            except Exception:
                continue
    plt.rcParams["font.sans-serif"] = [
        *font_names,
        "Noto Sans CJK SC",
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def read_json_list(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def audio_duration(path: Path) -> Optional[float]:
    if not path.exists():
        return None
    try:
        import soundfile as sf
    except ImportError:
        return None
    try:
        return float(sf.info(str(path)).duration)
    except Exception:
        return None


def load_effect_details(task_dir: Path) -> Dict[str, Dict[str, Any]]:
    details: Dict[str, Dict[str, Any]] = {}
    for path in sorted((task_dir / "jsons").glob("effect_*.json")):
        data = read_json(path)
        effect_id = str(data.get("effect_id", path.stem))
        details[effect_id] = data
    return details


def build_timeline(task_dir: Path) -> Dict[str, Any]:
    narration = read_json_list(task_dir / "narration" / "manifest.json")
    effects = read_json_list(task_dir / "mix_manifest.json")
    details = load_effect_details(task_dir)

    max_time = 0.0
    for seg in narration:
        start = float(seg.get("start_sec", 0.0))
        dur = float(seg.get("duration_sec", 0.0))
        max_time = max(max_time, start + dur)
    for event in effects:
        start = float(event.get("start_sec", 0.0))
        dur = float(event.get("duration_sec", 0.0))
        max_time = max(max_time, start + dur)

    result_duration = audio_duration(task_dir / "result.wav")
    if result_duration is not None:
        max_time = max(max_time, result_duration)

    return {
        "narration": narration,
        "effects": effects,
        "details": details,
        "max_time": max(max_time, 1.0),
        "result_duration": result_duration,
    }


def short_text(text: str, max_len: int = 24) -> str:
    text = str(text).strip().replace("\n", " ")
    return text if len(text) <= max_len else text[: max_len - 1] + "..."


def effect_label(effect_id: str, detail: Dict[str, Any]) -> str:
    description = detail.get("description", "")
    category = detail.get("category", "")
    if description and category:
        return f"{effect_id}: {description} ({category})"
    if description:
        return f"{effect_id}: {description}"
    return effect_id


def visualize_timeline(task_dir: Path, output: Optional[Path] = None, width: float = 14.0) -> Path:
    plt, Patch, font_manager = require_matplotlib()
    configure_fonts(plt, font_manager)

    timeline = build_timeline(task_dir)
    narration = timeline["narration"]
    effects = timeline["effects"]
    details = timeline["details"]
    max_time = float(timeline["max_time"])

    rows: List[Dict[str, Any]] = [{"kind": "narration", "label": "Narration"}]
    for event in effects:
        effect_id = str(event.get("effect_id", "effect"))
        detail = details.get(effect_id, {})
        rows.append({"kind": "effect", "label": effect_label(effect_id, detail), "event": event, "detail": detail})

    height = max(4.8, 1.25 + len(rows) * 0.48)
    fig, ax = plt.subplots(figsize=(width, height), dpi=160)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#ffffff")

    y_positions = list(range(len(rows)))
    bar_h = 0.68

    for y, row in zip(y_positions, rows):
        if row["kind"] == "narration":
            for seg in narration:
                start = float(seg.get("start_sec", 0.0))
                dur = float(seg.get("duration_sec", 0.0))
                ax.broken_barh([(start, dur)], (y - bar_h / 2, bar_h), facecolors="#cfe8ff", edgecolors="#2f80ed")
                ax.text(
                    start + min(dur * 0.05, 0.08),
                    y,
                    short_text(seg.get("segment_id", "segment"), 18),
                    va="center",
                    ha="left",
                    fontsize=8,
                    color="#102a43",
                )
        else:
            event = row["event"]
            detail = row["detail"]
            mix_semantic = detail.get("mix_semantic", {}) if isinstance(detail, dict) else {}
            spatial_semantic = detail.get("spatial_semantic", {}) if isinstance(detail, dict) else {}
            role = str(mix_semantic.get("role", "unknown"))
            color = ROLE_COLORS.get(role, ROLE_COLORS["unknown"])
            start = float(event.get("start_sec", 0.0))
            dur = float(event.get("duration_sec", 0.0))
            tail_limited = bool(event.get("tail_limited", False))
            ax.broken_barh([(start, dur)], (y - bar_h / 2, bar_h), facecolors=color, edgecolors=color, alpha=0.82)
            movement = spatial_semantic.get("movement", "")
            text = role if not movement or movement == "static" else f"{role} / {movement}"
            ax.text(
                start + min(dur * 0.04, 0.08),
                y,
                short_text(text, 24),
                va="center",
                ha="left",
                fontsize=8,
                color="#102a43",
            )
            if tail_limited:
                ax.axvline(start + dur, ymin=0, ymax=1, color="#bf360c", linewidth=1.4, linestyle=(0, (3, 2)), alpha=0.65)

    labels = [short_text(row["label"], 34) for row in rows]
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, max_time * 1.02)
    ax.set_xlabel("Time (seconds)", fontsize=10)
    ax.set_title(f"Timeline: {task_dir.name}", loc="left", fontsize=15, fontweight="bold", pad=16)
    ax.grid(axis="x", color="#d9e2ec", linewidth=0.8)
    ax.grid(axis="y", visible=False)

    result_duration = timeline.get("result_duration")
    subtitle = f"result duration: {result_duration:.2f}s" if result_duration else f"duration: {max_time:.2f}s"
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color="#52616b", ha="left", va="bottom")

    legend_items = [
        Patch(facecolor="#cfe8ff", edgecolor="#2f80ed", label="narration"),
        *[
            Patch(facecolor=color, edgecolor=color, alpha=0.82, label=role)
            for role, color in ROLE_COLORS.items()
            if role != "unknown"
        ],
    ]
    ax.legend(handles=legend_items, loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=5, frameon=False, fontsize=8)

    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#9aa5b1")

    fig.tight_layout()
    output = output or (task_dir / "timeline.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize narration and sound-effect overlay timeline with matplotlib.")
    parser.add_argument("--task", required=True, help="Task name or task directory.")
    parser.add_argument("--output", type=Path, help="Optional output image path. Defaults to task/timeline.png.")
    parser.add_argument("--width", type=float, default=14.0, help="Figure width in inches.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = visualize_timeline(resolve_task_dir(args.task), args.output, args.width)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
