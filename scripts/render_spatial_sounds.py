from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parent))

from common import DEFAULT_HRTF_DIR, read_json, resolve_task_dir, write_json
from spatial_engine import render_effect


def render_task_sounds(
    task_dir: Path,
    sound_library: Optional[Path] = None,
    hrtf_dir: Path = DEFAULT_HRTF_DIR,
    match_strategy: str = "llm",
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    max_candidates: int = 80,
) -> Path:
    json_dir = task_dir / "jsons"
    sounds_dir = task_dir / "sounds"
    sounds_dir.mkdir(parents=True, exist_ok=True)
    for json_path in sorted(json_dir.glob("effect_*.json")):
        effect = read_json(json_path)
        output_path = sounds_dir / f"{effect.get('effect_id', json_path.stem)}.wav"
        render_effect(
            effect,
            output_path,
            sound_library,
            hrtf_dir,
            match_strategy=match_strategy,
            model=model,
            base_url=base_url,
            max_candidates=max_candidates,
        )
        write_json(json_path, effect)
    return sounds_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2: render spatialized effect wav files from JSON specs.")
    parser.add_argument("--task", required=True, help="Task name or task directory.")
    parser.add_argument("--sound-library", type=Path, help="Optional sound library directory.")
    parser.add_argument("--hrtf-dir", type=Path, default=DEFAULT_HRTF_DIR, help="PKU-IOA HRTF database directory.")
    parser.add_argument(
        "--match-strategy",
        choices=["llm", "rule"],
        default="llm",
        help="Use LLM candidate selection from the sound file list, or local rule fallback.",
    )
    parser.add_argument("--model", help="LLM model name for candidate selection.")
    parser.add_argument("--base-url", help="OpenAI-compatible base URL for candidate selection.")
    parser.add_argument("--max-candidates", type=int, default=80, help="Maximum candidate files shown to LLM.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sounds_dir = render_task_sounds(
        resolve_task_dir(args.task),
        args.sound_library,
        args.hrtf_dir,
        match_strategy=args.match_strategy,
        model=args.model,
        base_url=args.base_url,
        max_candidates=args.max_candidates,
    )
    print(f"wrote spatial sounds under {sounds_dir}")


if __name__ == "__main__":
    main()
