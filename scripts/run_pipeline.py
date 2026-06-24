from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parent))

from common import DEFAULT_HRTF_DIR, ensure_dir, read_text, resolve_task_dir, write_text
from compose_audio import compose_task_audio
from generate_effect_jsons import generate_effect_jsons
from preprocess_story import preprocess_story
from render_spatial_sounds import render_task_sounds
from visualize_timeline import visualize_timeline


def run_pipeline(
    task: str,
    input_path: Optional[Path] = None,
    mock: bool = False,
    sound_library: Optional[Path] = None,
    hrtf_dir: Path = DEFAULT_HRTF_DIR,
    skip_audio: bool = False,
    tts: str = "auto",
    spatial_strategy: str = "semantic",
    match_strategy: str = "llm",
    max_candidates: int = 80,
    piper_model: Optional[Path] = None,
    piper_config: Optional[Path] = None,
    piper_speaker: Optional[int] = None,
    piper_length_scale: Optional[float] = None,
    piper_sentence_silence: Optional[float] = None,
    tail_pad_sec: float = 1.5,
    force_tts: bool = False,
    visualize: bool = True,
    timeline_width: float = 14.0,
    marker_policy: str = "open",
) -> Path:
    task_dir = resolve_task_dir(task)
    ensure_dir(task_dir)
    ensure_dir(task_dir / "jsons")
    ensure_dir(task_dir / "sounds")
    if input_path:
        write_text(task_dir / "origin.txt", read_text(input_path))
    preprocess_story(task_dir, use_mock=mock, sound_library=sound_library, marker_policy=marker_policy)
    generate_effect_jsons(
        task_dir,
        use_mock=mock,
        sound_library=sound_library,
        spatial_strategy=spatial_strategy,
    )
    if not skip_audio:
        render_task_sounds(
            task_dir,
            sound_library=sound_library,
            hrtf_dir=hrtf_dir,
            match_strategy=match_strategy,
            max_candidates=max_candidates,
        )
        compose_task_audio(
            task_dir,
            tts=tts,
            piper_model=piper_model,
            piper_config=piper_config,
            piper_speaker=piper_speaker,
            piper_length_scale=piper_length_scale,
            piper_sentence_silence=piper_sentence_silence,
            tail_pad_sec=tail_pad_sec,
            force_tts=force_tts,
        )
        if visualize:
            visualize_timeline(task_dir, width=timeline_width)
    return task_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run prototype pipeline through stage 3.")
    parser.add_argument("--task", required=True, help="Task name or task directory.")
    parser.add_argument("--input", type=Path, help="Optional story text file copied to origin.txt.")
    parser.add_argument("--mock", action="store_true", help="Use offline heuristics instead of LLM calls.")
    parser.add_argument("--sound-library", type=Path, help="Optional sound library directory.")
    parser.add_argument("--hrtf-dir", type=Path, default=DEFAULT_HRTF_DIR, help="PKU-IOA HRTF database directory.")
    parser.add_argument("--skip-audio", action="store_true", help="Only create expand.txt and jsons.")
    parser.add_argument("--tts", choices=["auto", "espeak", "piper", "none"], default="auto")
    parser.add_argument("--piper-model", type=Path, help="Path to Piper .onnx voice model.")
    parser.add_argument("--piper-config", type=Path, help="Optional path to Piper .onnx.json config.")
    parser.add_argument("--piper-speaker", type=int, help="Optional Piper speaker id.")
    parser.add_argument(
        "--piper-length-scale",
        type=float,
        default=None,
        help="Piper phoneme length scale; larger is slower. Omit to use the model default.",
    )
    parser.add_argument(
        "--piper-sentence-silence",
        type=float,
        default=None,
        help="Seconds of silence after each sentence. Omit to use the model default.",
    )
    parser.add_argument("--tail-pad-sec", type=float, default=1.5, help="Maximum result tail after narration ends.")
    parser.add_argument("--force-tts", action="store_true", help="Regenerate narration wavs even if cached files exist.")
    parser.add_argument("--skip-visualization", action="store_true", help="Do not generate task/timeline.png.")
    parser.add_argument("--timeline-width", type=float, default=14.0, help="Timeline figure width in inches.")
    parser.add_argument(
        "--marker-policy",
        choices=["open", "constrained", "hybrid"],
        default="open",
        help="Control whether story annotation may use free sound markers or only available SFX assets.",
    )
    parser.add_argument(
        "--spatial-strategy",
        choices=["semantic", "direct"],
        default="semantic",
        help="When using LLM JSON generation, infer discrete spatial labels or direct numeric coordinates.",
    )
    parser.add_argument(
        "--match-strategy",
        choices=["llm", "rule"],
        default="llm",
        help="For sound selection, ask LLM to choose from candidate file names or use local rule fallback.",
    )
    parser.add_argument("--max-candidates", type=int, default=80, help="Maximum candidate files shown to LLM.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    task_dir = run_pipeline(
        task=args.task,
        input_path=args.input,
        mock=args.mock,
        sound_library=args.sound_library,
        hrtf_dir=args.hrtf_dir,
        skip_audio=args.skip_audio,
        tts=args.tts,
        spatial_strategy=args.spatial_strategy,
        match_strategy=args.match_strategy,
        max_candidates=args.max_candidates,
        piper_model=args.piper_model,
        piper_config=args.piper_config,
        piper_speaker=args.piper_speaker,
        piper_length_scale=args.piper_length_scale,
        piper_sentence_silence=args.piper_sentence_silence,
        tail_pad_sec=args.tail_pad_sec,
        force_tts=args.force_tts,
        visualize=not args.skip_visualization,
        timeline_width=args.timeline_width,
        marker_policy=args.marker_policy,
    )
    print(f"task ready: {task_dir}")


if __name__ == "__main__":
    main()
