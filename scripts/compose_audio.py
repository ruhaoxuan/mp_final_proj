from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parent))

from common import read_json, read_text, resolve_task_dir, split_annotated_text, which_tts_command
from spatial_engine import read_mono_audio, resample_if_needed, write_audio


def _imports():
    from common import require_audio_deps

    require_audio_deps()
    import numpy as np
    import soundfile as sf

    return np, sf


def to_stereo(audio):
    np, _sf = _imports()
    if getattr(audio, "ndim", 1) == 1:
        return np.vstack([audio, audio]).T
    return audio


def read_any_audio(path: Path, target_sr: int):
    np, sf = _imports()
    audio, sr = sf.read(path, dtype="float32")
    if sr != target_sr:
        if getattr(audio, "ndim", 1) == 1:
            audio = resample_if_needed(audio, int(sr), target_sr)
        else:
            channels = [resample_if_needed(audio[:, i], int(sr), target_sr) for i in range(audio.shape[1])]
            audio = np.vstack(channels).T
    return to_stereo(audio)


def estimate_narration_seconds(text: str) -> float:
    clean = "".join(text.split())
    if not clean:
        return 0.15
    chinese = sum(1 for ch in clean if "\u4e00" <= ch <= "\u9fff")
    other = max(0, len(clean) - chinese)
    return max(0.35, chinese / 4.2 + other / 11.0)


def synthesize_silence_for_text(text: str, sr: int):
    np, _sf = _imports()
    n = int(estimate_narration_seconds(text) * sr)
    return np.zeros((max(1, n), 2), dtype=np.float32)


def gain_db_to_linear(gain_db: float) -> float:
    return 10.0 ** (float(gain_db) / 20.0)


def apply_fade_stereo(audio, sr: int, fade_out_ms: float = 300):
    np, _sf = _imports()
    audio = np.asarray(audio, dtype=np.float32).copy()
    fade_out = min(len(audio), int(sr * max(float(fade_out_ms), 0.0) / 1000.0))
    if fade_out > 1:
        audio[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)[:, None]
    return audio


def tts_with_espeak(text: str, out_path: Path, voice: str = "zh") -> bool:
    command = which_tts_command()
    if not command:
        return False
    try:
        subprocess.run(
            [command, "-v", voice, "-w", str(out_path), text],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return out_path.exists()
    except Exception:
        return False


def piper_config_path(model_path: Path, explicit_config: Optional[Path] = None) -> Optional[Path]:
    if explicit_config:
        return explicit_config
    candidates = [
        model_path.with_suffix(model_path.suffix + ".json"),
        model_path.with_suffix(".onnx.json"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def tts_with_piper(
    text: str,
    out_path: Path,
    model_path: Optional[Path],
    config_path: Optional[Path] = None,
    speaker: Optional[int] = None,
    length_scale: Optional[float] = None,
    sentence_silence: Optional[float] = None,
) -> bool:
    if not model_path:
        raise RuntimeError("使用 --tts piper 时必须提供 --piper-model，指向 .onnx voice model。")
    model_path = model_path.expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Piper model not found: {model_path}")
    resolved_config = piper_config_path(model_path, config_path)

    cmd = ["piper", "-m", str(model_path), "-f", str(out_path)]
    if resolved_config:
        cmd.extend(["-c", str(resolved_config)])
    if speaker is not None:
        cmd.extend(["--speaker", str(speaker)])
    if length_scale is not None:
        cmd.extend(["--length-scale", str(length_scale)])
    if sentence_silence is not None:
        cmd.extend(["--sentence-silence", str(sentence_silence)])

    subprocess.run(
        cmd,
        input=text,
        text=True,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    return out_path.exists()


def narration_audio(
    text: str,
    sr: int,
    tts: str = "auto",
    cache_path: Optional[Path] = None,
    piper_model: Optional[Path] = None,
    piper_config: Optional[Path] = None,
    piper_speaker: Optional[int] = None,
    piper_length_scale: Optional[float] = None,
    piper_sentence_silence: Optional[float] = None,
    force_tts: bool = False,
):
    if not text.strip():
        return synthesize_silence_for_text(text, sr)

    if cache_path and cache_path.exists() and not force_tts:
        return read_any_audio(cache_path, sr)

    if tts == "piper":
        if not cache_path:
            raise RuntimeError("Piper TTS requires a cache_path so narration wavs can be saved.")
        tts_with_piper(
            text,
            cache_path,
            piper_model,
            config_path=piper_config,
            speaker=piper_speaker,
            length_scale=piper_length_scale,
            sentence_silence=piper_sentence_silence,
        )
        return read_any_audio(cache_path, sr)

    if tts in {"auto", "espeak"}:
        if cache_path:
            if tts_with_espeak(text, cache_path):
                return read_any_audio(cache_path, sr)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                wav_path = Path(tmp) / "tts.wav"
                if tts_with_espeak(text, wav_path):
                    return read_any_audio(wav_path, sr)

    return synthesize_silence_for_text(text, sr)


def compose_task_audio(
    task_dir: Path,
    target_sr: int = 44100,
    tts: str = "auto",
    piper_model: Optional[Path] = None,
    piper_config: Optional[Path] = None,
    piper_speaker: Optional[int] = None,
    piper_length_scale: Optional[float] = None,
    piper_sentence_silence: Optional[float] = None,
    tail_pad_sec: float = 1.5,
    force_tts: bool = False,
) -> Path:
    np, _sf = _imports()
    expand_text = read_text(task_dir / "expand.txt")
    parts = split_annotated_text(expand_text)
    narration_chunks: List = []
    effect_events: List[Dict] = []
    narration_dir = task_dir / "narration"
    narration_dir.mkdir(parents=True, exist_ok=True)
    narration_index = 1
    manifest: List[Dict[str, str]] = []
    current_frame = 0
    for part in parts:
        if part["type"] == "narration":
            clean_text = part["text"].strip()
            if not clean_text:
                continue
            cache_path = narration_dir / f"segment_{narration_index:03d}.wav"
            segment = narration_audio(
                clean_text,
                target_sr,
                tts,
                cache_path=cache_path if tts != "none" else None,
                piper_model=piper_model,
                piper_config=piper_config,
                piper_speaker=piper_speaker,
                piper_length_scale=piper_length_scale,
                piper_sentence_silence=piper_sentence_silence,
                force_tts=force_tts,
            )
            narration_chunks.append(segment)
            manifest.append(
                {
                    "segment_id": f"segment_{narration_index:03d}",
                    "text": clean_text,
                    "path": str(cache_path) if cache_path.exists() else "",
                    "tts": tts,
                    "start_sec": f"{current_frame / target_sr:.3f}",
                    "duration_sec": f"{len(segment) / target_sr:.3f}",
                }
            )
            current_frame += len(segment)
            narration_index += 1
        else:
            effect_path = task_dir / "sounds" / f"{part['effect_id']}.wav"
            if effect_path.exists():
                effect_json_path = task_dir / "jsons" / f"{part['effect_id']}.json"
                effect_data = read_json(effect_json_path) if effect_json_path.exists() else {}
                mix = effect_data.get("mix", {})
                mix_semantic = effect_data.get("mix_semantic", {})
                effect_audio = read_any_audio(effect_path, target_sr)
                offset_frames = int(float(effect_data.get("placement", {}).get("offset_sec", 0.0)) * target_sr)
                start_frame = max(0, current_frame + offset_frames)
                timing = str(mix_semantic.get("timing", "during"))
                if timing in {"during", "before"}:
                    pre_roll_sec = min(1.5, max(0.0, len(effect_audio) / target_sr * 0.35))
                    if timing == "before":
                        pre_roll_sec = min(2.0, max(pre_roll_sec, len(effect_audio) / target_sr * 0.5))
                    start_frame = max(0, current_frame + offset_frames - int(pre_roll_sec * target_sr))
                effect_events.append(
                    {
                        "effect_id": part["effect_id"],
                        "audio": effect_audio,
                        "start_frame": start_frame,
                        "mix": mix,
                        "mix_semantic": mix_semantic,
                        "path": str(effect_path),
                        "tail_limited": False,
                    }
                )
    if narration_chunks:
        narration = np.vstack(narration_chunks)
    else:
        narration = np.zeros((max(1, current_frame), 2), dtype=np.float32)

    tail_limit = len(narration) + int(max(0.0, float(tail_pad_sec)) * target_sr)
    limited_events = []
    for event in effect_events:
        start = event["start_frame"]
        if start >= tail_limit:
            continue
        allowed = min(len(event["audio"]), tail_limit - start)
        if allowed <= 0:
            continue
        if allowed < len(event["audio"]):
            event = dict(event)
            event["audio"] = apply_fade_stereo(event["audio"][:allowed], target_sr, event["mix"].get("fade_out_ms", 300))
            event["tail_limited"] = True
        limited_events.append(event)
    effect_events = limited_events

    total_frames = len(narration)
    for event in effect_events:
        total_frames = max(total_frames, event["start_frame"] + len(event["audio"]))
    result = np.zeros((max(1, total_frames), 2), dtype=np.float32)
    result[: len(narration)] += narration

    for event in effect_events:
        start = event["start_frame"]
        end = start + len(event["audio"])
        if end > len(result):
            pad = np.zeros((end - len(result), 2), dtype=np.float32)
            result = np.vstack([result, pad])
        duck_db = float(event["mix"].get("duck_narration_db", 0.0) or 0.0)
        if duck_db < 0 and start < len(narration):
            duck_end = min(end, len(narration))
            result[start:duck_end] *= gain_db_to_linear(duck_db)
        result[start:end] += event["audio"]

    peak = float(np.max(np.abs(result))) if len(result) else 0.0
    if peak > 0.98:
        result = result / peak * 0.98
    out_path = task_dir / "result.wav"
    write_audio(out_path, result, target_sr)
    manifest_path = narration_dir / "manifest.json"
    manifest_path.write_text(
        __import__("json").dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    mix_manifest = [
        {
            "effect_id": event["effect_id"],
            "path": event["path"],
            "start_sec": round(event["start_frame"] / target_sr, 3),
            "duration_sec": round(len(event["audio"]) / target_sr, 3),
            "duck_narration_db": event["mix"].get("duck_narration_db", 0.0),
            "timing": event.get("mix_semantic", {}).get("timing", ""),
            "tail_limited": event.get("tail_limited", False),
        }
        for event in effect_events
    ]
    (task_dir / "mix_manifest.json").write_text(
        __import__("json").dumps(mix_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3: concatenate TTS narration and complete spatial effect wavs.")
    parser.add_argument("--task", required=True, help="Task name or task directory.")
    parser.add_argument("--sr", type=int, default=44100, help="Output sample rate.")
    parser.add_argument(
        "--tts",
        choices=["auto", "espeak", "piper", "none"],
        default="auto",
        help="Narration backend. 'none' creates duration-matched silence.",
    )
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = compose_task_audio(
        resolve_task_dir(args.task),
        args.sr,
        args.tts,
        piper_model=args.piper_model,
        piper_config=args.piper_config,
        piper_speaker=args.piper_speaker,
        piper_length_scale=args.piper_length_scale,
        piper_sentence_silence=args.piper_sentence_silence,
        tail_pad_sec=args.tail_pad_sec,
        force_tts=args.force_tts,
    )
    print(f"wrote {result}")


if __name__ == "__main__":
    main()
