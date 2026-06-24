from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parent))

from common import DEFAULT_HRTF_DIR, find_audio_files, require_audio_deps, sound_library_paths
from llm_client import chat_completion, extract_json_object, have_api_key, messages


def _imports():
    require_audio_deps()
    import numpy as np
    import soundfile as sf
    from scipy.signal import fftconvolve, resample

    return np, sf, fftconvolve, resample


class HRTFDatabase:
    def __init__(self, folder: Path = DEFAULT_HRTF_DIR, target_sr: int = 44100):
        np, _sf, _fftconvolve, resample = _imports()
        self.np = np
        self.resample = resample
        self.folder = Path(folder)
        self.target_sr = int(target_sr)
        self.db_sr = 65536
        self.data: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
        self.points: List[Tuple[int, int, int]] = []
        self._load_data()

    def _load_data(self) -> None:
        if not self.folder.exists():
            raise FileNotFoundError(f"HRTF database not found: {self.folder}")
        for path in self.folder.rglob("*.dat"):
            filename = path.name
            if "azi" not in filename:
                continue
            try:
                parts = filename.replace(".dat", "").split("_")
                azi = int(parts[0].replace("azi", ""))
                elev = int(parts[1].replace("elev", ""))
                dist = int(parts[2].replace("dist", ""))
                raw = self.np.fromfile(path, dtype=self.np.float64)
                if len(raw) != 2048:
                    continue
                left = raw[:1024]
                right = raw[1024:]
                if self.target_sr != self.db_sr:
                    n = int(1024 * self.target_sr / self.db_sr)
                    left = self.resample(left, n)
                    right = self.resample(right, n)
                self.data[(dist, elev, azi)] = {"left": left, "right": right}
                self.points.append((dist, elev, azi))
            except Exception:
                continue
        if not self.points:
            raise RuntimeError(f"No usable HRTF .dat files found under {self.folder}")

    def get_hrtf(self, azimuth_deg: float, elevation_deg: float, distance_cm: float) -> Dict[str, Any]:
        np = self.np
        az = int(round(azimuth_deg)) % 360
        el = int(round(elevation_deg))
        dist = int(round(distance_cm))
        if (dist, el, az) in self.data:
            return self.data[(dist, el, az)]

        def to_cartesian(point: Tuple[int, int, int]):
            d, e, a = point
            rad_e = math.radians(e)
            rad_a = math.radians(a)
            return np.array(
                [
                    d * math.cos(rad_e) * math.cos(rad_a),
                    d * math.cos(rad_e) * math.sin(rad_a),
                    d * math.sin(rad_e),
                ]
            )

        target = to_cartesian((dist, el, az))
        ordered = sorted(self.points, key=lambda p: np.linalg.norm(to_cartesian(p) - target))
        p1, p2 = ordered[0], ordered[min(1, len(ordered) - 1)]
        d1 = max(float(np.linalg.norm(to_cartesian(p1) - target)), 0.001)
        d2 = max(float(np.linalg.norm(to_cartesian(p2) - target)), 0.001)
        w1 = (1.0 / d1) / (1.0 / d1 + 1.0 / d2)
        w2 = (1.0 / d2) / (1.0 / d1 + 1.0 / d2)
        h1 = self.data[p1]
        h2 = self.data[p2]
        return {
            "left": h1["left"] * w1 + h2["left"] * w2,
            "right": h1["right"] * w1 + h2["right"] * w2,
        }


class SpatialAudioEngine:
    def __init__(self, hrtf_db: HRTFDatabase):
        np, _sf, fftconvolve, _resample = _imports()
        self.np = np
        self.fftconvolve = fftconvolve
        self.hrtf_db = hrtf_db

    def spatialize(self, mono_audio, hrtf):
        left = self.fftconvolve(mono_audio, hrtf["left"])[: len(mono_audio)]
        right = self.fftconvolve(mono_audio, hrtf["right"])[: len(mono_audio)]
        return self.np.vstack([left, right]).T

    def static_process(self, mono_audio, azimuth_deg: float, elevation_deg: float, distance_cm: float):
        hrtf = self.hrtf_db.get_hrtf(azimuth_deg, elevation_deg, distance_cm)
        out = self.spatialize(mono_audio, hrtf)
        gain = 1.0 / max(distance_cm / 50.0, 0.1)
        return out * gain

    def dynamic_process(self, mono_audio, start: Dict[str, float], end: Dict[str, float], steps: int = 32):
        np = self.np
        steps = max(1, min(int(steps), max(1, len(mono_audio))))
        chunks = np.array_split(mono_audio, steps)
        azs = np.linspace(start["azimuth_deg"], end["azimuth_deg"], steps)
        els = np.linspace(start["elevation_deg"], end["elevation_deg"], steps)
        dists = np.linspace(start["distance_cm"], end["distance_cm"], steps)
        rendered = []
        for chunk, az, el, dist in zip(chunks, azs, els, dists):
            if len(chunk) == 0:
                continue
            spatial = self.static_process(chunk, float(az), float(el), float(dist))
            rendered.append(spatial)
        return np.vstack(rendered)


def read_mono_audio(path: Path):
    np, sf, _fftconvolve, _resample = _imports()
    audio, sr = sf.read(path, dtype="float32")
    if getattr(audio, "ndim", 1) == 2:
        audio = audio.mean(axis=1)
    return np.asarray(audio, dtype=np.float32), int(sr)


def write_audio(path: Path, audio, sr: int) -> None:
    np, sf, _fftconvolve, _resample = _imports()
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(audio, dtype=np.float32), int(sr))


def resample_if_needed(audio, src_sr: int, dst_sr: int):
    np, _sf, _fftconvolve, resample = _imports()
    if int(src_sr) == int(dst_sr):
        return audio
    n = max(1, int(len(audio) * dst_sr / src_sr))
    return resample(audio, n).astype(np.float32)


def normalize_peak(audio, peak: float = 0.9):
    np, _sf, _fftconvolve, _resample = _imports()
    max_val = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if max_val > 0:
        return audio / max_val * peak
    return audio


def gain_db_to_linear(gain_db: float) -> float:
    return 10.0 ** (float(gain_db) / 20.0)


def apply_fade_mono(audio, sr: int, fade_in_ms: float = 0, fade_out_ms: float = 0):
    np, _sf, _fftconvolve, _resample = _imports()
    audio = np.asarray(audio, dtype=np.float32).copy()
    n = len(audio)
    if n == 0:
        return audio
    fade_in = min(n, int(sr * max(float(fade_in_ms), 0.0) / 1000.0))
    fade_out = min(n, int(sr * max(float(fade_out_ms), 0.0) / 1000.0))
    if fade_in > 1:
        audio[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if fade_out > 1:
        audio[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    return audio


def trim_representative_segment(audio, sr: int, max_duration_sec: Optional[float]):
    np, _sf, _fftconvolve, _resample = _imports()
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if not max_duration_sec or max_duration_sec <= 0:
        return audio, {"trimmed": False, "reason": "no max_duration_sec"}
    target_len = int(float(max_duration_sec) * sr)
    if target_len <= 0 or len(audio) <= target_len:
        return audio, {
            "trimmed": False,
            "original_duration_sec": round(len(audio) / sr, 3),
            "target_duration_sec": round(len(audio) / sr, 3),
        }

    frame_len = max(1, int(0.05 * sr))
    hop = max(1, int(0.02 * sr))
    squared = audio.astype(np.float64) ** 2
    frame_scores = []
    frame_starts = range(0, max(1, len(audio) - frame_len + 1), hop)
    for start in frame_starts:
        frame = squared[start : start + frame_len]
        frame_scores.append(float(np.mean(frame)))
    scores = np.asarray(frame_scores, dtype=np.float64)
    window_frames = max(1, int(target_len / hop))
    if len(scores) <= window_frames:
        start = int(np.argmax(scores) * hop)
    else:
        kernel = np.ones(window_frames, dtype=np.float64)
        window_scores = np.convolve(scores, kernel, mode="valid")
        start = int(np.argmax(window_scores) * hop)
    start = min(max(0, start), len(audio) - target_len)
    end = start + target_len
    return audio[start:end], {
        "trimmed": True,
        "original_duration_sec": round(len(audio) / sr, 3),
        "target_duration_sec": round(target_len / sr, 3),
        "start_sec": round(start / sr, 3),
        "end_sec": round(end / sr, 3),
        "method": "max_average_rms_window",
    }


def preprocess_effect_audio(audio, sr: int, effect: Dict[str, Any]):
    mix = effect.get("mix", {})
    max_duration = mix.get("max_duration_sec") or mix.get("target_duration_sec")
    trimmed, trim_info = trim_representative_segment(audio, sr, max_duration)
    faded = apply_fade_mono(trimmed, sr, mix.get("fade_in_ms", 0), mix.get("fade_out_ms", 0))
    return faded, trim_info


def synthesize_effect(effect: Dict[str, Any], sr: int = 44100):
    np, _sf, _fftconvolve, _resample = _imports()
    mix = effect.get("mix", {})
    duration = float(mix.get("target_duration_sec", 2.0))
    n = max(1, int(sr * duration))
    t = np.linspace(0, duration, n, endpoint=False)
    category = effect.get("category", "other")
    if category in {"animal", "vehicle"}:
        audio = 0.25 * np.sin(2 * np.pi * 180 * t) + 0.08 * np.sin(2 * np.pi * 410 * t)
    elif category in {"rain", "wind", "ambient"}:
        audio = 0.12 * np.random.default_rng(7).normal(0, 1, n)
    elif category == "thunder":
        audio = 0.35 * np.sin(2 * np.pi * 60 * t) * np.exp(-1.5 * t)
    elif category == "door":
        audio = 0.25 * np.sin(2 * np.pi * 120 * t) * np.exp(-4.0 * t)
    else:
        audio = 0.2 * np.sin(2 * np.pi * 440 * t) * np.exp(-2.5 * t)
    return audio.astype(np.float32), sr


def score_audio_candidate(path: Path, effect: Dict[str, Any]) -> int:
    effect_text = " ".join(
        [
            str(effect.get("description", "")),
            str(effect.get("source_query", "")),
            str(effect.get("category", "")),
        ]
    ).lower()
    score = 0
    aliases = {
        "奔马": ["马", "马蹄", "horse", "animal"],
        "buzzingbee": ["蜂", "蜜蜂", "嗡", "bee", "buzz", "animal"],
        "rain": ["雨", "rain"],
        "footstep": ["脚步", "footstep"],
        "door": ["门", "door"],
        "wind": ["风", "wind"],
        "thunder": ["雷", "thunder"],
        "vehicle": ["车", "vehicle", "car"],
    }
    name = path.stem.lower()
    for key, words in aliases.items():
        if key.lower() in name:
            score += sum(5 for word in words if word in effect_text)
    for token in str(effect.get("source_query", "")).lower().split():
        if token and token in name:
            score += 2
    return score


def llm_select_audio_candidate(
    effect: Dict[str, Any],
    candidates: List[Path],
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    max_candidates: int = 80,
) -> Tuple[Optional[Path], Dict[str, Any]]:
    shown_candidates = candidates[:max_candidates]
    candidate_lines = []
    for idx, path in enumerate(shown_candidates):
        try:
            display_path = path.relative_to(Path.cwd())
        except ValueError:
            display_path = path
        candidate_lines.append(f"[{idx}] name={path.name} | path={display_path}")

    effect_view = {
        "effect_id": effect.get("effect_id"),
        "description": effect.get("description"),
        "category": effect.get("category"),
        "source_query": effect.get("source_query"),
        "spatial_semantic": effect.get("spatial_semantic"),
        "notes": effect.get("notes"),
    }
    system_prompt = """你是有声书项目里的音效素材检索助手。你会收到一个音效需求 JSON 摘要，以及本地音效库候选文件列表。

任务：从候选列表中选择最接近需求的音频文件。只能选择候选列表里的 index，不要编造文件。

只输出 JSON 对象：
{
  "selected_index": 0,
  "confidence": 0.0,
  "reason": "为什么这个素材最接近"
}

confidence 范围 0 到 1。即使没有完美匹配，也请选择相对最接近的一个。"""
    user_prompt = f"""音效需求 JSON 摘要：
{json.dumps(effect_view, ensure_ascii=False, indent=2)}

候选音效文件：
{chr(10).join(candidate_lines)}

请返回最接近的 selected_index。"""
    raw = chat_completion(
        messages(system_prompt, user_prompt),
        model=model,
        base_url=base_url,
        temperature=0.1,
    )
    data = extract_json_object(raw)
    selected_index = int(data.get("selected_index", -1))
    if 0 <= selected_index < len(shown_candidates):
        return shown_candidates[selected_index], {
            "strategy": "llm_candidate_selection",
            "selected_index": selected_index,
            "candidate_count": len(candidates),
            "shown_candidate_count": len(shown_candidates),
            "confidence": data.get("confidence"),
            "reason": data.get("reason", ""),
        }
    return None, {
        "strategy": "llm_candidate_selection_failed",
        "candidate_count": len(candidates),
        "shown_candidate_count": len(shown_candidates),
        "raw_response": data,
    }


def select_source_audio(
    effect: Dict[str, Any],
    sound_library: Optional[Path] = None,
    match_strategy: str = "llm",
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    max_candidates: int = 80,
) -> Tuple[Optional[Path], Dict[str, Any]]:
    explicit = effect.get("source_path")
    if explicit:
        path = Path(explicit)
        if path.exists():
            return path, {"strategy": "explicit_source_path"}
    candidates = find_audio_files(sound_library_paths(sound_library))
    if not candidates:
        return None, {"strategy": "synthetic_fallback", "reason": "no audio candidates found"}

    if match_strategy == "llm" and have_api_key():
        try:
            selected, info = llm_select_audio_candidate(
                effect,
                candidates,
                model=model,
                base_url=base_url,
                max_candidates=max_candidates,
            )
            if selected is not None:
                return selected, info
        except Exception as exc:
            fallback_reason = str(exc)
        else:
            fallback_reason = "LLM returned no valid selected_index"
    elif match_strategy == "llm":
        fallback_reason = "DEEPSEEK_API_KEY is not set"
    else:
        fallback_reason = "match_strategy=rule"

    selected = max(candidates, key=lambda path: score_audio_candidate(path, effect))
    return selected, {
        "strategy": "rule_alias_fallback",
        "candidate_count": len(candidates),
        "score": score_audio_candidate(selected, effect),
        "fallback_reason": fallback_reason,
    }


def render_effect(
    effect: Dict[str, Any],
    output_path: Path,
    sound_library: Optional[Path],
    hrtf_dir: Path,
    match_strategy: str = "llm",
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    max_candidates: int = 80,
) -> Path:
    source, source_match = select_source_audio(
        effect,
        sound_library,
        match_strategy=match_strategy,
        model=model,
        base_url=base_url,
        max_candidates=max_candidates,
    )
    if source:
        mono, sr = read_mono_audio(source)
    else:
        mono, sr = synthesize_effect(effect)
    mono, trim_info = preprocess_effect_audio(mono, sr, effect)

    spatial = effect.get("spatial", {})
    hrtf_db = HRTFDatabase(hrtf_dir, sr)
    engine = SpatialAudioEngine(hrtf_db)
    if spatial.get("mode") == "dynamic" and spatial.get("start") and spatial.get("end"):
        out = engine.dynamic_process(mono, spatial["start"], spatial["end"], spatial.get("steps", 32))
    else:
        out = engine.static_process(
            mono,
            float(spatial.get("azimuth_deg", 0)),
            float(spatial.get("elevation_deg", 0)),
            float(spatial.get("distance_cm", 80)),
        )
    out = normalize_peak(out, 0.9)
    out = out * gain_db_to_linear(effect.get("mix", {}).get("gain_db", -6.0))
    write_audio(output_path, out, sr)
    effect["rendered_path"] = str(output_path)
    effect["source_match"] = source_match
    effect["preprocess"] = trim_info
    if source:
        effect["source_path"] = str(source)
    return output_path
