# Spatial Sound Prototype Method

This prototype uses a conservative hybrid strategy: LLMs handle semantic decisions, while rule-based code maps those decisions to stable audio parameters.

## 1. Text and Effect Planning

The story is stored in `tasks/<task>/origin.txt`.

Stage 1 expands the story into `expand.txt` by inserting sound-effect markers:

```text
一只马从我身旁掠过【奔马疾驰而过的风声】
```

Stage 2 extracts each marker and writes one JSON file under `jsons/`.

## 2. Discrete Spatial Interface

The preferred LLM mode is not direct numeric coordinate prediction. Instead, the LLM predicts discrete spatial labels:

```json
"spatial_semantic": {
  "position": "left",
  "distance": "near",
  "elevation": "ear_level",
  "movement": "left_to_right",
  "continuity": "one_shot"
}
```

Rule-based code maps these labels to HRTF parameters:

```text
left -> 270 deg
right -> 90 deg
front -> 0 deg
back -> 180 deg
near -> 50 cm
medium -> 80 cm
far -> 130 cm
left_to_right -> dynamic path from 270 deg to 90 deg
```

This reduces LLM burden and makes the spatial rendering reproducible.

## 3. Discrete Mix Interface

Mixing should follow the same pattern. The LLM may later output a compact semantic field:

```json
"mix_semantic": {
  "role": "foreground",
  "duration": "medium",
  "intensity": "medium",
  "timing": "during"
}
```

For the current prototype, these fields can be inferred by rules from `category` and `spatial_semantic`.

Rule examples:

```text
door/object -> short foreground event
footstep/animal/vehicle -> medium transition event
rain/wind/ambient -> long low background bed
thunder -> long impact event
```

The semantic fields are mapped into executable mix parameters:

```json
"mix": {
  "gain_db": -12.0,
  "target_duration_sec": 2.8,
  "max_duration_sec": 2.8,
  "fade_in_ms": 80,
  "fade_out_ms": 350,
  "overlay": true,
  "duck_narration_db": -2.0
}
```

## 4. Sound Selection

The renderer first scans the local sound library and creates a candidate list from real audio file names.

Preferred matching strategy:

1. If JSON has a valid `source_path`, use it.
2. Otherwise, ask the LLM to choose a candidate index from the file list using `description`, `category`, `source_query`, and `spatial_semantic`.
3. If there is no API key or the LLM returns an invalid result, fall back to local rule matching.

The selected source and matching reason are written back into each JSON under `source_match`.

## 5. Pre-Spatialization Trimming

Long source effects should not be spatialized in full by default. The current problem is that a long sound effect can dominate the narration.

Trimming is performed before HRTF processing:

```text
matched source audio
  -> mono conversion
  -> representative segment trimming
  -> fade in / fade out
  -> HRTF spatialization
  -> save sounds/effect_XXX.wav
```

The first prototype uses rule-based target duration:

```text
door: 1.2 s
object: 1.0 s
footstep: 2.0 s
animal: 2.8 s
vehicle: 3.5 s
thunder: 4.5 s
rain: 8.0 s
wind: 6.0 s
ambient: 8.0 s
other: 2.0 s
```

Dynamic movement such as `left_to_right`, `right_to_left`, `approaching`, or `receding` may add about `0.8 s`.

Trimming should avoid simply cutting from the beginning. A better default is:

1. Compute short-window RMS energy.
2. Slide a target-length window over the sound.
3. Select the window with the highest average RMS.
4. Add short fade in/out to avoid clicks.

This finds the most representative part of a long recording.

## 6. Composition Strategy

The final audiobook should not be:

```text
narration -> full sound effect -> narration
```

Instead, narration is the main timeline and effects are overlaid onto it:

```text
narration: 一只马从我身旁掠过
effect:          马蹄声从左到右掠过
```

The prototype should therefore:

1. Generate narration segments into `narration/segment_XXX.wav`.
2. Create one continuous narration bed.
3. Overlay spatialized sound effects at marker positions.
4. Apply low effect gain and optional light narration ducking.
5. Write the mixed result to `result.wav`.

This makes the output behave more like an audiobook sound design rather than alternating narration and raw sound clips.

