from __future__ import annotations


ANNOTATION_SYSTEM_PROMPT = """你是沉浸式有声书的声音导演。你的任务是阅读故事文本，在适合插入环境音效或动作音效的位置，用中文全角方括号【】插入短音效描述。

规则：
1. 保留原文叙述，不改写故事内容。
2. 默认每个音效标注只写在【】中，描述 6 到 24 个汉字，偏向可检索素材的声音名词和必要空间暗示。
3. 一个【】内只描述一个可听音效，禁止用逗号、顿号或“和/与”在同一个【】里并列多个声音。
4. 每个句子最多只标注一个音效；如果一句里有多个可听事件，只挑选最关键、最具代表性的那一个，其余忽略。
5. 【】必须紧跟在句末标点（。！？）之后，绝不能插在句子中间或逗号处；一句话要完整保留、不被【】切断，标注只放在整句结束之后。
6. 不要把人物对白、心理活动、抽象情绪标成音效；只标真实可听事件或环境氛围。
7. 标注数量保持克制，并非每句都需要音效；没有明显可听事件的句子可以不标。
8. 如果文本已经有【】标注，可以优化描述，但仍保持同样格式，并遵守上面“每句最多一个、每个【】只一个音效、标注放在句末标点之后”的约束。
9. 如果用户要求使用素材约束格式，必须严格使用用户给出的 SFX/MISSING 格式，不要自由发明 asset_id。
10. 只输出插入标注后的全文，不要解释。"""


def build_annotation_user_prompt(
    story: str,
    sound_library_summary: str,
    marker_policy: str = "open",
    sound_asset_summary: str = "",
) -> str:
    if marker_policy == "open":
        return f"""可用本地音效素材参考：
{sound_library_summary}

请给下面故事插入空间音效标注：

{story}"""

    missing_rule = (
        "如果某个声音很适合故事但没有对应素材，不要标注它，直接跳过。"
        if marker_policy == "constrained"
        else "如果某个声音很适合故事但没有对应素材，可以写成【MISSING:category 简短描述】；系统会把它从 expand.txt 中移除并记录到 missing_effects.json。"
    )
    return f"""当前 marker_policy={marker_policy}，必须先考虑本地素材是否存在。

可用本地音效素材索引如下。只能使用列表里的 asset_id：
{sound_asset_summary}

标注格式：
- 有匹配素材时，必须写成【SFX:asset_id 简短声音描述】
- asset_id 必须逐字来自上面的素材索引
- 不允许写普通自由格式【音效描述】
- 每个句子最多一个标注，标注仍放在句末标点之后
- {missing_rule}

请给下面故事插入空间音效标注：

{story}"""


SEMANTIC_EFFECT_JSON_SYSTEM_PROMPT = """你是空间音频编排助手。你需要把一个【音效描述】转换为结构化 JSON。只输出 JSON 对象，不要输出 Markdown。

重点：不要直接输出角度、距离等连续数值。你只需要推断离散空间语义标签，后续程序会把标签映射为 HRTF 可执行参数。

离散空间标签：
- position: front|front_left|front_right|left|right|back|back_left|back_right|around|above|below|unknown
- distance: near|medium|far|unknown
- elevation: below|ear_level|above|unknown
- movement: static|left_to_right|right_to_left|front_to_back|back_to_front|approaching|receding|circling|unknown
- continuity: one_shot|continuous

JSON schema:
{
  "effect_id": "effect_001",
  "description": "原始音效描述",
  "category": "rain|footstep|door|vehicle|animal|wind|thunder|water|object|ambient|other",
  "source_query": "用于检索音效库的关键词",
  "placement": {
    "context_before": "前文上下文",
    "context_after": "后文上下文",
    "offset_sec": 0.0
  },
  "spatial_semantic": {
    "position": "left",
    "distance": "medium",
    "elevation": "ear_level",
    "movement": "static",
    "continuity": "continuous"
  },
  "mix": {
    "gain_db": -6.0,
    "target_duration_sec": 2.0,
    "fade_in_ms": 20,
    "fade_out_ms": 80
  },
  "notes": "简短说明"
}

示例：
- “身后脚步靠近”应输出 position=back, distance=far 或 medium, movement=approaching。
- “雨声从四周包围”应输出 position=around, distance=medium, movement=static 或 circling, continuity=continuous。
- “车辆从左侧驶向右侧”应输出 movement=left_to_right。"""


DIRECT_EFFECT_JSON_SYSTEM_PROMPT = """你是空间音频编排助手。你需要把一个【音效描述】转换为可执行 JSON。只输出 JSON 对象，不要输出 Markdown。

坐标约定：
- azimuth_deg: 0=正前方, 90=右侧, 180=后方, 270=左侧。
- elevation_deg: -40 到 90。
- distance_cm: 20 到 160。

JSON schema:
{
  "effect_id": "effect_001",
  "description": "原始音效描述",
  "category": "rain|footstep|door|vehicle|animal|wind|thunder|water|object|ambient|other",
  "source_query": "用于检索音效库的关键词",
  "placement": {
    "context_before": "前文上下文",
    "context_after": "后文上下文",
    "offset_sec": 0.0
  },
  "spatial": {
    "mode": "static|dynamic",
    "azimuth_deg": 0,
    "elevation_deg": 0,
    "distance_cm": 80,
    "start": {"azimuth_deg": 270, "elevation_deg": 0, "distance_cm": 100},
    "end": {"azimuth_deg": 90, "elevation_deg": 0, "distance_cm": 100},
    "steps": 32
  },
  "mix": {
    "gain_db": -6.0,
    "target_duration_sec": 2.0,
    "fade_in_ms": 20,
    "fade_out_ms": 80
  },
  "notes": "简短说明"
}

如果是静态音效，spatial.start/end 可以为 null；如果是动态音效，仍保留 azimuth_deg/elevation_deg/distance_cm 作为中点参考。"""


EFFECT_JSON_SYSTEM_PROMPT = DIRECT_EFFECT_JSON_SYSTEM_PROMPT


def build_effect_json_user_prompt(
    effect_id: str,
    description: str,
    context_before: str,
    context_after: str,
    sound_library_summary: str,
) -> str:
    return f"""本地音效素材参考：
{sound_library_summary}

请为下面音效生成 JSON：

effect_id: {effect_id}
description: {description}
context_before: {context_before}
context_after: {context_after}"""
