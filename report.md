# 课程项目报告：基于文本故事的空间音频自动生成

## 一、项目背景与目标

传统有声书通常以单一旁白为主，环境音和动作音效需要人工设计、检索、剪辑和混音。这个过程依赖声音设计经验，制作成本较高。随着大语言模型在文本理解和结构化生成方面的能力提升，可以尝试让模型承担“声音导演”的部分工作：理解故事中哪些事件适合发声，判断声音的大致方向、距离和运动方式，并生成后续音频处理程序可以执行的编排信息。

本项目目标包括：

- 从中文故事文本中自动识别适合加入音效的位置。
- 将自然语言音效描述转换为可执行的空间音频参数。
- 从本地素材库中匹配或记录缺失音效。
- 基于 HRTF 生成具有双耳空间感的音效。
- 将旁白、音效和时间线可视化整合为可检查的输出结果。

## 二、系统总体设计

系统采用分阶段流水线设计，每个阶段都把中间结果保存到任务目录，便于检查、修改和复现实验。

```text
origin.txt
  -> preprocess_story.py
  -> expand.txt
  -> generate_effect_jsons.py
  -> jsons/effect_XXX.json
  -> render_spatial_sounds.py
  -> sounds/effect_XXX.wav
  -> compose_audio.py
  -> result.wav + mix_manifest.json
  -> visualize_timeline.py
  -> timeline.png
```

各阶段职责如下：

- 文本预处理阶段：在故事中插入 `【音效描述】` 或直接和音效库对应的素材 `【SFX:asset_id 描述】` 标注。
- JSON 编排阶段：生成每个音效的类别、空间语义、持续时间、响度和淡入淡出参数。
- 空间化阶段：读取素材音频，裁剪代表性片段，使用 HRTF 进行双耳卷积。
- 合成阶段：按旁白分段时间叠加音效，并根据音效角色对旁白做轻微 ducking。
- 可视化阶段：绘制旁白和音效的时间线，辅助检查音效是否过早、过晚或过长。

## 三、程序运行与生成 Pipeline

项目提供了一键运行脚本 `scripts/run_pipeline.py`，可以从故事文本直接生成最终音频和时间线图。运行时需要先进入项目所在工作目录，并确认 Python 依赖、音效库、HRTF 数据库和可选的 TTS 模型已经准备好。

### 1. 环境准备

本项目使用机器感知实验已有的 `mp` conda 环境运行：

```bash
cd /home/keyako/rhx
conda run -n mp pip install -r mp/final_proj/requirements.txt
```

如果使用大语言模型进行故事标注、JSON 编排和素材选择，需要配置 DeepSeek API：

```bash
export DEEPSEEK_API_KEY="你的 API Key"
export DEEPSEEK_MODEL="deepseek-chat"
export DEEPSEEK_API_BASE="https://api.deepseek.com/v1"
```

如果使用 Piper 生成中文旁白，还需要安装 `piper` 命令，并准备 `.onnx` 模型。例如项目中的模型路径为：

```text
mp/final_proj/tts_models/piper/zh_CN-huayan-medium/zh_CN-huayan-medium.onnx
```

HRTF 数据库默认读取路径由 `scripts/common.py` 中的 `DEFAULT_HRTF_DIR` 指定，由于此部分基于 lab2，当前默认位置为：

```text
mp/exp2/PKU-IOA HRTF database/
```

如果 HRTF 数据库放在其他目录，可以在运行时通过 `--hrtf-dir` 手动指定。

### 2. 一键生成完整结果

当任务目录中已经有 `origin.txt` 时，可以使用下面的命令完整运行 Pipeline：

```bash
conda run -n mp python mp/final_proj/scripts/run_pipeline.py \
  --task forest_demo \
  --marker-policy hybrid \
  --spatial-strategy semantic \
  --match-strategy llm \
  --tts piper \
  --piper-model mp/final_proj/tts_models/piper/zh_CN-huayan-medium/zh_CN-huayan-medium.onnx \
  --tail-pad-sec 1.5 \
  --force-tts
```

其中 `--task forest_demo` 表示输入和输出都位于：

```text
mp/final_proj/tasks/forest_demo/
```

运行完成后，该目录会生成或更新以下关键文件：

- `expand.txt`：插入音效标注后的故事文本。
- `available_assets.json`：程序扫描到的可用音效素材。
- `missing_effects.json`：故事需要但素材库中缺失的声音。
- `jsons/effect_XXX.json`：每个音效的空间与混音编排。
- `sounds/effect_XXX.wav`：HRTF 空间化后的音效文件。
- `narration/segment_XXX.wav`：TTS 生成的旁白分段。
- `narration/manifest.json`：旁白分段的时间信息。
- `mix_manifest.json`：音效叠加到旁白中的时间信息。
- `result.wav`：最终双声道有声书片段。
- `timeline.png`：旁白和音效的时间线可视化结果。

如果希望从外部文本文件新建任务，可以加入 `--input` 参数：

```bash
conda run -n mp python mp/final_proj/scripts/run_pipeline.py \
  --task my_demo \
  --input /path/to/story.txt \
  --marker-policy hybrid \
  --spatial-strategy semantic \
  --match-strategy llm \
  --tts piper \
  --piper-model mp/final_proj/tts_models/piper/zh_CN-huayan-medium/zh_CN-huayan-medium.onnx \
  --tail-pad-sec 1.5 \
  --force-tts
```

此时程序会把 `/path/to/story.txt` 复制为 `tasks/my_demo/origin.txt`，再继续执行后续生成流程。

### 3. 分步骤运行 Pipeline

为了调试和展示每个阶段，也可以按脚本逐步运行。

第一步，生成带音效标注的故事：

```bash
conda run -n mp python mp/final_proj/scripts/preprocess_story.py \
  --task forest_demo \
  --marker-policy hybrid
```

第二步，把音效标注转换为结构化 JSON：

```bash
conda run -n mp python mp/final_proj/scripts/generate_effect_jsons.py \
  --task forest_demo \
  --spatial-strategy semantic
```

第三步，根据 JSON 渲染空间化音效：

```bash
conda run -n mp python mp/final_proj/scripts/render_spatial_sounds.py \
  --task forest_demo \
  --match-strategy llm
```

第四步，合成旁白和音效：

```bash
conda run -n mp python mp/final_proj/scripts/compose_audio.py \
  --task forest_demo \
  --tts piper \
  --piper-model mp/final_proj/tts_models/piper/zh_CN-huayan-medium/zh_CN-huayan-medium.onnx \
  --tail-pad-sec 1.5 \
  --force-tts
```

第五步，生成时间线图：

```bash
conda run -n mp python mp/final_proj/scripts/visualize_timeline.py \
  --task forest_demo \
  --width 14
```

这种分步方式适合课程报告展示，因为每一步都能对应一个明确的中间产物，也便于在某个阶段听感不理想时只重跑局部流程。

### 4. 离线调试方式

如果没有 API Key，或者只想验证程序能否完整跑通，可以使用 mock 和规则匹配模式：

```bash
conda run -n mp python mp/final_proj/scripts/run_pipeline.py \
  --task demo_mock \
  --mock \
  --match-strategy rule \
  --tts none \
  --skip-visualization
```

该模式会使用关键词规则生成音效标注和 JSON，并用静音方式估计旁白时长。它不能代表最终听感，但可以快速检查目录结构、JSON 生成、音频渲染和混音逻辑是否连通。

### 5. 结果检查方法

完整运行后，可以通过以下命令检查生成结果：

```bash
cat mp/final_proj/tasks/forest_demo/expand.txt
cat mp/final_proj/tasks/forest_demo/jsons/effect_001.json
cat mp/final_proj/tasks/forest_demo/mix_manifest.json
ls -lh mp/final_proj/tasks/forest_demo/result.wav
ls -lh mp/final_proj/tasks/forest_demo/timeline.png
```

检查时重点关注三点：第一，`expand.txt` 中音效是否出现在合理的叙事位置；第二，`effect_XXX.json` 中的 `spatial_semantic`、`spatial` 和 `mix` 是否符合故事语义；第三，`timeline.png` 中音效是否和旁白时间线对齐，是否存在过长尾音或过密音效。

## 四、关键实现方法

### 1. 故事音效标注

系统在 `preprocess_story.py` 中实现故事标注。使用 LLM 时，提示词要求模型保留原文，只在适合的位置插入全角方括号标注，并限制每句话最多一个音效。为了减少素材错配，系统提供三种素材约束策略：

- `open`：允许自由生成音效标注，适合分析故事理论上需要哪些声音。
- `constrained`：只允许使用真实存在的素材 ID，适合最终演示。
- `hybrid`：匹配到素材的音效进入后续流程，未匹配需求记录到 `missing_effects.json`。

这种设计把“创意需求”和“工程可实现性”分开：系统既能保留故事中需要但当前没有素材的声音，也能避免最终音频出现明显错误的素材匹配。

### 2. 音效 JSON 结构化

`generate_effect_jsons.py` 会从 `expand.txt` 中提取标注，为每个音效生成独立 JSON。项目默认使用 `semantic` 空间策略：LLM 只输出离散标签，例如 `front_left`、`near`、`approaching`，再由程序映射为方位角、距离和运动轨迹。

这种方式比让 LLM 直接生成连续数值更稳定。程序中维护了语义到数值的映射表，例如 `left` 对应 270 度，`right` 对应 90 度，`approaching` 对应从远到近的动态轨迹。对于混音，系统根据音效类别和角色生成默认参数，例如背景声持续更久、淡入淡出更平滑，冲击类音效响度更高。

### 3. HRTF 空间化渲染

`spatial_engine.py` 负责核心空间音频处理。系统读取 PKU-IOA HRTF 数据库中的左右耳脉冲响应，对单声道素材分别进行卷积，形成双声道输出。静态声源使用固定方位和距离；动态声源会把音频分块，在起点和终点之间插值方位角、仰角和距离，从而模拟移动声源。

在渲染前，系统会对素材做三个预处理：

- 转为单声道并重采样到目标采样率。
- 根据 RMS 能量裁剪出最具代表性的片段。
- 根据混音参数添加淡入淡出，减少突兀切入和切出。

### 4. 旁白与音效混音

`compose_audio.py` 负责最终合成。系统先把带标注的文本拆成旁白段和音效事件，旁白可由 Piper TTS 生成，也可在离线模式下用静音占位。音效不是简单拼接，而是按照故事中的位置叠加到旁白轨上。

对于 `during` 或 `before` 类型的音效，系统会加入一定 pre-roll，让声音可以略早于对应文本出现。混音时还会根据音效角色对旁白做轻微 ducking，避免关键音效被旁白完全盖住。最终结果会进行峰值归一化，减少削波风险。

### 5. 时间线可视化

`visualize_timeline.py` 读取旁白 manifest、混音 manifest 和音效 JSON，生成 `timeline.png`。图中展示每段旁白和每个音效的开始时间、持续时间、角色类别和运动标签。如果音效因为 `tail_pad_sec` 被截断，图中会用虚线标记。这个可视化结果对课程展示和调试都很有帮助。

## 五、实验与结果

项目目录中包含多个任务样例，例如 `forest_demo`、`red_hat`、`horse_pass_by` 等。以 `forest_demo` 为例，系统可以从原始故事生成带音效标注的文本，进一步生成若干 `effect_XXX.json`，再输出空间化音效、旁白分段、最终混音和时间线图。

典型输出包括：

- `expand.txt`：可人工检查的音效标注文本。
- `jsons/effect_XXX.json`：每个音效的空间和混音编排。
- `sounds/effect_XXX.wav`：空间化后的双声道音效。
- `narration/manifest.json`：旁白分段及其起止时间。
- `mix_manifest.json`：音效叠加时间线。
- `result.wav`：最终有声书片段。
- `timeline.png`：可视化检查图。

从目前的结果来看，系统已经能够把一个文本故事转化为结构完整的音频工程产物。

## 六、不足与改进方向

当前系统仍然是原型，主要不足包括：

- 素材库规模较小，故事中复杂或细腻的声音经常缺少合适素材。
- 音效插入时间主要依赖文本顺序和启发式规则，尚未精确对齐句内动作。
- 动态 HRTF 通过分块插值实现，移动连续性和距离感仍有进一步优化空间。
- 混音参数主要由规则生成，缺少自动响度分析和主观评价反馈。
- LLM 标注偶尔会过度添加音效，仍需要更严格的叙事节奏控制。

后续可以从以下方向改进：

- 扩充并分类管理本地音效素材库，建立更可靠的标签系统。
- 引入 forced alignment 或语音时间戳，让音效与具体词语或句子更精确同步。
- 增加响度标准化、频段避让和自动压缩，提升最终混音质量。
- 对不同 HRTF 参数、空间策略和混音策略做主观听感评测。
- 构建简单 Web 或桌面界面，让用户可以试听、拖动时间线并手动微调。

## 七、总结

本项目实现了一个完整的文本到空间音频生成原型，把大语言模型的文本理解能力与传统音频信号处理方法结合起来。系统不仅能自动生成音效标注和空间参数，还能完成素材匹配、HRTF 渲染、TTS 旁白合成和时间线可视化。虽然当前结果仍需要人工听感检查和素材补充，但它已经证明了“文本语义驱动空间声音设计”的基本可行性，也为后续更精细的自动化有声书制作提供了工程基础。
