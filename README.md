# 基于文本故事的空间音频自动生成原型

本项目是一个课程项目原型，目标是把一段中文故事文本自动转换为带有空间感的有声书片段。系统会先在故事中插入音效标注，再把每个音效转换为结构化 JSON 编排，随后基于 HRTF 渲染左右耳空间化音效，并与 Piper 旁白进行 overlay 混音，最终生成 `result.wav` 和时间线可视化图 `timeline.png`。

## 功能概览

- 故事预处理：将 `origin.txt` 转换为带 `【音效描述】` 或 `【SFX:asset_id 描述】` 的 `expand.txt`。
- 音效结构化：为每个音效生成 `effect_XXX.json`，包含类别、位置语义、运动方式、混音参数等信息。
- 空间化渲染：根据 PKU-IOA HRTF 数据库对单声道素材进行双耳卷积，支持静态声源和动态移动声源。
- 素材匹配：支持 LLM 从本地音效库候选中选择素材，也支持无网络/API 时的规则回退。
- 旁白合成：支持 Piper TTS、espeak 或静音占位，并把音效按故事位置叠加到旁白轨道上。
- 结果检查：生成 `mix_manifest.json` 和 `timeline.png`，方便检查每段旁白与音效的时间关系。

## 项目结构

```text
final_proj/
  README.md                         # 项目说明
  report.md                         # 课程报告参考稿
  requirements.txt                  # Python 依赖
  scripts/                          # 核心流水线脚本
    run_pipeline.py                 # 一键运行入口
    preprocess_story.py             # 故事标注
    generate_effect_jsons.py        # 音效 JSON 编排
    render_spatial_sounds.py        # HRTF 空间化渲染
    compose_audio.py                # 旁白和音效混音
    visualize_timeline.py           # 时间线可视化
    spatial_engine.py               # 空间音频处理核心
  sound_library/                    # 本地音效素材库，通常不提交大文件
  tts_models/piper/                 # Piper 模型目录，通常不提交大文件
  tasks/
    task_name/
      origin.txt                    # 原始故事
      expand.txt                    # 插入音效标注后的故事
      available_assets.json         # 当前可用素材索引
      missing_effects.json          # 素材缺口记录
      jsons/effect_XXX.json         # 每个音效的结构化编排
      sounds/effect_XXX.wav         # 空间化后的音效
      narration/manifest.json       # 旁白分段清单
      mix_manifest.json             # 音效叠加时间线
      timeline.png                  # 可视化结果
      result.wav                    # 最终音频
```

## 环境准备

推荐在已有的 `mp` conda 环境中运行：

```bash
cd /home/keyako/rhx
conda run -n mp python mp/final_proj/scripts/run_pipeline.py --help
```

安装 Python 依赖：

```bash
conda run -n mp pip install -r mp/final_proj/requirements.txt
```

时间线可视化还需要 `matplotlib`，Piper 旁白需要系统中可执行的 `piper` 命令，以及 `.onnx` 模型和同目录的 `.onnx.json` 配置文件。

如果使用 LLM 阶段，需要设置 DeepSeek OpenAI-compatible API：

```bash
export DEEPSEEK_API_KEY="你的 API Key"
export DEEPSEEK_MODEL="deepseek-chat"
export DEEPSEEK_API_BASE="https://api.deepseek.com/v1"
```

未设置 API Key 时，脚本会在部分阶段使用 mock 或规则逻辑完成离线调试。

## 一键运行

已有任务目录和 `origin.txt` 时，可以运行：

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

从外部故事文本创建或覆盖任务：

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

运行结束后重点查看：

```bash
ls -lh mp/final_proj/tasks/forest_demo/result.wav
ls -lh mp/final_proj/tasks/forest_demo/timeline.png
cat mp/final_proj/tasks/forest_demo/mix_manifest.json
```

## 分步运行

1. 生成音效标注：

```bash
conda run -n mp python mp/final_proj/scripts/preprocess_story.py \
  --task forest_demo \
  --marker-policy hybrid
```

2. 生成音效 JSON：

```bash
conda run -n mp python mp/final_proj/scripts/generate_effect_jsons.py \
  --task forest_demo \
  --spatial-strategy semantic
```

3. 渲染空间化音效：

```bash
conda run -n mp python mp/final_proj/scripts/render_spatial_sounds.py \
  --task forest_demo \
  --match-strategy llm
```

4. 合成旁白和音效：

```bash
conda run -n mp python mp/final_proj/scripts/compose_audio.py \
  --task forest_demo \
  --tts piper \
  --piper-model mp/final_proj/tts_models/piper/zh_CN-huayan-medium/zh_CN-huayan-medium.onnx \
  --tail-pad-sec 1.5 \
  --force-tts
```

5. 单独生成时间线：

```bash
conda run -n mp python mp/final_proj/scripts/visualize_timeline.py \
  --task forest_demo \
  --width 14
```

## 关键参数

### `--marker-policy`

- `open`：允许 LLM 自由插入普通音效标注，适合探索故事中理论上需要的声音。
- `constrained`：只允许使用 `available_assets.json` 中存在的素材，适合避免素材错配。
- `hybrid`：推荐模式。能匹配的素材进入 `expand.txt`，缺素材的需求写入 `missing_effects.json`。

### `--spatial-strategy`

- `semantic`：推荐模式。LLM 输出离散空间语义，例如 `left`、`far`、`approaching`，程序再映射到 HRTF 参数。
- `direct`：LLM 直接输出角度、距离等数值，适合对照实验，但稳定性更依赖模型输出质量。

### `--match-strategy`

- `llm`：把候选文件名交给 LLM 选择最接近的本地素材。
- `rule`：使用文件名和关键词规则匹配，适合离线调试。

### `--tail-pad-sec`

控制旁白结束后最多保留多少秒音效尾音。默认建议为 `1.5`，可以避免最终音频在叙事结束后拖得过长。

## 离线调试

没有 API Key 或只想验证工程流程时，可以运行：

```bash
conda run -n mp python mp/final_proj/scripts/run_pipeline.py \
  --task demo_mock \
  --mock \
  --match-strategy rule \
  --tts none \
  --skip-visualization
```

该模式会使用关键词规则生成标注和 JSON，并用静音旁白或已有音频产物跑通流程。

## Git 管理说明

项目中的模型、音效库、生成的 wav、时间线图片和缓存文件通常体积较大，已经在 `.gitignore` 中排除。建议提交源码、README、报告、少量文本样例和必要配置；大文件素材可通过课程平台、网盘或单独压缩包交付。

## 当前局限

- 音效素材库规模有限，复杂故事容易出现缺素材或语义接近但听感不准确的问题。
- 音效插入时间主要依赖文本顺序和启发式 pre-roll，尚未做到精确对齐动作发生点。
- HRTF 渲染可以产生左右耳空间差异，但动态移动的平滑度和距离感仍有调参空间。
- 混音参数目前以规则为主，缺少自动响度均衡和主观听感评价闭环。
