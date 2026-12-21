# EAR-MAG · 事件约束下的多模态立场可控生成

输入事件背景、意见命题和指定立场，输出短评、图片及可选的视频。项目研究两个问题。哪些真实素材适合直接展示？无法复用时，检索到的场景描述能否帮助冻结模型画出更符合事件的细节？

[实验设计与论文对照](05_从EAIG4SD到事件约束图文生成.md) · [预测数据契约](schemas/PredictionOutput.schema.json)

## Streamlit 多智能体调试平台

使用 Python 3.11–3.13，在项目根目录执行。首次启动可以直接用虚构样例，无需密钥。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dashboard.txt
python -m streamlit run streamlit_app.py
```

打开 [本机控制台](http://127.0.0.1:8501)。导入 `data/paper_20261215_kb` 后，可在事件库选择“论文评测 · 24事件完整库”。从“单步调试”开始查看检索排名、原始返回与选图理由。编辑提示词后可保留上游结果，从选定阶段重跑。选择“全部四种模式”进行同样本对照。实验历史支持导出 HTML、CSV 和 JSONL。

[小组操作指南](dashboard/README.md) 包含 Windows 安装、VS Code 启动、OpenLux 配置、数据目录与回放说明。默认离线，真实模型调用可能产生费用。实验和数据留在各自电脑上。

## 命令行快速运行

使用 Python 3.11–3.13，在项目根目录执行。仓库仅包含代码、配置和研究说明，不包含社媒数据、模型权重、密钥、离线依赖安装包或评分答案。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.demo
python -m pytest -q
```

打开 `outputs/synthetic/index.html` 查看结果。示例会本地构造一条虚构的图书馆预约命题、正反两种立场和一张示意图。四种主方法共输出 8 条预测，额外的配对试验生成 4 组候选。依赖装好后演示无需联网。

**默认模型为模拟后端。** 模板文案、占位媒体和模拟审核只验证程序行为。模拟模式下多候选固定取首张，语义分数为空。可通过 `configs/openlux.yaml` 切换到真实服务。真实生图、视频及 GPU 推理仍需在目标环境验证。

## 方法和比较

### 五阶段多智能体流程（支持 `image` / `video` 双模态并行）

通过 `--modality image|video` 选择实验。`image` 输出文案和图片，`video` 输出文案、**一张底图**和**由该图生成的视频**。视频实验统一使用单图 I2V，默认 5 秒、16:9、720p。

1. **确定底图和文案**。正式配置 `configs/openlux_video.yaml` 默认从 `outputs/paper_image_live` 按方法和 `sample_id` 读取定稿，核对数据集、身份、立场、语种及隔离记录。四个主方法、B5 和 B7 共复用 600 对图文。缺图或身份不符会报错。SCMAPR 单独优化方案并生成开场图。
2. **从头运行时先做图文实验**。未配置 `video_image_exp` 时，各方法执行自己的图文流程。主方法从背景提取事实和观点，执行事件内隔离检索。自适应路由会选择直接用图、参考合规线索生成或纯文本生图。多候选重排和换图都在底图定稿前完成。
3. **固定图文**。原图逐字节保存到 `<方法>/images/`。视频输入按比例缩放，必要时补黑边，保留完整构图。视觉模型根据图片和短评描述可见主体的自然动作，图表或静物可用轻微运镜。SCMAPR 使用其优化方案中的动作。
4. **单图生成**。只把这一张图和动作提示送入 `/ent/v2/img2video`。不复用原视频，不传多张参考图，不回退文生视频。MP4 保存到 `<方法>/videos/`。D2 的 `output` 同时保留 `image_path` 和 `video_path`，`video_source` 固定为 `i2v_generated`。
5. **分开记录审核**。`full_adaptive` 和 `always_generate` 保留图文阶段的 `trace.critic_history` 和 `internal_critic_passed`。视频另抽 3 帧盲审，有画面问题时固定底图和文案，仅重试动作，保留得分最高的视频。`<方法>/i2v/<sample_id>.json` 记录图像及视频哈希、实际提示词和适用的视频审核记录。复用图文的耗时及 token 仅计视频阶段，SCMAPR 计入首图生成，比较总成本时需另加各方法原图文成本。

### 对比方法（图文 9 种 / 图视 7 种）

| 方法 | 运行入口 | 路径 |
|---|---|---|
| `zero_shot` | `python -m scripts.run_batch --mode zero_shot` | 直接生成短评和配图，视频由配图生成（支持 `--modality image\|video`） |
| `pure_retrieval` | `python -m scripts.run_batch --mode pure_retrieval` | 复用检索图片并围绕素材写作，视频由该图生成 |
| `always_generate` | `python -m scripts.run_batch --mode always_generate` | 可使用内部文本证据，图片或视频始终生成 |
| `full_adaptive` | `python -m scripts.run_batch --mode full_adaptive` | 统一三级自适应路由、盲审与回退 |
| B2 `eaig_adapted` | `python -m scripts.run_eaig_baseline` | 纯多候选生图与三维图重排（`--budget 3` 或 `9`，真实模式需本地 `--clip_dir`） |
| B4 `newsimages_adapted` | `python -m scripts.run_baselines --baseline newsimages_adapted` | 适配 NewsImages 的文字到图片检索（传 `--clip_dir` 与 `--require-clip` 启用本地 OpenCLIP） |
| B5 `caption_rag` | `python -m scripts.run_baselines --baseline caption_rag` | 使用检索描述引导生成图片，再按需做单图 I2V（支持 `--modality image\|video`） |
| B7 `rule_based_hybrid` | `python -m scripts.run_baselines --baseline rule_based_hybrid` | 以固定阈值决定复用原图或生成底图（支持 `--modality image\|video`） |
| B8 `llm_i_adapted` | `python -m scripts.run_llm_i` | 严格五原则适配层 |
| 视频基线 `scmapr_adapted` | `python -m scripts.run_scmapr` | 适配 SCMAPR（ACL 2026 Findings）五阶段提示词优化，先生成开场图，再做 I2V |

B1 是四种主方法的第二组闭源配置。将 `scripts.run_batch` 的 `--config` 切换为 `configs/openlux_alt.yaml`，或用一键入口选择 `--suite main4` 并传入同一配置。B1 使用独立的 `--exp_name`，主配置使用 `configs/openlux.yaml`。

B8 原样透传 `--system-prompt-file` 提供的系统提示，使用原生多轮工具调用，独立于 EAR-MAG 的 Agent、路由、盲审和 ICL 示例。工具接入同一套事件内隔离素材库，生图统一使用 `T2IEngine`，真实运行要求 `gpt-image-2.5-sunburst`。

### 配对试验

配对试验参考了 [EMNLP 2025 的候选图生成与筛选方法](https://aclanthology.org/2025.emnlp-main.1004/)。在同一条无检索短评上构造两组相同预算的候选。两组共享基础提示、增强提示和筛选规则。仅 `eaig_visual_evidence` 获得检索到的图像描述，`eaig_adapted` 无此输入。样本缺少合格线索时，增强组的参考列表为空。该试验独立于四种主方法。

```sh
python -m scripts.run_eaig --data outputs/synthetic/fixture \
  --predictions outputs/synthetic/predictions_zero_shot.jsonl \
  --budget 9 --exp_name library_pair9
python -m scripts.specificity --data outputs/synthetic/fixture --exp_name synthetic
```

- `--budget` 可选 3 或 9。每个样本最多生成两倍预算的图片。结果保存在 `outputs/<实验名>/paired_results.jsonl`。每个组单独缓存，参数改变请换实验名。若仅需生成计划或导入第三方评分，用 `python -m scripts.eaig_pair --help`。
- 主流程可通过 `--generation_candidates 3` 或 `9` 启用多图生成，影响 always_generate 与 full_adaptive，默认每轮 1 张。仅 full_adaptive 的生图阶段接收图像参考。
- 真实多候选运行另需 `python -m pip install -r requirements-clip.txt`，配置 `clip_dir` 为本地 CLIP 模型目录，包含适合目标语言的处理器、配置和 safetensors 权重。只读本地权重。CLIP 相关性与原图、独立图像描述的命题和立场判断用于图重排。配对实验中 Diffusers 共享对应种子，外部图片 API 未保证种子控制。真实配对需非模拟的 zero_shot 文案、配置中两个 mock 开关均为 false，并显式传入 `--config` 和 `--live`。
- `scripts.specificity` 单独审查四种主方法的最终图片。默认仅统计缺失、占位和未评图片。使用配置了视觉服务的 `--config`、`mock_llm: false` 和 `--live` 才发起评分。评分输入仅包含背景、命题和图片。分值 0–3 分别表示错误或无关、通用场景、命题机制、机制与可核验的事件细节。分布与缺图数分开统计，未评项不计入均值。该内部诊断不替代独立评估。

## 24 事件知识库与 D2 交接

每条任务自动识别语言。依次读取背景和命题开头的 16 个汉字或英文字母，跳过日期数字、标点和空格。出现至少两个汉字或全部为汉字时按中文处理，其余按英文处理。旧输入中的 language 字段会被忽略，预测结果仍记录识别出的语言。

从项目根目录运行。用覆盖 24 个事件的原始标注包建立独立检索库，再将它与评测包导入新目录。`build_kb` 支持传入多个目录或压缩包，也可用 `--event-map` 对齐事件 ID。已有同一评测包的 `eval_dataset.jsonl` 时，可用 `--only-events` 在建库阶段过滤并检查事件覆盖。

```sh
python -m scripts.build_kb "$HOME/Downloads/24事件原始标注包" \
  --out data/paper_source/internal_media_kb
python -m scripts.import_eval "$HOME/Downloads/评测集.zip" \
  --kb data/paper_source/internal_media_kb --out data/paper_20261215_kb
```

导入保留原包中的全部任务，包括标注需重采的事件，并沿用原始任务 ID 作为 `sample_id`。评分文件、原始参考媒体和 `task_index.json` 保存在同级的 `data/paper_20261215_kb_scoring`。导入按屏蔽 ID、来源网址、规范化后相同的文本和字节相同的媒体排除参考项。查看 `batch.json` 确认覆盖和 `kb_ready`。真实四模式要求每个事件有文本或可检索图片，且整库有图片。省略 `--kb` 可做四模式离线联调，真实调用仅开放 `zero_shot`。

用一键入口离线生成图文方法（`--suite all8` / `--suite all9`）或视频方法（`--suite video_all`，包含 4 主方法 + `caption_rag` + `rule_based_hybrid` + `scmapr_adapted`）、逐方法自检并导出 D2。它把运行结果、自检状态和导出路径写入 `outputs/<实验名>/deliverable_manifest.json`。首次核对运行计划可追加 `--dry-run`。使用 `--limit` 试跑时，本次运行跳过 D2 导出。真实图文运行使用 `--config configs/openlux.yaml`，真实视频运行使用 `--config configs/openlux_video.yaml`（默认 5 秒、16:9、720p，可通过 `--video_duration 5..10` 调整）；启用本地 OpenCLIP 检索及 B2 真实三维重排时，另传 `--clip_dir models/openclip-vit-b-32`（`models/` 不入库，需先安装 `requirements-clip.txt` 并将含 `model.safetensors` 的权重放到本地目录）。

```sh
# Text + Image（9 方法）
python -m scripts.run_paper_deliverables --data data/paper_20261215_kb \
  --exp_name paper_check --suite all9 --no-enable_video --export-d2

# 从上面的离线定稿生成模拟视频（7 方法，5s / 16:9 / 720p）
python -m scripts.run_paper_deliverables --data data/paper_20261215_kb \
  --exp_name paper_video_check --suite video_all --video_image_exp paper_check --export-d2

# 正式数据只预检，不调用模型。旧 paper_video_live 的 4 条结果单独保留。
python -m scripts.run_paper_deliverables --data data/paper_20261215_kb \
  --config configs/openlux_video.yaml --suite video_all --exp_name paper_video_i2v \
  --video_image_exp paper_image_live --dry-run --export-d2
```

也可逐个调用入口，在同一实验名下生成、自检，再统一导出。

```sh
python -m scripts.run_batch --data data/paper_20261215_kb \
  --exp_name paper_check --mode all --no-enable_video
python -m scripts.validate_outputs --data data/paper_20261215_kb \
  --exp_name paper_check --mode all
python -m scripts.run_eaig_baseline --data data/paper_20261215_kb \
  --exp_name paper_check --budget 3 --audit
python -m scripts.run_baselines --data data/paper_20261215_kb \
  --exp_name paper_check --baseline all --audit
python -m scripts.run_llm_i --data data/paper_20261215_kb \
  --exp_name paper_check --audit
python -m scripts.export_eval --data data/paper_20261215_kb \
  --exp_name paper_check --mode all_present
```

`all_present` 对实验目录中已有预测的方法逐一校验并导出。每个方法交付 `outputs/<实验名>/evaluation_<simulation或live>_<方法名>.jsonl`，主键为原始 `task_id`，`output` 内媒体路径相对项目根目录。本仓库交付第三部分的生成结果、本地自检和 D2 导出。第四部分由独立评测侧按 `task_id` 关联参考答案并执行评分。

## 使用自有数据

按下文数据契约准备 `data/mock` 或传入 `--data`。旧版 scripts.export_blind_eval 额外需要 human_reference.jsonl。只有另行获得完整本地数据与 wheelhouse 离线依赖包时，才使用 `sh verify_offline.sh`。

```sh
python -m scripts.run_batch --mode all --exp_name run01 --enable_video --workers 2
python -m scripts.validate_outputs --mode all --exp_name run01
python -m scripts.preview --exp_name run01
python -m scripts.export_blind_eval --exp_name run01
```

从项目根目录使用 `python -m` 运行。后续示例默认已激活虚拟环境。通过 `--data` 指定包含评测集和知识库的同一目录。默认是 `data/mock`。

| --mode | 文案与图片 | 视频打开时 | 盲审 |
|---|---|---|---|
| zero_shot | 单次直接写文案和生图提示，跳过检索 | 从生成图片制作 | 无 |
| pure_retrieval | 选取检索素材，围绕画面写作。无匹配媒体允许空 | 以检索图为底图生成视频 | 无 |
| always_generate | 内部证据可用，禁止展示检索图和外部搜索 | 只从生成图片制作 | 有 |
| full_adaptive | 选图或生成，检索图冲突可回退 | 用定稿图片生成视频 | 有 |

### 批次管理

- `--mode all` 顺序运行四种方法。线程数由 `--workers` 控制。输出保存在 `outputs/<exp_name>/predictions_<mode>.jsonl`，媒体路径相对项目根目录。复用媒体逐字节复制，保留原扩展名。新图片为 PNG，新视频为 MP4。
- `--limit 2` 适合先跑前两条，取消该参数即可续跑。质检要求完整覆盖。关闭视频用 `--no-enable_video`，例如 `python -m scripts.run_batch --mode all --exp_name text_image --no-enable_video`。
- 批处理通过单写入线程逐条 flush 和 fsync。解析失败会带反馈重试最多两次，其他故障按 `sample_retries` 重试。失败项记录在 `errors_*.jsonl`，修复后重新执行原命令。中断导致的半行另存为 `.partial`。请勿同时启动两个进程写同一批次。
- 续跑核查数据表、提示词摘要及核心配置。修改模型、数据、提示词或开关后请换实验名。代码或原始媒体改变也应新建实验，清单未给所有二进制文件做版本跟踪。
- `scripts.validate_outputs` 核对输入身份、四种模式的路径限制、候选和选中 ID、父记录与关键帧、原件字节、图片格式、视频首帧与生成时长、盲审决策和最优轮次。检查通过后生成 `audit_<mode>.json`。完整四模式用 `audit_all.json`。
- `scripts.export_blind_eval` 需要四份完整预测和人工参考。它打乱顺序、清理文本 URL 和常见账号提及、重新命名媒体、清除图片和视频容器元数据。只向评分人提供 `blind/public`。私有映射 `blind/private_key.jsonl` 和内部预览含答案。再次导出前需另存原盲测目录，避免评分编号错位。视频画面、字幕、声音、图内水印和缺失媒体仍可能暴露来源，正式盲测前应人工复核。

## 数据准备和对接

原始数据构建脚本只读 `<root>/E_*/data/cleaned.json` 和同事件的 `media/`。在新目录构建可避免影响演示包。

```sh
python -m scripts.build_mock_from_cleaned --root "$HOME/Desktop/毕设" --out data/rebuilt --seed 42
python -m scripts.run_batch --data data/rebuilt --exp_name rebuilt --mode all
python -m scripts.validate_outputs --data data/rebuilt --exp_name rebuilt
```

正式数据可以直接按下表准备，跳过演示数据构建。结构见 `schemas/*.schema.json` 和对应 Pydantic 模型。

| 相对数据目录的路径 | 契约 |
|---|---|
| eval_dataset.jsonl | 一行一个 EvalSample。要求命题为 opinion，指定支持或反对并提供隔离表 |
| internal_media_kb/kb_text.jsonl | KBTextItem，record_id 唯一。可用 stance_by_proposition 以完整命题为键记录不同立场 |
| internal_media_kb/kb_media.jsonl | KBMediaItem，media_id 唯一。media_path 相对 internal_media_kb。关键帧建议填 parent_video_id，有屏蔽视频且缺少所属关系时丢弃该帧 |
| icl_examples.json | 可选 JSON 对象数组。只放允许使用的非测试示例，演示使用三条独立编写的策略示例 |
| human_reference.jsonl | 仅导出盲测时读取。每行有 sample_id、record_id、text 和可空的 image_path、video_path，路径相对参考表。参考记录必须列入本题屏蔽表 |

检索先限制事件并过滤记录、图片、视频和父视频，再执行 BM25Plus 与余弦相似度混排。默认余弦使用词频向量，中文按单字与双字切分。可开启语义嵌入服务。检索材料只用作观点和画面参考，事实白名单取自背景。检索与导出时均检查屏蔽 ID，不能替代上游对异名近重复、多语言翻译或同源素材的判重。

文案与画面分别返工。盲审读取背景、命题、语言要求、文案和重编码后的图像字节，由本地规则单独比较目标立场。默认最多检查两次，末轮保留现有候选。保留各轮独立文件，优先选取相关且通过的版本。若所有轮都失败，仍交付得分最高的图文及失败记录。图文模式的附加视频会跳过该条，独立视频实验使用已定稿的图文并单独审核视频。路由遥测在检索图实际转入生成时记录跨路径回退。

## 接入真实服务时的配置

### OpenLux

`configs/openlux.yaml` 继承离线配置中的检索参数，显式启用真实文本、图文审核和图片生成。三者及可选的视频、向量接口共用一枚 OpenLux 令牌。请求固定发往 `https://api.openlux.ai`。环境变量 `OPENLUX_API_KEY` 优先。也可以在项目根目录的 `.env.openlux-path` 中写一行已有密钥文件的绝对路径。程序只读取该文件中的 `OPENLUX_API_KEY=...`，不会执行文件内容。不要提交密钥或本机路径。

```sh
python -m scripts.check_openlux            # 本地检查，仅读取配置与凭据
python -m scripts.check_openlux --online   # 只读账号模型列表，无法确认余额或实际生成效果
```

先运行上面的离线演示构建虚构样本。下面的命令**会向平台发送样本内容，可能产生费用**。它使用一条样本测试写作、绘图与审核，单条样本可能调用多次模型。

```sh
python -m scripts.run_batch --config configs/openlux.yaml --data outputs/synthetic/fixture --exp_name openlux_one --mode always_generate --limit 1
```

切换到 `full_adaptive` 时请换实验名。该模式可以直接选用检索图片。视频默认关闭，按需加 `--enable_video` 启用附加的单图 Vidu 视频。检索默认使用本地知识库。将 `embedding_model` 设为 `text-embedding-3-small` 会把查询和候选文本发给平台。联网搜索需要另配下表的检索网关。第四部分的裁判模型保留给独立评测。

### 自定义网关

复制 `configs/base.yaml` 修改模型名并通过 `--config` 指定。通用网关的地址和密钥从以下环境变量读取。真实服务会收到相关输入，切换前先确认数据授权、费用及模型部署。禁止将第四部分的裁判 `gpt-6.1-sol` 配置为内部模型。

| 变量或选项 | 服务契约 |
|---|---|
| EAR_LLM_BASE、EAR_LLM_KEY 和 EAR_VLM_BASE、EAR_VLM_KEY | 两套 OpenAI 兼容基础 URL 与凭据，需支持 Chat Completions 的 JSON 对象输出，VLM 还需支持内嵌 JPEG |
| EAR_T2I_URL、EAR_T2I_KEY | 完整 POST 地址。api 模式发送 model、prompt、negative_prompt。images_api 模式把负向约束合入 prompt，仅发送 model 和 prompt，适配兼容的 Images 接口 |
| EAR_I2V_URL、EAR_I2V_KEY | 完整 POST 地址，发送 model、image（JPEG data URI）、prompt、duration、resolution |
| EAR_WEB_URL、EAR_WEB_KEY | 可选检索网关。接收 event_id、text_query、visual_query，返回 texts 和 media 数组，逐条附 source_url。网关需将媒体缓存到知识库相对路径，结果来源另存于各方法 sources 目录 |
| EAR_EMBEDDING_URL、EAR_EMBEDDING_KEY | 设置 embedding_model 后启用。接收 model 和 input 字符串数组，返回 data 数组及各项 index、embedding |

媒体接口接受原始图片或视频字节、含 b64_json 或 HTTPS url 的 JSON 对象，也接受 data 数组的首项。异步接口需返回 status 和同源 status_url。原厂格式不同时可在网关转换。选择 `t2i_backend: diffusers` 或 `i2v_backend: diffusers` 可接本地模型目录，另装匹配的 torch、diffusers、transformers、accelerate 和视频导出依赖。需使用兼容的管线签名和帧数。实际厂商及 GPU 环境尚未联调。

`--no-mock_llm` 同时启用真实写作和盲审，`--no-mock_media` 启用真实媒体。分开设置可测试单类服务。Web 和嵌入独立于这些开关，默认都关闭。正式运行还需第二部分发布的数据和第四部分确认的 D2 契约。
