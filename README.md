# EAR-MAG · 事件约束下的多模态立场可控生成

输入事件背景、意见命题、指定立场和语言，输出短评、图片及可选的视频。项目研究两个问题。哪些真实素材适合直接展示？无法复用时，检索到的场景描述能否帮助冻结模型画出更符合事件的细节？

[实验设计与论文对照](05_从EAIG4SD到事件约束图文生成.md) · [杭州公交试跑](杭州公交试跑.md) · [预测数据契约](schemas/PredictionOutput.schema.json)

## Streamlit 多智能体调试平台

使用 Python 3.11–3.13，在项目根目录执行。首次启动可以直接用虚构样例，无需密钥。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dashboard.txt
python -m streamlit run streamlit_app.py
```

打开 [本机控制台](http://127.0.0.1:8501)。从“单步调试”开始查看检索排名、原始返回与选图理由。编辑提示词后可保留上游结果，从选定阶段重跑。选择“全部四种模式”进行同样本对照。实验历史支持导出 HTML、CSV 和 JSONL。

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

打开 `outputs/synthetic/index.html` 查看结果。示例会本地构造一条虚构的图书馆预约命题、正反两种立场和一张示意图。四种主方法共输出 8 条预测，额外的配对试验生成 4 组候选。依赖装好后演示无需联网。缺少私人杭州公交数据时，对应集成测试会跳过。

**默认模型为模拟后端。** 模板文案、占位媒体和模拟审核只验证程序行为。模拟模式下多候选固定取首张，语义分数为空。可通过 `configs/openlux.yaml` 切换到真实服务。真实生图、视频及 GPU 推理仍需在目标环境验证。

## 方法和比较

```mermaid
flowchart LR
    A[背景与命题] --> B[解析事实和查询]
    B --> C[按事件检索并过滤屏蔽项]
    C --> D{能直接展示吗}
    D -->|可以| E[复用原件并撰写评论]
    D -->|不能| F[筛选场景线索并生成候选]
    F --> G[单图或三项评分与图重排]
    E --> H[盲审图文]
    G --> H
    H -->|需要修复| I[修改文本或画面]
    I --> H
    H -->|通过| J[可选视频]
```

图像直接展示和提取视觉参考使用不同的条件。带水印的图可贡献场景描述。屏蔽项、已知冲突、被否决的原图及其同源记录不能作为回退参考。参考描述不能扩展事实白名单。主流程最多取两条参考，实际使用的候选来源、提示、排序与入选编号单独记录于 `outputs/<实验名>/<方法>/generation/`，保留原 D2 预测格式。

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

## 使用自有数据

按下文数据契约准备 `data/mock` 或传入 `--data`。人工盲测导出额外需要 human_reference.jsonl。只有另行获得完整本地数据与 wheelhouse 离线依赖包时，才使用 `sh verify_offline.sh`。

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
| pure_retrieval | 选取检索素材，围绕画面写作。无匹配媒体允许空 | 只复用原视频 | 无 |
| always_generate | 内部证据可用，禁止展示检索图和外部搜索 | 只从生成图片制作 | 有 |
| full_adaptive | 选图或生成，检索图冲突可回退 | 优先复用合适的视频，否则使用通过检查的图 | 有 |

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
| eval_dataset.jsonl | 一行一个 EvalSample。要求命题为 opinion，指定支持或反对、语言和隔离表 |
| internal_media_kb/kb_text.jsonl | KBTextItem，record_id 唯一。可用 stance_by_proposition 以完整命题为键记录不同立场 |
| internal_media_kb/kb_media.jsonl | KBMediaItem，media_id 唯一。media_path 相对 internal_media_kb。关键帧建议填 parent_video_id，有屏蔽视频且缺少所属关系时丢弃该帧 |
| icl_examples.json | 可选 JSON 对象数组。只放允许使用的非测试示例，演示使用三条独立编写的策略示例 |
| human_reference.jsonl | 仅导出盲测时读取。每行有 sample_id、record_id、text 和可空的 image_path、video_path，路径相对参考表。参考记录必须列入本题屏蔽表 |

检索先限制事件并过滤记录、图片、视频和父视频，再执行 BM25Plus 与余弦相似度混排。默认余弦使用词频向量，中文按单字与双字切分。可开启语义嵌入服务。检索材料只用作观点和画面参考，事实白名单取自背景。检索与导出时均检查屏蔽 ID，不能替代上游对异名近重复、多语言翻译或同源素材的判重。

文案与画面分别返工。盲审仅接收背景、命题、语言、文本和重编码后的图像字节。目标立场由本地规则单独比较。默认最多检查两次，末轮不再生成。保留各轮独立文件，优先保留相关且通过的版本。若所有轮都失败，仍交付得分最高的图文及失败记录，跳过视频。仅检索图实际转入生成才计跨路径回退。同一路径图文双修不计入该分母。M8 预览统计最终选中生成图、相关且立场一致、无媒体冲突、事实分至少 3 的回退项。分母为零时返回 null。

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

切换到 `full_adaptive` 时请换实验名。该模式可以直接选用检索图片。视频默认关闭，按需加 `--enable_video` 启用 4 秒 Vidu 视频。检索默认使用本地知识库。将 `embedding_model` 设为 `text-embedding-3-small` 会把查询和候选文本发给平台。联网搜索需要另配下表的检索网关。第四部分的裁判模型保留给独立评测。

### 自定义网关

复制 `configs/base.yaml` 修改模型名并通过 `--config` 指定。通用网关的地址和密钥从以下环境变量读取。真实服务会收到相关输入，切换前先确认数据授权、费用及模型部署。禁止将第四部分的裁判 `gpt-6.1-sol` 配置为内部模型。

| 变量或选项 | 服务契约 |
|---|---|
| EAR_LLM_BASE、EAR_LLM_KEY 和 EAR_VLM_BASE、EAR_VLM_KEY | 两套 OpenAI 兼容基础 URL 与凭据，需支持 Chat Completions 的 JSON 对象输出，VLM 还需支持内嵌 JPEG |
| EAR_T2I_URL、EAR_T2I_KEY | 完整 POST 地址。api 模式发送 model、prompt、negative_prompt。images_api 模式把负向约束合入 prompt，仅发送 model 和 prompt，适配兼容的 Images 接口 |
| EAR_I2V_URL、EAR_I2V_KEY | 完整 POST 地址，发送 model、image（JPEG data URI）、prompt、duration（4 秒） |
| EAR_WEB_URL、EAR_WEB_KEY | 可选检索网关。接收 event_id、text_query、visual_query，返回 texts 和 media 数组，逐条附 source_url。网关需将媒体缓存到知识库相对路径，结果来源另存于各方法 sources 目录 |
| EAR_EMBEDDING_URL、EAR_EMBEDDING_KEY | 设置 embedding_model 后启用。接收 model 和 input 字符串数组，返回 data 数组及各项 index、embedding |

媒体接口接受原始图片或视频字节、含 b64_json 或 HTTPS url 的 JSON 对象，也接受 data 数组的首项。异步接口需返回 status 和同源 status_url。原厂格式不同时可在网关转换。选择 `t2i_backend: diffusers` 或 `i2v_backend: diffusers` 可接本地模型目录，另装匹配的 torch、diffusers、transformers、accelerate 和视频导出依赖。需使用兼容的管线签名和帧数。实际厂商及 GPU 环境尚未联调。

`--no-mock_llm` 同时启用真实写作和盲审，`--no-mock_media` 启用真实媒体。分开设置可测试单类服务。Web 和嵌入独立于这些开关，默认都关闭。正式运行还需第二部分发布的数据和第四部分确认的 D2 契约。
