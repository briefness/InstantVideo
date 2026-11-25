# Seedance

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![FFmpeg](https://img.shields.io/badge/FFmpeg-required-007808?logo=ffmpeg&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2ea44f)

一个可恢复、可验证的 AI 短视频生产流水线。输入一句中文需求，即可完成生产计划、分镜、视频片段、转场、调色、配乐、口播、字幕和多平台导出。

项目通过火山引擎 Ark 调用 Seedance 2.0 Mini，并同时提供 Web 工作台和 CLI。它不会把长提示词直接交给视频模型，而是先编译为可验证的生产计划，再按镜头顺序生成和验收。

> [!IMPORTANT]
> 本项目是非官方实现。模型可用性、接口参数和价格以[火山方舟官方文档](https://www.volcengine.com/docs/82379)为准。真实生成会调用付费服务。

## 成片示例

https://github.com/user-attachments/assets/abfd9e19-f63f-427c-8dd5-d67ad66afc87

该样例由本项目完成生产计划、分镜、片段生成、验收、后期与导出；成片 33.5 秒，输出规格为 480p、16:9。[下载原始 MP4](https://github.com/briefness/InstantVideo/releases/download/demo-20260803/final.mp4)。

## Web 工作台

![Seedance Web 工作台](assets/screenshots/seedance-studio.jpg)

工作台可创建任务、查看已有工作区、跟踪镜头进度、恢复中断任务，以及预览和下载成片。它直接复用 CLI 的 `VideoPipeline`、运行账本和恢复规则，不维护第二套生成逻辑。

```bash
python web_server.py
```

打开 <http://127.0.0.1:8765>。服务默认只监听本机地址；关闭浏览器不会中断服务端正在执行的任务。

## 选择审查模式

跨镜承接同时核对完整前镜历史与本镜画面；连续动态近复制属于核心衔接问题，两种模式都会停止。相似背景或静止画面本身不等于动作重演。该检查提供反证，不能保证模型生成质量。[离线依据与范围](docs/validation/sequence-reuse-offline-20261117.md)。

网页新建任务时可手动选择，默认是**严格模式**。两种模式都执行内容审查，并沿用当前模型、素材、预算和正式生成流程。

| 模式 | 遇到审查问题时 |
| --- | --- |
| 严格（默认） | 任一审查不通过或证据不确定，停止后续生成和整片导出，保留已有素材。 |
| 正常 | 已分类的构图、站位、屏幕方向、风格节奏或有限采样时间问题可以带警告继续；核心事件、身份、因果、物体状态、动作衔接及技术/数据问题仍停止。 |

CLI 使用 `--delivery-mode strict`（兼容原值 `reviewed`）或 `--delivery-mode normal`。例如：

```bash
python main.py "你的影片需求" --delivery-mode normal --plan-only \
  --no-planning-repair --take-policy single_pass --paid-take-budget 0
```

上述命令只做文本规划，仍可能产生文本模型费用，不提交视频。正常模式不跳过审查，不把失败改写为通过；网页、运行账本和 `delivery_report.json` 保留具体警告，成片标为“有审查警告”。两种模式遇到审查拒绝均不会自动追加视频重拍。模式随工作区保存，恢复时不能切换，也不能把历史严格模式的失败素材直接当作正常模式已通过。正常模式提高对轻微质量偏差的容忍度，不能保证必定生成或内容完全达标。离线验证见[审查模式验收记录](docs/validation/review-modes-20261117.md)。

使用创作前已冻结目标的正常模式分镜时，导演自行安排的切镜景别可以保留为构图警告。两次观察冲突或无法确认时，程序保留原始证据并继续核对其他要求。用户指定的景别、关键动作、身份和因果仍按各自目标指定的单镜、切点或整片范围验收。历史构图分歧只有在相同工作区能验证完整的两份原始响应、目标合同及媒体指纹时才能离线重算。

文字创作的目标在规划时标记所需的画面范围。单镜审查核对本镜承担的动作和结果。动态衔接核对引用上一镜末段和本镜开头；剪辑产生的切换效果和全片目标在拼接后、交付前核对。两种模式共用这份证据要求。正式运行会按需调用已配置的视觉审查模型，工作区的 `assembly_reviews/` 保存剪辑问题、样本时间、媒体摘要及原始回答，交付报告引用通过的核对记录。

## 兼容已有预览片流程

已有 `preview` 工作区仍可恢复，CLI/API 保留 `--delivery-mode preview` 兼容入口；网页新任务只提供严格与正常两种模式。预览流程沿用已配置的模型、正式规划、镜头顺序和实际尾帧衔接，生成各段后自动拼接、处理音画并导出 `preview.mp4`。此模式只检查技术可用性，不逐镜调用视觉验收，也不把计划中的动作结果冒充实际观察；人物、动作和运镜均为待验收。

```bash
# 仅规划，不提交视频；交付方式随工作区保存
python main.py "约15秒，三段连续的双人舞" --plan-only \
  --delivery-mode preview --take-policy single_pass --paid-take-budget 0
```

预览片不等于合格成片。`delivery_report.json` 分别记录技术检查和内容验收状态。预算不足、远端状态不明、损坏视频或必要素材缺失仍会停止；不会用重复片段补齐。付费授权仍须另行明确，`single_pass` 每镜最多一次提交；本地导出失败后恢复复用已有片段。`--resume` 沿用原交付方式，不允许把旧失败任务自动改成预览模式。未指定时仍采用原有 `reviewed` 逐镜验收流程。

需要单次文本规划验收时，同时使用 `--plan-only --no-planning-repair --paid-take-budget 0`。`--no-planning-repair` 禁止初稿失败后的 JSON 修复和分镜重写，并随工作区保存；它与限制视频提交的 `--take-policy single_pass` 是独立参数。失败会保留原始文本响应与检查结果，恢复沿用原策略。未传此参数的历史任务保留原有规划行为。

新的文字自由创作共用逐镜规划流程：先冻结故事、人物与场景对象，再承接上一镜的实际创作状态，最后审查并投影生成请求。普通多人物表演、无人产品展示不需要虚构交互指标；密集动作仍保留原定工作量。这个流程可能比旧的批量分镜增加文本调用，但不以自动重写或重复视频提交换取通过。旧任务没有新协议标记时保留原合同，已失败的原稿不会自动迁移成已通过方案。

动作表达区分主体自身的主动表演、对外部对象的作用、位置过渡和状态停留。操作物体造成的状态变化有独立语义，不必写成冲击命中。相同含义贯穿创作、生成请求和审查；类型合法仍不代表事件完成，人物、因果、目标和镜头要求继续按证据检查。这项改动经过离线链路验证，不保证模型每次分类正确或成片质量达标。

## 核心能力

- **风格与导演方法进入正式流程**：主题描述或 `--style` 中的表达要求由同一次意图解析选择具体方法，保留原文依据和取舍理由；同一选择进入故事、分镜、普通/安全生成请求与后期。首批接入 8 种风格、8 位导演对应的 12 种通用方法，完整研究见[风格库](docs/cinematic-style-atlas.md)与[导演方法库](docs/director-method-atlas.md)。明确的硬切和仅现场声要求会约束自动转场与自动配乐；显式提供的音乐文件仍优先。未选择时保留旧行为，不改变模型、动作配额或时长分配。离线验证保证契约传递，尚不代表模型已实现相应电影质感。
- **结果只判定一次**：新创作按人物和物体记录可观察结果，无需作者同时决定验收重要性。所有结果候选完整交给独立审查；可替换细节仍用于生成，必要结果才成为执行义务。待审稿不能提交付费视频，旧任务保持原有含义。
- **动作速度与密度分开**：明确的主体快慢、正常播放或慢镜头要求独立进入创作、生成与验收合同；密集事件、快速运镜和 Fast 模型名称不会被当作主体速度。连续动作可以共同完成一个剧情作用，新的伤害和结局仍须明确创作；不通过后期倍速冒充动作改善。该能力保证要求传递，不保证生成模型的武打观感。
- **结构化生产计划**：先解释完整需求的重心、节奏和明确结局，保存原文依据，再冻结时长与镜头职责。解析失败会停止，不按关键词降级猜测。
- **创作与执行共用控制域**：新创作请求将有界整数及明确声明的离散控制量编译为枚举，与本地解码共用定义。动作相对时间预算采用十分位选择，实际帧时间仍由编译器分配；旧稿不迁移、不修写。自由文本仍需本地检查，结构正确不代表成片动作一定实现。正常/严格模式均遵守此边界，见[离线验收记录](docs/validation/authoring-domains-20261117.md)。
- **动作时间预算**：密集动作按节拍的实际交互时段校验，不把整镜时长算作打斗时间；入场、停顿、运镜和结果保持分开计时。
- **采样观察与动作时长分离**：新编译稿的测时审查只引用实际采样帧，单帧见证不算作正持续时长，连续活动按采样边界计算上下界、重叠取并集。索引越界、重复、跨事件范围在解码时停止；同帧因果先后无法确认属于语义不确定。逐镜和整片共用计时器，严格模式停止，正常模式仅按既有质量策略保留警告；坏来源、核心动作缺失和已确认逆序不会获准。旧原始记录不改写，详见[离线验收记录](docs/validation/sampled-timing-20261118.md)。
- **统一动作合约**：用 Action Contract 表达接触、定向路径、区域与间接作用；多事件各自保留执行者、目标、作用与反应时刻、可见结果，允许角色交替，不再把连续动作压成一次接触。
- **连续性传递**：无缝接续保留首帧约束，有意切镜使用状态参考并允许新构图。人物裁剪和剪辑区间末帧用于本地观察；Fast 生成引用对应的官方原始视频及人物/时间定位，只有官方完整尾帧可承担原图首帧，不把本地加工图冒充受信原件。
- **身份基准与动作历史分离**：新运行保留固定身份锚点供独立审查，续拍优先使用最近已接受镜头中的清晰人物观察。状态和身份可以共同引用同一官方原视频，避免为了认人反复带入首段动作。观察缺失则保留上次可靠引用，拒绝片段不推进，文件损坏不静默回退；恢复按已接受记录重建，旧运行保留原策略。
- **跨镜动作承接**：新运行在切镜处保留动态原片；若剪辑选到了原片末端且有可用的官方尾图，可同时提供末端状态参考。验收比较上一镜及实际使用的原视频：除了近似逐帧复制，也检查换取景后多个运动细节是否在相同的相对时间再次出现。明确的重演在严格和正常模式都会停止；没有找到匹配不能证明动作一定推进。[原片回放、适用条件与限制](docs/validation/reframed-continuation-20261119.md)。
- **按实际状态续拍**：在提交前检查真实尾帧与已验收终态。旧模式仅调整入场过渡；v6 表现编舞还可调整首个交互的进入路径，但参与者、作用结果、后续节拍、结局和运镜保持不变。方案与尾帧哈希落盘，恢复复用同一方案，不兼容时暂停。
- **完整保留跨镜来源**：新续拍请求把共同使用的动作来源存入单份目录，通过有序引用关联目标、动作和空间上下文，发送前验证可完整还原。不会截断证据或放大容量上限；真正超限时在调用前停止，并保存 `continuations/context_diagnostics/` 大小诊断。严格与正常模式共用此机制，历史缓存保持原协议。见[离线验收记录](docs/validation/continuation-context-20261117.md)。
- **区分编舞建议与硬要求**：v6 将精确复现与表现编舞分开；后者允许路径和节奏变化，仍需证明每次作用、反应和状态变化，并以实际时间证据计算交互密度。原始需求单独验收，旧任务不自动放宽。
- **明确身份参考绑定**：可在首次视频执行前准备本地定妆素材。系统验证图片、角色 ID 和内容哈希，并按实际请求顺序绑定图片编号。缺少素材会记录为文字起拍；已绑定素材失效不能静默丢弃或换绑。[准备格式与边界](docs/director-execution.md#2026-10-29制作意图执行与验收分层)
- **可执行运镜**：结构化主运镜、速度、起止景别和轴线进入普通请求、安全重试、验收与指纹；无法识别的主运镜在提交前报错。
- **双层质量检查**：执行技术质量检查和可选的时序语义验收，失败只允许有限、定向的处理。
- **付费提交前硬门**：在调用 Provider 前校验模型、分辨率、画幅、时长、生成链、Action Contract 投影与视觉锁，配置或编译结果不完整时直接停止。
- **安全恢复**：持久化任务 ID、提示词指纹、合约签名、参考职责和验收上下文，避免恢复时重复提交付费任务。
- **可审计失败证据**：把 Provider、技术 QA、语义验收和状态错误记录为结构化证据，并从 `run_manifest.json` 只读派生 Take、尝试与失败模式统计。
- **完整后期链路**：自动完成规格统一、转场、BGM、TTS、LUT、字幕与多平台导出。按分镜时长剪辑，不额外添加片头；动作片硬切以保留招式时间。
- **双入口**：Web 工作台和 CLI 共享同一套流水线与工作区格式。

## 工作原理

```text
用户需求
  -> 完整语义意图与原文依据
  -> 生产计划与故事骨架
  -> 分镜详情与生成前就绪校验
  -> 严格顺序视频生成
  -> 技术 QA + 可选语义验收
  -> 已接受终态交接到下一镜
  -> 规格统一 / 转场 / 音频 / 调色 / 字幕 / 导出
```

对动作镜头，系统把准备、作用、结果与范围外主体拆到结构化合同中。Provider 提示词、安全重编译、语义验收和定向重拍共享同一合同投影，避免为单个题材添加关键词补丁。

恢复时，已接受的本地片段只会在验收上下文匹配时复用；上下文变化会先触发离线复核。远端未决任务只轮询原任务，不重新提交。已返回但本地下载或技术 QA 失败的任务会停止，避免隐式重复扣费。

新运行在整片通过技术检查后保存 `delivery_checkpoint.json`。若随后平台导出中断，正式 `--resume` 直接复用该母版和已完成导出，只补做缺失或损坏的平台文件，不重新规划、生成视频、合成口播或混音。成片与导出以 SHA-256 绑定原检查结果；母版或记录损坏时保留现场并停止。该能力不改变内容验收状态，也不为没有检查点的旧工作区补造证明。实现与离线故障验证见 [OpenMontage 借鉴与交付恢复](docs/validation/openmontage-delivery-offline-20261104.md)。

失败统计不解析可能变化的自然语言错误信息，也不维护第二套账本。只有已接受 Take 可以推进 Canonical State；失败模式按同一提示词指纹聚合，样本不足时明确返回 `insufficient_evidence`，不会把单次失败推断成结构性问题。

15 秒密集动作请求分为三个 5 秒片段，每镜至少 3.5 秒主体交互，末镜至少留 0.5 秒确认已建立的结果。新 v5 计划在明确要求结局时，将最低事件配额分配为 2/3/1，避免把受击倒下计作另一招；没有明确结局时仍为 2/2/2。程序固定镜头槽位、编译动作时间，模型只写动作原因与结果。创作接口使用严格 JSON Schema，失败不整稿重试或降级普通 JSON。普通请求、安全重试和验收使用同一时间契约；中间事件缺失不能由最终结果替代。70%、事件配额和 0.5 秒是当前工程默认值，不是已验证的最佳节奏。

上述能力属于正式 `VideoPipeline`，不是样片专用脚本。新多事件运行依次解析意图、冻结故事身份、逐镜创作，并在付费前独立审查动作语义；检查覆盖每个节拍，证据由程序从原字段取回，拒绝时停止而不改稿。审稿报告绑定稿件、模型和版本，恢复复用并校验，不一致时停止。结构通过不等于语义正确，模型审稿也可能误判。离线测试证明协议、请求传递、恢复和媒体拼接，不证明真实模型的理解准确率或电影级观感。实现依据、验收边界和 GitHub 参考见 [导演执行闭环](docs/director-execution.md)。

可使用 `python main.py "15秒动作短片需求" --plan-only --paid-take-budget 3` 先生成并审查完整分镜。该模式只调用文本模型，不预约或提交视频任务；计划保存在输出工作区。确认后用 `python main.py --resume <工作区路径>` 执行同一计划，不重写分镜。新多事件创作对支持的 Seed 模型显式开启思考；提取和既有短输出调用保留原设置。思考参数不能保证创意或动作一定正确，仍需通过独立检查与真实画面验收。

需求解释的依据由原文语句限定，模型只能选择，不再自由拼接引文；动作响应与作用方式使用同一组合法组合约束生成和校验。相对时间权重作用于完整镜头，只有最低交互时间、单动作下限和结果停留要求不满足时才调整。失败的意图返回与安全错误分类保存在工作区，便于重放，不记录接口异常中的请求头。临时用 `LLM_MODEL` 选择文本模型时，恢复该计划也应使用相同模型，避免审核指纹失配。

新事件计划在存在多个场景编号时，还会独立核对实际地点归属，避免模型逐镜编号导致同地点丢失尾帧参考。`scene_binding_review.json` 保存绑定依据和稿件指纹，`execution_storyboard.json` 保存执行用的场景归属；原分镜和动作文字不改写。真正换地点仍保持独立，归属不确定或新绑定会改变已提交镜头时停止。恢复只复用与原稿一致的绑定；这一步判断地点语义，不代表视频已经保持人物或动作一致。

## 动作预演（离线实验）

已有编导动作稿时，可通过 `python -m tools.prepare_authored_run <动作稿.json>` 离线导入新工作区，再用 `main.py --resume <工作区> --plan-only` 做相同的独立语义检查。导入默认视频预算为零，保留署名和输入指纹，不覆盖自动创作失败记录；后续生成、验收、连续性与拼接仍走正式流程。输入格式与辅助创作示例见 [紫禁·借势归锋](examples/zijin_directed/README.md)。辅助编导的成功不代表自动分镜已稳定。

正式流程也可准备动作参考：在需求中明确要求骨架/建模动作参考，或使用 `--motion-control reference_motion`。同一工作区自动进行数值规划、几何校验和 FFmpeg 导出；模型规划最多纠正一次，恢复时复核文件且不重复规划。数值规划调用文本模型，视频预算为零不代表文本模型免费。Web API 接受相同 `motion_control` 参数；默认 `auto` 遵循冻结需求，`text_guided` 不得覆盖已明确的参考要求。

`execution_control.json` 记录实际的文字或参考视频模式，`motion_preparation.json` 记录来源和准备结果。没有托管地址时停在 `prepared_unbound`，保留真实 `reference.mp4`；超出下述 v1 范围时返回 `unsupported`。两者都不会隐式退回文字生成或消耗视频 Take。现有上传/素材绑定工具用于后续接入；不会自动购买存储或上传素材。

Fast 正式流程在同场景、已接受原片的动态续拍中自动规划动作接入。程序从成片实际选取的剪辑末端测量运动，估计摄影机位移，再按下一镜已有的动作、重音和停顿生成短时姿态轨迹。macOS 可用系统 Vision 测量关节，其他环境或姿态不可辨时使用可追踪的物体特征。动作图使用前镜二维坐标，新机位仍由当前分镜决定。Fast 使用普通参考图接收轨迹，原始素材继续承担身份和状态参考。精确首帧、图位已满或缺少可靠运动时，可在提交记录的 `motion_match_transport` 查看实际采用的方式。

已存的运行可在本机用同一套计算回放剪辑点。以下命令在新目录导出原速 MP4、动作图和测量 JSON，输入为运行目录和下一镜编号。

```bash
python -m tools.match_previs output/RUN_ID --shot 2 --output output/preview-shot-2
```

这个单镜衔接预演先播放原片末段，再显示下一镜开头的骨架或特征点。短时动作预测结束后，游标按原速走完整个分镜，圆点大小表示当下的计划重音。Fast 实际执行的动作及换机位后的衔接，仍需对照生成的两段原片核验。

新分镜需要测量交互时长时，验收会逐个事件、逐个采样点记录「活动」「非活动」或「未知」。程序依据连续的活动观察和实际帧时间计算时长范围。未知样点会中断已确认的持续段。

需求指定「连续 17 秒」时，系统在提交前检查分镜里是否排得出一整段。逐镜生成后按实际剪辑顺序合并有证据的相邻区间，硬切两侧都采到持续动作才可接续。叠化期间的可见性单独保留为未确认。「累计 17 秒」允许多段相加，重叠时间只计一次。普通模式和严格模式都要求实测下界达到明确指定的秒数。运行目录中的 `film_rhythm_review.json` 可查看区间、镜头来源和上下界。

要在本地回放已归档的动作采样，可运行以下命令。报告按原片哈希选取证据，对齐原审查的采样帧，列出像素变化、可归属于各事件的观察点和交互时长上下界。只有像素变化时，动作状态记为未知。镜头合同的判定与相对创作计划的时长差距分别报告。报告写在原运行目录之外，保留当时的验收结论。

```bash
python -m tools.offline_sample_activity output/RUN_ID --shot 1 --output output/shot-1-activity.json
```

如要在生成前观看整份分镜的走位、回应节拍和机位，可直接导出整片预演。命令仅读取分镜，在指定的新目录写入 `previs.mp4` 和逐镜时间线。画面使用简化的人物或物体表示计划运动，原片中的实际动作仍需单独验收。

```bash
python -m tools.storyboard_previs --storyboard output/RUN_ID/storyboard.json --output output/film-previs
```

新建 Fast 续拍会把上一镜测得的关节动势带入下一镜开场。已定位的双足演员使用关节骨架排演。切点可辨认的关节保留实测位置，遮挡部分按演员体型建模；记录中可以区分实测关节和建模关节。只有位置证据的道具仍使用轮廓。两位演员按冻结的节拍走位、伸手和同时应答，接触戏利用已安排的走位接近对方，摄影机按分镜景别和合演范围取景。正式流程将动作和运镜渲染成 24 fps 的二维预演，保存在运行目录的 `successor_previs/`。恢复已提交镜头时使用当时的预演版本和文件指纹。

网页创建运行时可以选择「动作组」，终端使用 `--crew auto|action|wuxia|off`。默认为 `auto`。导演意图选择武侠风格时启用动作指导和武术指导，一般动作、歌舞或肢体喜剧可自动启用动作指导。也可用 `--crew wuxia` 直接指定两项职责。

动作指导在编写分镜前统筹走位、同场表演、快慢和镜头交接。武术指导为虚构人物设计可跨镜辨认的银幕身法。角色设定可以选用均衡、绵延、悬停或重音鲜明的运动质感；没有单独指定时沿用动作组的基础质感。正式分镜、拍摄请求和动态预演读取同一份角色设定。明确绑定的精确参考动作优先。岗位共用已有的规划调用，配置随运行保存。

在自由编排的交互镜头中，预演分别表现发起者和回应者怎样抵达重音、何时回收。普通与安全提交文本按人列出当拍职责、重音时间和收势。生成模型的实际表现仍由返回画面验收。

如已有直接对外提供 HTTPS 文件的静态目录，可配置 `SEEDANCE_PREVIS_PUBLIC_DIR` 和对应的 `SEEDANCE_PREVIS_PUBLIC_URL`。正式流程自动发布内容寻址的 MP4，并在提交前核验远端字节。请求中的 `previs_video` 标明下一镜预演的实际视频编号，上一镜原片仍用于人物和起始状态。无托管时，`previs_frames` 表示实际发送的是按时间排列的关键帧图。Fast 的多视频容量限制仍然生效，无法同时容纳所需视频时会在提交前停止。

新编排且已托管的 Fast 动态预演续拍使用一条视频时间线。系统从上一镜原片量取剪辑点的姿态和动势，把人物外观观察和选定的起始画面分别编成静态参考图，再将本镜的表演、响应和运镜渲染到唯一的参考视频。较小的观察图用中性边框补足输入尺寸，保留原观察像素。原片留在本地供相邻镜头重演核对。请求记录保存原片、观察图、实际送出图片和预演的指纹；恢复已提交任务时沿用当时的素材协议。

派生观察按普通图片接受供应商审核，原视频的信任资格只适用于原件。含真人人脸的参考须使用方舟支持的肖像素材渠道。Fast 接受参考视频，未提供逐关节锁定参数，动作和摄影的实际执行仍须核对返回原片。[方舟素材指南](https://docs.volcengine.com/docs/ark/seedance-portrait-asset-guide?lang=zh) · [Fast 模型能力](https://docs.volcengine.com/docs/ark/seedance-2-0?lang=zh)

本机安装 `cloudflared` 后，也可在 `.env` 设置 `SEEDANCE_PREVIS_HOST=quick_tunnel`，与静态托管二选一。系统只对外提供当前预演 MP4，核对公网读回的 SHA-256，保留上一段官方原片和既有构图参考。直接生成时，托管随生成调用结束。提前预检时，独立托管进程在预检退出后继续提供同一个地址，租期一小时。本机须保持在线。正式提交重新读取该地址并核验文件，托管失效或文件不符时在付款预算预留前停止。[Cloudflare 临时隧道说明](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

准备恢复尚未提交的冻结镜头时，传入本轮运行目录和镜号。预检使用该目录的冻结文件和前段验收记录，经正式生成流程在本机截获方舟 SDK 的创建请求。报告记录实际视频操作数的次序、内容指纹、地址指纹和到期时间。有效期内再次预检和正式恢复都使用同一地址。过期后须显式重新预检。整个预检不预留视频预算，也不向方舟发出创建请求。

```bash
python -m tools.preflight_successor_video output/RUN_ID --shot 2 --frozen --output output/NEW_PREFLIGHT
```

若临时链接在租期内失效，可在这条冻结预检命令中加入 `--renew-host`。预检为同一内容指纹重新取得地址，核验成功后替换租约；已提交镜头继续沿用原任务记录。

回查已有提交记录的历史镜头时，可使用下列命令核对当时的请求与素材。

```bash
python -m tools.preflight_successor_video output/RUN_ID --shot 2 --output output/NEW_PREFLIGHT
```

用已有两段原片和已保存的实际请求离线复核，可运行 `python -m tools.replay_successor_previs output/RUN_ID --shot 2 --output output/NEW_DIRECTORY`。输出包括原速预演、关键帧和请求对照。旧运行缺少逐拍数值轨迹时，回放按历史分镜几何关系推导粗略走位，并在报告中标记来源。

对于实际提交过动态预演的运行，加上 `--aligned` 可输出带时间码的原速四画面对照。上排是上一镜原片和本镜返回原片，下排是实际提交的冻结预演和新版本地预演。四格各自从零秒开始，方便比较动作是否重演。

可在生成前先用二维骨架编排一个双人接触动作，检查关键帧、接触位置和反应顺序。当前版本支持**独立镜头、固定机位、两个双足角色、一次直接接触**；不会自动把复杂打斗简化成模板，也不会把预演当成已生成或已验收的视频。

```bash
# 检查示例：不需要 API Key，不调用生成服务
python -m tools.motion_previs validate \
  --storyboard examples/contact_previs/storyboard.json \
  --plan examples/contact_previs/motion.json

# 导出 4 秒预演视频、关键帧拼图、逐帧坐标和实验方案
# output 父目录须已存在；已有目标目录不会被覆盖
python -m tools.motion_previs render \
  --storyboard examples/contact_previs/storyboard.json \
  --plan examples/contact_previs/motion.json \
  --output output/contact-previs
```

导出需要已安装的 Pillow、Pydantic、FFmpeg 和 ffprobe，无需 Blender、GPU 或额外模型。打开输出目录中的 `preview.mp4` 查看动作，`contact_sheet.png` 对照准备、接触、反应和收势。检查失败时退出码为 `2`，并给出原因。

自验同时检查真实编码画面：在采样时刻独立核对角色颜色、数值关节位置及前景像素，防止规格和哈希正确但内容黑屏、静止、倒放或位置错误。该检查用于受控骨架参考，不代替生成视频的语义验收。新工作区在参考视频旁保存 `motion_plan.json`；旧工作区缺失计划会明确停止，需从原预演包离线重新准备，不会自动重建或扣费。

另行导出无标注的 `reference.mp4`，供动作输入使用。生成接口支持绑定 `asset://` 视频素材或公网 HTTPS 文件直链，当前限定单镜头独立工作区，不能与首尾帧模式混用。文件、源分镜、模型与素材地址纳入提交和验收记录；变化后停止复用或恢复。

```bash
# 只准备本地工作区，默认预算 0，不上传、不生成
python -m tools.prepare_motion_run \
  --storyboard examples/contact_previs/storyboard.json \
  --package output/contact-previs --output-root output
```

也可给准备命令添加 `--video-url https://你的文件域名/不可覆盖的文件名.mp4`（实际地址须为 ASCII URL），无需先入库取得素材 ID。该步骤仍不访问链接；实际创建生成任务前才下载核对远端 SHA-256，失败则停止并释放预留预算。链接须无登录、无查询参数、无跳转且可公开读取；不接受私网地址。URL 方式不能与 `--asset-uri` 同时使用。

几何检查通过不代表 Seedance 会遵循预演。尚未执行付费对照实验；真实生成前还需要托管同一文件、配置可用模型，并明确授权预算。预演和离线准备不会推进 Canonical State。

自定义建模、输入格式、开源参考和验证边界见 [动作预演说明](examples/contact_previs/README.md)。

上传与对照实验现在也有独立入口，默认只做离线检查：

```bash
python -m tools.publish_motion_reference --package output/contact-previs
python -m tools.motion_experiment prepare \
  --storyboard examples/contact_previs/storyboard.json \
  --package output/contact-previs --output output/contact-experiment
python -m tools.motion_experiment check --experiment output/contact-experiment
python -m tools.motion_experiment report --experiment output/contact-experiment
```

默认准备三对、共六个零预算样本；检查返回阻塞是预期保护。后续明确执行时，上传工具使用条件 PUT 和 SHA-256 对象名，实验工具每个样本最多允许一个付费 Take，恢复只轮询原任务。支持原始 Take 导出、隐藏分组标签、人工帧号记录和汇总；不自动把技术通过记为动作正确。真实运行步骤见示例说明的“完整实验操作”。

评审支持明确的“未评／无法判断／已评”状态和双人分歧核对。可先运行 `python -m tools.motion_calibration build --output output/contact-review-calibration` 生成六个离线教学案例，再用 `score --bundle output/contact-review-calibration` 核对人工填写的评分表。空白表单保持未评估；校准包不属于真实生成结果，详细说明见“离线反例校准与双人复核”。

## 环境要求

- Python 3.11 或 3.12。Python 3.14 目前会触发 Ark SDK 的 Pydantic V1 兼容警告。
- [FFmpeg](https://ffmpeg.org/download.html) 与 `ffprobe`。
- 已开通 Seedance 2.0 Mini 的火山方舟 API Key。
- macOS 默认使用系统 `say` 生成口播；其他系统可配置豆包语音合成。

安装 FFmpeg：

```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt install ffmpeg
```

确认本地环境：

```bash
python --version
ffmpeg -version
python main.py --help
```

建议在独立虚拟环境中安装依赖，并运行 `python -m pip check`。不要在依赖不一致的共享环境中执行真实 API 验收；模块可以导入不代表运行环境完整可用。

## 快速开始

### 1. 安装依赖

```bash
python -m pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env`，至少填写：

```dotenv
ARK_API_KEY=your_ark_api_key
```

### 3. 启动 Web 工作台

```bash
python web_server.py
```

或者直接使用 CLI：

```bash
python main.py "制作一个15秒的视频，机器人在末日城市清除丧尸"
```

首次生成会创建独立的 `output/<run_id>/` 工作区。不要提交 `.env`、`output/` 或其中可能包含的私有媒体。

## CLI 用法

```bash
# 基础生成
python main.py "15秒咖啡品牌广告，从咖啡豆到拿铁的过程"

# 720p 与指定风格
python main.py "科技感产品介绍" --resolution 720p --style futuristic

# 竖版与指定导出平台
python main.py "旅行短视频" --ratio 9:16 --platforms tiktok instagram_reels

# 指定背景音乐
python main.py "运动品牌宣传" --music music/upbeat_electronic.mp3

# 限制本次运行允许提交的付费 Take 数量
python main.py "30秒末日动作短片" --paid-take-budget 8

# 从已有工作区恢复
python main.py --resume output/20260730_153000_123456
```

支持的输出规格：

| 类型 | 可选值 | 默认值 |
| --- | --- | --- |
| 分辨率 | `480p`、`720p` | `480p` |
| 画幅 | `16:9`、`9:16`、`4:3`、`1:1`、`3:4`、`21:9` | `16:9` |
| 平台 | `youtube`、`tiktok`、`bilibili`、`instagram_reels`、`instagram_feed` | `youtube`、`tiktok` |

请求 `720p` 时，生成链允许同模型降级到 `480p`。完整参数以 `python main.py --help` 为准。

## 配置

默认值由 [`.env.example`](.env.example) 和 [`config.py`](config.py) 共同定义。

| 变量 | 必填 | 说明 |
| --- | --- | --- |
| `ARK_API_KEY` | 是 | Ark 默认 API Key，供 LLM 与视频接口使用。 |
| `ARK_API_KEY_SEEDANCE` | 否 | 可选独立视频 Key；Agent Plan 直接复用 `ARK_API_KEY`。 |
| `ARK_BASE_URL` | 否 | 分镜 LLM 接口。 |
| `ARK_BASE_URL_SEEDANCE` | 否 | 共享 Key 默认跟随 `ARK_BASE_URL`；独立视频 Key 默认 `/api/v3`。显式 URL 优先。Agent Plan 应使用 `/api/plan/v3`。 |
| `SEEDANCE_MODEL` | 否 | 代码默认 `doubao-seedance-2-0-mini-260615`；Agent Plan 使用 `doubao-seedance-2.0-mini` / `doubao-seedance-2.0-fast` 等官方名称，不能混用接口与模型名。 |
| `LLM_MODEL` | 否 | 分镜文本模型，默认 `doubao-seed-2.0-lite`。 |
| `SEMANTIC_REVIEW_MODEL` | 否 | 语义验收模型，默认复用 `LLM_MODEL`。 |
| `SEMANTIC_REVIEW_ENABLED` | 否 | 是否启用语义验收，默认 `true`。关闭后仅记录技术验收。 |
| `SEMANTIC_REVIEW_IMAGE_DETAIL` | 否 | 语义验收图片细节级别，默认 `high`。 |
| `TTS_ENGINE` | 否 | `macos` 或 `volcano`，默认 `macos`。 |
| `TTS_VOICE` | 否 | macOS 口播音色，默认 `Tingting`。 |
| `VOLCANO_TTS_API_KEY` | 否 | 使用 `TTS_ENGINE=volcano` 时需要。 |

## 恢复与费用安全

真实生成会调用付费的 LLM、视频生成、可选语义验收和可选 TTS 服务。

要保留已验收的前段并重做后段，可运行
`python main.py --resume <父工作区> --redo-from-shot 2 --authorize-paid-takes 3`。
这条命令沿用冻结分镜和审查模式，在相邻的新工作区从第二镜执行到片尾。
新账本只计算本轮提交，每镜一次。重复相同命令会进入同一轮；也可直接对新工作区使用 `--resume`。
原片、审查记录和父账本均保留；父运行仍有未结算提交时会停止。

- `--resume` 使用原运行参数，不能同时覆盖画幅、风格、音乐、平台或付费 Take 预算。
- 已提交但未决的远端任务会记录不可变提交描述符；恢复时仅轮询同一任务 ID。
- 下载中断或已验收原片遗失时，恢复使用原任务 ID。已保存的原片指纹用于核对重新取得的文件。原片和收据均完好时，本地质检中断只重跑质检。
- 已接受镜头会复用；验收上下文变化时先离线复核，不降低质量门强行放行。
- 语义失败最多触发一次定向重拍；被拒片段不会成为后续镜头的状态或身份参考。
- `--paid-take-budget N` 在提交前预留授权并写入 `run_manifest.json`；轮询已有任务不消耗新预算。
- 只有已验收且成功提取的身份锚点才能重置 `Reference Chain Depth`。
- 本地物化或技术 QA 失败会显式停止，不授权恢复流程自动提交新的付费任务。

自动化测试不应使用真实 Key 或真实视频生成任务。

## 输出目录

```text
output/<run_id>/
├── storyboard.json          # 已确认的分镜
├── run_manifest.json        # 参数、镜头状态、恢复与验收元数据
├── generation_results.json  # 片段生成结果
├── shots/                   # 原始镜头、尾帧与生成谱系
├── normalized/              # 统一规格后的片段
├── semantic_reviews/        # 本地语义验收缓存
├── exports/                 # 平台导出文件
└── final.mp4                # 最终成片
```

工作区是恢复的唯一依据。移动或清理其中的 `run_manifest.json`、镜头、尾帧或谱系文件，会使恢复流程无法安全判断状态并主动停止。

新运行还保存私有的 `*_provider_output.json`、`*.material.json` 和 `submission_requests/`，
分别记录官方原始产物、观察图的来源定位、提交前最终请求证据。它们参与生成与恢复检查，
不能手工修改来源或从其他账号复制过来使用。原始URL通常只有24小时可访问，不能与30天产物信任期混淆；
当前使用23小时保守窗口，过期会在新提交前停止。长期复用须先按官方方式转存未修改原件。
人物隐私审核拒绝后不删参考、不改纯文本、不自动重试。详见[离线修复与能力边界](docs/validation/provider-materials-offline-20261104.md)。

## 项目结构

```text
seedance/
├── main.py                 # CLI 入口
├── web_server.py           # Web 工作台服务入口
├── web/                    # 原生 HTML、CSS 与 JavaScript 界面
├── config.py               # 支持规格、模型与运行默认值
├── pipeline/               # 分镜、合约、生成、验收、恢复与编排
├── tools/                  # Ark、FFmpeg、TTS、节拍与帧处理
├── prompts/                # 分镜系统提示词
├── luts/                   # LUT 调色文件
├── music/                  # 本地背景音乐库
├── assets/screenshots/     # README 截图
├── tests/                  # 离线测试
├── docs/adr/               # 架构决策记录
└── output/                 # 每次运行的独立工作区
```

主要代码入口：`main.py`、`web_server.py`、`pipeline/orchestrator.py`、`pipeline/storyboard.py`、`pipeline/generator.py`、`pipeline/run_state.py`。

## 测试

测试使用本地 fixture、模拟 Provider 和临时工作区，不会调用真实 Ark/Seedance API，也不会产生视频生成费用。

```bash
# 完整回归测试
python -m pytest -q

# Python 编译检查
python -m compileall -q pipeline tests

# Web 前端语法检查
node --check web/app.js
```

测试覆盖分镜合约、时长与规格约束、Provider 能力契约、付费提交前校验、动作因果、视觉不变量、结构化失败证据、生产统计、状态恢复、转场、音频时间线和 Web 适配层。离线行为评测矩阵覆盖 15/30 秒、action/product/balanced、单/多角色、同/跨场景、四种交互模式以及 normal/policy-safe 编译。

离线测试不会替代真实链路验收。发布前仍需在受支持的 Python 3.11/3.12 独立环境中验证真实视频生成、远程语义验收和所选远程 TTS。

## 架构约束

生产计划、Provider 提示词、语义验收和定向重拍必须共享同一 Action Contract，不得各自解释动作语义。Planned State、Observed State 与 Canonical State 相互分离，只有已接受 Take 可以推进 Canonical State。完整决策见 [`docs/adr/0001-single-action-contract-owner.md`](docs/adr/0001-single-action-contract-owner.md)。

## 已知限制

- Seedance 2.0 Mini 当前仅支持 `480p` 与 `720p`，不支持 `1080p`。
- 生成式视频仍可能出现主体漂移、复杂交互失真、文字渲染错误或物理因果不稳定。
- 语义验收会提高可靠性，但同时增加模型调用、运行时间与费用。
- 按观察状态调整起手动作也会调用配置的文本模型；没有观察证据时不虚构调整。它只处理同场景、使用真实尾帧、具有多段动作节拍的 active 镜头，不自动重写整个故事或修复已生成的错误动作。
- 新运镜验收版本不会把旧片段自动当作已满足新要求。已有远端任务若缺少所需续拍来源记录，会停止并保留原任务，不隐式重新生成；旧成片文件不受改写。
- 同场景连续性依赖上一镜已接受尾帧；尾帧不可用或被接口拒绝时，流水线会停止依赖镜头。
- Linux 和 Windows 默认没有 macOS `say`，需要配置豆包语音或接受无口播输出。
- 背景音乐和 LUT 依赖本地文件；文件缺失时会跳过对应处理或使用可用替代路径。
- 剪辑在提交前核算播放时长。精确时长保留全部镜头时间；近似时长只在允许的范围内采用重叠转场，余量不足时采用硬切。母版按剪辑时间线以 0.15 秒容差检查，横竖版默认等比适配并居中补边，保留边缘主体和已烧录字幕。
- 新运行完成逐镜验收后冻结剪辑输入。使用 `--resume` 可从未完成的本地步骤继续；已完成的片段规格化、混音、视觉处理和平台导出按文件指纹复用。若整片审查遇到超时、进程中断或响应截断，显式恢复会对相同剪辑重新请求未完成的审查项，保留各次记录。审查可能产生模型费用，恢复剪辑不会重新提交视频生成任务。

## 贡献

提交 Issue 时请附上复现命令、完整错误信息，以及可脱敏的 `output/<run_id>/run_manifest.json`。不要提交 `.env`、API Key、私有素材或完整付费生成产物。

提交 Pull Request 前请运行测试和编译检查。生成、恢复或验收相关改动必须使用模拟 Provider 覆盖，不得把真实付费生成作为自动化测试步骤。

## License

本项目基于 [MIT License](LICENSE) 发布。
