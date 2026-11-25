本文汇总AngelSlim端侧模型的量化方案、体积、实测性能与部署方式，细节可跳转到对应仓库查看。

> 更新时间：2026-11-25。表中体积为 Hugging Face 仓库的实际文件大小（GiB）。

---

## 0. AngelSlim 与端侧低比特

### 0.1 AngelSlim 是什么

**[AngelSlim](https://github.com/Tencent/AngelSlim)** 是腾讯混元 AI Infra 团队开源的大模型压缩工具箱，我们的目标是做"更易用、更全面、更高效的大模型压缩工具"

我们覆盖四类模型 —— **LLM、VLM、Diffusion、语音（TTS/ASR）**，并沿四条技术线提供能力：

| 技术线       | 代表方法                                                                                                                                                                                                                                                                        |
| --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **量化**    | 低比特量化 [Tequila](https://arxiv.org/abs/2509.23809) / [Sherry](https://arxiv.org/abs/2601.07892) FP8-Static/Dynamic、INT8-Dynamic、INT4-GPTQ/AWQ/GPTAQ、NVFP4、LeptoQuant、[DAQ](https://arxiv.org/abs/2603.22324)                                                                 |
| **投机解码**  | [Eagle3](https://angelslim.readthedocs.io/zh-cn/latest/features/speculative_decoding/eagle/index.html)、[SpecExit](http://arxiv.org/abs/2509.24248)、[DFlare](https://angelslim.readthedocs.io/zh-cn/latest/features/speculative_decoding/dflare.html)（端到端最高 5.52×）、D-Cut、MTP |
| **稀疏注意力** | [Stem](https://angelslim.readthedocs.io/zh-cn/latest/features/sparse_attention/stem.html)（动态选 top-k key block 加速长上下文 Prefill）                                                                                                                                               |
| **其他**    | 蒸馏（支持全精度 HF 模型与 QAT 式量化模型）、VLM Token Compression 等                                                                                                                                                                                                                          |

我们在设计上强调三点：把主流算法集成进**统一框架**一键使用；持续产出**自研算法**并开源；以**端到端性能**为导向 —— 例如让 Qwen3-235B、DeepSeek-R1 这类模型能在单卡上完成量化。

**本文聚焦我们在「混元 Hy 系列模型 × 极限低比特」这个方向上的全部产出。** 工具箱的其他能力（FP8、Eagle3、Diffusion 量化等）请移步 [AngelSlim 主仓库](https://github.com/Tencent/AngelSlim)。

### 0.2 端侧部署新时代

我们把大模型做到端上，要解决的不是"能不能跑"，而是四件事：

1. **硬件门槛从机房降到桌面与手机。** Hy4-flash 的 BF16 原始权重是 410.27 GiB，意味着一整机多卡服务器；压到 IQ2-AH 的 125.73 GiB 之后，一台 128 GB 统一内存的 Mac、一台 DGX Spark，甚至一张 48 GB 显存的卡配合 offload 就能承载同一个 224B MoE 模型。同一条路径在小模型上走得更远：Hy-MT 1.8B 翻译模型从 3.3 GB 的 FP16 压到 1.25-bit 的 **440 MB**，配合我们为移动端 CPU 定制的 STQ kernel，一部普通手机就能装下并离线运行，推理速度还提升 1.5×。
2. **数据不出端。** 翻译、取词、输入法这类高频场景天然涉及个人内容。我们为 Hy-MT 提供的 Android Demo 做到无需联网、不收集数据、一次下载永久使用 —— 这是云端方案在产品形态上给不了的。
3. **延迟与可用性。** 没有网络往返，飞机上、地铁里、弱网环境都能用。
4. **边际成本归零。** 推理算力由用户设备承担，服务方不再为每一次调用付费。

而端侧真正的约束，**是内存带宽和容量，不是算力**。我们在 Hy4-flash 的 Mac 部署文档里把这笔账算得很清楚：decode 阶段每生成一个 token 要把约 10.4 GB 的权重读一遍，在约 550 GB/s 的带宽下，单 token 的理论下限就是约 19 ms（实测约 27 ms）—— 也就是说，**decode 速度几乎正比于"权重有多大"**。

这就把"端侧"和"低比特"直接焊死在了一起：想在端上跑得动、跑得快，最直接的杠杆就是把权重压小。这也是我们这一系列工作的立足点。

### 0.3 技术概览：这些模型是怎么做小的

这些模型不是单一算法的产物，而是我们**五层能力叠加**的结果。这五层也是后文每个仓库的组织主线：

**① 混合精度分配** — 低比特不是全模型一刀切。通过敏感性分析将不敏感权重压至低比特，其余保留高bit。"把 bit 花在刀刃上"是我们所有旗舰模型的共同思路。

**② 量化格式创新** — 在 llama.cpp 既有的 K-quant / i-quant 之外，我们自研了几种格式：**STQ1_0 / Sherry** 用三值 `{-d,0,+d}` 配 3:4 细粒度稀疏，做到 1.3125 bpw 且天然对齐 SIMD；**SEQ** 把权重拉伸到 `{-1.5,-0.5,0.5,1.5}` 实现 2-bit；**q2_0c** 是配合 ARM KleidiAI SME2 内核的 per-channel int2。格式与内核是成对设计的。

**③ 训练侧补强** — 极限位宽下 PTQ 难以挽回的精度，我们用 QAT 和量化感知蒸馏补回来。

**④ 解码加速** — 在完全不动权重的前提下提吞吐：MTP 自投机、DFly 草稿模型。Hy4-flash 在 Mac 上靠这层把 decode 从 AR 的 ~36 tok/s 拉到 MTP 的 44–48、DFly2 的 51.95 tok/s。

**⑤ 硬件专属内核与运行时** — Metal 的 MLA decode kernel 与算子融合、Spark 的 SPARK-4Bit MMQ 调优与 MoE 并发、手机端的 STQ / KleidiAI SME2 内核。这一层我们以 **llama.cpp 补丁**的形式交付，每个模型都配有对应的分支与补丁。

---

## 1. AngelSlim端侧模型总览

| 仓库 | 家族 | 产物格式 | 最小体积 | 目标硬件 | 运行时 |
|---|---|---|---:|---|---|
| [Hy4-flash-GGUF](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) | Hy4-flash (A12B, VL) | GGUF ×5 + mmproj + dfly 草稿 | 125.7 GiB | Mac M5 Max / DGX Spark / 单卡 48G | llama.cpp (PR #32517 + patch) |
| [Hy4-GGUF](https://huggingface.co/AngelSlim/Hy4-GGUF) | Hy4 (A49B, VL) | GGUF ×3 + mmproj | 214.7 GiB | 8×H20 节点 | llama.cpp (PR #32517 + STQ1_0 patch) |
| [Hy4-preview-GGUF](https://huggingface.co/AngelSlim/Hy4-preview-GGUF) | Hy4-preview | GGUF ×3 | 213.7 GiB | 8×H20 节点 | llama.cpp (patch ×2) / prima-server |
| [Hy3-GGUF](https://huggingface.co/AngelSlim/Hy3-GGUF) | Hy3 | GGUF ×8（4 档 × 有无 MTP） | 83.3 GiB | 1–4×H20 | llama.cpp 上游 master |
| [Hy-MT2-1.8B-1.25Bit-GGUF](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-1.25Bit-GGUF) | Hy-MT2 翻译 | GGUF (STQ1_0) | 440 MiB | 手机 / ARM CPU | llama.cpp (PR #22836) |
| [Hy-MT2-1.8B-2Bit-GGUF](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-2Bit-GGUF) | Hy-MT2 翻译 | GGUF (q2_0c) | 573 MiB | SME2 设备 | llama.cpp (PR #19357) |
| [Hy-MT2-1.8B-Q4-GGUF](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-Q4-GGUF) | Hy-MT2 翻译 | GGUF (Q4) | 1.1 GiB | 通用 CPU/GPU | llama.cpp 上游 |
| [Hy-MT1.5-1.8B-1.25bit](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-1.25bit) | Hy-MT1.5 翻译 | safetensors | 3.8 GiB | —（待转 GGUF） | 自行转换 |
| [Hy-MT1.5-1.8B-1.25bit-GGUF](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-1.25bit-GGUF) | Hy-MT1.5 翻译 | GGUF (STQ1_0) | 440 MiB | 手机 / ARM CPU | llama.cpp (PR #22836) |
| [Hy-MT1.5-1.8B-2bit](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-2bit) | Hy-MT1.5 翻译 | safetensors | 3.3 GiB | —（待转 GGUF） | 自行转换 |
| [Hy-MT1.5-1.8B-2bit-GGUF](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-2bit-GGUF) | Hy-MT1.5 翻译 | GGUF (SEQ 2bit) | 573 MiB | SME2 设备 | llama.cpp (PR #19357) |
| [HY-1.8B-2Bit](https://huggingface.co/AngelSlim/HY-1.8B-2Bit) | HY-1.8B 通用 | safetensors (QAT) | 7.6 GiB | — | vLLM 等效权重评测 |
| [HY-1.8B-2Bit-GGUF](https://huggingface.co/AngelSlim/HY-1.8B-2Bit-GGUF) | HY-1.8B 通用 | GGUF (q2_0c/q4_0/fp16) | 573 MiB | Apple M4 / vivo x300 等 SME2 | llama.cpp (PR #19357) |

这批模型按用途分三类：

- **第 1 类 · 旗舰 MoE（百 GiB 级）** — Hy4-flash、Hy4、Hy4-preview、Hy3。目标是把原本要整机服务器的模型塞进单台工作站或一张大显存卡。
- **第 2 类 · 端侧翻译（百 MiB 级）** — Hy-MT2 / Hy-MT1.5 的 1.8B 系列。目标是手机离线翻译。
- **第 3 类 · 端侧通用小模型** — 早期HY-1.8B-2Bit，2-bit QAT 的通用对话 / 推理模型。

---

## 2. 按模型家族

### 2.1 Hy4-flash —— 端侧旗舰，覆盖面最广

**仓库**：[AngelSlim/Hy4-flash-GGUF](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) ｜ 基座 [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) ｜ [中文卡](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/blob/main/README_CN.md)

这是我们目前工程化程度最高的一个发布：BF16 原始权重 410.27 GiB，最小版本 IQ2-AH 压到 125.73 GiB（约 3.26:1），并且**针对三类端侧硬件分别提供了独立的部署文档和补丁**。

| 文件 | 体积 | bpw（整体 / 不含 Engram 表） | 定位 |
|---|---:|---|---|
| `Hy4-flash-Q4_K_M.gguf` | 156.79 GiB | 6.05 / 5.27 | 标准 4-bit，安全默认 |
| `Hy4-flash-SPARK-4Bit.gguf` | 151.3 GiB | 5.84 / 4.78 | NVIDIA 4-bit 浮点格式，Spark 专用 |
| `Hy4-flash-SPARK-4Bit-Fast.gguf` | 148.6 GiB | 5.74 / 4.63 | 上者变体，小 2.7 GiB |
| `Hy4-flash-Q3_K.gguf` | 144.70 GiB | 5.58 / 4.62 | 专家层 Q3_K/Q4_K 混合（按敏感性选层） |
| `Hy4-flash-IQ2-AH.gguf` | 125.73 GiB | 4.85 / 3.60 | 最小；专家 gate/up 走 IQ2_XXS |

我们还额外提供了几个文件：`Hy4-flash-Q4_K_M_MTP_Q8_0`（94.5+59.0 GiB，带 MTP 头）、`Hy4-flash-Q4_K_M_MTP_Q8_0_Prune25`（72.7+59.0 GiB，剪枝 25%）、`hy4-flash_dfly_Q8_0.gguf`（862 MiB，DFly 草稿模型）、`mmproj-Hy4-flash-bf16.gguf`（996 MiB，视觉编码器）。

我们在真实 workbuddy 场景下的实测速度：

| 硬件 | 格式 | Prefill (4K/16K/32K) | Decode (4K/16K/32K) |
|---|---|---|---|
| Mac M5 Max 128GB | Q4_K_M | 629.8 / 448.1 / 418.6 | 48.13 / 45.18 / 44.15 |
| Mac M5 Max 128GB | Q3_K | 743.2 / 563.0 / 520.6 | 50.34 / 49.47 / 47.37 |
| RTX Spark 128GB | SPARK-4Bit-Fast | 799 / 717 / 707 | 31.95 / 33.14 / 33.39 |
| RTX Spark 128GB | SPARK-4Bit | 765 / 686 / 666 | 25.80 / 28.16 / 30.3 |

代码生成场景：Q3_K 可达 70 tok/s，SPARK-4Bit-Fast 可达 40 tok/s。

我们为不同硬件准备了专属部署文档，含完整的调优参数与实测数据：

- 🍎 [README_MAC-Metal.md](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/blob/main/README_MAC-Metal.md) — Apple Silicon / Metal
- 🟩 [README_SPARK-4Bit.md](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/blob/main/README_SPARK-4Bit.md) — NVIDIA DGX Spark

---

### 2.2 Hy4 (A49B) —— 多模态旗舰

**仓库**：[AngelSlim/Hy4-GGUF](https://huggingface.co/AngelSlim/Hy4-GGUF) ｜ 基座 [tencent/Hy4](https://huggingface.co/tencent/Hy4) ｜ [中文卡](https://huggingface.co/AngelSlim/Hy4-GGUF/blob/main/README_zh.md)

`HYV4VLForConditionalGeneration`，256 个路由专家、78 层，视觉编码器单独打包成 mmproj。

| 文件 | 体积 | bpw | 说明 |
|---|---:|---:|---|
| `Hy4-Q4_K_M.gguF` | 437.93 GiB | 4.89 | 标准 4-bit |
| `Hy4-IQ2.gguf` | 309.58 GiB | 3.45 | 专家 gate/up 降到 IQ2_XS，其余同 Q4_K_M |
| `Hy4-STQ1_0.gguf` | 214.65 GiB | 2.39 | MIX-STQ1_0 混合精度，约为 Q4_K_M 一半 |
| `mmproj-HY4-VL-BF16.gguf` | 2.49 GiB | — | 40 层 SigLIP 风格 ViT + `rmsnorm_mlp_adapter` 投影 |

关键点：

- 文本 GGUF 从 VL checkpoint 转出，带 `rope.dimension_sections = [12,10,10,0]`，跑的是交错 M-RoPE（IMROPE）；纯文本 prompt 的旋转结果与普通 RoPE 等价。
- **mmproj 需搭配 VL 文本 GGUF 使用** —— 图像 token 的 M-RoPE 位置由 rope sections 提供。
- 全驻留显存：438 / 310 / 215 GiB + KV cache + ~3 GiB mmproj。一台 8×H20（8×96 GiB）都放得下。

---

### 2.3 Hy4-preview —— STQ1_0 方法论的完整公开

**仓库**：[AngelSlim/Hy4-preview-GGUF](https://huggingface.co/AngelSlim/Hy4-preview-GGUF) ｜ 基座 [tencent/Hy4-preview](https://huggingface.co/tencent/Hy4-preview)

| 文件 | 体积 | bpw | 说明 |
|---|---:|---:|---|
| `Hy4-preview-Q4_K_M.gguf` | 435.20 GiB | 4.86 | 标准 4-bit |
| `Hy4-preview-UD-IQ1_M.gguf` | 219.83 GiB | 2.44 | UD-IQ1_M 混合精度 |
| `Hy4-preview-STQ1_0.gguf` | 213.66 GiB | 2.38 | MIX-STQ1_0 混合精度 |

我们在这个仓库里完整公开了 **STQ1_0 的改进思路**，想了解 1.25-bit 路线建议从这里读起：

- 上游量化器面向已落在三值网格上的 QAT 输入设计：取 `d = amax`，零位置放在 `argmin|x|`。我们在此基础上针对训练后量化（PTQ）场景做了改进。
- 我们保持**格式逐字节兼容**，只改两个决策：① 加权最小二乘 scale `d = Σ(w·sel·x)/Σ(w·sel²)`；② imatrix-aware 零位置（比较增量代价而非最小幅值）。交替 3 轮。
- 1200 行真实专家权重实测：仅 LS scale 就降低 **89.7%** 加权 SSD，imatrix 项再补 **4.1%**。
- 三个路由专家族占全部参数的 **97.7%**，所以我们的配方在其余张量上"舍得花"。

---

### 2.4 Hy3 —— 可单卡部署的旗舰，支持 MTP 自投机

**仓库**：[AngelSlim/Hy3-GGUF](https://huggingface.co/AngelSlim/Hy3-GGUF) ｜ 基座 [tencent/Hy3](https://huggingface.co/tencent/Hy3)

Hy3 **开箱即用、无需打补丁** —— `hy_v3` 支持已经合进 llama.cpp 上游（[PR #25395](https://github.com/ggml-org/llama.cpp/pull/25395)，`505b1ed` 之后的任意 commit）。

我们提供 8 个产物 = 4 个精度档 × 有无 MTP 头：

| 精度 | 无 MTP | 带 MTP |
|---|---:|---:|
| IQ1_M | 83.3 GiB | 85.5 GiB |
| Q2_K_XL | 93.3 GiB | 94.6 GiB |
| Q3_K_M | 125.4 GiB | 127.1 GiB |
| Q4_K_M | 169.8 GiB | 172.0 GiB |

我们推荐的配置：

| GPU | 档位 | MTP | context | KV cache |
|---|---|---|---|---|
| 1×H20 (96G) | IQ1_M | 否 | `-c 65536` | `-ctk q8_0 -ctv q8_0` |
| 2×H20 (192G) | IQ1_M | 是 | 默认 | f16 |
| 2×H20 (192G) | Q4_K_M | 是 | `-c 65536` | q8_0（主 + 草稿） |
| 4×H20 (384G) | Q4_K_M | 是 | 默认 | f16 |

我们还提供了 `recipes/` 下 4 份混合精度配方（q4km / iq1m × mtp / 非 mtp），可以用自己的校准集重新量化。其中 **MTP block 的专家固定留在 K-quant 而非 IQ**，因为 imatrix 只覆盖主干层。

---

### 2.5 Hy-MT2 1.8B —— 最新一代端侧翻译

我们为 Hy-MT2 家族的 1.8B 翻译模型提供三档量化产物，支持 **33 种语言**：

| 仓库 | 文件 | 体积 | 依赖 kernel |
|---|---|---:|---|
| [Hy-MT2-1.8B-1.25Bit-GGUF](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-1.25Bit-GGUF) | `Hy-MT2-1.8B-1.25Bit.gguf` / `-v2` | 440.5 MiB | STQ ([PR #22836](https://github.com/ggml-org/llama.cpp/pull/22836)) |
| [Hy-MT2-1.8B-2Bit-GGUF](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-2Bit-GGUF) | `Hy-MT2-1.8B-2Bit.gguf` / `-v2` / 小写版 | 572.7 MiB | Q2_0c ([PR #19357](https://github.com/ggml-org/llama.cpp/pull/19357)) |
| [Hy-MT2-1.8B-Q4-GGUF](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-Q4-GGUF) | `Hy-MT2-1.8B-Q4.gguf` | 1.1 GiB | 上游即可 |

Hy-MT2 是"快思考"多语种翻译模型族，有 1.8B / 7B / 30B-A3B（MoE）三档；我们的 **1.25-bit 量化把 1.8B 的存储压到 440 MB，推理速度提升 1.5×**。7B 与 30B-A3B 在快思考模式下优于 DeepSeek-V4-Pro、Kimi K2.6 等开源模型，轻量 1.8B 整体也超过微软、豆包等主流商业 API。

模型卡里我们还给出了**翻译指令模板表**（默认翻译 / 术语 / 风格 / 个性化 / 分隔符保留 / 结构化数据 / 背景信息，中英对照），以及 transformers、vLLM、SGLang、llama.cpp 四套部署示例。

推荐采样参数：1.8B 与 7B 用 `temperature 0.7 / top_p 0.6 / top_k 20 / repetition_penalty 1.05`；30B-A3B 用 `0.7 / 1.0 / -1 / 1.0`。模型**没有默认 system prompt**。

配套开源：[IFMTBench](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-1.25Bit-GGUF/blob/main/IFMTBench/README.md)（翻译指令跟随评测集）、Hy-MT2-Translator Skill（[ClawHub](https://clawhub.ai/tencent-adm/hy-mt2-translator-skill) / [SkillHub](https://skillhub.cn/skills/hy-mt2-translator)）。

---

### 2.6 Hy-MT1.5 1.8B —— Sherry 算法的首发载体，带 Android Demo

我们提供 4 个仓库 = 2 个精度 × （HF 权重 / GGUF）：

| 仓库 | 形态 | 体积 | 算法 |
|---|---|---:|---|
| [Hy-MT1.5-1.8B-1.25bit](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-1.25bit) | safetensors | 3.8 GiB | Sherry 1.25-bit |
| [Hy-MT1.5-1.8B-1.25bit-GGUF](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-1.25bit-GGUF) | GGUF (STQ1_0) | 440.5 MiB | Sherry 1.25-bit |
| [Hy-MT1.5-1.8B-2bit](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-2bit) | safetensors | 3.3 GiB | SEQ 2-bit |
| [Hy-MT1.5-1.8B-2bit-GGUF](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-2bit-GGUF) | GGUF (q2_0c) | 572.7 MiB | SEQ 2-bit |

基座 [tencent/HY-MT1.5-1.8B](https://huggingface.co/tencent/HY-MT1.5-1.8B) 原生支持 **33 种语言、5 种方言/少数民族语言、1056 个翻译方向**，1.8B 的体量全面超过 Tower-Plus-72B、Qwen3-32B 以及微软、豆包等商业翻译 API。

我们用了两种量化路线：

- **Sherry（1.25-bit，ACL 2026）** — 三值量化 + **3:4 细粒度稀疏**：每 4 个权重里最重要的 3 个存 1-bit `{-1,+1}`，剩下 1 个置零，4 个权重打包进 5 bit，2 的幂对齐。3.3 GB FP16 → **440 MB**。论文 [arXiv:2601.07892](https://arxiv.org/abs/2601.07892)，代码 [Sherry](https://github.com/Tencent/AngelSlim/tree/sherry/Sherry)。
- **SEQ（2-bit）** — Stretched Elastic Quantization，权重量化到 `{-1.5, -0.5, 0.5, 1.5}` 配合量化感知蒸馏，3.3 GB → **574 MB**，近乎无损。细节见 [AngelSlim 技术报告](https://arxiv.org/abs/2602.21233)。

我们提供的 **Android Demo APK**（离线翻译，含跨 App 后台取词模式，无需联网、不收集数据）：
[下载](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-1.25bit-GGUF/resolve/main/Hy-MT-demo.apk)。Demo 实测设备为骁龙 865 / 888 / 7+ Gen 2。

> 我们提供两种取用方式：`-GGUF` 仓库开箱即用；`*-1.25bit` / `*-2bit` 两个 safetensors 仓库提供原始权重，方便用 `convert_hf_to_gguf.py` + `llama-quantize` 自行转换与二次开发。

---

### 2.7 HY-1.8B-2Bit —— 2-bit QAT 通用端侧模型

**仓库**：[HY-1.8B-2Bit](https://huggingface.co/AngelSlim/HY-1.8B-2Bit)（权重）｜ [HY-1.8B-2Bit-GGUF](https://huggingface.co/AngelSlim/HY-1.8B-2Bit-GGUF)（GGUF）

我们基于 早期的 hy小模型 Hunyuan-1.8B-Instruct 做**量化感知训练（QAT）**，压到 2-bit 权重精度。这是本系列里的通用端侧小模型。

三个核心特性：

1. **对齐 PTQ-INT4** — 数学/人文/编程多维评测下相比全精度仅掉 **3.97%**，与 INT4 变体仅差 **0.13%**，但位宽只有一半。
2. **同体量碾压 dense 小模型** — 对比体积相当的 HY-0.5B：0.5B dense 平均掉 21.87%，而 HY-1.8B-2Bit 在 GSM8K 上高出 **22.29%**、LiveCodeBench 高出 **20.62%**。
3. **完整推理能力** — 继承 full-thinking，支持 Dual-CoT（短 CoT 走直觉问题、长 CoT 走重计算任务），是业界最小的支持复杂推理路径的模型。

GGUF 仓库里我们提供了完整的转换链路文件：`hunyuan-fp16-qdq.gguf`（3.3 GiB，QDQ 后的 fp16）→ `hunyuan-q2_0.gguf` / `Hy-1.8B-Q2_0C.gguf`（573 MiB）、`hunyuan-q4_0.gguf`（1.0 GiB）。转换说明见 [README_convert_gguf.md](https://huggingface.co/AngelSlim/HY-1.8B-2Bit-GGUF/blob/main/README_convert_gguf.md)。

> 运行环境：**SME2 设备**（Apple M4、vivo x300 等带 SME2 的 ARM CPU）。Neon kernel 规划中。

---

## 3. 按部署路径

走 llama.cpp 的几条路线有三点通用说明：

- **chat 需加** `--jinja` —— Hy 系列使用自己的 chat template。模型会先思考再回答，`-n` / `max_tokens` 留充裕一些。
- 读这些文件的 Python 工具请使用**打过补丁的** `gguf-py`，并用绝对路径：`sys.path.insert(0, '/path/to/llama.cpp/gguf-py')`。
- STQ1_0 需要提供 **imatrix**，编码器用它做 scale 求解与零位置选择。

### 3.1 多卡数据中心 GPU

适用：[Hy4-GGUF](https://huggingface.co/AngelSlim/Hy4-GGUF)、[Hy4-preview-GGUF](https://huggingface.co/AngelSlim/Hy4-preview-GGUF)、[Hy3-GGUF](https://huggingface.co/AngelSlim/Hy3-GGUF)。

- **llama.cpp + CUDA**：Hy4 / Hy4-preview 需打补丁，`-DCMAKE_CUDA_ARCHITECTURES=90`（H20/H100）。离线构建**必须同时**给 `-DLLAMA_BUILD_UI=OFF` 和 `-DLLAMA_USE_PREBUILT_UI=OFF`，只给前者仍会去下载预构建资源。
- 通用建议：**GGUF 放本地盘**，llama.cpp 默认走 mmap，本地盘能发挥最佳加载速度；放在网络存储上时加 `-lm none`（旧版 `--no-mmap`）改为顺序读取。

### 3.2 Apple Silicon / Mac（Metal）

适用：[Hy4-flash-GGUF](https://huggingface.co/AngelSlim/Hy4-flash-GGUF)（Mac M5 Max 128GB 实测）。完整文档：[README_MAC-Metal.md](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/blob/main/README_MAC-Metal.md)。

三种模式：

| 模式 | Decode | 视觉 |
|---|---|---|
| AR | ~36 tok/s | 支持 |
| MTP（`draft-mtp`, K=2） | 44–48 tok/s | 支持 |
| DFly（`--dfly`, K=4） | 51.95 tok/s（接受率 0.611，均接受长度 3.44） | 纯文本 |

### 3.3 NVIDIA DGX Spark

适用：[Hy4-flash-GGUF](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) 的 SPARK-4Bit / SPARK-4Bit-Fast。完整文档：[README_SPARK-4Bit.md](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/blob/main/README_SPARK-4Bit.md)。

- 我们把架构支持、CUDA 优化与 MTP 合并进单份 `hy4-flash-spark.patch`，打在上游 `2cbca389f`。
- `-DCMAKE_CUDA_ARCHITECTURES=121a`（Spark / GB10，CC 12.1）。
- 相比仅含架构支持的版本，我们本地 A/B 的参考增益约 **Prefill +30% / Decode +20%**（SPARK-4Bit 矩阵乘调优、gate/up 与 HC 融合、Q8 activation 复用、MoE 并发）。

### 3.4 手机 / ARM CPU（端侧小模型）

适用：[Hy-MT2](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-1.25Bit-GGUF)、[Hy-MT1.5](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-1.25bit-GGUF)、[HY-1.8B-2Bit-GGUF](https://huggingface.co/AngelSlim/HY-1.8B-2Bit-GGUF) 全系。

我们提供两条 kernel 路线，按量化格式选用对应分支：

| 量化 | kernel | llama.cpp 分支 | 硬件要求 |
|---|---|---|---|
| 1.25-bit（Sherry / STQ1_0） | STQ | `git fetch origin pull/22836/head:pr-22836-stq_0` | 普通手机 CPU 即可，SIMD 对齐 |
| 2-bit（SEQ / q2_0c） | Q2_0c + KleidiAI | `git fetch origin pull/19357/head:pr-19357-sme2-int2` | **SME2 设备**（Apple M4、vivo x300 等） |

### 3.5 transformers / vLLM / SGLang

我们在 [Hy-MT2](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-1.25Bit-GGUF) 模型卡中给出了三套完整示例（`transformers>=5.6.0`、vLLM 源码构建、SGLang 源码构建），覆盖 Hy-MT2 全家族。示例以 `tencent/Hy-MT2-30B-A3B` 为例，换成所需的模型路径即可。

---

## 4. 量化方法速查

| 方法 | bpw | 原理 | 用在哪 |
|---|---|---|---|
| Q4_K_M | ~4.9–6.1 | llama.cpp 标准 K-quant | 所有旗舰的安全默认档 |
| Q3_K / Q2_K_XL / Q3_K_M | 2.5–5.6 | K-quant 混合，按敏感性选层 | Hy4-flash、Hy3 |
| IQ2_XXS / IQ2_XS / IQ2-AH | 2.0625–3.6 | i-quant，专家 gate/up 降档 | Hy4-flash、Hy4 |
| IQ1_M / UD-IQ1_M | 1.75–2.44 | 极限 i-quant 混合 | Hy3、Hy4-preview |
| **STQ1_0 / Sherry** | **1.3125** | 三值 `{-d,0,+d}` + 3:4 稀疏；4 权重 = 4-bit code + 1-bit 选表，256 权重共用 fp16 scale | Hy4、Hy4-preview、Hy-MT* 1.25bit |
| **SEQ** | 2 | Stretched Elastic Quantization，权重落在 `{-1.5,-0.5,0.5,1.5}` + 量化感知蒸馏 | Hy-MT1.5-2bit |
| **q2_0c** | 2 | per-channel int2，配 KleidiAI SME2 kernel | HY-1.8B-2Bit、Hy-MT* 2bit |
| QAT 2-bit | 2 | 量化感知训练 | HY-1.8B-2Bit |
| SPARK-4Bit | ~4 | NVIDIA 4-bit 浮点格式 | Hy4-flash（Spark） |

我们在三个旗舰模型上采用一致的混合精度思路：路由专家占参数绝大多数（Hy4-preview 实测 **97.7%**），所以把激进低比特全压在 `ffn_gate_exps`/`ffn_up_exps` 上，而 `ffn_down_exps`（直接写回残差流，误差不被后续 gate 衰减）、共享专家、attention、MLA、router、norms 一律保高位。

---

## 5. 选型建议

| 你的硬件 | 推荐 |
|---|---|
| 手机 / 普通 ARM CPU | [Hy-MT2-1.8B-1.25Bit-GGUF](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-1.25Bit-GGUF)（440 MB，翻译） |
| Apple M4 / vivo x300（SME2） | [HY-1.8B-2Bit-GGUF](https://huggingface.co/AngelSlim/HY-1.8B-2Bit-GGUF)（通用对话 + 推理） |
| Mac 128GB 统一内存 | [Hy4-flash-GGUF](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) Q3_K + MTP（~50 tok/s） |
| NVIDIA DGX Spark 128GB | [Hy4-flash-GGUF](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) SPARK-4Bit-Fast（~40 tok/s 代码场景） |
| 单卡 48GB 显存 | Hy4-flash Q4_K_M + Strata offload（89.4 tok/s，Strata 版本即将发布） |
| 1×H20 96GB | [Hy3-GGUF](https://huggingface.co/AngelSlim/Hy3-GGUF) IQ1_M，`-c 65536` + q8_0 KV |
| 2–4×H20 | Hy3 Q4_K_M + MTP |
| 8×H20 节点，要多模态 | [Hy4-GGUF](https://huggingface.co/AngelSlim/Hy4-GGUF) STQ1_0（215 GiB）或 IQ2（310 GiB）+ mmproj |

---

## 6. 参考链接

**项目**

- AngelSlim GitHub：https://github.com/Tencent/AngelSlim
- 文档：https://angelslim.readthedocs.io/
- HF 组织：https://huggingface.co/AngelSlim ｜ ModelScope：https://modelscope.cn/organization/AngelSlim
- Sherry 代码：https://github.com/Tencent/AngelSlim/tree/sherry/Sherry

**论文**

- AngelSlim 技术报告：[arXiv:2602.21233](https://arxiv.org/abs/2602.21233)
- Sherry: Hardware-Efficient 1.25-Bit Ternary Quantization（ACL 2026）：[arXiv:2601.07892](https://arxiv.org/abs/2601.07892)
- HY-MT1.5 技术报告：[arXiv:2512.24092](https://arxiv.org/abs/2512.24092)

**llama.cpp PR**

- [#32517](https://github.com/ggml-org/llama.cpp/pull/32517) Hy4-flash 架构支持（未合入）
- [#25395](https://github.com/ggml-org/llama.cpp/pull/25395) `hy_v3` 架构支持（**已合入**）
- [#22836](https://github.com/ggml-org/llama.cpp/pull/22836) STQ1_0 kernel
- [#19357](https://github.com/ggml-org/llama.cpp/pull/19357) SME2 int2 / q2_0c kernel
