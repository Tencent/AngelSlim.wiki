This document summarises the quantization recipes, file sizes, measured performance and deployment paths of AngelSlim's on-device models. Every section links back to the corresponding repository for the details.

> Updated 2026-11-25. Sizes in the tables are the actual file sizes on Hugging Face (GiB).

---

## 0. AngelSlim and Low-bit On-Device Models

### 0.1 What AngelSlim is

**[AngelSlim](https://github.com/Tencent/AngelSlim)** is the large-model compression toolkit open-sourced by the Tencent Hunyuan AI Infra team. Our goal is to build "a more accessible, comprehensive, and efficient toolkit for large model compression".

We cover four kinds of models — **LLMs, VLMs, Diffusion, and speech (TTS/ASR)** — along four technical tracks:

| Track | Representative methods |
| --- | --- |
| **Quantization** | Low-bit quantization [Tequila](https://arxiv.org/abs/2509.23809) / [Sherry](https://arxiv.org/abs/2601.07892), FP8-Static/Dynamic, INT8-Dynamic, INT4-GPTQ/AWQ/GPTAQ, NVFP4, LeptoQuant, [DAQ](https://arxiv.org/abs/2603.22324) |
| **Speculative decoding** | [Eagle3](https://angelslim.readthedocs.io/zh-cn/latest/features/speculative_decoding/eagle/index.html), [SpecExit](http://arxiv.org/abs/2509.24248), [DFlare](https://angelslim.readthedocs.io/zh-cn/latest/features/speculative_decoding/dflare.html) (up to 5.52× end-to-end), D-Cut, MTP |
| **Sparse attention** | [Stem](https://angelslim.readthedocs.io/zh-cn/latest/features/sparse_attention/stem.html) — dynamically selects top-k key blocks to accelerate long-context prefill |
| **Others** | Distillation (for full-precision HF models and QAT-style quantized models), VLM token compression, and more |

Three things we emphasise in the design: mainstream algorithms integrated into **one framework** with one-click access; **in-house algorithms** released continuously; and an **end-to-end performance** focus — for example, making models like Qwen3-235B and DeepSeek-R1 quantizable on a single GPU.

**This document focuses on everything we have produced at the intersection of "Hunyuan Hy-series models × extreme low-bit".** For the rest of the toolkit (FP8, Eagle3, Diffusion quantization and so on), see the [AngelSlim main repository](https://github.com/Tencent/AngelSlim).

### 0.2 A new era for on-device deployment

Putting large models on-device is not about "can it run at all". It is about four things:

1. **The hardware bar drops from the data centre to the desk and the phone.** Hy4-flash in BF16 is 410.27 GiB of weights — a full multi-GPU server. Compressed to 125.73 GiB with IQ2-AH, the same 224B MoE model fits on a Mac with 128 GB of unified memory, a DGX Spark, or even a single 48 GB GPU with offload. The same path goes further on small models: the Hy-MT 1.8B translation model goes from 3.3 GB in FP16 to **440 MB** at 1.25-bit, and with the STQ kernel we built for mobile CPUs an ordinary phone can hold it and run it offline — 1.5× faster, too.
2. **Data never leaves the device.** Translation, word lookup and IME are high-frequency scenarios that inherently touch personal content. The Android demo we ship for Hy-MT needs no network, collects no data, and is a one-time download — something a cloud service cannot offer as a product.
3. **Latency and availability.** No network round trip, so it works on a plane, in the subway, or on a weak connection.
4. **Zero marginal cost.** Inference runs on the user's own hardware; the service provider no longer pays per call.

The real constraint on-device is **memory bandwidth and capacity, not compute**. We worked this out explicitly in the Hy4-flash Mac deployment guide: every decoded token reads roughly 10.4 GB of weights, and at about 550 GB/s that puts the floor at about 19 ms per token (about 27 ms measured). In other words, **decode speed is close to inversely proportional to how big the weights are**.

That welds "on-device" and "low-bit" together: to run at all, and to run fast, the most direct lever is to make the weights smaller. That is the premise behind this whole line of work.

### 0.3 Technical overview: how these models were made small

These models are not the product of a single algorithm. They come from **five layers stacked together**, and those five layers are also the organising thread for every repository below.

**① Mixed-precision allocation** — low-bit is not applied uniformly. Sensitivity analysis decides which weights drop to low bit-width and which stay high. "Spend the bits where they matter" is the shared approach across all our flagship models.

**② New quantization formats** — beyond llama.cpp's existing K-quant and i-quant, we developed several of our own: **STQ1_0 / Sherry** uses ternary `{-d, 0, +d}` with 3:4 fine-grained sparsity, reaching 1.3125 bpw while aligning naturally to SIMD; **SEQ** stretches weights onto `{-1.5, -0.5, 0.5, 1.5}` for 2-bit; **q2_0c** is per-channel int2 paired with the ARM KleidiAI SME2 kernel. Format and kernel are designed as a pair.

**③ Training-side recovery** — accuracy that PTQ cannot recover at extreme bit-widths, we win back with QAT and quantization-aware distillation.

**④ Decoding acceleration** — more throughput without touching the weights at all: MTP self-speculation and the DFly draft model. On a Mac this layer takes Hy4-flash decode from ~36 tok/s in plain AR to 44–48 with MTP and 51.95 with DFly.

**⑤ Hardware-specific kernels and runtimes** — the MLA decode kernel and operator fusions on Metal, SPARK-4Bit MMQ tuning and concurrent MoE on Spark, and the STQ / KleidiAI SME2 kernels on phones. We ship this layer as **llama.cpp patches**, with a matching branch and patch for every model.

---

## 1. All AngelSlim on-device models at a glance

| Repository | Family | Artifacts | Smallest | Target hardware | Runtime |
|---|---|---|---:|---|---|
| [Hy4-flash-GGUF](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) | Hy4-flash (A12B, VL) | 5 × GGUF + mmproj + DFly draft | 125.7 GiB | Mac M5 Max / DGX Spark / single 48 GB GPU | llama.cpp (PR #32517 + patch) |
| [Hy4-GGUF](https://huggingface.co/AngelSlim/Hy4-GGUF) | Hy4 (A49B, VL) | 3 × GGUF + mmproj | 214.7 GiB | 8×H20 node | llama.cpp (PR #32517 + STQ1_0 patch) |
| [Hy4-preview-GGUF](https://huggingface.co/AngelSlim/Hy4-preview-GGUF) | Hy4-preview | 3 × GGUF | 213.7 GiB | 8×H20 node | llama.cpp (2 patches) / prima-server |
| [Hy3-GGUF](https://huggingface.co/AngelSlim/Hy3-GGUF) | Hy3 | 8 × GGUF (4 tiers × with/without MTP) | 83.3 GiB | 1–4×H20 | llama.cpp upstream master |
| [Hy-MT2-1.8B-1.25Bit-GGUF](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-1.25Bit-GGUF) | Hy-MT2 translation | GGUF (STQ1_0) | 440 MiB | Phone / ARM CPU | llama.cpp (PR #22836) |
| [Hy-MT2-1.8B-2Bit-GGUF](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-2Bit-GGUF) | Hy-MT2 translation | GGUF (q2_0c) | 573 MiB | SME2 devices | llama.cpp (PR #19357) |
| [Hy-MT2-1.8B-Q4-GGUF](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-Q4-GGUF) | Hy-MT2 translation | GGUF (Q4) | 1.1 GiB | Any CPU/GPU | llama.cpp upstream |
| [Hy-MT1.5-1.8B-1.25bit](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-1.25bit) | Hy-MT1.5 translation | safetensors | 3.8 GiB | — (convert to GGUF) | Convert yourself |
| [Hy-MT1.5-1.8B-1.25bit-GGUF](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-1.25bit-GGUF) | Hy-MT1.5 translation | GGUF (STQ1_0) | 440 MiB | Phone / ARM CPU | llama.cpp (PR #22836) |
| [Hy-MT1.5-1.8B-2bit](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-2bit) | Hy-MT1.5 translation | safetensors | 3.3 GiB | — (convert to GGUF) | Convert yourself |
| [Hy-MT1.5-1.8B-2bit-GGUF](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-2bit-GGUF) | Hy-MT1.5 translation | GGUF (SEQ 2-bit) | 573 MiB | SME2 devices | llama.cpp (PR #19357) |
| [HY-1.8B-2Bit](https://huggingface.co/AngelSlim/HY-1.8B-2Bit) | HY-1.8B general | safetensors (QAT) | 7.6 GiB | — | vLLM equivalent-weight evaluation |
| [HY-1.8B-2Bit-GGUF](https://huggingface.co/AngelSlim/HY-1.8B-2Bit-GGUF) | HY-1.8B general | GGUF (q2_0c / q4_0 / fp16) | 573 MiB | Apple M4, vivo x300 and other SME2 | llama.cpp (PR #19357) |

By purpose these fall into three classes:

- **Class 1 · Flagship MoE (hundreds of GiB)** — Hy4-flash, Hy4, Hy4-preview, Hy3. The goal is to fit a model that used to need a full server onto a single workstation or one large-memory GPU.
- **Class 2 · On-device translation (hundreds of MiB)** — the 1.8B Hy-MT2 / Hy-MT1.5 series. The goal is offline translation on a phone.
- **Class 3 · General-purpose on-device small model** — the earlier HY-1.8B-2Bit, a 2-bit QAT chat and reasoning model.

---

## 2. By model family

### 2.1 Hy4-flash — the on-device flagship, with the broadest coverage

**Repository**: [AngelSlim/Hy4-flash-GGUF](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) ｜ base model [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) ｜ [Chinese model card](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/blob/main/README_CN.md)

This is the most thoroughly engineered release we have: 410.27 GiB of BF16 weights down to 125.73 GiB in the smallest IQ2-AH build (about 3.26:1), with **separate deployment guides and patches for three classes of on-device hardware**.

| File | Size | bpw (overall / excl. Engram table) | Role |
|---|---:|---|---|
| `Hy4-flash-Q4_K_M.gguf` | 156.79 GiB | 6.05 / 5.27 | Standard 4-bit, the safe default |
| `Hy4-flash-SPARK-4Bit.gguf` | 151.3 GiB | 5.84 / 4.78 | NVIDIA 4-bit floating-point format, for Spark |
| `Hy4-flash-SPARK-4Bit-Fast.gguf` | 148.6 GiB | 5.74 / 4.63 | Variant of the above, 2.7 GiB smaller |
| `Hy4-flash-Q3_K.gguf` | 144.70 GiB | 5.58 / 4.62 | Mixed Q3_K/Q4_K experts, layers chosen by sensitivity |
| `Hy4-flash-IQ2-AH.gguf` | 125.73 GiB | 4.85 / 3.60 | Smallest; expert `gate`/`up` run IQ2_XXS |

We also ship a few additional files: `Hy4-flash-Q4_K_M_MTP_Q8_0` (94.5 + 59.0 GiB, with an MTP head), `Hy4-flash-Q4_K_M_MTP_Q8_0_Prune25` (72.7 + 59.0 GiB, 25% pruned), `hy4-flash_dfly_Q8_0.gguf` (862 MiB, the DFly draft model), and `mmproj-Hy4-flash-bf16.gguf` (996 MiB, the vision encoder).

Speeds we measured in real workbuddy scenarios:

| Hardware | Format | Prefill tok/s (4K / 16K / 32K) | Decode tok/s (4K / 16K / 32K) |
|---|---|---|---|
| Mac M5 Max 128GB | Q4_K_M | 629.8 / 448.1 / 418.6 | 48.13 / 45.18 / 44.15 |
| Mac M5 Max 128GB | Q3_K | 743.2 / 563.0 / 520.6 | 50.34 / 49.47 / 47.37 |
| RTX Spark 128GB | SPARK-4Bit-Fast | 799 / 717 / 707 | 31.95 / 33.14 / 33.39 |
| RTX Spark 128GB | SPARK-4Bit | 765 / 686 / 666 | 25.80 / 28.16 / 30.3 |

For code generation, Q3_K reaches up to 70 tok/s and SPARK-4Bit-Fast up to 40 tok/s.

We prepared dedicated deployment guides for each kind of hardware, with the full tuning parameters and measurements:

- 🍎 [README_MAC-Metal.md](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/blob/main/README_MAC-Metal.md) — Apple Silicon / Metal
- 🟩 [README_SPARK-4Bit.md](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/blob/main/README_SPARK-4Bit.md) — NVIDIA DGX Spark

---

### 2.2 Hy4 (A49B) — the multimodal flagship

**Repository**: [AngelSlim/Hy4-GGUF](https://huggingface.co/AngelSlim/Hy4-GGUF) ｜ base model [tencent/Hy4](https://huggingface.co/tencent/Hy4) ｜ [Chinese model card](https://huggingface.co/AngelSlim/Hy4-GGUF/blob/main/README_zh.md)

`HYV4VLForConditionalGeneration`, 256 routed experts, 78 layers, with the vision encoder packaged separately as an mmproj file.

| File | Size | bpw | Notes |
|---|---:|---:|---|
| `Hy4-Q4_K_M.gguF` | 437.93 GiB | 4.89 | Standard 4-bit |
| `Hy4-IQ2.gguf` | 309.58 GiB | 3.45 | Expert `gate`/`up` drop to IQ2_XS, rest as Q4_K_M |
| `Hy4-STQ1_0.gguf` | 214.65 GiB | 2.39 | MIX-STQ1_0 mixed precision, about half of Q4_K_M |
| `mmproj-HY4-VL-BF16.gguf` | 2.49 GiB | — | 40-layer SigLIP-style ViT + `rmsnorm_mlp_adapter` projector |

Key points:

- The text GGUFs are converted from the VL checkpoint and carry `rope.dimension_sections = [12,10,10,0]`, so they run interleaved M-RoPE (IMROPE). Text-only prompts give the same rotation as plain RoPE.
- **The mmproj must be paired with a VL text GGUF** — the M-RoPE positions for image tokens come from the rope sections.
- Fully resident VRAM: 438 / 310 / 215 GiB plus the KV cache and about 3 GiB for the mmproj. One 8×H20 node (8 × 96 GiB) holds any of them.

---

### 2.3 Hy4-preview — the full STQ1_0 methodology

**Repository**: [AngelSlim/Hy4-preview-GGUF](https://huggingface.co/AngelSlim/Hy4-preview-GGUF) ｜ base model [tencent/Hy4-preview](https://huggingface.co/tencent/Hy4-preview)

| File | Size | bpw | Notes |
|---|---:|---:|---|
| `Hy4-preview-Q4_K_M.gguf` | 435.20 GiB | 4.86 | Standard 4-bit |
| `Hy4-preview-UD-IQ1_M.gguf` | 219.83 GiB | 2.44 | UD-IQ1_M mixed precision |
| `Hy4-preview-STQ1_0.gguf` | 213.66 GiB | 2.38 | MIX-STQ1_0 mixed precision |

This repository is where we document **how we improved STQ1_0** in full. If you want to understand the 1.25-bit route, start here.

- The upstream quantizer targets QAT inputs that already sit on the ternary grid: it takes `d = amax` and puts the zero at `argmin |x|`. We improved on that for post-training quantization (PTQ).
- We keep the format **byte-for-byte compatible** and change only two decisions: ① a weighted least-squares scale, `d = Σ(w·sel·x) / Σ(w·sel²)`; ② imatrix-aware zero placement, comparing the incremental cost rather than the smallest magnitude. Alternating for 3 rounds.
- Measured on 1200 real expert rows: the LS scale alone cuts weighted SSD by **89.7%**, and the imatrix term adds another **4.1%**.
- The three routed-expert families are **97.7%** of all parameters, which is why our recipe can afford to spend freely on everything else.

---

### 2.4 Hy3 — a flagship that fits on one GPU, with MTP self-speculation

**Repository**: [AngelSlim/Hy3-GGUF](https://huggingface.co/AngelSlim/Hy3-GGUF) ｜ base model [tencent/Hy3](https://huggingface.co/tencent/Hy3)

Hy3 **works out of the box, with no patch needed** — `hy_v3` support is already merged into llama.cpp upstream ([PR #25395](https://github.com/ggml-org/llama.cpp/pull/25395), any commit after `505b1ed`).

We provide 8 artifacts = 4 precision tiers × with/without an MTP head:

| Precision | Without MTP | With MTP |
|---|---:|---:|
| IQ1_M | 83.3 GiB | 85.5 GiB |
| Q2_K_XL | 93.3 GiB | 94.6 GiB |
| Q3_K_M | 125.4 GiB | 127.1 GiB |
| Q4_K_M | 169.8 GiB | 172.0 GiB |

The configurations we recommend:

| GPUs | Tier | MTP | Context | KV cache |
|---|---|---|---|---|
| 1×H20 (96G) | IQ1_M | no | `-c 65536` | `-ctk q8_0 -ctv q8_0` |
| 2×H20 (192G) | IQ1_M | yes | default | f16 |
| 2×H20 (192G) | Q4_K_M | yes | `-c 65536` | q8_0 (main + draft) |
| 4×H20 (384G) | Q4_K_M | yes | default | f16 |

We also ship 4 mixed-precision recipes under `recipes/` (q4km / iq1m × mtp / non-mtp) so you can re-quantize with your own calibration set. Note that **the MTP block's experts stay at K-quant rather than IQ\***, because the imatrix only covers the trunk layers.

---

### 2.5 Hy-MT2 1.8B — the latest generation of on-device translation

We provide three quantization tiers of the 1.8B Hy-MT2 translation model, all supporting **33 languages**:

| Repository | Files | Size | Kernel required |
|---|---|---:|---|
| [Hy-MT2-1.8B-1.25Bit-GGUF](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-1.25Bit-GGUF) | `Hy-MT2-1.8B-1.25Bit.gguf` / `-v2` | 440.5 MiB | STQ ([PR #22836](https://github.com/ggml-org/llama.cpp/pull/22836)) |
| [Hy-MT2-1.8B-2Bit-GGUF](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-2Bit-GGUF) | `Hy-MT2-1.8B-2Bit.gguf` / `-v2` / lowercase | 572.7 MiB | Q2_0c ([PR #19357](https://github.com/ggml-org/llama.cpp/pull/19357)) |
| [Hy-MT2-1.8B-Q4-GGUF](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-Q4-GGUF) | `Hy-MT2-1.8B-Q4.gguf` | 1.1 GiB | Upstream is enough |

Hy-MT2 is a family of "fast-thinking" multilingual translation models in three sizes — 1.8B, 7B and 30B-A3B (MoE). Our **1.25-bit quantization brings the 1.8B down to 440 MB of storage and makes inference 1.5× faster**. In fast-thinking mode the 7B and 30B-A3B outperform open-source models such as DeepSeek-V4-Pro and Kimi K2.6, and the lightweight 1.8B beats mainstream commercial APIs from Microsoft and Doubao overall.

In the model card we also provide a **table of translation instruction templates** (default translation, terminology, style, personalisation, delimiter preservation, structured data, background context — in both Chinese and English), plus four sets of deployment examples: transformers, vLLM, SGLang and llama.cpp.

Recommended sampling parameters: `temperature 0.7 / top_p 0.6 / top_k 20 / repetition_penalty 1.05` for 1.8B and 7B; `0.7 / 1.0 / -1 / 1.0` for 30B-A3B. The models have **no default system prompt**.

Released alongside: [IFMTBench](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-1.25Bit-GGUF/blob/main/IFMTBench/README.md), a benchmark for translation instruction following, and the Hy-MT2-Translator Skill ([ClawHub](https://clawhub.ai/tencent-adm/hy-mt2-translator-skill) / [SkillHub](https://skillhub.cn/skills/hy-mt2-translator)).

---

### 2.6 Hy-MT1.5 1.8B — where the Sherry algorithm debuted, with an Android demo

We provide 4 repositories = 2 precisions × (HF weights / GGUF):

| Repository | Form | Size | Algorithm |
|---|---|---:|---|
| [Hy-MT1.5-1.8B-1.25bit](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-1.25bit) | safetensors | 3.8 GiB | Sherry 1.25-bit |
| [Hy-MT1.5-1.8B-1.25bit-GGUF](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-1.25bit-GGUF) | GGUF (STQ1_0) | 440.5 MiB | Sherry 1.25-bit |
| [Hy-MT1.5-1.8B-2bit](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-2bit) | safetensors | 3.3 GiB | SEQ 2-bit |
| [Hy-MT1.5-1.8B-2bit-GGUF](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-2bit-GGUF) | GGUF (q2_0c) | 572.7 MiB | SEQ 2-bit |

The base model [tencent/HY-MT1.5-1.8B](https://huggingface.co/tencent/HY-MT1.5-1.8B) natively supports **33 languages, 5 dialects and minority languages, and 1,056 translation directions**. At just 1.8B parameters it comprehensively outperforms Tower-Plus-72B and Qwen3-32B, as well as commercial translation APIs from Microsoft and Doubao.

We used two quantization routes:

- **Sherry (1.25-bit, ACL 2026)** — ternary quantization with **3:4 fine-grained sparsity**: of every 4 weights the 3 most important are stored in 1-bit `{-1, +1}` and the remaining one is zeroed, packing 4 weights into 5 bits with power-of-two alignment. 3.3 GB in FP16 → **440 MB**. Paper: [arXiv:2601.07892](https://arxiv.org/abs/2601.07892); code: [Sherry](https://github.com/Tencent/AngelSlim/tree/sherry/Sherry).
- **SEQ (2-bit)** — Stretched Elastic Quantization, which quantizes weights to `{-1.5, -0.5, 0.5, 1.5}` together with quantization-aware distillation. 3.3 GB → **574 MB**, near-lossless. Details in the [AngelSlim technical report](https://arxiv.org/abs/2602.21233).

The **Android demo APK** we provide (offline translation, including a background word-extraction mode that works across apps; no network, no data collection): [download](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-1.25bit-GGUF/resolve/main/Hy-MT-demo.apk). The demo was measured on Snapdragon 865 / 888 / 7+ Gen 2 devices.

> Two ways to use these: the `-GGUF` repositories work out of the box, while the `*-1.25bit` / `*-2bit` safetensors repositories provide the original weights for your own conversion with `convert_hf_to_gguf.py` + `llama-quantize`, and for further development.

---

### 2.7 HY-1.8B-2Bit — a 2-bit QAT general-purpose on-device model

**Repositories**: [HY-1.8B-2Bit](https://huggingface.co/AngelSlim/HY-1.8B-2Bit) (weights) ｜ [HY-1.8B-2Bit-GGUF](https://huggingface.co/AngelSlim/HY-1.8B-2Bit-GGUF) (GGUF)

We applied **quantization-aware training (QAT)** to the earlier Hunyuan-1.8B-Instruct small model, compressing it to 2-bit weight precision. This is the general-purpose on-device small model in this series.

Three core characteristics:

1. **On par with PTQ-INT4** — across a multi-dimensional evaluation covering maths, humanities and programming, it loses only **3.97%** against full precision and is within **0.13%** of the INT4 variant, at half the bit-width.
2. **Decisively ahead of dense models of the same footprint** — compared with the similarly sized HY-0.5B, the 0.5B dense model drops 21.87% on average, while HY-1.8B-2Bit leads it by **22.29%** on GSM8K and **20.62%** on LiveCodeBench.
3. **Full reasoning capability** — it inherits full-thinking and supports Dual-CoT (short CoT for intuitive queries, long CoT for compute-heavy tasks), making it the smallest model in the industry to support sophisticated reasoning paths.

In the GGUF repository we provide the complete conversion chain: `hunyuan-fp16-qdq.gguf` (3.3 GiB, fp16 after QDQ) → `hunyuan-q2_0.gguf` / `Hy-1.8B-Q2_0C.gguf` (573 MiB) and `hunyuan-q4_0.gguf` (1.0 GiB). See [README_convert_gguf.md](https://huggingface.co/AngelSlim/HY-1.8B-2Bit-GGUF/blob/main/README_convert_gguf.md) for the procedure.

> Runtime environment: **SME2 devices** (Apple M4, vivo x300 and other ARM CPUs with SME2). A Neon kernel is planned.

---

## 3. By deployment path

Three notes that apply to all the llama.cpp routes:

- **Chat needs `--jinja`** — the Hy series uses its own chat template. The model thinks before it answers, so leave `-n` / `max_tokens` generous.
- Python tools reading these files should use the **patched** `gguf-py`, with an absolute path: `sys.path.insert(0, '/path/to/llama.cpp/gguf-py')`.
- STQ1_0 requires an **imatrix**; the encoder uses it for the scale solve and the zero placement.

### 3.1 Multi-GPU data centre

Applies to: [Hy4-GGUF](https://huggingface.co/AngelSlim/Hy4-GGUF), [Hy4-preview-GGUF](https://huggingface.co/AngelSlim/Hy4-preview-GGUF), [Hy3-GGUF](https://huggingface.co/AngelSlim/Hy3-GGUF).

- **llama.cpp + CUDA**: Hy4 and Hy4-preview need a patch, with `-DCMAKE_CUDA_ARCHITECTURES=90` (H20/H100). An offline build needs **both** `-DLLAMA_BUILD_UI=OFF` and `-DLLAMA_USE_PREBUILT_UI=OFF`; the first alone still downloads prebuilt assets.
- General advice: **keep the GGUF on local disk**. llama.cpp uses mmap by default and a local disk gives the best load speed; on network storage, add `-lm none` (`--no-mmap` in older builds) to read sequentially instead.

### 3.2 Apple Silicon / Mac (Metal)

Applies to: [Hy4-flash-GGUF](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) (measured on a Mac M5 Max 128GB). Full guide: [README_MAC-Metal.md](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/blob/main/README_MAC-Metal.md).

Three modes:

| Mode | Decode | Vision |
|---|---|---|
| AR | ~36 tok/s | yes |
| MTP (`draft-mtp`, K=2) | 44–48 tok/s | yes |
| DFly (`--dfly`, K=4) | 51.95 tok/s (acceptance 0.611, mean accepted length 3.44) | text only |

### 3.3 NVIDIA DGX Spark

Applies to: the SPARK-4Bit / SPARK-4Bit-Fast builds of [Hy4-flash-GGUF](https://huggingface.co/AngelSlim/Hy4-flash-GGUF). Full guide: [README_SPARK-4Bit.md](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/blob/main/README_SPARK-4Bit.md).

- We merged the architecture support, the CUDA optimizations and MTP into a single `hy4-flash-spark.patch`, applied on upstream `2cbca389f`.
- Use `-DCMAKE_CUDA_ARCHITECTURES=121a` (Spark / GB10, CC 12.1).
- Against a build with architecture support only, our local A/B gives an indicative gain of about **Prefill +30% / Decode +20%** (SPARK-4Bit matmul tuning, gate/up and HC fusion, Q8 activation reuse, concurrent MoE).

### 3.4 Phones / ARM CPUs (on-device small models)

Applies to: the whole of [Hy-MT2](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-1.25Bit-GGUF), [Hy-MT1.5](https://huggingface.co/AngelSlim/Hy-MT1.5-1.8B-1.25bit-GGUF) and [HY-1.8B-2Bit-GGUF](https://huggingface.co/AngelSlim/HY-1.8B-2Bit-GGUF).

We provide two kernel routes; pick the branch that matches your quantization format:

| Quantization | Kernel | llama.cpp branch | Hardware |
|---|---|---|---|
| 1.25-bit (Sherry / STQ1_0) | STQ | `git fetch origin pull/22836/head:pr-22836-stq_0` | Ordinary phone CPUs, SIMD-aligned |
| 2-bit (SEQ / q2_0c) | Q2_0c + KleidiAI | `git fetch origin pull/19357/head:pr-19357-sme2-int2` | **SME2 devices** (Apple M4, vivo x300, etc.) |

### 3.5 transformers / vLLM / SGLang

The [Hy-MT2](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-1.25Bit-GGUF) model card contains three complete sets of examples (`transformers>=5.6.0`, building vLLM from source, building SGLang from source) covering the whole Hy-MT2 family. The examples use `tencent/Hy-MT2-30B-A3B`; just substitute the model path you need.

---

## 4. Quantization methods at a glance

| Method | bpw | How it works | Used in |
|---|---|---|---|
| Q4_K_M | ~4.9–6.1 | Standard llama.cpp K-quant | The safe default tier for every flagship |
| Q3_K / Q2_K_XL / Q3_K_M | 2.5–5.6 | Mixed K-quant, layers chosen by sensitivity | Hy4-flash, Hy3 |
| IQ2_XXS / IQ2_XS / IQ2-AH | 2.0625–3.6 | i-quant, expert `gate`/`up` dropped a tier | Hy4-flash, Hy4 |
| IQ1_M / UD-IQ1_M | 1.75–2.44 | Extreme mixed i-quant | Hy3, Hy4-preview |
| **STQ1_0 / Sherry** | **1.3125** | Ternary `{-d, 0, +d}` + 3:4 sparsity; 4 weights = a 4-bit code plus a 1-bit table select, one fp16 scale per 256 weights | Hy4, Hy4-preview, Hy-MT\* 1.25-bit |
| **SEQ** | 2 | Stretched Elastic Quantization, weights on `{-1.5, -0.5, 0.5, 1.5}` + quantization-aware distillation | Hy-MT1.5-2bit |
| **q2_0c** | 2 | Per-channel int2, paired with the KleidiAI SME2 kernel | HY-1.8B-2Bit, Hy-MT\* 2-bit |
| QAT 2-bit | 2 | Quantization-aware training | HY-1.8B-2Bit |
| SPARK-4Bit | ~4 | NVIDIA 4-bit floating-point format | Hy4-flash (Spark) |

We use a consistent mixed-precision approach across the three flagships: the routed experts hold the vast majority of the parameters (**97.7%** as measured on Hy4-preview), so all the aggressive low-bit pressure goes onto `ffn_gate_exps` / `ffn_up_exps`, while `ffn_down_exps` (which writes straight into the residual stream, so its error is not attenuated by a later gate), the shared experts, attention, MLA, the router and the norms all stay high.

---

## 5. Choosing a model

| Your hardware | Recommendation |
|---|---|
| Phone / ordinary ARM CPU | [Hy-MT2-1.8B-1.25Bit-GGUF](https://huggingface.co/AngelSlim/Hy-MT2-1.8B-1.25Bit-GGUF) (440 MB, translation) |
| Apple M4 / vivo x300 (SME2) | [HY-1.8B-2Bit-GGUF](https://huggingface.co/AngelSlim/HY-1.8B-2Bit-GGUF) (general chat + reasoning) |
| Mac with 128 GB unified memory | [Hy4-flash-GGUF](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) Q3_K + MTP (~50 tok/s) |
| NVIDIA DGX Spark 128GB | [Hy4-flash-GGUF](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) SPARK-4Bit-Fast (~40 tok/s for code) |
| Single 48 GB GPU | Hy4-flash Q4_K_M + Strata offload (89.4 tok/s; Strata release coming soon) |
| 1×H20 96GB | [Hy3-GGUF](https://huggingface.co/AngelSlim/Hy3-GGUF) IQ1_M, `-c 65536` + q8_0 KV |
| 2–4×H20 | Hy3 Q4_K_M + MTP |
| 8×H20 node, multimodal needed | [Hy4-GGUF](https://huggingface.co/AngelSlim/Hy4-GGUF) STQ1_0 (215 GiB) or IQ2 (310 GiB) + mmproj |

---

## 6. References

**Project**

- AngelSlim on GitHub: https://github.com/Tencent/AngelSlim
- Documentation: https://angelslim.readthedocs.io/
- Hugging Face: https://huggingface.co/AngelSlim ｜ ModelScope: https://modelscope.cn/organization/AngelSlim
- Sherry code: https://github.com/Tencent/AngelSlim/tree/sherry/Sherry

**Papers**

- AngelSlim technical report: [arXiv:2602.21233](https://arxiv.org/abs/2602.21233)
- Sherry: Hardware-Efficient 1.25-Bit Ternary Quantization (ACL 2026): [arXiv:2601.07892](https://arxiv.org/abs/2601.07892)
- HY-MT1.5 technical report: [arXiv:2512.24092](https://arxiv.org/abs/2512.24092)

**llama.cpp PRs**

- [#32517](https://github.com/ggml-org/llama.cpp/pull/32517) Hy4-flash architecture support (not yet merged)
- [#25395](https://github.com/ggml-org/llama.cpp/pull/25395) `hy_v3` architecture support (**merged**)
- [#22836](https://github.com/ggml-org/llama.cpp/pull/22836) STQ1_0 kernel
- [#19357](https://github.com/ggml-org/llama.cpp/pull/19357) SME2 int2 / q2_0c kernel

