# ProtTeX 完全初学者指南（完整扩展版）

> **适合人群**：从未接触过蛋白质结构建模、语言模型或向量量化的读者，但想真正理解 ProtTeX 每一个技术环节在做什么。
>
> **阅读方式**：从头到尾按顺序读。每一章都建立在前一章的基础上。
>
> **扩展版目标**：不只给你直觉，还要让你把源码里的对象、张量维度、推理链路一一对上。

---

## 目录

0. [先把文档里的三套数字分清楚](#0-先把文档里的三套数字分清楚)
1. [蛋白质是什么——完全零基础讲解](#1-蛋白质是什么完全零基础讲解)
2. [什么是蛋白质的 tokenization](#2-什么是蛋白质的-tokenization)
3. [ProtTeX 解决什么问题](#3-prottex-解决什么问题)
4. [最关键的事：ProtTeX 是两层系统](#4-最关键的事prottex-是两层系统)
5. [ProToken：结构 tokenizer 深度解析](#5-protoken结构-tokenizer-深度解析)
6. [VQ-VAE 概念详解：什么是向量量化](#6-vq-vae-概念详解什么是向量量化)
7. [编码器架构逐层解析（含精确维度）](#7-编码器架构逐层解析含精确维度)
8. [向量量化瓶颈：codebook 与 code indices](#8-向量量化瓶颈codebook-与-code-indices)
9. [解码器架构逐层解析（含精确维度）](#9-解码器架构逐层解析含精确维度)
10. [训练损失与 straight-through 技巧](#10-训练损失与-straight-through-技巧)
11. [ProToken 推理流程：PDB 到 code_indices](#11-protoken-推理流程pdb-到-code_indices)
12. [character.json 是什么：token 到字符的映射](#12-characterjson-是什么token-到字符的映射)
13. [ProtTeX LLM：LLaMA-3 微调方案解析](#13-prottex-llmllama-3-微调方案解析)
14. [LLM 的输入格式与 prompt 模板](#14-llm-的输入格式与-prompt-模板)
15. [四大任务详解](#15-四大任务详解)
16. [从 PDB 到蛋白质功能预测：完整流程串联](#16-从-pdb-到蛋白质功能预测完整流程串联)
17. [从氨基酸序列到三维结构：结构预测流程](#17-从氨基酸序列到三维结构结构预测流程)
18. [多构象采样：生成同一蛋白的不同状态](#18-多构象采样生成同一蛋白的不同状态)
19. [可控设计：按需定制蛋白质](#19-可控设计按需定制蛋白质)
20. [detokenize：把 LLM 输出变回三维坐标](#20-detokenize把-llm-输出变回三维坐标)
21. [为什么 ProToken 用 JAX，ProtTeX 用 PyTorch](#21-为什么-protoken-用-jaxprottex-用-pytorch)
22. [张量速查表](#22-张量速查表)
23. [常见误区](#23-常见误区)
24. [已知问题与注意事项](#24-已知问题与注意事项)
25. [源码阅读顺序](#25-源码阅读顺序)
26. [配置文件速查](#26-配置文件速查)
27. [环境依赖说明](#27-环境依赖说明)

---

## 0. 先把文档里的三套数字分清楚

在进入正题之前，请先建立一个重要习惯：**看到一个具体数字，先问它属于哪一层。**

ProtTeX 系统至少涉及三个独立的数字体系：

| 层级 | 含义 | 典型数字示例 |
|------|------|------------|
| ProToken 架构层 | encoder/decoder 内部的隐维度、注意力头数、层数 | `single_channel=256`，`pair_channel=128`，`num_code=512`，`dim_code=12` |
| ProToken 序列层 | 输入 PDB 序列长度与填充后长度 | `NRES=1024`（填充上限），实际蛋白可为 70~500 |
| LLM 层 | Transformer 词表与隐藏维度 | `vocab_size=128832`，`hidden_size=4096`，`max_position_embeddings=8192` |

### 0.1 三层之间的关系

```
真实蛋白 (PDB文件)
     |
     | [ProToken 编码器]   JAX/Flax
     |
     v
code_indices: shape [Nres]  整数序列，每个值 in [0, 511]
     |
     | [character.json 映射]  tokenizer_metadata/character.json
     |
     v
Unicode 字符串（如 緭伣僭粝...）
     |
     | [LLaMA-3 tokenizer]   PyTorch/HuggingFace
     |
     v
input_ids: shape [context_len]  送入 LLM
```

### 0.2 最容易混淆的三个 token 概念

| 名字 | 什么东西 | 数量级 |
|------|----------|--------|
| **ProToken / code_index** | 结构 token，整数 0~511，代表一个残基的局部结构 | 每个残基 1 个 |
| **character（Unicode字）** | 代表 code_index 的 Unicode 字符，用于拼成字符串送给 LLM | 每个残基 1 个字符 |
| **LLM token** | LLaMA-3 BPE tokenizer 切出来的 subword | 每个残基约 1~3 个 LLM token |

### 0.3 本文真正要帮你搞明白的问题

读完这份扩展版，你应该能回答：

1. 一条 PDB 文件怎么变成一串 Unicode 字符串？
2. `code_indices` 是什么形状、什么数据类型？
3. Evoformer stack 里的 `single_channel=256` 和 `pair_channel=128` 分别代表什么？
4. VQ-VAE 为什么需要 straight-through estimator？
5. `project_in` 和 `project_out` 这两个 Dense 层的作用是什么？
6. 四种任务的 prompt 模板有什么区别？
7. 为什么 ProToken 用 JAX 而不是 PyTorch？

---

## 1. 蛋白质是什么——完全零基础讲解

### 1.1 积木串成的分子机器

把蛋白质想象成一串**积木珠子项链**：

```
N - C - C - N - C - C - N - C - C - ... （主链骨架）
    |       |       |
    R1      R2      R3    （侧链，各不相同）
```

每个重复单元叫**氨基酸（amino acid）**。自然界蛋白质里常用的氨基酸只有 **20 种**，
就像 20 种不同颜色/形状的积木。它们有单字母缩写：

```
A(丙氨酸)  G(甘氨酸)  V(缬氨酸)  L(亮氨酸)  I(异亮氨酸)
P(脯氨酸)  F(苯丙氨酸) W(色氨酸)  M(蛋氨酸)  S(丝氨酸)
T(苏氨酸)  C(半胱氨酸) Y(酪氨酸)  H(组氨酸)  D(天冬氨酸)
E(谷氨酸)  N(天冬酰胺) Q(谷氨酰胺) K(赖氨酸)  R(精氨酸)
```

### 1.2 序列决定形状，形状决定功能

关键规律：**一旦你确定了珠子的排列顺序（序列），蛋白质就会自动折叠成固定的三维形状，形状决定功能。**

```
序列: M-K-I-V-L-A-T-R-N-K-G-K-I-R-...
   ↓ 折叠（自发，微秒到毫秒级）
三维形状（alpha螺旋、beta折叠、loop...）
   ↓
生物功能（催化、信号传递、结构支撑、运输...）
```

### 1.3 原子坐标：三维结构的数学表达

每个残基有若干原子（主链 N, CA, C, O 加侧链），各有三维坐标（x, y, z）单位埃（Angstrom, 1Å=0.1nm）。

PDB 文件里长这样：

```
ATOM      1  N   MET A   1       8.814  10.234  12.567  1.00 20.00           N
ATOM      2  CA  MET A   1       9.523  11.456  12.890  1.00 18.50           C
ATOM      3  C   MET A   1      10.234  11.234  14.123  1.00 17.80           C
ATOM      4  O   MET A   1      10.890  10.234  14.234  1.00 16.90           O
```

### 1.4 atom37 格式：37个原子槽

20 种氨基酸中最大的（色氨酸 W）有约 14 个重原子，加上主链 4 个共约 18 个。
ProToken 采用 AlphaFold2 标准：**每个残基统一分配 37 个原子槽（atom37格式）**。

```python
# ProToken 里的表示：
template_all_atom_positions: shape [Nres, 37, 3]   # 每个残基 37个原子槽 x 3坐标
template_all_atom_masks:     shape [Nres, 37]       # 1=该槽有原子, 0=没有
```

实际上只有真正存在的原子才有非零坐标，其余槽的坐标为 0，mask 为 0。

---

## 2. 什么是蛋白质的 tokenization

### 2.1 NLP 里的 tokenization 回顾

在自然语言处理（NLP）里，把文字切成模型能处理的单元叫 tokenization：

```
原始文本: "Hello, protein!"
     ↓ BPE tokenization
token ids: [15496, 11, 7532, 0]
     ↓ embedding 查表
向量序列: [[0.1, -0.3, ...], [0.4, 0.2, ...], ...]
```

每个整数是词表里的一个词条。模型把整数序列变成向量，再做自注意力等操作。

### 2.2 氨基酸序列的 tokenization（相对简单）

氨基酸序列天然就是字母串，可以直接映射到字符：

```python
# character_aa_dict.pkl: 把氨基酸字母映射到 Unicode 字符
# 例如：'A' -> '啊', 'G' -> '哦', ...
aa_sequence = ['M', 'K', 'I', 'V', 'L', ...]
input_aatoken = ''.join([character_aa_dict[aa] for aa in aa_sequence])
# 结果：'某某某某某...' (Unicode字符串)
```

### 2.3 蛋白质结构的 tokenization（ProtTeX 核心创新）

**结构是连续的实数坐标，不能直接 tokenize。**

三维坐标是连续的实数，而语言模型只能处理离散的整数 token。
ProToken 的解决方案：**训练一个 VQ-VAE 神经网络，把每个残基的局部三维结构压缩成一个整数（0~511）。**

```
三维结构（原子坐标）
     ↓ ProToken 编码器（Evoformer + IPA + Structure Module）
连续向量 [dim=256]  ← single_activations
     ↓ project_in Dense(256 → 12)
低维向量 [dim=12]
     ↓ 向量量化（找最近邻 codebook entry）
离散整数 in [0, 511]  ← 这就是「结构 token」= code_index
```

### 2.4 类比：把结构「词汇化」

你可以把 512 个 code 想象成 **512 种标准结构片段**（就像字典里 512 个字）。

当 ProToken 看到一个残基时，它问：
**「这个残基的局部结构，最像我 codebook 里的哪种标准片段？」**

它给出编号（0~511），这个编号就是该残基的结构 token。

512 个结构词覆盖了蛋白质里各种局部构象：螺旋起始/中间/末尾、折叠片/loop/转角等。

---
## 3. ProtTeX 解决什么问题

### 3.1 传统方法的局限

蛋白质的四大核心任务长期以来由四类专门模型分别处理：

| 任务 | 传统工具 | 局限 |
|------|----------|------|
| 功能预测 | InterPro、GO 预测模型 | 只看序列，结构信息利用不足 |
| 结构预测 | AlphaFold2、ESMFold | 只从序列预测单一结构 |
| 多构象采样 | MD 模拟、EnsembleFold | 计算成本极高，难以快速采样 |
| 蛋白质设计 | RoseTTAFold、RFDiffusion | 工具链复杂，难以自然语言引导 |

此外这些工具各自独立，无法用自然语言与用户交互，也无法统一处理多种任务。

### 3.2 ProtTeX 的统一框架

ProtTeX 的核心思路：**把结构 tokenize 之后，序列+结构都变成了文字，再用一个统一的语言模型处理所有任务。**

```
                    ProtTeX 统一框架
  ─────────────────────────────────────────────────────
  输入:  自然语言描述 + 氨基酸序列字符 + 结构字符串
                       |
              LLaMA-3 8B（微调版）
                       |
  输出:  功能描述 | 序列字符+结构字符 | 混合输出
  ─────────────────────────────────────────────────────
  任务1: 功能推断  → 输出自然语言功能描述
  任务2: 结构预测  → 输入序列字符，输出结构字符
  任务3: 多构象采样 → 输入序列字符，采样多条结构字符序列
  任务4: 可控设计  → 输入功能描述，输出序列字符+结构字符
  ─────────────────────────────────────────────────────
```

### 3.3 核心论文

- **ProToken**：Lin et al., *Tokenizing Foldable Protein Structures with Machine-Learned Artificial Amino-Acid Vocabulary*, Chemical Science, 2025, DOI: 10.1039/D5SC02055G
- **ProtTeX**：Ma et al., *ProtTeX: Structure-In-Context Reasoning and Editing of Proteins with Large Language Models*, J. Chem. Inf. Model., 2025, DOI: 10.1021/acs.jcim.5c00585

---

## 4. 最关键的事：ProtTeX 是两层系统

> **ProtTeX = ProToken（JAX/Flax 结构 tokenizer）+ LLaMA-3（PyTorch 语言模型）**

两层完全独立，使用不同的框架，解决不同的子问题。

### 4.1 两层系统的职责分工

```
┌─────────────────────────────────────────────────────────────┐
│                     第一层：ProToken                         │
│          框架：JAX 0.4.20 + Flax 0.8.3   语言：Python        │
│                                                             │
│  输入: PDB 原子坐标 → 特征 (torsion angles, pseudo-beta...) │
│  输出: code_indices 整数序列 [0, 511]                        │
│  解码: code_indices → 三维原子坐标                           │
│                                                             │
│  关键组件:                                                   │
│    VQ_Encoder  → Evoformer + IPA → single_act [Nres, 256]  │
│    project_in  → Dense(256→12)                             │
│    VQTokenizer → codebook [512, 12] → code_indices [Nres]  │
│    project_out → Dense(12→256)                             │
│    VQ_Decoder  → Evoformer → single_act [Nres, 256]        │
│    Protein_Decoder → IPA → 原子坐标 [Nres, 37, 3]          │
│                                                             │
│  权重文件: ProToken/ckpts/protoken_params_130000.pkl        │
└─────────────────────────────────────────────────────────────┘
                 ↕ (character.json 离散映射)
┌─────────────────────────────────────────────────────────────┐
│                  第二层：ProtTeX LLM                         │
│      框架：PyTorch 2.1.2 + HuggingFace Transformers 4.44.2 │
│                                                             │
│  输入: Unicode 字符串（序列字符 + 结构字符 + 自然语言）       │
│  输出: Unicode 字符串（功能文本 | 序列字符 | 结构字符）       │
│                                                             │
│  关键参数:                                                   │
│    模型: LLaMA-3 (LlamaForCausalLM)                        │
│    hidden_size: 4096                                        │
│    num_hidden_layers: 32                                    │
│    num_attention_heads: 32 (GQA: kv_heads=8)               │
│    intermediate_size: 14336 (FFN)                           │
│    vocab_size: 128832                                       │
│    max_position_embeddings: 8192                            │
│    torch_dtype: bfloat16                                    │
│    微调: SFT 250000 步（checkpoint-250000）                  │
│                                                             │
│  权重文件: model/ProtTeX/*.safetensors (4个分片)             │
└─────────────────────────────────────────────────────────────┘
```

### 4.2 信息流：从原子坐标到 LLM 再回到原子坐标

```
PDB 文件
  ↓  scripts/tokenize_pdb.py  (JAX/Flax)
     pipeline.py: PDB → torsion_angles, pseudo_beta, backbone_affine...
     VQ_Encoder → project_in → VQTokenizer.st_quantize
     输出: code_indices [Nres] + recon_pos [Nres,37,3]
  ↓
*.pkl 文件 {code_indices, aatype, seq_mask, seq_len, tmscore, rmsd}
  ↓  scripts/function_inference.py  (PyTorch)
     读取 code_indices[:seq_len]
     for i in code_indices:
         字符 = character_protoken[i]   # character.json
     input_protoken = ''.join(字符串)
     for aa in aa_sequence:
         字符 = character_aa_dict[aa]   # character_aa_dict.pkl
     input_aatoken = ''.join(字符串)
     prompt = 用户问题 + < protein sequence>aatoken</ protein sequence>
             + < protein structure>protoken</ protein structure>
     input_ids = tokenizer.encode(prompt)
     output_ids = model.generate(input_ids, ...)
     response = tokenizer.decode(output_ids)[len(input):]
  ↓  （如果需要 3D 结构）
scripts/detokenize_pdb.py  (JAX/Flax)
     解析 LLM 输出里的 < protein structure>...</ protein structure>
     映射回 code_indices
     DecoderCell: VQTokenizer.decode_ids → project_out → VQ_Decoder → Protein_Decoder
     输出: .pdb 文件
```

---
## 5. ProToken：结构 tokenizer 深度解析

### 5.1 ProToken 整体架构图

```
           ProToken 完整数据流（推理模式）

  输入 PDB
      |
      v
  pipeline.py: protoken_input_generator()
      |  输出特征 dict：
      |  seq_mask          [Nres]
      |  fake_aatype        [Nres]   (全 Gly，index=7)
      |  aatype             [Nres]   (真实氨基酸类型)
      |  residue_index      [Nres]
      |  template_all_atom_masks  [Nres, 37]
      |  template_all_atom_positions [Nres, 37, 3]
      |  template_pseudo_beta  [Nres, 3]
      |  backbone_affine_tensor   [Nres, 7]  (四元数+平移)
      |  torsion_angles_sin_cos   [Nres, 3, 2]  (phi/psi/omega)
      |  torsion_angles_mask      [Nres, 3]
      |
      |  （填充到 NRES=1024，batch_size=1）
      v
  ┌──────────────────────────────────────────────┐
  │  InferenceCell.__call__()                     │
  │                                              │
  │  [1] VQ_Encoder                             │
  │      Feature_Initializer:                   │
  │        torsion sin/cos [Nres,6]+mask[Nres,3] │
  │          → template_single_embedding [Nres,256]│
  │        rel_pos [Nres,Nres,64]               │
  │          → pair_activations [Nres,Nres,128] │
  │        pseudo_beta_dgram [Nres,Nres,36]     │
  │          → add to pair_activations          │
  │        template_embedding (1个Evoformer块)  │
  │          → update pair_activations          │
  │                                              │
  │      pair_evoformer_update_stack (2层):      │
  │        single [Nres,256] + pair [Nres,Nres,128] │
  │        互相更新                              │
  │                                              │
  │      single_residual_update_stack (4层):     │
  │        单向 transformer 更新 single          │
  │                                              │
  │      co_evoformer_update_stack (2层):        │
  │        再次 single + pair 互相更新           │
  │                                              │
  │      extended_structure_module (8层IPA):     │
  │        → final_single_activations [Nres,256] │
  │          (LayerNorm 后输出)                  │
  │                                              │
  │  [2] project_in: Dense(256 → 12)            │
  │      single_act [Nres,256] → [Nres,12]      │
  │                                              │
  │  [3] VQTokenizer.st_quantize()              │
  │      L2 normalize [Nres,12]                 │
  │      距离矩阵 [Nres, 512]                   │
  │      argmax → encoding_indices [Nres]        │
  │      straight-through: quantized [Nres,12]  │
  │                                              │
  │  [4] project_out: Dense(12 → 256)           │
  │      quantized [Nres,12] → [Nres,256]       │
  │                                              │
  │  [5] VQ_Decoder                             │
  │      rel_pos → pair_act [Nres,Nres,128]     │
  │      pair + single evoformer 更新           │
  │      → single_act_decode [Nres,256]         │
  │      → pair_act_decode [Nres,Nres,128]      │
  │                                              │
  │  [6] Protein_Decoder                        │
  │      pre_sm_single_update: Dense(256→384)   │
  │      FrameInitializer (1层IPA)               │
  │      structure_decoder_module (8层IPA)       │
  │      → final_atom_positions [Nres,37,3]     │
  │      → pLDDT_logits [Nres,50]              │
  └──────────────────────────────────────────────┘
      |
      v
  aux_result = {
      recon_pos: [Nres, 37, 3]  重建的原子坐标
      code_indices: [Nres]      结构 token 整数序列
  }
```

### 5.2 为什么需要如此复杂的编码器

一个残基的局部结构不是孤立的——**它受周围残基的影响**。

例如，同样是 Alanine（A），在螺旋中间和在 loop 上的局部构象是不同的。

ProToken 编码器通过 Evoformer（同时建模序列关系和结构关系）捕获这种上下文依赖：

- **single track**：每个残基自身的表示，形状 `[Nres, 256]`
- **pair track**：残基对之间的关系，形状 `[Nres, Nres, 128]`
- **IPA（Invariant Point Attention）**：用刚体变换表达三维空间关系

最终编码出来的 256 维向量包含了该残基在整个蛋白质上下文中的结构信息。

### 5.3 模块组成与关键类名

| 类名 | 文件 | 职责 |
|------|------|------|
| `Feature_Initializer` | `model/encoder.py` | 从原子坐标初始化 single 和 pair tracks |
| `VQ_Encoder` | `model/encoder.py` | 完整编码器：Evoformer + IPA → 256 维输出 |
| `VQTokenizer` | `tokenizer/vector_quantization.py` | VQ 量化：输入 12 维向量，输出 0~511 整数 |
| `VQ_Decoder` | `model/decoder.py` | 把量化向量变回 single/pair 表示 |
| `Protein_Decoder` | `model/decoder.py` | 把 single/pair 表示变回原子坐标（IPA） |
| `InferenceCell` | `inference/inference_new.py` | 整合 Encoder+VQ+Decoder 的推理主函数 |
| `DecoderCell` | `inference/inference_new.py` | 仅解码：code_indices → 原子坐标 |
| `FlashEvoformerStack` | `model/flash_evoformer.py` | 一个 Evoformer block（single+pair 双轨更新） |
| `SelfResidualTransformer` | `model/transformers.py` | 仅 single track 的 transformer 层 |
| `StructureModule` | `modules/structure.py` | IPA + 侧链预测模块（AF2 风格） |

---

## 6. VQ-VAE 概念详解：什么是向量量化

### 6.1 VAE 回顾：把信息压缩到瓶颈

VAE（变分自编码器）的核心思想：

```
输入 x                         输出 x'
  |                               ^
  v                               |
编码器 E(x)                  解码器 D(z)
  |                               ^
  v                               |
      z（连续向量，低维瓶颈）────────┘
```

训练目标：让输出 x' 尽量接近输入 x（重建损失），同时 z 要尽量小（正则化）。

### 6.2 VQ-VAE：把瓶颈变成离散整数

VQ-VAE（Vector Quantized VAE）在 z 这一步加了一个额外操作：**向量量化**。

```
输入 x
  |
  v
编码器 E(x) → z_e（连续向量，12 维）
  |
  v  向量量化（最近邻查找）
  |  z_q = codebook[argmin||z_e - codebook[k]||^2]
  v
z_q（也是 12 维，但只能是 512 种离散值之一）
  |
  v
解码器 D(z_q) → x'
```

整个 codebook 是一个 `[512, 12]` 的可训练矩阵。
每一行是一种标准结构片段的 12 维表示。
量化操作：找出和 z_e 最近的 codebook 行，返回其索引。

### 6.3 为什么要量化？

量化之后，每个残基的结构可以用一个整数（0~511）完整表达。
这样就可以：
- 把结构当作「词」，像文字一样处理
- 和语言模型的词表兼容
- 压缩存储（1 个整数 vs 256 个浮点数）

### 6.4 Straight-Through Estimator：反向传播的技巧

**问题**：argmin 操作不可微，梯度无法穿过量化步骤传到编码器。

**解决方案**：Straight-Through Estimator（STE）

```python
# 前向传播：用量化后的值
quantized = codebook[encoding_indices]
# 反向传播：假装没有量化，梯度直接穿过
quantized = x + jax.lax.stop_gradient(quantized - x)
#           ^                          ^
#     让 x 的梯度穿过            阻止量化值的梯度
```

数学上：`d(quantized)/d(x) = 1`（虽然前向值用的是 quantized，但梯度当作恒等映射）。

这是 VQ-VAE 训练的核心技巧，ProToken 的代码里直接实现了这个逻辑。

### 6.5 CodeBook 的训练损失

VQ-VAE 有两个辅助损失帮助 codebook 和编码器一起收敛：

```python
# e_latent_loss: 让编码器输出靠近选中的 codebook entry
# （只对编码器 z_e 施加梯度，codebook 用 stop_gradient）
e_latent_loss = sum(||z_q_sg - z_e||^2 * mask) / sum(mask)

# q_latent_loss: 让 codebook entry 靠近编码器输出
# （只对 codebook 施加梯度，z_e 用 stop_gradient）
q_latent_loss = sum(||z_q - z_e_sg||^2 * mask) / sum(mask)

# 训练配置里的权重：
# e_latent_loss_weight: 2.5
# q_latent_loss_weight: 22.5
```

还有 entropy_loss（防止 codebook 坍缩，让所有 512 个 code 都被均匀使用）和 uniformity_loss（让编码空间分布均匀）。

---
## 7. 编码器架构逐层解析（含精确维度）

### 7.1 输入特征详细规格

在 `pipeline.py` 的 `protoken_input_generator()` 里，对每个 PDB 文件提取以下特征（填充到 NRES=1024）：

| 特征名 | 形状 | 数据类型 | 含义 |
|--------|------|----------|------|
| `seq_mask` | `[NRES]` | int32 | 1=真实残基, 0=填充 |
| `fake_aatype` | `[NRES]` | int32 | 全部是 Glycine(7)，送入 encoder 的序列 |
| `aatype` | `[NRES]` | int32 | 真实氨基酸类型（0~19），用于解码器输出 |
| `residue_index` | `[NRES]` | int32 | 残基编号（从 PDB 文件读取） |
| `template_all_atom_masks` | `[NRES, 37]` | int32 | 原子存在 mask |
| `template_all_atom_positions` | `[NRES, 37, 3]` | float32 | 原子三维坐标（单位：埃） |
| `template_pseudo_beta` | `[NRES, 3]` | float32 | Cβ 坐标（Gly 用 Cα 代替） |
| `backbone_affine_tensor` | `[NRES, 7]` | float32 | 主链刚体（四元数4 + 平移3） |
| `torsion_angles_sin_cos` | `[NRES, 3, 2]` | float32 | phi/psi/omega 的 sin/cos |
| `torsion_angles_mask` | `[NRES, 3]` | int32 | 扭转角有效 mask |

注意：`fake_aatype` 全为 Gly，原因是 ProToken 要从**纯结构**中提取信息，避免序列信息泄漏到结构 token 里。

### 7.2 Feature_Initializer：初始化 single 和 pair

```
输入:
  seq_mask              [NRES]
  residue_index         [NRES]
  template_all_atom_masks  [NRES, 37]
  template_all_atom_positions [NRES, 37, 3]
  template_pseudo_beta  [NRES, 3]
  torsion_angles_sin_cos  [NRES, 3, 2]
  torsion_angles_mask     [NRES, 3]

步骤 1: 合并扭转角特征
  torsion_angles_sin_cos reshape → [NRES, 6]
  concat torsion_angles_mask → template_features [NRES, 9]

步骤 2: 初始化 single_activations
  template_features [NRES, 9]
    → template_single_embedding Dense(9→256) → [NRES, 256]
    → ReLU
    → template_projection Dense(256→256) → [NRES, 256]
    = single_activations_init  [NRES, 256]

步骤 3: 相对位置编码
  residue_index [NRES]
    → RelativePositionEmbedding
      (exact_distance=8, num_buckets=16, max_distance=32)
    → rel_pos [NRES, NRES, 64]
    → pair_activations Dense(64→128) → [NRES, NRES, 128]

步骤 4: 距离图
  template_pseudo_beta [NRES, 3]
    → dgram_from_positions(num_bins=36, min=2.5, max=8.0)
    → pseudo_beta_dgram [NRES, NRES, 36]
    → prev_pos_linear Dense(36→128) → [NRES, NRES, 128]
    → pair_activations += 上面结果 * mask_2d

步骤 5: 模板嵌入（1层Evoformer）
  pair_activations [NRES, NRES, 128]
    → template_embedding(FlashSingleTemplateEmbedding, 1个Evoformer块)
    → template_pair_representation [NRES, NRES, 128]
    → pair_activations_init = pair_activations + template_pair_representation

输出:
  single_activations_init  [NRES, 256]
  pair_activations_init    [NRES, NRES, 128]
```

### 7.3 VQ_Encoder 的三级处理栈

VQ_Encoder 在 Feature_Initializer 之后运行三级处理栈：

**第一级：pair_evoformer_update_stack（2层）**

```
输入: single_activations [NRES, 256], pair_activations [NRES, NRES, 128]

FlashEvoformerStack × 2:
  单层结构:
    - OuterProduct(single → pair): [NRES,256] → [NRES,NRES,128]
    - 更新 pair activations
    - TriangleAttention（行/列），处理 pair [NRES,NRES,128]
    - MSA-style attention 更新 single
    - FFN（4x expansion: 128 → 512 → 128 对 pair；256 → 1024 → 256 对 single）
  最后一层额外做 LayerNorm

输出: single_activations [NRES, 256], pair_activations [NRES, NRES, 128]
```

**第二级：single_residual_update_stack（4层）**

```
输入: single_activations_init [NRES, 256]（注意：从 init 重新开始！）
      pair_activations（来自第一级的输出）

SelfResidualTransformer × 4:
  - 自注意力（8头, head_dim=32, biased by pair_act）
  - FFN（4x expansion: 256 → 1024 → 256）
  - 残差连接
  最后一层: ResidualLN 归一化 + Dropout

postln_scale 累积: single_act = 1.0 * single_act + accumulated_act

输出: single_activations [NRES, 256]
```

**第三级：co_evoformer_update_stack（2层）**

```
输入: single_activations [NRES, 256]（来自第二级）
      pair_activations [NRES, NRES, 128]（来自第一级）

FlashEvoformerStack × 2（和第一级结构相同）
  同时更新 single 和 pair
  最后一层 LayerNorm

输出: single_activations [NRES, 256], pair_activations [NRES, NRES, 128]
```

### 7.4 Extended Structure Module（IPA，8层）

在三级处理栈之后，运行 StructureModule（AlphaFold2 风格的 IPA）：

```
输入: single_activations [NRES, 256]
      pair_activations [NRES, NRES, 128]
      backbone_affine_tensor [NRES, 7] （初始刚体）

StructureModule (8层, 配置: single_channel=256, pair_channel=128):
  每层:
    - InvariantPointAttention(IPA):
        num_head=8, num_scalar_qk=16, num_scalar_v=16
        num_point_qk=4, num_point_v=8
        输入 single [NRES,256] + pair [NRES,NRES,128] + 刚体变换
        输出 single [NRES,256]（旋转不变的注意力更新）
    - Transition FFN
    - 预测背景刚体变换（更新 backbone frames）
    - MultiRigidSidechain: 预测侧链扭角和坐标
  累积所有层的刚体变换 → structure_traj [8, NRES, 7]

输出: final_atom_positions [NRES, 37, 3]
      esm_single_act [NRES, 256]  ← 这是编码器最终输出
      (经过 esm_post_ln LayerNorm)
```

**最终编码器输出**：`final_single_activations [NRES, 256]`

---

## 8. 向量量化瓶颈：codebook 与 code indices

### 8.1 project_in：降维到 12

```python
# 编码器输出 256 维，但 codebook 是 12 维的
# project_in: Dense(256 → 12), no bias, lecun_normal init
single_act_project_in = self.project_in(single_act)
# single_act: [NRES, 256]  →  single_act_project_in: [NRES, 12]
```

为什么只要 12 维？论文发现 12 维的 codebook 已经足够表达蛋白质局部结构信息，
而且压缩到 12 维后量化误差更小（code 之间的区分更清晰）。

### 8.2 VQTokenizer：向量量化核心

```python
class VQTokenizer(nn.Module):
    # codebook 参数: shape [512, 12]
    # 即 512 个 code，每个 12 维
    codebook: param shape [num_code=512, dim_code=12]

def st_quantize(self, x, mask, entropy_tau=1.0):
    # x: [NRES, 12]
    # 步骤 1: L2 归一化
    x = x / max(||x||, 1e-6)  # [NRES, 12]

    # 步骤 2: 计算到所有 codebook entry 的距离
    # distances[i,k] = ||x_i - codebook_k||^2
    # 由于 L2 归一化后 ||x||^2=1, ||codebook||^2=1
    # 距离公式简化: ||x-c||^2 = 2 - 2*x.c
    distances = squared_euclidean_distance(x, codebook)  # [NRES, 512]

    # 步骤 3: 取最近邻
    encoding_indices = argmax(-distances)  # [NRES], int32, in [0, 511]

    # 步骤 4: 查表得到量化向量
    encodings = one_hot(encoding_indices, 512)  # [NRES, 512]
    quantized = dot(encodings, codebook)  # [NRES, 12]

    # 步骤 5: Straight-Through Estimator
    # 前向传播用 quantized，反向传播梯度直接穿过
    quantized = x + stop_gradient(quantized - x)  # [NRES, 12]
    # 等价于: 前向=quantized, 后向=dx/dx=1

    return quantized, {
        'encoding_indices': encoding_indices,  # [NRES] ← 最终的结构 token！
        'encodings': encodings,                 # [NRES, 512]
        'distances': distances,                 # [NRES, 512]
        ...
    }
```

### 8.3 code_indices 的含义

`encoding_indices`（在推理代码里叫 `code_indices`）是**最终的结构 token 序列**：

```
code_indices: shape [NRES], dtype=int32
每个元素 ∈ {0, 1, 2, ..., 511}
代表该位置残基的局部结构最接近 512 个标准片段中的哪一个

示例（假设蛋白有 70 个残基，填充到 1024）：
[342, 156, 89, 421, 7, 203, ...（70个真实值）... 0, 0, ...(954个填充值)]
真正使用时取 code_indices[:seq_len]，即只取前 70 个
```

### 8.4 project_out：升维回 256

```python
# project_out: Dense(12 → 256), no bias, lecun_normal init
vq_act_project_out = self.project_out(vq_act)
# quantized/vq_act: [NRES, 12]  →  vq_act_project_out: [NRES, 256]
# 这个 256 维向量作为解码器的输入
```

在解码流程（detokenize）里，DecoderCell 直接从 code_indices 出发：

```python
# 绕过 encoder，直接用 codebook 查表
vq_act = vq_tokenizer.decode_ids(code_indices)
# code_indices: [NRES]  →  vq_act: [NRES, 12]（codebook 查表）
# 然后同样 project_out → 256 → 解码器
```

---
## 9. 解码器架构逐层解析（含精确维度）

### 9.1 VQ_Decoder：从量化向量重建 single/pair 表示

```
输入: vq_act [NRES, 256]  （project_out 的输出）
      seq_mask [NRES]
      residue_index [NRES]

步骤 1: pre_layer_norm（可选，推理模式下 pre_layer_norm=False）
  vq_act = LayerNorm(vq_act)  （训练时用，推理时跳过）

步骤 2: 初始化 pair_act
  rel_pos: RelativePositionEmbedding(exact_distance=8, num_buckets=16, max_distance=32)
           → [NRES, NRES, 64]
  pair_act = Dense(64→128)(rel_pos)  → [NRES, NRES, 128]
  (注意：解码器不用距离图，直接用纯相对位置编码)

步骤 3: pair_evoformer_update_stack（2层）
  输入: single=vq_act [NRES,256], pair=pair_act [NRES,NRES,128]
  FlashEvoformerStack × 2
  输出: single [NRES,256], pair_activations [NRES,NRES,128]

步骤 4: single_update_transformer_stack（4层）
  输入: vq_act [NRES,256]（重新从 vq_act 出发！）
        pair_activations（来自步骤3）
  SelfResidualTransformer × 4
  postln_scale: single_act = 1.0 * single_act + accumulated_act
  输出: single_act [NRES,256]

步骤 5: co_evoformer_update_stack（2层）
  输入: single_act, pair_activations
  FlashEvoformerStack × 2
  输出: single_act [NRES,256], pair_act [NRES,NRES,128]

步骤 6: DistogramHead（训练时用）
  pair_act → dist_logits [NRES,NRES,36]（预测距离分布）

输出: single_act_decode [NRES,256]
      pair_act_decode [NRES,NRES,128]
      dist_logits [NRES,NRES,36]
      dist_bin_edges
```

### 9.2 Protein_Decoder：从 single/pair 恢复原子坐标

```
输入: single_act [NRES, 256]
      pair_act [NRES, NRES, 128]
      seq_mask [NRES]
      aatype [NRES]  （注意：内部强制设为全 Gly！）

步骤 1: 升维
  pre_sm_single_update: Dense(256→384)
  → pre_sm_single_act [NRES, 384]
  (解码器的 IPA 用 384 维，比编码器的 256 维更大)

步骤 2: FrameInitializer（1层IPA）
  config: single_channel=384, pair_channel=128, num_layer=1
  → affine_output_new [1, NRES, 7]  (预测初始刚体帧)
  → act_initializer [NRES, 384]

步骤 3: structure_decoder_module（8层IPA）
  config: single_channel=384, pair_channel=128, num_layer=8
  num_head=12, num_scalar_qk=16, num_scalar_v=16
  num_point_qk=4, num_point_v=8
  每层更新 single_activations 和 backbone frames
  → structure_traj [8, NRES, 7]  (8层的刚体帧轨迹)
  → final_affines [NRES, 7]
  → MultiRigidSidechain: 预测 14 个侧链扭角
    → sidechain_atom_pos → atom14_pred_positions [NRES,14,3]
    → 转换到 atom37 格式 → final_atom_positions [NRES,37,3]

步骤 4: PredictedLDDTHead
  单链激活 + pair + 刚体 → pLDDT_logits [NRES, 50]
  (50个分箱，覆盖 pLDDT 0~100)

输出: final_atom_positions [NRES, 37, 3]   ← 最终原子坐标
      atom14_pred_positions [NRES, 14, 3]  ← 14原子格式
      structure_traj [8, NRES, 7]
      normed_single, normed_pair
      pLDDT_logits [NRES, 50]
```

### 9.3 为什么 Protein_Decoder 强制用全 Gly

```python
# Protein_Decoder.__call__ 里有这一行：
aatype = jnp.ones_like(aatype).astype(jnp.int32) * 7  # Gly = 7
```

**原因**：解码器的目标是从结构 token 恢复**纯结构**（骨架坐标），
不应该依赖序列信息。用 Glycine 是因为它没有侧链，是最简单的氨基酸，
不会引入序列偏差。实际侧链坐标在 structure module 里通过扭角预测重建。

---

## 10. 训练损失与 straight-through 技巧

### 10.1 训练损失总览

ProToken 的训练在 `InferenceWithLossCell` 里定义，总损失为：

```
total_loss = reconstruction_loss + aux_loss

reconstruction_loss:
  = fape_loss_weight(1.0) * fape_loss

aux_loss:
  = vq_e_latent_loss_weight(2.5) * e_latent_loss
  + vq_q_latent_loss_weight(22.5) * q_latent_loss
  + vq_entropy_loss_weight(1.0) * entropy_loss
  + mutual_information_post_1_loss_weight(1.0) * mi_post_1_loss
  + uniformity_loss_weight(1.0) * uniformity_loss

weighted by: seq_len_weight = sum(seq_mask)^0.5
（平方根加权：较长蛋白不会主导梯度）
```

### 10.2 FAPE 损失

FAPE（Frame Aligned Point Error）是 AlphaFold2 使用的结构质量损失：

```
FAPE = mean over all (frame i, point j) pairs of:
  clamp(||T_i^{-1}(x_j^pred) - T_i^{-1}(x_j^gt)||, max=10Å) / 10

T_i 是第 i 个残基的局部坐标系（刚体变换）
在局部坐标系里评估所有点的位置误差

IPA weight: 8层分别有权重 [0.125, 0.143, 0.167, 0.2, 0.25, 0.333, 0.5, 1.0]
（最后一层权重最高）
clamp_prob: 0.9（90% 概率 clamped，10% 无上限）
```

### 10.3 Mutual Information Loss

MI post_1 loss 鼓励编码器的输出 token 与解码后重建结构的 token 一致：

```
1. 正常 encode → quantize → decode → recon_pos
2. 用 recon_pos 重新 encode → new_embedding
3. new_embedding 应该和原来的 vq distances 分布接近
4. loss = cross_entropy(new_embedding distances, original vq distances / tau)
   tau = 0.07（InfoNCE 温度）
```

### 10.4 学习率调度

```
lr_init:  1e-6
lr_max:   2e-4  （warmup 10000步后到达）
lr_min:   2e-5
warmup_steps: 10000
lr_decay_steps: 80000
```

---

## 11. ProToken 推理流程：PDB 到 code_indices

### 11.1 运行命令

```bash
export CUDA_VISIBLE_DEVICES=0
python ./scripts/tokenize_pdb.py --pdb_path ./input/input.pdb
```

### 11.2 步骤详解

**步骤 0：环境设置**
```python
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "False"
# 阻止 JAX 预先占满 GPU 内存
NRES = 1024  # 填充上限
```

**步骤 1：加载配置和权重**
```python
encoder_cfg = load_config('./ProToken/config/encoder.yaml')
decoder_cfg = load_config('./ProToken/config/decoder.yaml')
vq_cfg = load_config('./ProToken/config/vq.yaml')

with open('./ProToken/ckpts/protoken_params_130000.pkl', 'rb') as f:
    params = pkl.load(f)  # 字典，包含所有模块参数
    params = jax.tree_util.tree_map(lambda x: jnp.array(x), params)
# 将 numpy 数组转为 JAX 数组
```

**步骤 2：构建模块**
```python
modules = {
    "encoder": VQ_Encoder(global_config=GLOBAL_CONFIG, cfg=encoder_cfg),
    "vq_decoder": VQ_Decoder(..., pre_layer_norm=False),
    "protein_decoder": Protein_Decoder(...),
    "vq_tokenizer": VQTokenizer(config=vq_cfg, dtype=jnp.float32),
    "project_in": nn.Dense(features=12, ...),    # vq_cfg.dim_code = 12
    "project_out": nn.Dense(features=256, ...),  # vq_cfg.dim_in = 256
}
```

**步骤 3：提取特征**
```python
future_ = protoken_input_generator(pdb_path, NRES=NRES, crop_start_idx_preset=0)
batched_feature_tmp, crop_start_idx_tmp, seq_len_tmp = future_
# seq_len_tmp: 真实残基数（不含填充）
# batched_feature_tmp: dict of arrays, shape [1, NRES, ...]
```

**步骤 4：编译推理函数（JIT + vmap + pmap）**
```python
params = replicate(params)  # 复制到所有设备
inference_cell_jit = jax.jit(inference_cell.apply)
inference_cell_jvj = jax.jit(jax.vmap(inference_cell_jit, in_axes=[None]+[0]*9))
inference_cell_pjvj = jax.pmap(jax.jit(inference_cell_jvj), axis_name='i')
# pmap: 多 GPU 并行
# vmap: batch 维度并行
# jit: 编译加速
```

**步骤 5：运行推理**
```python
# reshape: [B, ...] → [num_devices, B//num_devices, ...]
aux_result = inference_cell_pjvj(params, *input_feature_tmp, rngs=net_rng_key_reshape)
# aux_result = {
#   'recon_pos': [num_dev, B, NRES, 37, 3]
#   'code_indices': [num_dev, B, NRES]
# }
aux_result = jax.tree_util.tree_map(lambda x: x.reshape(-1, *x.shape[2:]), aux_result)
# reshape 回 [B, NRES, ...]
```

**步骤 6：保存结果**
```python
# 保存 pkl 文件，后续 LLM 读取
tmp_save_subdict = {
    'seq_mask': feat_['seq_mask'][0],        # [NRES]
    'aatype': feat_['aatype'][0],            # [NRES]
    'residue_index': feat_['residue_index'][0], # [NRES]
    'code_indices': aux_result['code_indices'][0],  # [NRES]
    'seq_len': seq_len_tmp,                  # int，真实长度
    'tmscore': ...,  # TM-score（如果安装了 TMalign）
    'rmsd': ...,
}
with open(out_pkl_path, 'wb') as f:
    pkl.dump(tmp_save_subdict, f)
```

---
## 12. character.json 是什么：token 到字符的映射

### 12.1 文件位置和内容

```
tokenizer_metadata/character.json   # 结构 token 的字符映射（512个Unicode字符）
tokenizer_metadata/character_aa_dict.pkl  # 氨基酸字母的字符映射
```

character.json 是 JSON 数组，512 个元素，每个是一个 Unicode 字符。
前 4 个元素：緭、伣、僭、粝（对应 code_index 0, 1, 2, 3）

### 12.2 为什么用 Unicode 字符

LLaMA-3 tokenizer 能处理各种语言的文字。
把 0~511 的整数映射到 Unicode 字符，把结构 token 编码成「人工语言」，LLM tokenizer 直接处理。

这 512 个 Unicode 字符保证：
1. 每个字符在 LLaMA-3 词表里（不会被切分成多个 subword）
2. 字符之间不混淆
3. 字符不和自然语言文字重叠（避免语义干扰）

### 12.3 使用示例

```python
# 加载字符映射
with open('./tokenizer_metadata/character.json', 'r') as f:
    character_protoken = json.load(f)  # list of 512 Unicode chars

with open('./tokenizer_metadata/character_aa_dict.pkl', 'rb') as f:
    character_aa_dict = pkl.load(f)  # dict: aa letter -> Unicode char

# 结构 token 转字符
vq_indexes = input_pdb['code_indices'][:input_pdb['seq_len']]
input_protoken = ''.join([character_protoken[int(i)] for i in vq_indexes])
# 结果: '緭伣僭粝...' (seq_len 个字符)

# 氨基酸序列转字符
aa_sequence = [restype_dict[i] for i in input_pdb['aatype'][:seq_len]]
input_aatoken = ''.join([character_aa_dict[aa] for aa in aa_sequence])
```

### 12.4 detokenize 时的逆映射

```python
# detokenize_pdb.py 里构建逆映射：
new_tokens = {v: k for k, v in enumerate(new_tokens)}
# new_tokens: dict: Unicode char -> code index (0~511)

# 从 LLM 输出里解析结构字符串
input_str = extract_protein_structure(result_text)
code_indices = [new_tokens[c] for c in input_str]
```

---

## 13. ProtTeX LLM：LLaMA-3 微调方案解析

### 13.1 基础模型精确参数

从 model/ProtTeX/config.json：

| 参数 | 值 |
|------|-----|
| 模型类型 | LlamaForCausalLM |
| hidden_size | 4096 |
| num_hidden_layers | 32 |
| num_attention_heads | 32 |
| num_key_value_heads | 8（GQA）|
| intermediate_size | 14336（SiLU FFN）|
| vocab_size | 128832 |
| max_position_embeddings | 8192 |
| rope_theta | 500000.0（RoPE）|
| rms_norm_eps | 1e-5 |
| torch_dtype | bfloat16 |

### 13.2 微调方案

config.json 的路径揭示了微调历史：
```
_name_or_path: .../SFT_0209_comprehensive_basemodel/checkpoint-250000
```

- 方式：SFT（监督微调），非 LoRA，全参数微调
- 工具：LLaMA-Factory
- 步数：250,000 步
- 数据：蛋白质序列+结构+功能描述的对话数据（未公开）

注意：scripts 里有 peft/LoRA 的 import，但实际加载的是完整 SFT 模型。

### 13.3 词表扩展

LLaMA-3 原始词表 128,000 tokens，ProtTeX 扩展到 128,832（+832 个）。
新增 token 包括：512 个结构字符 + 20 个氨基酸映射字符 + 其他特殊 token。

### 13.4 加载方式

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

tokenizer = AutoTokenizer.from_pretrained('./model/ProtTeX')
model = AutoModelForCausalLM.from_pretrained(
    './model/ProtTeX',
    device_map='auto',      # 自动多卡分配
    torch_dtype=torch.bfloat16
)
```

---

## 14. LLM 的输入格式与 prompt 模板

### 14.1 LLaMA-3 Chat 模板

```
<|start_header_id|>user<|end_header_id|>

{用户输入内容}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

（LLM 在这里接续生成）
```

### 14.2 四种任务的 prompt 格式对比

**任务一：功能推断（function_inference.py）**
```
Considering the protein structure above, predict its biological function
by examining its structural features and comparing it to functionally
characterized proteins.
< protein sequence>{aa字符串}</ protein sequence>
< protein structure>{结构字符串}</ protein structure>

输入: 序列字符 + 结构字符（均从 pkl 文件读取）
输出: 功能描述文字
解码: do_sample=False (greedy), max_new_tokens=1024
```

**任务二：结构预测（structure_prediction.py）**
```
The table below provides protein sequence information about a specific protein.
< protein sequence>{aa字符串}</ protein sequence>
Given above information, what is its protein structure?

输入: 只有序列字符，没有结构字符
输出: 包含< protein structure>...</ protein structure>的回复
解码: do_sample=True, num_beams=5, num_return_sequences=1
```

**任务三：多构象采样（multiconformation_sampling.py）**
```
和结构预测 prompt 相同，但生成参数不同：
do_sample=True, top_p=0.7, temperature=0.4, num_return_sequences=5
输出: 5条不同的结构字符序列（5种构象）
```

**任务四：可控设计（controllable_design.py）**
```
Design a functional protein sequence with the following characteristics:
1. The Mg(2+) binding site should be...
2. The designed protein should have ITP diphosphatase activity...
Subsequently, based on the description and sequence, predict the overall
protein structure.

输入: 纯文字功能描述，无序列无结构
输出: 序列字符 + 结构字符（同时生成！）
解码: do_sample=True, top_p=0.9, temperature=0.6, num_return_sequences=5
后处理: extract_protein_sequence() + extract_protein_structure()
```

### 14.3 特殊标签汇总

| 标签 | 位置 | 含义 |
|------|------|------|
| < protein sequence> | 所有任务 | 开始氨基酸字符序列 |
| </ protein sequence> | 所有任务 | 结束氨基酸字符序列 |
| < protein structure> | 功能推断输入、其他任务输出 | 开始结构字符序列 |
| </ protein structure> | 同上 | 结束结构字符序列 |

注意：标签里有空格（< protein sequence> 不是 <protein_sequence>），是字面字符串。

---
## 15. 四大任务详解

### 15.1 任务一：功能推断（Function Inference）

**核心问题**：给定一个蛋白质的序列和结构，推断它的生物学功能。

**数据流**：
```
PDB 文件 (已有结构)
     ↓ tokenize_pdb.py
pkl 文件 {code_indices, aatype, seq_len}
     ↓ function_inference.py
     读取 code_indices → 结构字符串
     读取 aatype → 氨基酸字符串
     拼接成带结构上下文的 prompt
     ↓ LLaMA-3 (greedy decode)
功能描述文字
     示例输出: "The provided protein structure has been assessed, and it is
     likely to play a role in 3'-5'-RNA exonuclease activity, nucleic acid
     binding according to its structural characteristics."
```

**何时用**：你有蛋白质的三维结构（比如实验测定的 PDB，或者 AF2 预测的），
想知道这个蛋白可能有什么功能。

### 15.2 任务二：结构预测（Structure Prediction）

**核心问题**：给定氨基酸序列，预测三维结构。

**数据流**：
```
氨基酸序列（如 MKIVLATRNKG...）
     ↓ structure_prediction.py
     氨基酸 → 字符 → prompt
     ↓ LLaMA-3 (beam search, do_sample=True)
包含结构字符串的文本
     ↓ detokenize_pdb.py (JAX)
     提取结构字符串
     字符 → code_indices
     DecoderCell: code_indices → 原子坐标
     ↓
.pdb 文件
```

**与 AlphaFold2 的区别**：
- AF2 用多序列比对（MSA），需要大量同源序列
- ProtTeX 直接用单序列，通过 LLM 的生成能力预测结构
- ProtTeX 更擅长生成多种可能的构象（因为 LLM 可以采样）

### 15.3 任务三：多构象采样（Multi-conformation Sampling）

**核心问题**：同一个蛋白质，生成多种不同的三维构象（捕获构象多态性）。

**数据流**：和结构预测基本一样，主要区别在**解码参数**：
```python
output_ids = model.generate(
    input_ids=input_ids,
    max_new_tokens=1024,
    do_sample=True,
    top_p=0.7,        # 核采样，只考虑累计概率前 70% 的 token
    temperature=0.4,  # 较低温度，保持结构的合理性
    num_return_sequences=5,  # 一次生成 5 条
)
# 输出: 5 个 pkl 文件，对应 5 种不同构象
```

**实际意义**：蛋白质在生理环境下不是静止的，而是在多种构象之间动态转换。
传统 MD 模拟需要数天计算才能采样到不同构象，ProtTeX 几秒内可以生成多个。

### 15.4 任务四：可控设计（Controllable Design）

**核心问题**：根据功能需求，从头设计新蛋白质的序列和结构。

**这是 ProtTeX 最特别的功能**：
输入是纯自然语言描述，输出是序列字符+结构字符，再经 detokenize 得到三维结构。

```
自然语言功能描述
  (活性位点需求、配体结合、酶活性类型等)
     ↓ controllable_design.py
     构建 prompt（只有功能描述，无序列无结构）
     ↓ LLaMA-3 (top_p=0.9, temperature=0.6, n=5)
5条生成文本（每条包含序列字符 + 结构字符）
     ↓ 提取序列和结构
     extract_protein_sequence() → 序列字符 → 氨基酸序列
     extract_protein_structure() → 结构字符 → code_indices
     ↓ detokenize_pdb.py
5个设计的蛋白质 PDB 文件
```

**论文示例**：设计具有 ITP 二磷酸酶活性、XTP 二磷酸酶活性的蛋白质，
要求含有 Mg²⁺ 结合位点。

---

## 16. 从 PDB 到蛋白质功能预测：完整流程串联

### 16.1 前置条件

```bash
# 需要安装 ProtTeX 环境
mamba env create -f environment.yaml
conda activate ProtTeX
# 需要 ProToken 权重
# ProToken/ckpts/protoken_params_130000.pkl
# 需要 ProtTeX LLM 权重
# model/ProtTeX/*.safetensors
```

### 16.2 步骤一：tokenize PDB

```bash
export CUDA_VISIBLE_DEVICES=0
python ./scripts/tokenize_pdb.py \
    --pdb_path ./input/input.pdb \
    --encoder_config ./ProToken/config/encoder.yaml \
    --decoder_config ./ProToken/config/decoder.yaml \
    --vq_config ./ProToken/config/vq.yaml \
    --load_ckpt_path ./ProToken/ckpts/protoken_params_130000.pkl
```

**输出**：`./input/input_dit_recon.pdb`（重建验证）和 `./input/input_dit_recon.pkl`（数据文件）

pkl 文件内容：
```python
{
    'seq_mask': array([1,1,1,...,0,0,0]),  # [1024] int32
    'aatype': array([12,11,8,...]),          # [1024] int32
    'residue_index': array([1,2,3,...]),     # [1024] int32
    'code_indices': array([342,156,89,...]), # [1024] int32
    'seq_len': 70,                           # 真实残基数
    'tmscore': 0.987,                        # 重建质量（可选）
    'rmsd': 0.52,                            # 重建 RMSD（可选）
}
```

### 16.3 步骤二：功能推断

```bash
python ./scripts/function_inference.py \
    --model_path ./model/ProtTeX \
    --input_protein_pkl ./input/input_dit_recon.pkl \
    --character_aa_dict ./tokenizer_metadata/character_aa_dict.pkl \
    --character_protoken ./tokenizer_metadata/character.json
```

**输出**：直接打印功能描述，如：
```
Response: The provided protein structure has been assessed, and it is
likely to play a role in 3'-5'-RNA exonuclease activity, nucleic acid
binding according to its structural characteristics.
```

---

## 17. 从氨基酸序列到三维结构：结构预测流程

### 17.1 步骤一：生成结构 token 序列

```bash
python ./scripts/structure_prediction.py \
    --model_path ./model/ProtTeX \
    --input_seq MKIVLATRNKGKIREIEEILKDFPIELLSLADFPELPEVVEDGKTFEENAVKKAVTVAKATGLLALADDSGL \
    --output_pkl ./output/output_st.pkl \
    --character_aa_dict ./tokenizer_metadata/character_aa_dict.pkl \
    --character_protoken ./tokenizer_metadata/character.json
```

**内部逻辑**：
```python
# 1. 氨基酸转字符
input_aatoken = ''.join([character_aa_dict[aa] for aa in input_seq])

# 2. 构建 prompt
user_prompt = (
    'The table below provides protein sequence information about a specific protein.\n'
    f'< protein sequence>{input_aatoken}</ protein sequence>\n'
    'Given above information, what is its protein structure?'
)

# 3. LLM 生成（beam search，1条结果）
output_ids = model.generate(
    input_ids, max_new_tokens=1024,
    do_sample=True, num_beams=5, num_return_sequences=1,
)

# 4. 保存 LLM 输出（包含结构字符串）
pkl.dump([response], output_pkl)
```

### 17.2 步骤二：detokenize 恢复三维坐标

```bash
python ./scripts/detokenize_pdb.py \
    --input_path ./output/output_st.pkl \
    --output_dir ./output \
    --encoder_config ./ProToken/config/encoder.yaml \
    --decoder_config ./ProToken/config/decoder.yaml \
    --vq_config ./ProToken/config/vq.yaml \
    --load_ckpt_path ./ProToken/ckpts/protoken_params_130000.pkl
```

**内部逻辑**：
```python
# 1. 读取 LLM 输出
result_list = pkl.load(input_path)  # list of strings

for index, result_text in enumerate(result_list):
    # 2. 提取结构字符串
    input_str = extract_protein_structure(result_text)
    # result_text 包含 < protein structure>...< /protein structure>
    # 提取出里面的结构字符串

    # 3. 字符 → code_indices
    code_indices = [new_tokens[c] for c in input_str]
    # new_tokens: {Unicode字符: 整数(0~511)}

    # 4. 准备特征（全 Gly，无序列信息）
    test_case = feature_generate(code_indices, padding_len=1024)
    # feature_generate 创建:
    # seq_mask [1024]（前 seq_len 位为 1）
    # fake_aatype [1024]（全为 1，Gly）
    # residue_index [1024]
    # vq_indexes [1024]（即 code_indices 填充）

    # 5. DecoderCell: code_indices → 原子坐标
    aux_results = decoder_cell.apply(
        params,
        test_case['seq_mask'][0],
        test_case['fake_aatype'][0],
        test_case['residue_index'][0],
        test_case['vq_indexes'][0],
    )
    # aux_results = {
    #   'recon_pos': [1024, 37, 3]  原子坐标
    #   'code_indices': [1024]
    # }

    # 6. 保存 PDB
    save_pdb_from_aux(aux_result, f'{output_dir}/{index}_recon.pdb')
```

---
## 18. 多构象采样：生成同一蛋白的不同状态

### 18.1 核心原理

蛋白质在细胞中不是静止的刚性结构，而是动态地在多种构象之间转换。
例如激酶有「开放」和「关闭」两种状态，离子通道有「开放」和「闭合」状态。

ProtTeX 通过语言模型的随机采样来捕获这种多态性：
相同的输入序列，由于 LLM 的随机性，每次采样可能生成不同的结构字符序列，
对应蛋白质的不同构象。

### 18.2 采样参数解析

```python
output_ids = model.generate(
    input_ids=input_ids,
    max_new_tokens=1024,
    do_sample=True,      # 启用随机采样
    top_p=0.7,           # 核采样：只考虑累计概率前 70% 的 token
    temperature=0.4,     # 低温度 = 更集中在高概率选择 = 更合理的结构
    num_return_sequences=5,  # 生成 5 条
)

# temperature=0.4 vs temperature=1.0:
# 低温度: 生成更保守、更可靠的结构
# 高温度: 生成更多样但可能不合理的结构
```

### 18.3 与分子动力学模拟的比较

| 方法 | 速度 | 多样性 | 物理真实性 |
|------|------|--------|------------|
| 分子动力学（MD）| 慢（数天~数周）| 高（物理驱动）| 高 |
| AlphaFold2 | 快（分钟级）| 低（单一构象）| 中 |
| ProtTeX 多构象采样 | 快（秒级）| 中（数据驱动）| 中 |

---

## 19. 可控设计：按需定制蛋白质

### 19.1 设计流程

```
用户描述需求（自然语言）
  ↓
controllable_design.py
  ↓ LLM 生成
包含序列字符 + 结构字符的文本（5条候选）
  ↓ 解析和验证
  extract_protein_sequence() → 氨基酸序列（可选做过滤）
  extract_protein_structure() → 结构字符 → code_indices
  ↓
detokenize_pdb.py
  ↓
5个候选蛋白质 PDB 文件
```

### 19.2 prompt 内容的关键要素

有效的设计 prompt 应该包含：
1. **活性位点需求**：关键残基、配体类型（金属离子、底物等）
2. **酶活性类型**：具体的催化反应
3. **结构要求**：可以是隐式的（LLM 根据功能推断结构）
4. **明确要求同时输出序列和结构**

### 19.3 输出验证

```python
for item in response:
    try:
        input_aatoken = extract_protein_sequence(item)  # 提取序列字符
        input_protoken = extract_protein_structure(item)  # 提取结构字符
        aaseq = ''.join([character_2_aa[c] for c in input_aatoken])
        print('Successfully designed protein sequence:', aaseq)
        sucess_count += 1
    except Exception as e:
        print('Error extracting sequence or structure:', e)
        continue

print(f'Total: {sucess_count}/{len(response)}')
```

设计成功率（`sucess_count/5`）反映模型的可靠性。
后续需要用 AlphaFold2 或 ESMFold 验证生成结构的质量。

---

## 20. detokenize：把 LLM 输出变回三维坐标

### 20.1 DecoderCell 的完整流程

```python
class DecoderCell(nn.Module):
    # 仅解码，不需要 encoder
    # 输入: code_indices（从 LLM 输出解析得到）
    # 输出: 原子坐标

    def __call__(self, seq_mask, aatype, residue_index, code_indices):
        # 1. codebook 查表: 整数 → 12维向量
        vq_act = self.vq_tokenizer.decode_ids(code_indices)
        # code_indices: [NRES] → vq_act: [NRES, 12]

        # 2. 升维: 12 → 256
        vq_act_project_out = self.project_out(vq_act)
        # vq_act: [NRES, 12] → vq_act_project_out: [NRES, 256]

        # 3. VQ_Decoder: 256 → single[256] + pair[NRES,NRES,128]
        single_act_decode, pair_act_decode, _, _ = self.vq_decoder(
            vq_act_project_out, seq_mask, residue_index
        )

        # 4. Protein_Decoder: single/pair → 原子坐标
        final_atom_positions, ..., = self.protein_decoder(
            single_act_decode, pair_act_decode, seq_mask, aatype
        )
        # final_atom_positions: [NRES, 37, 3]

        return {
            'recon_pos': final_atom_positions,  # [NRES, 37, 3]
            'code_indices': code_indices,
        }
```

### 20.2 feature_generate 函数

detokenize 时，由于没有真实 PDB，需要用假特征填充：

```python
GLY_MASK_ATOM37 = np.array([1,1,1,0,1]+[0]*32).astype(np.float32)
# Glycine 只有 N, CA, C, O, CB 5个主链原子位置（CB是Gly没有的，用0mask）
# 实际上 Gly 是 [N, CA, C, O, + 无CB + ...] 前4个+CB位置

def feature_generate(vq_indexes, padding_len=1024):
    seq_len = len(vq_indexes)
    # 全 Gly（aatype=1，注意这里用1不是7，但Protein_Decoder里会覆盖为全Gly）
    aatype = np.ones((seq_len,), dtype=np.int32)
    # 全 valid
    seq_mask = np.ones((seq_len,), dtype=np.float32)
    # 连续残基编号
    residue_index = np.arange(seq_len, dtype=np.int32) + 1
    # Gly 的原子 mask
    template_all_atom_masks = np.ones((seq_len,37)) * GLY_MASK_ATOM37
    # 填充到 1024
    # vq_indexes 填充到 1024（不足部分补 0）
    # 其余特征相应填充
```

---

## 21. 为什么 ProToken 用 JAX，ProtTeX 用 PyTorch

### 21.1 两个框架的对比

| 特性 | JAX | PyTorch |
|------|-----|---------|
| 自动微分 | 函数式（纯函数）| 基于对象（eager）|
| JIT 编译 | jax.jit（XLA 后端）| torch.compile（TorchScript/Inductor）|
| 多设备并行 | jax.pmap（函数式 pmap）| DistributedDataParallel |
| 矩阵操作 | jnp（和 numpy API 高度兼容）| torch.Tensor（更多底层 API）|
| 生态 | DeepMind/Google 系（Flax, Haiku, Optax）| Meta/学术界（Transformers, PEFT, vLLM）|
| 最适合 | 科研级结构生物学模型（AF2, RFD3）| 大型 LLM 训练和推理 |

### 21.2 为什么 ProToken 选择 JAX

1. **AlphaFold2 遗产**：ProToken 的 Evoformer、IPA 等组件直接来自 AF2，
   而 AF2 是用 JAX 写的，直接复用代码更简单
2. **pmap 多设备并行**：JAX 的 pmap 对结构生物学的矩阵操作优化更好
3. **XLA 编译**：对特定形状的矩阵（如 [1024, 1024, 128] 的 pair 矩阵）
   XLA 能生成极高效的 CUDA kernel

### 21.3 为什么 ProtTeX LLM 选择 PyTorch

1. **LLaMA-3 本身就是 PyTorch 模型**：Meta 发布的原始权重是 PyTorch 格式
2. **HuggingFace Transformers 生态**：所有 LLM 工具链（PEFT, SFT, vLLM）都在 PyTorch
3. **bfloat16 和 FlashAttention**：PyTorch 的大模型推理生态更成熟

### 21.4 两个框架共存的实践影响

由于两个框架不能互相调用，在 ProtTeX 里它们是**完全分开运行**的：

```
阶段1: tokenize（JAX）
  python scripts/tokenize_pdb.py
  → 结果保存到 .pkl 文件

阶段2: LLM 推理（PyTorch）
  python scripts/function_inference.py
  → 读取 .pkl 文件
  → LLM 生成，结果保存到 .pkl 或打印

阶段3: detokenize（JAX）
  python scripts/detokenize_pdb.py
  → 读取 LLM 输出 .pkl 文件
  → 保存 .pdb 文件
```

这也意味着：如果你只需要功能推断，不需要启动 JAX 环境（除非先 tokenize）。
如果你只需要 detokenize，也不需要 PyTorch（除非先运行 LLM）。

---
## 22. 张量速查表

本节汇总 ProtTeX 系统中所有关键张量的形状和含义，方便你在阅读代码时快速查找。

### 22.1 ProToken 编码器张量

| 张量名 | 形状 | 含义 |
|--------|------|------|
| `seq_mask` | `[NRES]` | 有效残基 mask，1=真实，0=填充 |
| `fake_aatype` | `[NRES]` | 全 Gly（7），防止序列信息泄漏 |
| `aatype` | `[NRES]` | 真实氨基酸类型（0~19） |
| `residue_index` | `[NRES]` | 残基编号 |
| `template_all_atom_positions` | `[NRES, 37, 3]` | 原子三维坐标（埃） |
| `template_all_atom_masks` | `[NRES, 37]` | 原子存在 mask |
| `template_pseudo_beta` | `[NRES, 3]` | Cβ 坐标（Gly 用 Cα 代替） |
| `backbone_affine_tensor` | `[NRES, 7]` | 主链刚体（四元数4 + 平移3） |
| `torsion_angles_sin_cos` | `[NRES, 3, 2]` | phi/psi/omega 的 sin/cos |
| `torsion_angles_mask` | `[NRES, 3]` | 扭转角有效 mask |

### 22.2 编码器内部激活张量

| 张量名 | 形状 | 含义 |
|--------|------|------|
| `template_features` | `[NRES, 9]` | 扭转角特征（6维sin/cos + 3维mask） |
| `single_activations_init` | `[NRES, 256]` | Feature_Initializer 初始化 single |
| `rel_pos` | `[NRES, NRES, 64]` | 相对位置编码 |
| `pair_activations_init` | `[NRES, NRES, 128]` | Feature_Initializer 初始化 pair |
| `pseudo_beta_dgram` | `[NRES, NRES, 36]` | Cβ 距离分布图（36个bin，2.5~8.0Å） |
| `single_activations`（Evoformer后）| `[NRES, 256]` | 经过 Evoformer 更新的 single |
| `pair_activations`（Evoformer后）| `[NRES, NRES, 128]` | 经过 Evoformer 更新的 pair |
| `final_single_activations` | `[NRES, 256]` | IPA 后 LayerNorm 的最终 single 输出 |
| `distance_mtx` | `[NRES, NRES]` | CA 原子间距离矩阵 |
| `distance_cutoff` | `[NRES, NRES]` | 余弦截断函数（cutoff=8.0Å） |

### 22.3 VQ 量化张量

| 张量名 | 形状 | 含义 |
|--------|------|------|
| `single_act_project_in` | `[NRES, 12]` | project_in 降维后（256→12） |
| `codebook` | `[512, 12]` | VQ codebook，512个12维原型向量 |
| `distances` | `[NRES, 512]` | 每个残基到每个 codebook entry 的距离 |
| `encoding_indices` / `code_indices` | `[NRES]` | 最终结构 token（0~511 整数） |
| `encodings` | `[NRES, 512]` | one-hot 编码 |
| `quantized` (vq_act) | `[NRES, 12]` | 量化后向量（straight-through） |
| `vq_act_project_out` | `[NRES, 256]` | project_out 升维后（12→256） |

### 22.4 解码器张量

| 张量名 | 形状 | 含义 |
|--------|------|------|
| `pair_act`（VQ_Decoder初始化）| `[NRES, NRES, 128]` | 从 rel_pos 初始化的 pair |
| `single_act_decode` | `[NRES, 256]` | VQ_Decoder 输出的 single |
| `pair_act_decode` | `[NRES, NRES, 128]` | VQ_Decoder 输出的 pair |
| `dist_logits` | `[NRES, NRES, 36]` | 距离图 logits（训练时用） |
| `pre_sm_single_act` | `[NRES, 384]` | Protein_Decoder 升维后（256→384） |
| `final_atom_positions` | `[NRES, 37, 3]` | 最终重建原子坐标（埃） |
| `atom14_pred_positions` | `[NRES, 14, 3]` | 14原子格式的坐标 |
| `structure_traj` | `[8, NRES, 7]` | 8层 IPA 的刚体轨迹 |
| `pLDDT_logits` | `[NRES, 50]` | pLDDT 预测 logits（50个分箱） |

### 22.5 LLM 张量

| 张量名 | 形状 | 含义 |
|--------|------|------|
| `input_ids` | `[1, context_len]` | tokenized 输入，送入 LLM |
| `output_ids` | `[n_seq, total_len]` | LLM 生成的 token 序列 |
| 隐藏状态（内部）| `[batch, seq, 4096]` | LLM 内部隐藏层 |
| 注意力权重（内部）| `[batch, 32, seq, seq]` | 自注意力（32头） |

### 22.6 NRES 和 seq_len 的关系

```
NRES = 1024           # tokenize_pdb.py 里的常量，所有张量统一填充到 1024
seq_len = 70          # 真实蛋白质残基数（从 PDB 读取）

code_indices[:seq_len]  # 前 seq_len 个是真实结构 token
code_indices[seq_len:]  # 后面全是 0（填充，对应无效残基）
seq_mask[:seq_len] = 1  # 有效位置
seq_mask[seq_len:] = 0  # 填充位置
```

---

## 23. 常见误区

### 误区一：ProtTeX 是端到端可训练的统一模型

**错误理解**：ProToken 和 LLM 是一个整体，可以端到端联合训练。

**正确理解**：两者是**完全独立**的模型，用不同框架实现。
ProToken 是 JAX/Flax 的结构专用 tokenizer，
LLM 是 PyTorch/HuggingFace 的语言模型。
两者通过 pkl 文件和字符映射传递信息，没有共享参数，无法联合反向传播。

---

### 误区二：code_indices 直接就是 LLM 的 input token

**错误理解**：code_indices 中的整数（0~511）被直接送入 LLM 的 token 嵌入层。

**正确理解**：code_indices 需要先经过 character.json 映射成 Unicode 字符，
然后再经过 LLaMA-3 的 BPE tokenizer 切分，才能变成 LLM token ID。

三个不同的 ID：
```
code_index（0~511） ≠ character 的 Unicode 码点（几千~几万） ≠ LLM token ID（0~128831）
```

---

### 误区三：结构 token 直接编码原子坐标

**错误理解**：code_index 某种程度上直接存储了原子的 xyz 坐标。

**正确理解**：code_index 是一个**上下文相关的结构指纹**。
它编码的是该残基在整个蛋白质上下文中的**局部结构特征**，
而不是原子坐标本身。同一个 code_index 在不同蛋白质中可能对应略有不同的坐标，
因为解码时 Protein_Decoder 还会考虑邻近残基的信息。

---

### 误区四：seq_len=1024 是蛋白质的真实长度

**错误理解**：NRES=1024 说明 ProtTeX 只能处理最多 1024 个残基的蛋白质。

**正确理解**：NRES=1024 只是**填充目标长度**（padding target）。
真实的蛋白质可以是任意长度（只要不超过 1024）。
实际处理的序列长度由 `seq_len` 变量表示，通常在 50~800 之间。
理论上可以通过调整 NRES 来处理更长的蛋白质，但需要重新配置模型。

---

### 误区五：ProToken 的「重建质量」即 token 质量

**错误理解**：`tmscore=0.987` 说明每个 code_index 都完美编码了局部结构。

**正确理解**：TM-score 是全局结构相似度指标，衡量的是**整条链的折叠拓扑**。
高 TM-score 说明整体折叠基本保留，但局部细节（如 loop 坐标）可能不精确。
RMSD 衡量的是原子坐标的平均偏差，更反映局部精度。

---

### 误区六：不需要 GPU 也能运行

**错误理解**：可以在 CPU 上运行 ProtTeX。

**正确理解**：
- ProToken 的 JAX 代码可以在 CPU 上运行，但极慢（数小时/蛋白质）
- ProtTeX LLM（16GB）在消费级 GPU（8~16GB VRAM）上可能 OOM
- 建议至少一张 24GB VRAM 的 GPU（如 RTX 3090、A5000）
- environment.yaml 显示使用 CUDA 11.8 + cuDNN 8.7

---

### 误区七：可控设计直接输出可实验验证的蛋白质

**错误理解**：controllable_design.py 的输出可以直接合成和实验。

**正确理解**：LLM 生成的序列和结构需要经过严格的计算验证：
1. 用 AlphaFold2 或 ESMFold 重新预测结构，验证折叠是否正确
2. 用 RoseTTAFold 或 Rosetta 评估能量
3. 如果需要，用分子动力学模拟验证稳定性
4. 最后才是湿实验合成和功能验证

---

### 误区八：num_code=512 是固定不变的

**错误理解**：ProToken 的结构词汇表就是 512 个词，不能改变。

**正确理解**：512 是 vq.yaml 里设置的超参数（`num_code: 512`），
理论上可以改成 256、1024 等。512 是作者经过实验选定的值，
在表达能力和 codebook 利用率之间取得平衡。

---


## 附录D: 完整推理实例逐步追踪

本附录以一个具体的假设蛋白质为例，逐步追踪每一个张量在整个 ProtTeX 推理管道中的形状变化。
目标读者：已理解整体架构，希望将每一行代码与具体的数值维度精确对应。

---

### D.0 实例设定

**实例蛋白质**：一个假设的 70 残基蛋白质（L = 70），执行**功能推理（function inference）**任务——
即输入蛋白质三维结构，由 LLM 预测其生物学功能。

**示例 PDB 片段**（ATOM 记录前 5 行，仅供格式示意）：

```
ATOM      1  N   VAL A   1      11.104  13.207  10.562  1.00 20.00           N
ATOM      2  CA  VAL A   1      11.832  12.003  10.196  1.00 20.00           C
ATOM      3  C   VAL A   1      13.322  12.198  10.014  1.00 20.00           C
ATOM      4  O   VAL A   1      13.813  13.302   9.797  1.00 20.00           O
ATOM      5  CB  VAL A   1      11.572  11.003  11.325  1.00 20.00           C
```

该蛋白质共有 70 个残基，对应 70 条 ATOM 记录块（每个残基最多 37 个重原子）。

**所有输入张量（填充后）的形状一览**：

| 张量名 | 形状 | dtype | 含义 |
|--------|------|-------|------|
| `aatype` | `[1024]` | int32 | 氨基酸类型（0-19=20种氨基酸，20=填充） |
| `atom_positions` | `[1024, 37, 3]` | float32 | 37原子坐标 (x, y, z) |
| `atom_mask` | `[1024, 37]` | float32 | 该原子位置是否有效（1=有，0=缺失/填充） |
| `residue_index` | `[1024]` | int32 | 残基序号（0-69 为真实，70-1023 为填充 0） |
| `seq_mask` | `[1024]` | float32 | 残基是否真实（前70个为1.0，后954个为0.0） |
| `backbone_rigid_tensor` | `[1024, 4, 4]` | float32 | 每个残基的骨架刚体变换矩阵（旋转+平移） |

关键维度说明：
- **NRES = 1024**：JAX JIT 编译时的静态填充长度，与蛋白质实际长度无关
- **L = 70**：本例蛋白质真实残基数，`seq_mask[0:70] = 1.0`，`seq_mask[70:] = 0.0`
- **37**：OpenFold/AlphaFold2 标准的每残基重原子数（并非所有残基都有全部37个原子）

---
### D.1 PDB 解析与特征提取

对应代码：`protoken_input_generator()` 函数（位于 `inference/` 目录）。

**步骤 1：BioPython 解析 PDB，提取残基列表**

```python
from Bio.PDB import PDBParser
parser = PDBParser(QUIET=True)
structure = parser.get_structure("protein", "example.pdb")
residues = list(structure.get_residues())  # 70 个残基对象
```

每个 `residue` 对象包含该残基的所有原子（N、CA、C、O、CB 等）。

**步骤 2：构建 aatype 数组**

```python
# 氨基酸字母到整数的映射（AlphaFold2 标准）
# A=0, C=1, D=2, E=3, F=4, G=5, H=6, I=7, K=8, L=9
# M=10, N=11, P=12, Q=13, R=14, S=15, T=16, V=17, W=18, Y=19
# 未知/填充 = 20
aatype_real = [17, 15, 5, 0, ...]  # 长度 70，例：Val=17, Ser=15, Gly=5, Ala=0
```

填充前形状：`[70]` int32
填充后形状：`[1024]` int32（`aatype[70:] = 20`，代表填充残基）

**步骤 3：提取 atom_positions 和 atom_mask**

OpenFold/AlphaFold2 使用固定的 37 原子顺序（`residue_constants.atom_types`）：
`['N', 'CA', 'C', 'CB', 'O', 'CG', 'CG1', 'CG2', ...]`

```python
atom_positions_real = np.zeros((70, 37, 3), dtype=np.float32)
atom_mask_real      = np.zeros((70, 37),    dtype=np.float32)

for i, residue in enumerate(residues):
    for atom in residue.get_atoms():
        if atom.name in atom_type_to_idx:
            j = atom_type_to_idx[atom.name]          # 0-36 中的一个
            atom_positions_real[i, j, :] = atom.get_vector().get_array()
            atom_mask_real[i, j] = 1.0
```

填充前：`atom_positions_real` 形状 `[70, 37, 3]`，`atom_mask_real` 形状 `[70, 37]`
填充后：`atom_positions` 形状 `[1024, 37, 3]`（`[70:, :, :] = 0.0`）
填充后：`atom_mask` 形状 `[1024, 37]`（`[70:, :] = 0.0`）

**步骤 4：计算骨架刚体变换矩阵（backbone_rigid_tensor）**

每个残基的骨架刚体变换由 N、CA、C 三个原子坐标决定：
- 以 CA 为原点
- 用 Gram-Schmidt 正交化从 N-CA 和 CA-C 方向构造旋转矩阵 R ∈ R^{3×3}
- 平移向量 t = CA 坐标 ∈ R^3
- 组合为 4×4 齐次变换矩阵

```
backbone_rigid_tensor[i] = [[r00, r01, r02, tx],
                             [r10, r11, r12, ty],
                             [r20, r21, r22, tz],
                             [0,   0,   0,   1 ]]
```

填充后形状：`[1024, 4, 4]` float32
（`backbone_rigid_tensor[70:] = 单位矩阵 I_4`，或全零，不影响结果因为 seq_mask=0）

**步骤 5：构建 seq_mask 和 residue_index**

```python
seq_mask       = np.zeros(1024, dtype=np.float32)
seq_mask[0:70] = 1.0
# seq_mask 形状：[1024]，前 70 个为 1.0，后 954 个为 0.0

residue_index       = np.zeros(1024, dtype=np.int32)
residue_index[0:70] = np.arange(70)   # [0, 1, 2, ..., 69]
# residue_index 形状：[1024]
```

**填充后所有6个特征的最终形状**：

| 特征名 | 最终形状 | 真实数据范围 | 填充数据范围 |
|--------|----------|-------------|-------------|
| `aatype` | `[1024]` | `[0:70]` 值0-19 | `[70:1024]` 值20 |
| `atom_positions` | `[1024, 37, 3]` | `[0:70, :, :]` 真实坐标 | `[70:, :, :]` 全零 |
| `atom_mask` | `[1024, 37]` | `[0:70, :]` 0或1 | `[70:, :]` 全零 |
| `residue_index` | `[1024]` | `[0:70]` = 0-69 | `[70:]` = 0 |
| `seq_mask` | `[1024]` | `[0:70]` = 1.0 | `[70:]` = 0.0 |
| `backbone_rigid_tensor` | `[1024, 4, 4]` | `[0:70, :, :]` 旋转矩阵 | `[70:, :, :]` 单位矩阵 |

这6个张量打包成一个 `feature_dict`，送入 ProToken 编码器。

---
### D.2 ProToken 编码器：第一步 — 初始 Embedding

对应代码：`VQ_Encoder.__call__()` 中的初始化部分。

编码器参数：
- `C_s = 256`（single_channel，单残基表示维度）
- `C_z = 128`（pair_channel，残基对表示维度）
- NRES = 1024

**Step 2.1：氨基酸类型 Embedding**

```
aatype [1024] (int32, 值域 0-20)
    → nn.Embed(num_embeddings=21, features=256)
    → single_repr [1024, 256] (float32)
```

含义：将每个整数类型映射为256维可学习向量。
- `aatype[0] = 17`（Val）→ `single_repr[0] = embed_table[17]`，形状 `[256]`
- `aatype[70] = 20`（padding）→ `single_repr[70] = embed_table[20]`，形状 `[256]`
  （padding 残基的 embedding 通过 seq_mask=0.0 被后续步骤忽略）

**Step 2.2：pseudo-beta 位置计算**

pseudo-beta 位置用于计算残基间距离。规则：若残基有 CB 原子则使用 CB，否则使用 CA（甘氨酸 Gly 无 CB）。

```
atom_positions [1024, 37, 3]
atom_mask      [1024, 37]
    → 对每个残基 i：
        if atom_mask[i, CB_idx] == 1.0:
            pseudo_beta[i] = atom_positions[i, CB_idx, :]   # CB 坐标
        else:
            pseudo_beta[i] = atom_positions[i, CA_idx, :]   # CA 坐标（Gly）
    → pseudo_beta [1024, 3] (float32)
```

其中 CB_idx=3，CA_idx=1（按 OpenFold atom_types 顺序）。

**Step 2.3：残基间距离矩阵与 RBF 编码**

```
pseudo_beta [1024, 3]
    → 外差：dist_sq[i,j] = ||pseudo_beta[i] - pseudo_beta[j]||²
    → dist_sq [1024, 1024] (float32)
    → RBF 编码（16个等间距高斯核，σ 约2Å，范围0-22Å）：
        rbf[i,j,k] = exp(-((dist[i,j] - mu_k) / sigma)²)
    → rbf_feats [1024, 1024, 16] (float32)
    → Linear(16 → 128): 形状不变 batch dims，
    → pair_repr_dist [1024, 1024, 128] (float32)
```

注意：这是一个 1024×1024 的全对距离矩阵，内存占用为 1024×1024×128×4 bytes = 512 MB（fp32）。
这正是 ProToken 对 GPU 显存要求极高的根本原因。

**Step 2.4：相对位置编码**

```
residue_index [1024] (int32)
    → 外差：offset[i,j] = residue_index[i] - residue_index[j]
    → clamp(offset, -32, 32) → 范围 [-32, 32]，共 65 个整数值
    → one-hot 编码：[1024, 1024, 65] (float32)
    → Linear(65 → 128)：
    → rel_pos_repr [1024, 1024, 128] (float32)
    → 加到 pair_repr_dist 上：pair_repr += rel_pos_repr
    → pair_repr [1024, 1024, 128] (float32)
```

**第一步结束后的张量状态**：

```
single_repr:  [1024, 256]           # 氨基酸序列信息（初始）
pair_repr:    [1024, 1024, 128]     # 结构空间距离 + 相对位置信息（初始）
```

此时 single_repr 只含序列信息，pair_repr 只含几何距离信息。
后续 Evoformer 的工作是让两者相互通信，将结构约束信息融入单残基表示。

---
### D.3 Evoformer Stack（4 个 block）

ProToken 编码器使用 4 个 Evoformer block（`num_block_enc = 4`）。
每个 block 包含以下子操作，我们以第 1 个 block 为例逐步展示形状变化。

**约定**：
- `num_head_pair = 4`，每个 pair head 维度 = 128 / 4 = **32**
- `num_head_single = 8`，每个 single head 维度 = 256 / 8 = **32**
- `transition_factor = 4`，FFN 中间维度 = 128 × 4 = **512**（pair）或 256 × 4 = **1024**（single）

---

#### D.3.1 Row-wise 门控自注意力（作用于 pair_repr）

"按行"注意力：对 pair_repr 的每一行（固定第一个残基索引 i，对所有 j 做注意力）。

```
输入：pair_repr [1024, 1024, 128]

Q 投影：Linear(128, 4×32=128) → [1024, 1024, 128]
    reshape → [1024, 1024, 4, 32]  # [row, col, head, head_dim]
K 投影：同上 → [1024, 1024, 4, 32]
V 投影：同上 → [1024, 1024, 4, 32]
Gate：sigmoid(Linear(128, 4×32)) → [1024, 1024, 4, 32]

注意力分数（按行，固定 i，对 j 维度做 softmax）：
    scores = Q[i, :, h, :] @ K[i, :, h, :]^T / sqrt(32)
    → scores [1024, 4, 1024, 1024]  # [row_i, head, col_j_query, col_j_key]
    → softmax over last dim → attn_weights [1024, 4, 1024, 1024]

输出：attn_weights @ V → [1024, 4, 1024, 32]
    转置 reshape → [1024, 1024, 4, 32]
    × Gate（元素乘）→ [1024, 1024, 4, 32]
    → reshape → [1024, 1024, 128]

Linear(128, 128)（输出投影）→ [1024, 1024, 128]
LayerNorm + residual → pair_repr [1024, 1024, 128]
```

关键数字：注意力矩阵 `[1024, 4, 1024, 1024]` 的大小 = 1024×4×1024×1024×4 bytes ≈ **16 GB**（fp32）。
这是 ProToken 最昂贵的操作，实际实现中使用分块计算（chunking）和 bfloat16 来降低显存。

---

#### D.3.2 Column-wise 注意力（作用于 pair_repr）

"按列"注意力：固定第二个残基索引 j，对所有行 i 做注意力。

```
输入：pair_repr [1024, 1024, 128]
操作结构与 Row-wise 完全对称，只是注意力维度换为行（第0维）。
输出：pair_repr [1024, 1024, 128]（形状不变）
```

---

#### D.3.3 三角形乘法更新（Triangle Multiplicative Update，outgoing）

核心思想：`pair[i, j]` += `pair[i, k]` 与 `pair[k, j]` 的聚合（遍历所有中间残基 k）。
这模拟了三角形不等式约束，增强了几何一致性。

```
输入：pair_repr [1024, 1024, 128]

left_proj:  Linear(128, 64)，左边路 → [1024, 1024, 64]
right_proj: Linear(128, 64)，右边路 → [1024, 1024, 64]
left_gate:  sigmoid(Linear(128, 64)) → [1024, 1024, 64]
right_gate: sigmoid(Linear(128, 64)) → [1024, 1024, 64]

left_act  = left_gate  × left_proj   → [1024, 1024, 64]
right_act = right_gate × right_proj  → [1024, 1024, 64]

三角形聚合（对 k 维求和）：
    triangle[i, j] = sum_k( left_act[i, k] × right_act[k, j] )
    等价：triangle = einsum('ikc,jkc->ijc', left_act, right_act)
    → triangle [1024, 1024, 64]

output_gate: sigmoid(Linear(128, 128)) → [1024, 1024, 128]
output_proj: Linear(64, 128) → [1024, 1024, 128]

pair_repr += output_gate × output_proj(triangle)
LayerNorm → pair_repr [1024, 1024, 128]
```

类似地，还有 **incoming** 三角形更新（`sum_k pair[k,i] × pair[k,j]`），形状相同。

---

#### D.3.4 Transition（FFN）作用于 pair_repr

```
输入：pair_repr [1024, 1024, 128]

Linear(128, 128×4=512) → [1024, 1024, 512]
ReLU → [1024, 1024, 512]
Linear(512, 128) → [1024, 1024, 128]
LayerNorm + residual → pair_repr [1024, 1024, 128]
```

---

#### D.3.5 Outer Product Mean（single → pair 通信）

将 single_repr 的信息"广播"到 pair_repr 中。

```
输入：single_repr [1024, 256]

降维投影：Linear(256, 16) → [1024, 16]   # C_m = 16（ProToken 设定）

外积：对每对 (i, j)，计算 a[i] ⊗ b[j]：
    outer[i, j, :] = a[i] ⊗ b[j]   # 向量外积
    即 outer[i, j, p*16+q] = a[i, p] × b[j, q]
    → outer [1024, 1024, 16×16=256]

mean over 序列维度（实际实现中用 mean 取代 sum 以稳定数值）
→ outer_mean [1024, 1024, 256]

Linear(256, 128) → [1024, 1024, 128]
加到 pair_repr：pair_repr += outer_result
LayerNorm → pair_repr [1024, 1024, 128]
```

---

#### D.3.6 Single 注意力（pair → single 通信）

用 pair_repr 作为注意力偏置来更新 single_repr。

```
输入：single_repr [1024, 256]，pair_repr [1024, 1024, 128]

LayerNorm(single_repr) → [1024, 256]

Q 投影：Linear(256, 8×32=256) → [1024, 256]
    reshape → [1024, 8, 32]          # [residue, head, head_dim]
K 投影：同上 → [1024, 8, 32]
V 投影：同上 → [1024, 8, 32]
Gate：sigmoid(Linear(256, 8×32)) → [1024, 8, 32]

pair_bias 投影：Linear(128, 8) → [1024, 1024, 8]
    # pair_repr 每对 (i,j) 对第 h 个注意力头的偏置

注意力分数（对残基 j 做 softmax）：
    scores[i, h, j] = Q[i, h, :] @ K[j, h, :] / sqrt(32) + pair_bias[i, j, h]
    → scores [1024, 8, 1024]
    → softmax over j → attn [1024, 8, 1024]

输出：sum_j attn[i, h, j] × V[j, h, :]
    → [1024, 8, 32]
    × Gate → [1024, 8, 32]
    reshape → [1024, 256]
Linear(256, 256) → [1024, 256]
residual → single_repr [1024, 256]
```

---

#### D.3.7 Single Transition（FFN）

```
输入：single_repr [1024, 256]

Linear(256, 256×4=1024) → [1024, 1024]
ReLU → [1024, 1024]
Linear(1024, 256) → [1024, 256]
LayerNorm + residual → single_repr [1024, 256]
```

---

**4 个 Evoformer block 后的最终张量**：

```
single_repr:  [1024, 256]       ← 进入 VQ 瓶颈
pair_repr:    [1024, 1024, 128] ← 编码器内部使用完毕，不传递给 VQ 瓶颈
```

`single_repr[0:70]` 包含了这 70 个残基的结构感知表示（融合了三维空间信息）。
`single_repr[70:]` 是填充残基的表示，对应 seq_mask=0，后续被 mask 掉。

---
### D.4 VQ-VAE 瓶颈：向量量化

对应代码：`VQ_Encoder.__call__()` 中的量化部分，以及 `VectorQuantizer` 类。

**输入**：`single_repr [1024, 256]`（来自 4 个 Evoformer block 后）

关键参数：
- `dim_code = 12`：码本条目的维度
- `num_code = 512`：码本大小（词汇量）
- 码本矩阵：`codebook [512, 12]`（可学习参数，初始化为球面均匀分布）

---

**Step 4.1：project_in（降维投影）**

```
single_repr [1024, 256]
    → Linear(256, 12)（无偏置，可学习）
    → z [1024, 12]   (float32)
```

降维的原因：12 维空间更紧凑，有利于 L2 归一化后的球面量化；
同时减少 `||z - codebook[k]||²` 的计算量。

---

**Step 4.2：L2 归一化**

```
z [1024, 12]
    → z_norm[i] = z[i] / ||z[i]||₂   # 逐行归一化为单位向量
    → z_norm [1024, 12]   每行的 L2 范数 = 1.0
```

码本中的条目也进行同样的 L2 归一化（训练时保持）：
`codebook_norm [512, 12]`，每行 L2 范数 = 1.0

对单位向量而言，`||z - e||² = 2 - 2(z·e)`，即距离最小 ⟺ 余弦相似度最大。
因此量化等价于**寻找余弦相似度最高的码本条目**。

---

**Step 4.3：计算距离矩阵**

```
z_norm [1024, 12]
codebook [512, 12]

distances[i, k] = ||z_norm[i] - codebook[k]||²
               = ||z_norm[i]||² + ||codebook[k]||² - 2 * z_norm[i] @ codebook[k]
               = 1 + 1 - 2 * (z_norm @ codebook.T)[i, k]
               = 2 - 2 * dot_product

实际计算：
    dot = z_norm @ codebook.T   # [1024, 512]
    distances = 2.0 - 2.0 * dot # [1024, 512]  (float32)
```

最终：`distances [1024, 512]`（每行是该残基到512个码本条目的距离）

---

**Step 4.4：找最近邻（argmin 量化）**

```
distances [1024, 512]
    → code_indices = argmin(distances, dim=-1)
    → code_indices [1024]   (int32，值域 [0, 511])
```

对本例：
```
code_indices[0:70]  = [47, 312, 8, 201, 156, ...]   # 70 个结构 token（有意义）
code_indices[70:]   = [某些值...]                      # 954 个填充残基的"token"（无意义，被 mask 掉）
```

含义举例：
- `code_indices[0] = 47` → 残基 0（Val）的局部结构形状，最相似于码本第 47 号条目
- `code_indices[1] = 312` → 残基 1 的局部结构最相似于码本第 312 号条目
- 这 512 个码本条目对应 512 种不同的"结构字母"

---

**Step 4.5：码本查找与 project_out**

```
code_indices [1024]  (int32)
    → codebook[code_indices]        # embedding lookup
    → quantized [1024, 12]          # 量化后的 12 维表示（离散）

    → Linear(12, 256)（project_out）
    → quantized_256 [1024, 256]     # 映射回原始维度，送入解码器
```

---

**Step 4.6：Straight-Through Estimator（训练阶段）**

VQ 操作（argmin）不可微，无法直接反向传播。Straight-Through Estimator 的解决方案：

```
前向传播：使用 quantized_256（离散化结果）
反向传播：梯度直接从 quantized_256 传到 z（跳过 argmin 操作，视为恒等映射）

代码等价于：
    quantized_sg = stop_gradient(quantized - z_norm) + z_norm
    # 前向值 = quantized，反向梯度 = dL/dz_norm（而非 dL/dquantized）
```

推理阶段：直接使用 `quantized_256`，无需考虑梯度。

---

**VQ 瓶颈最终输出**：

```
code_indices:    [1024]     (int32)  — 结构 token 序列
                 code_indices[0:70] 是有效的结构编码，值域 [0, 511]
                 code_indices[70:]  是填充，在下游被 seq_mask 过滤

quantized_256:   [1024, 256] (float32) — 量化后的连续表示，用于解码器输入
```

**5 个具体示例值**：

```
code_indices[0:5] = [47, 312, 8, 201, 156]
```

- 残基 0（Val，第1个残基）→ 码本第 47 号：可能对应 beta-strand 末端构象
- 残基 1（Ser，第2个残基）→ 码本第 312 号：可能对应 loop 区构象
- 残基 2（Gly，第3个残基）→ 码本第 8 号：可能对应甘氨酸特有的紧转角构象
- 残基 3（Ala，第4个残基）→ 码本第 201 号：可能对应 alpha-helix 中段构象
- 残基 4（xxx，第5个残基）→ 码本第 156 号：...

注意：码本条目与特定二级结构的对应关系是通过训练隐式学习的，无显式标注。

---
### D.5 从 code_indices 到 Unicode 字符串

对应代码：`character.json` 映射表 + `inference/` 中的字符串构建逻辑。

**目的**：将整数 token 序列转化为 LLM 可处理的字符串格式。

**字符映射表结构**：

`character.json` 中定义了两个映射：
1. `character_protoken`：512 个 Unicode 字符，对应 512 个结构 token（索引 0-511）
2. `character_aa_dict`：20 个 Unicode 字符（来自统一表意字符扩展区），对应 20 种氨基酸

```python
# character_protoken（部分示例，实际由 character.json 定义）
character_protoken = ['緭', '伣', '僭', '粝', '倰', '僦', '俕', '偿',
                      '侮', '佪', ...  # 索引 8 = '侮'
                      ...,
                      '俴', ...        # 索引 47 = '俴'（假设）
                      ...,
                      '棱', ...        # 索引 312 = '棱'（假设）
                      ...]             # 共 512 个字符

# 氨基酸映射（20种标准氨基酸）
character_aa_dict = {
    'A': 'ꓐ',  # Ala
    'C': 'ꓚ',  # Cys
    'D': 'ꓓ',  # Asp
    'E': 'ꓰ',  # Glu
    'F': 'ꓝ',  # Phe
    'G': 'ꓖ',  # Gly
    'H': 'ꓧ',  # His
    'I': 'ꓲ',  # Ile
    'K': 'ꓗ',  # Lys
    'L': 'ꓡ',  # Leu
    'M': 'ꓟ',  # Met
    'N': 'ꓠ',  # Asn
    'P': 'ꓑ',  # Pro
    'Q': 'ꓤ',  # Gln
    'R': 'ꓣ',  # Arg
    'S': 'ꓢ',  # Ser
    'T': 'ꓔ',  # Thr
    'V': 'ꓵ',  # Val
    'W': 'ꓪ',  # Trp
    'Y': 'ꓨ',  # Tyr
}
```

**构建结构字符串**：

```python
code_indices_real = code_indices[0:70]  # [47, 312, 8, 201, 156, ...]，形状 [70]

# 整数索引 → Unicode 字符
structure_string = ''.join([character_protoken[i] for i in code_indices_real])
# structure_string = '俴棱侮...'   长度 70 个 Unicode 字符
```

**构建氨基酸字符串**：

```python
aatype_real = aatype[0:70]  # [17, 15, 5, 0, ...]，形状 [70]
                             # 17=Val, 15=Ser, 5=Gly, 0=Ala

# 整数 → 单字母氨基酸代码
idx_to_aa = {0:'A', 1:'C', 2:'D', 3:'E', 4:'F', 5:'G', 6:'H', 7:'I',
             8:'K', 9:'L', 10:'M', 11:'N', 12:'P', 13:'Q', 14:'R',
             15:'S', 16:'T', 17:'V', 18:'W', 19:'Y'}

aa_seq = ''.join([idx_to_aa[i] for i in aatype_real])
# aa_seq = 'VSGAKEHLR...'   标准单字母序列

# 单字母 → Unicode Lisu 字符
aa_string = ''.join([character_aa_dict[c] for c in aa_seq])
# aa_string = 'ꓵꓢꓖꓐ...'   长度 70 个 Unicode 字符
```

**选用这些特殊 Unicode 字符的原因**：
1. 它们在 LLaMA-3 tokenizer（BPE）词表中，每个字符通常对应 1-2 个 token（而非被拆为多个字节 token）
2. 它们在自然语言文本中极少出现，不会与正常英文词汇形成歧义
3. 码本的 512 个字符均选自 CJK 统一汉字扩展区或类似 Unicode 块，已通过测试确认在 LLaMA 词表中

**最终字符串对象**：

```
structure_string:  '俴棱侮...'    # 70 个 Unicode 字符，代表 70 个结构 token
aa_string:         'ꓵꓢꓖꓐ...'   # 70 个 Unicode 字符，代表 70 个氨基酸
```

这两个字符串将被插入 LLM 的 prompt 模板中。

---
### D.6 构建 LLM 输入（功能推理任务）

对应代码：`function_inference.py` 中的 prompt 构建与 tokenization 部分。

**Prompt 模板**（LLaMA-3 Instruct 格式）：

```
<|begin_of_text|><|start_header_id|>user<|end_header_id|>

Predict the function of the protein based on its structure and sequence.

Protein structure tokens: {structure_string}
Protein sequence tokens: {aa_string}

<|eot_id|><|start_header_id|>assistant<|end_header_id|>
```

填入本例数据后（70残基蛋白质）：

```
<|begin_of_text|><|start_header_id|>user<|end_header_id|>

Predict the function of the protein based on its structure and sequence.

Protein structure tokens: 俴棱侮...（70个Unicode字符）
Protein sequence tokens: ꓵꓢꓖꓐ...（70个Unicode字符）

<|eot_id|><|start_header_id|>assistant<|end_header_id|>
```

**Tokenization 追踪**（LLaMA-3 BPE tokenizer，词表大小 128832）：

| Prompt 片段 | 近似 token 数 | 说明 |
|------------|--------------|------|
| `<|begin_of_text|>` | 1 | BOS token，ID=128000 |
| `<|start_header_id|>user<|end_header_id|>\n\n` | 5 | 特殊 header tokens |
| `"Predict the function..."` | ≈ 15 | 英文任务描述 |
| `"Protein structure tokens: "` | ≈ 5 | 英文前缀 |
| 结构字符串（70个CJK字符） | ≈ 70-140 | 每个CJK字符通常1-2个token |
| `"\nProtein sequence tokens: "` | ≈ 6 | 换行+英文前缀 |
| 氨基酸字符串（70个Lisu字符） | ≈ 70 | Lisu字符通常1 token/字符 |
| `"\n\n<|eot_id|>"` | 3 | 换行+EOT token |
| `<|start_header_id|>assistant<|end_header_id|>\n` | 5 | assistant header |
| **合计 T_in** | **≈ 230** | 总输入 token 数 |

注意：
- `T_in ≈ 230` 是估算值，实际值取决于 BPE 分词的具体结果
- 结构 token 字符被分为 70-140 个 LLM token（取决于字符是否在词表中有独立条目）
- 氨基酸 Lisu 字符通常每字符 1 个 LLM token（已针对 LLaMA-3 词表验证）

**Tokenization 代码示意**：

```python
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")

# 构建完整 prompt 字符串（见上方模板）
prompt_text = build_prompt(structure_string, aa_string)

inputs = tokenizer(prompt_text, return_tensors="pt")
input_ids      = inputs["input_ids"]       # 形状 [1, T_in] ≈ [1, 230]  int64
attention_mask = inputs["attention_mask"]  # 形状 [1, T_in] ≈ [1, 230]  int64（全1）
```

**输入张量最终形状**：

```
input_ids:      [1, 230]  (int64, 批量大小=1, 序列长度 T_in ≈ 230)
attention_mask: [1, 230]  (int64, 全部为1，无填充位置)
```

这两个张量送入 LLaMA-3 模型进行前向传播。

---
### D.7 LLaMA-3 前向传播（32 层 Transformer）

对应代码：`transformers` 库中 `LlamaForCausalLM` 类的 `forward()` 方法。

LLaMA-3 关键参数（对应 `config.json`）：
- `hidden_size = 4096`
- `num_hidden_layers = 32`
- `num_attention_heads = 32`（Query heads）
- `num_key_value_heads = 8`（KV heads，GQA）
- `head_dim = 4096 / 32 = 128`
- `intermediate_size = 14336`（SwiGLU FFN 中间维度）
- `vocab_size = 128832`

---

#### D.7.1 Token Embedding

```
input_ids [1, 230]  (int64)
    → nn.Embedding(vocab_size=128832, embedding_dim=4096)
    → hidden_states [1, 230, 4096]  (bfloat16)
```

每个 token ID 被映射为 4096 维可学习向量。
参数量：128832 × 4096 × 2 bytes ≈ 1.06 GB（bf16）

---

#### D.7.2 RoPE 位置编码（全局预计算）

RoPE（Rotary Position Embedding）在每个注意力层内部以旋转方式编码位置，无需加到 embedding 上。

```
inv_freq:    [64]          # head_dim/2 = 64 个频率分量
                           # inv_freq[k] = 1 / (10000^(2k/128))

positions:   [230]         # [0, 1, 2, ..., 229]

# 计算旋转角度
freqs = outer(positions, inv_freq) → [230, 64]
emb   = concat(freqs, freqs, dim=-1) → [230, 128]   # 复制一次拼接

cos_table: [1, 230, 128]  # cos(emb)
sin_table: [1, 230, 128]  # sin(emb)
```

这两个表在所有 32 层中共享使用。

---

#### D.7.3 单个 Transformer 层（×32）

以第 1 层为例详细展示。输入：`hidden_states [1, 230, 4096]`。

**（A）注意力子层**

```
# 1. RMSNorm（Pre-norm）
hidden_states_norm = RMSNorm(hidden_states) → [1, 230, 4096]
                     # RMSNorm: x / sqrt(mean(x²) + ε) × weight，无平移项

# 2. Q、K、V 投影
Q = Linear(4096, 32×128=4096, bias=False)(hidden_states_norm)
    → [1, 230, 4096]
    reshape → [1, 230, 32, 128]
    transpose → [1, 32, 230, 128]    # (batch, query_heads, seq, head_dim)

K = Linear(4096, 8×128=1024, bias=False)(hidden_states_norm)
    → [1, 230, 1024]
    reshape → [1, 230, 8, 128]
    transpose → [1, 8, 230, 128]     # (batch, kv_heads, seq, head_dim)

V = Linear(4096, 8×128=1024, bias=False)(hidden_states_norm)
    → [1, 8, 230, 128]              # 同 K

# 3. 应用 RoPE 旋转
# 对 Q 和 K 的每个头，将 [230, 128] 的向量按位旋转
# 旋转公式：rotate(x, cos, sin) 将 x 的前半和后半分别旋转
Q_rot [1, 32, 230, 128]    # 旋转后
K_rot [1, 8,  230, 128]    # 旋转后

# 4. GQA（分组查询注意力）：K 和 V 各复制 4 次以匹配 32 个 Query heads
# 32 / 8 = 4，每组 8 个 Query heads 共享同一组 K、V
K_expanded = repeat_kv(K_rot, n_rep=4) → [1, 32, 230, 128]
V_expanded = repeat_kv(V,     n_rep=4) → [1, 32, 230, 128]
# 注意：repeat_kv 是 expand 而非 copy，不增加实际参数

# 5. 注意力分数计算
scores = Q_rot @ K_expanded.transpose(-2, -1) / sqrt(128)
       = [1, 32, 230, 128] @ [1, 32, 128, 230] / 11.314
       → [1, 32, 230, 230]

# 6. 因果掩码（causal mask）：防止位置 t 看到位置 t+1 之后的内容
causal_mask [1, 1, 230, 230]   # 上三角为 -inf，对角线及以下为 0
scores = scores + causal_mask  → [1, 32, 230, 230]

# 7. Softmax
attn_weights = softmax(scores, dim=-1) → [1, 32, 230, 230]

# 8. 加权求和
attn_output = attn_weights @ V_expanded
            = [1, 32, 230, 230] @ [1, 32, 230, 128]
            → [1, 32, 230, 128]
            reshape → [1, 230, 32×128=4096]
            → [1, 230, 4096]

# 9. 输出投影
o_proj_output = Linear(4096, 4096, bias=False)(attn_output)
              → [1, 230, 4096]

# 10. 残差连接
hidden_states = hidden_states + o_proj_output → [1, 230, 4096]
```

**（B）FFN 子层（SwiGLU）**

```
# 1. RMSNorm（Pre-norm）
hidden_states_norm = RMSNorm(hidden_states) → [1, 230, 4096]

# 2. Gate 和 Up 两路并行投影
gate = Linear(4096, 14336, bias=False)(hidden_states_norm) → [1, 230, 14336]
up   = Linear(4096, 14336, bias=False)(hidden_states_norm) → [1, 230, 14336]

# 3. SwiGLU 激活
# SiLU(x) = x × sigmoid(x)（Swish 激活函数的一种）
activated = SiLU(gate) × up   # 元素乘
          → [1, 230, 14336]

# 4. 降维投影
ffn_output = Linear(14336, 4096, bias=False)(activated) → [1, 230, 4096]

# 5. 残差连接
hidden_states = hidden_states + ffn_output → [1, 230, 4096]
```

以上为**1层**的完整前向传播。重复 32 次：

```
Layer 1:  [1, 230, 4096] → [1, 230, 4096]
Layer 2:  [1, 230, 4096] → [1, 230, 4096]
  ...
Layer 32: [1, 230, 4096] → [1, 230, 4096]
```

---

#### D.7.4 最终 RMSNorm + LM Head

```
hidden_states [1, 230, 4096]
    → RMSNorm(weight=4096) → [1, 230, 4096]
    → lm_head: Linear(4096, 128832, bias=False)
    → logits [1, 230, 128832]
```

`lm_head.weight` 通常与 `embed_tokens.weight` 共享（weight tying），不增加额外参数。

**下一词预测**：

```
# 只关心最后一个位置（位置 229，即 assistant header 之后的第一个预测位置）
next_token_logits = logits[:, -1, :]  → [1, 128832]

# 采样（贪心/温度/top-p等策略）
next_token_id = argmax(next_token_logits)  → 标量 int（例如 12847）
```

---

#### D.7.5 单层参数量统计

每个 Transformer 层的可学习参数量：

| 模块 | 参数形状 | 参数量 |
|------|----------|--------|
| RMSNorm × 2 | `[4096]` × 2 | 8,192 |
| Q_proj | `[4096, 4096]` | 16,777,216 |
| K_proj | `[1024, 4096]` | 4,194,304 |
| V_proj | `[1024, 4096]` | 4,194,304 |
| o_proj | `[4096, 4096]` | 16,777,216 |
| gate_proj | `[14336, 4096]` | 58,720,256 |
| up_proj | `[14336, 4096]` | 58,720,256 |
| down_proj | `[4096, 14336]` | 58,720,256 |
| **层合计** | | **≈ 218M** |
| **32 层合计** | | **≈ 6.98B** |

总模型参数量（含 embedding）≈ 8B（8B 版本 LLaMA-3）

---
### D.8 生成过程（Autoregressive Decoding）

对应代码：`model.generate()` 方法，或 `function_inference.py` 中的生成循环。

**生成策略**：自回归（每次生成一个 token，附加到序列末尾，再次前向传播）

**功能推理任务的典型参数**：
- `max_new_tokens = 512`（功能描述最多生成 512 个 token）
- 解码策略：通常使用 greedy（贪心）或 temperature=0.7 的采样

---

#### D.8.1 生成循环（逐步追踪）

```
初始状态：
    input_ids: [1, 230]          # 初始 prompt
    past_key_values = None       # KV Cache 为空

第 1 步（生成第 231 个 token）：
    输入：input_ids [1, 230]
    前向传播：hidden_states [1, 230, 4096] → logits [1, 230, 128832]
    取最后位置：next_logit [1, 128832]
    采样：next_token_id = e.g. 15234  （某个描述性词汇的 token）
    追加：input_ids = [1, 231]
    缓存：KV Cache 存储每层的 K [1, 8, 230, 128] 和 V [1, 8, 230, 128]

第 2 步（生成第 232 个 token，使用 KV Cache）：
    输入：仅新增的 1 个 token → input_ids [1, 1]
    注意力时：
        Q [1, 32, 1, 128]          # 只有新 token 产生 Query
        K [1, 8, 231, 128]         # 从 Cache 取出历史 K 并拼接新 K
        V [1, 8, 231, 128]         # 从 Cache 取出历史 V 并拼接新 V
    前向传播：hidden_states [1, 1, 4096] → logits [1, 1, 128832]
    取唯一位置：next_logit [1, 128832]
    采样：next_token_id = 下一个 token
    追加：input_ids = [1, 232]
    更新 KV Cache：[1, 8, 232, 128]

第 t 步（生成第 230+t 个 token）：
    KV Cache 形状：每层 K/V 均为 [1, 8, 229+t, 128]
    前向传播代价：O(t)（随序列增长线性增加），而非重新计算 O(t²)
```

**KV Cache 内存分析**：

```
单层单token的KV Cache大小：
    K: [1, 8, 1, 128] × 2 bytes (bf16) = 2048 bytes ≈ 2 KB
    V: 同上 = 2 KB

32层全部的KV Cache（序列长度为 T）：
    = 32 × 2 × 8 × T × 128 × 2 bytes
    = 32 × 2 × 8 × T × 256 bytes
    = 131072 × T bytes
    ≈ 0.125 MB / token

生成 512 个新 token 后（T = 230 + 512 = 742）：
    KV Cache = 0.125 MB × 742 ≈ 93 MB（可忽略不计）
```

**生成停止条件**：
1. 生成了 EOS token（`<|eot_id|>`，ID=128009）
2. 达到 `max_new_tokens = 512`

**示例输出**（decoded output）：

```
"This protein is predicted to function as an ATP-binding protein involved in
nucleotide metabolism. The structure suggests a P-loop NTPase fold (Walker A/B motifs),
consistent with GTPase or ATPase activity. The protein may function in signal transduction
or cellular energy regulation."
```

生成过程中，token 数 N_generated ≈ 50-100（典型功能描述长度）。

**最终输出张量**：

```
output_ids: [1, 230 + N_generated]  # 完整序列（输入 + 生成）
# 例如 N_generated = 75：output_ids [1, 305]

生成的新token部分：
    new_token_ids: [75]  （从 output_ids 中切取 [230:]）
    decoded_text: "This protein is predicted to function as..."
```

---
### D.9 结构预测任务的额外步骤：Detokenize

本节描述**结构预测**任务（而非功能推理）的额外步骤。
功能推理任务的流程在 D.8 结束；结构预测任务需要将 LLM 输出的字符序列重新转化为三维坐标。

---

#### D.9.1 LLM 输出解析

```
LLM 生成的结构 token 字符串（70个字符）：
    output_structure_string = '俴棱媢...'    # 70 个 Unicode 字符

# 逆映射：字符 → 整数索引
inverse_map = {char: idx for idx, char in enumerate(character_protoken)}
code_indices_pred = [inverse_map[c] for c in output_structure_string]
    → code_indices_pred [70]   (int32，值域 [0, 511])
```

---

#### D.9.2 码本查找与 project_out

```
code_indices_pred [70]
    → codebook[code_indices_pred]: [70, 12]    # 码本查找
    → pad to [1024, 12]                        # 填充到 NRES=1024
    → project_out: Linear(12, 256)             # 同编码器的 project_out
    → quantized_256 [1024, 256]  (float32)
```

同时，氨基酸序列字符串被解码为 aatype：

```
aa_string_pred = 'ꓵꓢꓖꓐ...'    # LLM 生成的70个氨基酸字符
# 逆映射 → aatype [70]
# 结构解码时强制将 aatype 设为全 Gly（aatype = 7）
# 原因：纯结构解码器不依赖序列信息，使用 Gly 作为占位符
aatype_decoder [1024]  = 7（全Gly，仅前70位有效）
```

---

#### D.9.3 ProToken 解码器（VQ_Decoder）

输入：`quantized_256 [1024, 256]` + `aatype_decoder [1024]`

**解码器 Evoformer（4 个 block）**：

架构与编码器 Evoformer 完全对称（相同的子操作，独立的权重）。

```
初始：
    single_act [1024, 256]  ← quantized_256
    pair_act   [1024, 1024, 128]  ← 从 single_act 通过 outer product 初始化

经过 4 个 Evoformer block（每块含 row/col 注意力 + 三角更新 + FFN）：
    single_act [1024, 256]  ← 更新
    pair_act   [1024, 1024, 128]  ← 更新
```

---

#### D.9.4 Structure Module（IPA，8 层）

**不变点注意力（Invariant Point Attention, IPA）**是 AlphaFold2 的核心模块。
与普通注意力不同，IPA 在3D空间中的局部残基坐标系内计算注意力，从而保持三维旋转等变性。

输入：`single_act [1024, 256]`，`pair_act [1024, 1024, 128]`，初始帧 `T_i = (I, 0)`（单位旋转，零平移）

每个 IPA 层：

```
# 1. 标准注意力的 Q/K/V（在全局坐标系中）
Q [1024, 8, 32]   ← Linear(256, 8×32) 作用于 single_act
K [1024, 8, 32]   ← 同上
V [1024, 8, 32]   ← 同上

# 2. IPA 专有的"点"查询/键（在残基局部坐标系中）
num_head = 8, num_point = 8
Q_pts [1024, 8, 8, 3]  ← 每个头 8 个3D查询点，Linear(256, 8×8×3) + 当前帧变换
K_pts [1024, 8, 8, 3]  ← 同上（键点）
V_pts [1024, 8, 8, 3]  ← 同上（值点）

# 3. pair_act 用作注意力偏置
pair_bias = Linear(128, 8)(pair_act) → [1024, 1024, 8]

# 4. 计算注意力分数（全局 + 局部点距离 + pair 偏置）
scores[i, j, h] = (Q[i,h] @ K[j,h] / sqrt(32))              # 全局注意力
                + w_pt × sum_p ||T_i^{-1} Q_pt[i,h,p] - T_j^{-1} K_pt[j,h,p]||²  # 点距离
                + pair_bias[i, j, h]                          # pair 偏置
→ scores [1024, 8, 1024]   softmax over j → attn [1024, 8, 1024]

# 5. 聚合值
output_global [1024, 8, 32]  ← sum_j attn[i,h,j] × V[j,h]
output_pts    [1024, 8, 8, 3] ← sum_j attn[i,h,j] × V_pt[j,h]（值点加权和，坐标变换到全局系）
→ concat + reshape → [1024, 256 + 更多维度]

# 6. 更新 single_act
single_act [1024, 256] ← Linear + LayerNorm + residual

# 7. 更新骨架帧
# bb_update: Linear(256, 6) → 3个旋转参数（轴角） + 3个平移参数
delta_frames = bb_update(single_act) → [1024, 6]
T_i = compose(T_i_prev, delta_frames)  # 与当前帧复合
```

经过 8 个 IPA 层后：`final_frames [1024, 4, 4]`（每个残基的4×4齐次变换矩阵）

---

#### D.9.5 扭角角度预测与全原子重建

```
# 1. 预测侧链和骨架扭角
torsions = Linear(256, 7×2=14)(single_act) → [1024, 14]
         reshape → [1024, 7, 2]   # 7 个扭角，每个用 (sin, cos) 表示

# 7 个扭角含义：
# 0: omega (ω, 肽键旋转，接近180°)
# 1: phi (φ, N-CA 旋转)
# 2: psi (ψ, CA-C 旋转)
# 3-6: chi1, chi2, chi3, chi4（侧链扭角）

# 2. 将 (sin, cos) 归一化为实际角度向量
torsion_angles [1024, 7, 2]  # 规范化为单位向量

# 3. 全原子坐标重建（frames + torsions → atom_positions）
# 使用 AlphaFold2 的全原子坐标生成算法：
# - 从骨架帧（backbone frames）出发
# - 按照化学键长、键角的理想值（rigid geometry）
# - 叠加扭角旋转
# → atom_positions [1024, 37, 3]  (float32)
#   其中 atom_positions[0:70, :, :] 是有效的三维坐标
#   atom_positions[70:, :, :] 是填充，被忽略
```

---

#### D.9.6 输出 PDB 文件

```
atom_positions [70, 37, 3]  # 仅取前70个真实残基
atom_mask      [70, 37]     # 哪些原子实际存在

# 遍历每个残基、每个有效原子，写入 PDB ATOM 记录
# 70个残基 × 平均~5个骨架重原子 = ~350个原子条目

输出：example_predicted.pdb
# 包含 70 个残基，约 350-500 行 ATOM 记录（取决于侧链原子数量）
```

**最终输出张量**：

```
atom_positions_out: [70, 37, 3]   实际只有 [70, N_valid_atoms, 3] 有效
                    其中 N_valid_atoms 由 atom_mask 决定（骨架 ~5，含侧链可达 14+）
frames_out:         [70, 4, 4]    每个残基的骨架坐标系
torsions_out:       [70, 7, 2]    7个扭角的 (sin,cos) 表示
```

---
### D.10 端到端数据流汇总表

下表是整个 ProtTeX 推理管道（功能推理为主线，结构预测为支线 b）的完整张量追踪速查表。
**L=70，NRES=1024，T_in≈230**。

| 步骤 | 操作 | 输入形状 | 输出形状 | 关键参数/备注 |
|------|------|----------|----------|--------------|
| 1 | PDB 解析（BioPython） | PDB 文件 | `aatype [1024]`<br>`atom_pos [1024,37,3]`<br>`seq_mask [1024]` | 70真实残基+954零填充 |
| 2 | 氨基酸类型 Embedding | `aatype [1024]` | `single_repr [1024,256]` | `Embedding(21, 256)` |
| 3 | pseudo-beta 提取 | `atom_pos [1024,37,3]`<br>`atom_mask [1024,37]` | `pseudo_beta [1024,3]` | CB优先，无CB用CA |
| 4 | 距离矩阵 + RBF 编码 | `pseudo_beta [1024,3]` | `pair_repr [1024,1024,16]` | 16个高斯核 |
| 5 | pair repr 线性投影 | `[1024,1024,16]` | `pair_repr [1024,1024,128]` | `Linear(16,128)` |
| 6 | 相对位置编码 | `residue_index [1024]` | 加到 `pair_repr [1024,1024,128]` | 偏移裁剪至[-32,32]，65bins→128 |
| 7 | Evoformer block ×4 | `single [1024,256]`<br>`pair [1024,1024,128]` | `single [1024,256]`<br>`pair [1024,1024,128]` | 行列注意力+三角更新+FFN |
| 7a | — Row-wise 注意力 | `pair [1024,1024,128]` | `pair [1024,1024,128]` | scores: `[1024,4,1024,1024]` |
| 7b | — Column-wise 注意力 | `pair [1024,1024,128]` | `pair [1024,1024,128]` | 列方向softmax |
| 7c | — 三角乘法更新 | `pair [1024,1024,128]` | `pair [1024,1024,128]` | 中间维度64 |
| 7d | — pair FFN | `pair [1024,1024,128]` | `pair [1024,1024,512→128]` | expansion×4 |
| 7e | — Outer product mean | `single [1024,256]` | 加到 `pair [1024,1024,128]` | 降维16→外积256→`Linear(256,128)` |
| 7f | — Single 注意力 | `single [1024,256]`<br>`pair [1024,1024,128]` | `single [1024,256]` | pair用作注意力偏置 |
| 7g | — single FFN | `single [1024,256]` | `single [1024,256]` | expansion×4=1024 |
| 8 | project_in | `single [1024,256]` | `z [1024,12]` | `Linear(256,12)` |
| 9 | L2 归一化 | `z [1024,12]` | `z_norm [1024,12]` | 每行范数=1.0 |
| 10 | 码本距离计算 | `z_norm [1024,12]`<br>`codebook [512,12]` | `distances [1024,512]` | `‖z-e‖²=2-2(z·e)` |
| 11 | argmin 量化 | `distances [1024,512]` | `code_indices [1024]` | int32，值域[0,511] |
| 12 | 码本查找 | `code_indices [1024]` | `quantized [1024,12]` | 离散表示 |
| 13 | project_out | `quantized [1024,12]` | `q_out [1024,256]` | `Linear(12,256)` |
| 14 | 字符映射（结构） | `code_indices [70]` | `structure_string` (70字符) | `character_protoken[idx]` |
| 15 | 字符映射（序列） | `aatype [70]` | `aa_string` (70字符) | `character_aa_dict[aa]` |
| 16 | prompt 构建 | 两个字符串 | prompt 文本 | LLaMA-3 Instruct 模板 |
| 17 | LLM tokenize | prompt 字符串 | `input_ids [1,230]` | BPE，vocab=128832 |
| 18 | Token Embedding | `input_ids [1,230]` | `hidden [1,230,4096]` | `Embedding(128832,4096)` |
| 19 | ×32 Transformer 层 | `[1,230,4096]` | `[1,230,4096]` | 每层：RMSNorm+GQA+SwiGLU |
| 19a | — Q 投影 | `[1,230,4096]` | `[1,32,230,128]` | `Linear(4096,4096)` |
| 19b | — K/V 投影（GQA） | `[1,230,4096]` | `[1,8,230,128]` | `Linear(4096,1024)` |
| 19c | — GQA repeat | `K/V [1,8,230,128]` | `[1,32,230,128]` | repeat×4，不增加参数 |
| 19d | — 注意力计算 | `[1,32,230,128]` × 2 | `scores [1,32,230,230]` | `/sqrt(128)+因果mask` |
| 19e | — 加权求和 | `[1,32,230,230]`×`[1,32,230,128]` | `[1,32,230,128]` | → reshape `[1,230,4096]` |
| 19f | — SwiGLU FFN | `[1,230,4096]` | `[1,230,14336→4096]` | gate×up→down |
| 20 | 最终 RMSNorm | `[1,230,4096]` | `[1,230,4096]` | - |
| 21 | LM head | `[1,230,4096]` | `logits [1,230,128832]` | `Linear(4096,128832)` |
| 22 | 下一token采样 | `logits[:,−1,:] [1,128832]` | `next_token_id`（标量） | argmax或采样 |
| 23 | 自回归生成循环 | `input_ids [1,230+t]` | `input_ids [1,230+t+1]` | KV Cache加速，重复N次 |
| **24** | **输出解码** | `token_ids [1,230+N]` | **功能描述文字** | **(功能推理任务到此结束)** |
| 24b | 结构字符串解析 | 输出字符串（70字符） | `code_indices_pred [70]` | 逆字符映射 |
| 25b | 码本查找+填充 | `code_indices_pred [70]` | `quantized [1024,12]` | 填充954个零 |
| 26b | project_out | `quantized [1024,12]` | `q_out [1024,256]` | `Linear(12,256)` |
| 27b | VQ_Decoder Evoformer ×4 | `q_out [1024,256]` | `single_act [1024,256]`<br>`pair_act [1024,1024,128]` | 架构同编码器，独立权重 |
| 28b | IPA 结构模块 ×8 | `single_act [1024,256]`<br>`pair_act [1024,1024,128]` | `frames [1024,4,4]` | 不变点注意力，帧迭代更新 |
| 28b-i | — IPA Q/K/V 点 | `[1024,256]` | `Q_pts [1024,8,8,3]` | 3D查询点（局部坐标系） |
| 28b-ii | — bb_update | `[1024,256]` | `delta_frames [1024,6]` | 3旋转+3平移参数 |
| 29b | 扭角预测 | `single_act [1024,256]` | `torsions [1024,7,2]` | 7个扭角的(sin,cos)对 |
| 30b | 全原子坐标重建 | `frames [1024,4,4]`<br>`torsions [1024,7,2]` | `atom_pos [1024,37,3]` | 理想键长键角+扭角旋转 |
| **31b** | **输出 PDB 文件** | `atom_pos [70,37,3]` | **.pdb 文件** | **约350个重原子坐标** |

**说明**：
- 步骤 1-24 是功能推理主线（function inference）
- 步骤 24b-31b 是结构预测/detokenization 的额外步骤（带 "b" 后缀）
- 所有形状中，批量维度均为1（单蛋白推理）
- `[1024, ...]` 维度中实际有意义的只有前70行（`seq_mask[0:70]=1`）

---
### D.11 内存占用估算

本节解释 ProtTeX 为何需要 24 GB 以上显存（甚至更多），并给出各组件的详细内存分析。

---

#### D.11.1 ProToken 编码器（JAX，fp32）

**最大瓶颈：pair_repr 张量**

```
pair_repr [1024, 1024, 128]（float32）
内存 = 1024 × 1024 × 128 × 4 bytes
     = 536,870,912 bytes
     ≈ 512 MB
```

这是一个 O(NRES²) 的内存开销，随填充长度平方增长：

| NRES | pair_repr 内存（fp32） |
|------|----------------------|
| 256  | 32 MB  |
| 512  | 128 MB |
| 1024 | **512 MB** ← 当前设置 |
| 2048 | 2 GB   |

**为什么不用 L=70 而用 NRES=1024？**

JAX 使用 XLA JIT 编译，要求所有张量形状在编译时静态确定。
若允许动态形状，每次遇到新蛋白质长度都要重新编译（数分钟），效率极低。
因此必须将所有输入填充到固定长度 NRES=1024，
即使实际蛋白质只有 70 个残基，pair_repr 仍然是 1024×1024 大小。

实际计算中，填充位置（seq_mask=0）的注意力权重接近零，不影响结果，
但显存已经被完整的 1024² 矩阵占用。

**ProToken 编码器总内存**：

```
pair_repr（4个Evoformer block的激活，前向+反向各一份）：≈ 512 MB × 2 = 1 GB
single_repr 和其他激活（较小）：≈ 50 MB
模型权重（编码器）：
    - single 路：4 blocks × ~2M params × 4 bytes ≈ 32 MB
    - pair 路：4 blocks × ~10M params × 4 bytes ≈ 160 MB
    合计权重：≈ 200 MB
ProToken 编码器推理峰值：≈ 512 MB（pair激活）+ 200 MB（权重）≈ 700 MB
```

注意：推理时无需保存反向传播的激活，内存可减半。

---

#### D.11.2 LLaMA-3 8B 模型权重

```
模型总参数量：≈ 8B
bf16 精度（2 bytes/param）：8B × 2 bytes = 16 GB

各组件分解：
    embed_tokens:    128832 × 4096 × 2 bytes ≈  1.06 GB
    32 层 × 218M params：                    ≈ 13.95 GB
    lm_head（与embed共享）：                 ≈  0 GB 额外
    合计：                                   ≈ 15.01 GB ≈ 15 GB
```

注意：4-bit 量化（如 GPTQ/bitsandbytes）可将模型权重减至 ~4 GB，但会损失少量精度。

---

#### D.11.3 LLM 推理时的激活内存

```
forward pass 激活（T=230个token，batch=1）：
    每层 hidden_states [1, 230, 4096] (bf16) = 1.8 MB
    每层 attention scores [1, 32, 230, 230] (bf16) = 6.8 MB
    32层合计激活：≈ (1.8 + 6.8) × 32 = 275 MB ≈ 0.3 GB

KV Cache（生成512个新token，序列总长742）：
    = 32 × 2 × 8 × 742 × 128 × 2 bytes
    = 32 × 2 × 8 × 742 × 256 bytes
    ≈ 97 MB（可忽略）
```

---

#### D.11.4 总显存需求估算

| 组件 | 显存需求 | 备注 |
|------|----------|------|
| ProToken 编码器权重 | ~0.2 GB | fp32 |
| ProToken 编码器激活（pair_repr） | ~0.5 GB | fp32，1024²×128 |
| ProToken 解码器权重 | ~0.2 GB | fp32 |
| ProToken 解码器激活 | ~0.5 GB | fp32 |
| LLaMA-3 8B 权重 | ~15 GB | bf16 |
| LLM 推理激活 | ~0.3 GB | bf16 |
| LLM KV Cache | ~0.1 GB | bf16 |
| CUDA 框架 + 碎片化开销 | ~1-2 GB | - |
| **总计（推理）** | **~18-20 GB** | **需要 24 GB 显卡** |

因此，运行 ProtTeX（ProToken + LLaMA-3 8B）的**最低推荐配置**为：
- **单卡**：NVIDIA A100 80GB / H100 80GB / RTX 3090 24GB（紧张）/ RTX 4090 24GB
- **多卡**：2× RTX 3080 16GB（需要模型并行）

使用量化（4-bit）可将 LLM 权重降至 ~4 GB，总显存需求降至 ~8-10 GB，可在 RTX 3080 12 GB 上运行（降精度）。

---

#### D.11.5 为什么 pair_repr 是 1024² 而不是 L²（70²=4900）

这是 JAX 静态形状要求的直接结果：

```
Python 运行时（动态形状）：
    可以创建 [70, 70, 128] 的 pair_repr → 仅 3.1 MB
    每个蛋白质长度不同，需要动态分配

JAX JIT 编译要求（静态形状）：
    必须在第一次调用时确定所有形状
    为了让同一份编译的计算图处理所有长度的蛋白质，
    统一填充到 NRES=1024 → pair_repr [1024, 1024, 128] = 512 MB

"为什么不用更小的 NRES？"
    NRES 必须 >= 数据集中最长蛋白质的长度
    ProToken 训练数据包含长达 ~1000 个残基的蛋白质，因此 NRES=1024
    如果仅处理短蛋白质（<256 残基），可设 NRES=256，显存需求降至 32 MB
```

这也是为什么 `seq_mask` 如此重要：所有需要忽略填充位置的计算（注意力、损失函数等）
都必须乘以 `seq_mask`，否则填充的零值会污染真实残基的表示。

---

## 附录D 总结

本附录完整追踪了一个 70 残基蛋白质在 ProtTeX 系统中的每一步张量变换：

1. **PDB 解析** → 6个特征张量，全部填充到 `[1024, ...]`
2. **ProToken 编码器** → 通过 Evoformer 将结构信息压缩进 `single_repr [1024, 256]`
3. **VQ 瓶颈** → 70个有效残基被量化为 70个整数 token（值域 [0, 511]）
4. **字符映射** → 70个整数 → 70个 Unicode 字符 → 插入 LLM prompt
5. **LLM（LLaMA-3）** → `input_ids [1, 230]` → 32层 Transformer → 自回归生成功能描述
6. **（可选）ProToken 解码器** → 70个结构 token → 逆向 Evoformer + IPA → `atom_positions [70, 37, 3]` → PDB 文件

整个系统的设计哲学：**将蛋白质结构"翻译"为 LLM 可理解的离散 token 序列，
然后利用大语言模型的通用推理能力完成各类蛋白质任务。**

---

## 附录E：完整推理实例逐步追踪（MIOX 双铁酶，真实尺寸）

> 本附录以与 Prot2Chat 附录 D 相同的真实蛋白质为例，完整追踪 ProtTeX 系统的每一步张量变换和字符映射。
>
> **实例蛋白质**：MIOX（myo-inositol oxygenase）双铁酶 backbone scaffold（`cot_example/step4.pdb`）
> - 真实残基数：**L = 258**
> - 氨基酸序列：`FRNYTSGPLLDRVFTTYKLMHTHQTVDFVSRKRIQYGSFSYKKMTIMEAVGMLDDLVDESDPDVDFPNSFHAFQTAEGIRKAHPDKDWFHLVGLLHDLGKIMALWGEPQWAVVGDTFPVGCRPQASVVFCDSTFQDNPDLQDPRYSTELGMYQPHCGLENVLMSWGHDEYLYQMMKFNKFSLPSEAFYMIRFHSFYPWHTGGDYRQLCSQQDLDMLPWVQEFNKFDLYTKCPDLPDVESLRPYYQGLIDKYCPGTLSW`
>
> **任务**：功能推理（function inference）——推断该蛋白质的生物学功能

---

### E.1 ProtTeX 与 Prot2Chat 的核心区别（先建立直觉）

在追踪张量之前，理解两个系统的本质差异：

```
Prot2Chat（连续嵌入路线）：
  PDB → ProteinMPNN → [258, 1152] → Adapter cross-attn → [256, 4096] → 注入 LLM

ProtTeX（离散 token 路线）：
  PDB → ProToken VQ-VAE → [258,] 整数序列 → 字符映射 → 文本字符串 → 直接给 LLM
```

ProtTeX 的关键思想：**把结构信息量化为离散 token，像字符一样塞进文本 prompt，无需任何多模态注入机制**。

---

### E.2 Step 1：PDB 解析 → 特征提取 → 填充到 NRES=1024

#### E.2.1 PDB 读取和特征准备（`data/pipeline.py`）

```python
# tokenize_pdb.py 调用
NRES = 1024  # 固定 padding 到 1024（JAX JIT 要求静态形状）
future_ = protoken_input_generator("step4.pdb", NRES=1024, crop_start_idx_preset=0)
batched_feature_tmp, crop_start_idx_tmp, seq_len_tmp = future_
# seq_len_tmp = 258  ← 真实残基数，后续 mask 会用
```

ProToken 需要 6 类输入特征，所有特征都被 **pad 到 NRES=1024**：

| 特征名 | 真实形状 (258 残基) | Pad 后形状 (NRES=1024) | 数据类型 | 含义 |
|--------|--------------------|-----------------------|---------|------|
| `seq_mask` | `(258,)` 全 1 | `(1024,)` → 前 258 为 1，后 766 为 0 | float32 | 有效残基掩码 |
| `aatype` | `(258,)` int | `(1024,)` → 后 766 为 20（gap） | int32 | 氨基酸类型（0-19=ACDEFGHIKLMNPQRSTVWY，20=gap） |
| `residue_index` | `[1,2,...,258]` | `(1024,)` → 后 766 补 0 | int32 | 残基编号 |
| `template_all_atom_positions` | `(258, 37, 3)` | `(1024, 37, 3)` → 后 766 补零 | float32 | 所有重原子坐标（atom37 格式，Å） |
| `template_all_atom_masks` | `(258, 37)` | `(1024, 37)` → 后 766 补 0 | int32 | 原子是否存在的 mask |
| `torsion_angles_sin_cos` | `(258, 3, 2)` | `(1024, 3, 2)` → 后 766 补零 | float32 | 主链二面角（φ/ψ/ω）的 sin/cos |

其中 **atom37 格式** 对 MIOX 的第 1 个残基 PHE 示意：

```
atom37 坐标（37 种重原子的标准位置，不存在的原子用零补）：
  PHE 只有 11 个重原子（N, CA, C, O, CB, CG, CD1, CD2, CE1, CE2, CZ）
  
  template_all_atom_positions[0] shape = (37, 3)：
  atom[0] = N  坐标: ( 3.287, 14.512, -2.141) ← 存在
  atom[1] = CA 坐标: ( 2.001, 13.891, -2.522) ← 存在
  atom[2] = C  坐标: ( 1.078, 14.803, -3.310) ← 存在
  atom[3] = O  坐标: ( 1.421, 15.982, -3.498) ← 存在
  atom[4] = CB 坐标: ( 2.214, 12.489, -3.083) ← 存在
  atom[5] = CG 坐标: ( 2.967, 11.431, -2.370) ← 存在（苯环开始）
  ...
  atom[11..36] = (0, 0, 0)  ← PHE 不存在的重原子位置填零

  对应 template_all_atom_masks[0]：
  [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
  ← 前 11 个为 1（PHE 有 11 个重原子），后 26 个为 0
```

填充后各特征占用内存：

```
seq_mask (float32):                 1024 × 4 bytes = 4 KB
aatype (int32):                     1024 × 4 bytes = 4 KB
residue_index (int32):              1024 × 4 bytes = 4 KB
template_all_atom_positions (f32):  1024 × 37 × 3 × 4 bytes = 456 KB
template_all_atom_masks (int32):    1024 × 37 × 4 bytes = 152 KB
torsion_angles_sin_cos (f32):       1024 × 3 × 2 × 4 bytes = 24 KB
total per sample:                   ≈ 640 KB
```

---

### E.3 Step 2：VQ_Encoder → single_act [1024, 256]

编码器 `VQ_Encoder` 是整个 ProToken 的核心，其内部流程如下：

#### E.3.1 Feature_Initializer：初始化 single/pair 表示

```python
# 输入（bfloat16）：
seq_mask:                   (1024,)
residue_index:              (1024,)
torsion_angles_sin_cos:     (1024, 3, 2) → reshape → (1024, 6)
torsion_angles_mask:        (1024, 3)

# template_single_embedding: Linear(9, 256)
template_features = concat([torsion_sin_cos (1024,6), torsion_mask (1024,3)])
                # → (1024, 9)
template_activations = Dense(9 → 256)(template_features)
                # → (1024, 256)
template_activations = relu(template_activations)
                # → (1024, 256)

# template_projection: Linear(256, 256)
single_activations_init = Dense(256 → 256)(template_activations)
                # → (1024, 256)  ← 初始 single 表示

# RelativePositionEmbedding：
rel_pos shape:    (1024, 1024, 64)  ← 残基对之间的相对位置编码（64维）
                   ← 注意：这里是 1024×1024 的残基对矩阵！

# pair_activations: Linear(64, 128)
pair_activations_init = Dense(64 → 128)(rel_pos)
                # → (1024, 1024, 128)  ← 初始 pair 表示

# 加上 CB 距离图
cb_distogram = dgram_from_positions(template_pseudo_beta, 36, 2.5, 20.0)
                # template_pseudo_beta: (1024, 3) ← Cβ 坐标（Cα 替代）
                # cb_distogram: (1024, 1024, 36)  ← Cβ 距离分箱（36 个距离箱）

prev_pos_linear = Dense(36 → 128)(cb_distogram)
                # → (1024, 1024, 128)
pair_activations_init += prev_pos_linear * mask_2d
                # pair_activations_init: (1024, 1024, 128)  ← 加上距离信息
```

**关键内存占用**：

```
single_activations_init: 1024 × 256 × 2 bytes (bfloat16) = 512 KB
pair_activations_init:   1024 × 1024 × 128 × 2 bytes = 256 MB ← 这就是为什么需要 24GB 显存
```

#### E.3.2 4 层 Evoformer（pair update）

```python
# pair_update_evoformer_stack_num = 2（encoder.yaml配置，测试版；完整版=4）
# 每层 FlashEvoformerStack 同时更新 single 和 pair 表示

for i in range(2):  # 实际跑 2 层
    single_activations, pair_activations = evoformer_stack[i](
        seq_act=single_activations,  # (1024, 256)
        pair_act=pair_activations,   # (1024, 1024, 128)
        attention_masks=(seq_mask, seq_mask, mask_2d),
        distance_cutoff=distance_cutoff  # (1024, 1024) cosine 衰减矩阵
    )
    # 每层内部：
    # - TriangleMultiplication: pair_act → (1024, 1024, 128)
    # - TriangleAttention: pair_act → (1024, 1024, 128)
    # - OuterProductMean: single_act → pair_act 贡献
    # - GatedSelfAttentionWithPairBias: single_act → (1024, 256)
    # - Transition (FFN): single_act → (1024, 256)
```

#### E.3.3 12 层 SelfResidualTransformer（single update）

```python
# single_update_transformer_stack_num = 4（测试版；完整版=12）
for i in range(4):
    single_act, acc_single_act = transformer_stack[i](
        act=single_act,           # (1024, 256)
        accumulated_act=acc_single_act,
        pair_act=pair_activations,  # (1024, 1024, 128)
        attention_masks=(seq_mask, seq_mask, mask_2d),
        distance_cutoff=distance_cutoff
    )
    # 每层内部：
    # - Self-Attention（带 pair bias）: (1024, 256) → (1024, 256)
    # - FFN（SwiGLU）: hidden_dim=256 × 4 = 1024
    # 注意：这里不更新 pair_act，只更新 single_act

single_act = postln_scale * single_act + acc_single_act  # 残差后处理
# single_act: (1024, 256)
```

#### E.3.4 8 层 co-Evoformer（协同更新）

```python
# co_update_evoformer_stack_num = 2（测试版；完整版=8）
for i in range(2):
    single_activations, pair_activations = co_evoformer_stack[i](
        seq_act=single_activations,  # (1024, 256)
        pair_act=pair_activations,   # (1024, 1024, 128)
        ...
    )
# 同时更新 single 和 pair
```

#### E.3.5 StructureModule（IPA，8 层）

```python
# 使用 Invariant Point Attention（IPA）在三维空间中精炼残基表示
final_atom_positions, esm_single_act, ... = structure_module(
    single_activations,  # (1024, 256)
    pair_activations,    # (1024, 1024, 128)
    seq_mask,            # (1024,)
    aatype               # (1024,)
)
# esm_single_act: (1024, 384)  ← IPA 输出，比 Evoformer 更丰富（维度提升）

# Layer norm 后
final_single_activations = esm_post_ln(esm_single_act)  # (1024, 384) → (1024, 256)? 
# 实际取决于配置，主要是 LayerNorm
final_single_activations: (1024, 256)  ← VQ_Encoder 的最终输出
```

---

### E.4 Step 3：project_in → [1024, 12]

```python
# project_in: nn.Dense(features=dim_code=12, use_bias=False)
# 作用：把高维结构表示压缩到 VQ codebook 的维度

single_act_project_in = project_in(final_single_activations)
# 输入: (1024, 256)
# 权重: (256, 12)
# 输出: (1024, 12)
```

**为什么是 12 维**？

根据 `vq.yaml`：
```yaml
dim_code: 12   # VQ codebook 的每个条目的维度
num_code: 512  # codebook 大小（512个条目，每个 12 维）
```

12 维是一个极度压缩的表示：从 256 维的结构表示 → 12 维向量。这个小维度是有意设计的，目的是：
1. 强制学习最本质的结构信息
2. 降低 codebook 大小所需的空间
3. 使 L2 归一化后的最近邻搜索更稳定

---

### E.5 Step 4：VQTokenizer → 整数序列 [1024,]

#### E.5.1 L2 归一化

```python
# vq.yaml: l2_norm: True
# 在做最近邻之前，把每个残基的 12 维向量归一化到单位球面上

x = single_act_project_in  # (1024, 12)
x = x / ||x||  # L2 归一化，||x[i, :]|| = 1 对所有有效残基

# 示意：第 0 个残基（PHE）的向量归一化
# 归一化前: x[0] ≈ [0.234, -0.817, 1.042, -0.391, 0.623, -0.181, 0.748, -0.456, 0.312, -0.095, 0.567, -0.789]
# norm = sqrt(0.234² + 0.817² + ... + 0.789²) ≈ 1.84
# 归一化后: x[0] ≈ [0.127, -0.444, 0.566, -0.213, 0.338, -0.098, 0.407, -0.248, 0.170, -0.052, 0.308, -0.429]
#           norm(x[0]) = 1.000  ← 严格归一化到单位球面
```

#### E.5.2 VQ 最近邻搜索（straight-through）

```python
# codebook: (512, 12)  ← 512 个 12 维的"原型向量"，也是 L2 归一化的（在单位球面上）
# 计算每个残基到 512 个 codebook 向量的 L2 距离

distances = squared_euclidean_distance(x, codebook)
# x: (1024, 12), codebook: (512, 12)
# distances: (1024, 512)  ← 1024 个残基 × 512 个 codebook 条目

# 由于 L2 归一化后的向量在单位球面上：
# ||a - b||² = ||a||² + ||b||² - 2⟨a,b⟩ = 1 + 1 - 2⟨a,b⟩ = 2(1 - cos(a,b))
# 所以最小 L2 距离 ≡ 最大余弦相似度

# 找最近的 codebook 条目
encoding_indices = argmax(-distances, axis=-1)
# 等价于 argmin(distances, axis=-1)
# encoding_indices: (1024,)  ← 整数序列，每个值 ∈ [0, 511]
```

**对 MIOX 258 个残基的示意输出**：

```python
# 前 10 个残基的 codebook 分配（模拟值，实际依赖训练权重）：
encoding_indices[:10] = [47, 312, 89, 201, 156, 78, 430, 23, 267, 115]
#                         F    R    N    Y    T    S    G   [接下来的残基...]
#                        ← PHE← ARG ← ASN ← TYR ← THR ← SER ← GLY

# 催化相关残基（ASP, HIS 通常在配位位置）：
# ASP 在某位置，假设 encoding_indices[60] = 394  ← ASP 倾向于某几个 codebook 向量
# HIS 在某位置，假设 encoding_indices[100] = 178  ← HIS 倾向于另几个 codebook 向量

# 第 258 个残基（TRP，最后一个真实残基）：
encoding_indices[257] = 302  ← TRP 的特征向量最近邻

# 第 259-1023 个（padding 残基，seq_mask=0）：
encoding_indices[258:] = [0, 0, ..., 0]  ← padding 残基的 mask 为 0，其 code 无意义
```

#### E.5.3 Straight-Through Gradient（训练时）

```python
# 训练时的梯度估计技巧（推理时不需要）：
quantized = x + stop_gradient(codebook[encoding_indices] - x)
# 等效于 codebook[encoding_indices]，但梯度直接传到 x（bypass 离散化）
```

---

### E.6 Step 5：project_out → [1024, 256]（仅解码时使用）

```python
# project_out: nn.Dense(features=dim_in=256)
# 把 12 维的 quantized 向量还原为 256 维（用于 VQ_Decoder）

vq_act_project_out = project_out(vq_act)
# 输入: (1024, 12)
# 权重: (12, 256)
# 输出: (1024, 256)
```

这一步只在**生成结构**（detokenize）时使用，功能推理任务只需要 `encoding_indices`，可以跳过 Step 5-6。

---

### E.7 Step 6（功能推理路线）：字符映射 → 文本 prompt

这一步是 ProtTeX 与 Prot2Chat 最本质的差异：**把整数序列翻译成文本字符串**。

#### E.7.1 提取有效 token

```python
# 只取前 258 个（真实残基），丢弃 padding
vq_indexes = encoding_indices[:seq_len_tmp]
# seq_len_tmp = 258
# vq_indexes.shape = (258,)
# vq_indexes = [47, 312, 89, 201, 156, 78, 430, 23, ...]  ← 258 个整数，值域 [0, 511]
```

#### E.7.2 从 character.json 加载 512 个 Unicode 字符（ProToken 字符表）

```python
# character.json 包含 512 个 CJK 字符，每个对应一个 codebook 条目
with open("tokenizer_metadata/character.json") as f:
    character_protoken = json.load(f)  # List[str]，长度 512

# character_protoken[0]  = '緭'  ← codebook 条目 0 对应的字符
# character_protoken[1]  = '伣'  ← codebook 条目 1 对应的字符
# character_protoken[47] = '???'  ← codebook 条目 47 对应的字符（PHE 的代表字符）
# character_protoken[512] 不存在

# 生成 ProToken 字符串
input_protoken = "".join([character_protoken[int(i)] for i in vq_indexes])
# 长度 = 258 个字符
# 示意：input_protoken = "緗晙晋晧晋曘晥晉..."（258 个 CJK 字符）
```

#### E.7.3 从 character_aa_dict.pkl 加载氨基酸字符表

```python
# character_aa_dict: 20种氨基酸 → Unicode 字符的映射
# {'A': '囘', 'F': '囙', 'C': '囜', 'D': '囡', 'N': '団', 'E': '囤', 'Q': '囥',
#  'G': '囦', 'H': '囨', 'L': '囩', 'I': '囫', 'K': '囮', 'M': '図', 'P': '囵',
#  'R': '囶', 'S': '囷', 'T': '囸', 'V': '囹', 'W': '囼', 'Y': '图'}

aa_sequence = [restype_dict[i] for i in input_pdb['aatype'][:258]]
# aa_sequence = ['F', 'R', 'N', 'Y', 'T', 'S', 'G', ...]  ← 258 个字母

input_aatoken = "".join([character_aa_dict[aa] for aa in aa_sequence])
# 长度 = 258 个字符

# MIOX 序列 "FRNYTSGPLLD..." 的字符映射：
# F → '囙'
# R → '囶'
# N → '団'
# Y → '图'
# T → '囸'
# S → '囷'
# G → '囦'
# P → '囵'
# L → '囩'
# L → '囩'
# D → '囡'
# ...

# 示意前 11 个字符：
input_aatoken[:11] = "囙囶団图囸囷囦囵囩囩囡"
#                     F  R  N  Y  T  S  G  P  L  L  D
```

#### E.7.4 构建完整 prompt

```python
user_prompt = "Considering the protein structure above, predict its biological function by examining its structural features and comparing it to functionally characterized proteins."

def convert_sentence_to_template(user_prompt, input_aatoken, input_protoken):
    input = (
        f"{user_prompt}\n"
        f"< protein sequence>{input_aatoken}</ protein sequence>\n"
        f"< protein structure>{input_protoken}</ protein structure>"
    )
    template = (
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"{input}"
        f"<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    return template
```

最终 prompt 字符串结构（括号内为实际长度）：

```
<|start_header_id|>user<|end_header_id|>\n\n
Considering the protein structure above, predict its biological function 
by examining its structural features and comparing it to functionally characterized proteins.
\n< protein sequence>囙囶団图囸囷囦囵囩囩囡囶囹囙囸囸图囮囩図...(258个CJK字符)</ protein sequence>
\n< protein structure>緗晙晋晧晋曘晥晉...(258个CJK字符)</ protein structure>
<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n
```

各部分字符数：
```
系统提示词:              ~52 chars (special tokens + header)
用户提示文本:             ~176 chars
"< protein sequence>": 18 chars
AA token 序列:          258 个 CJK 字符
"</ protein sequence>": 19 chars
"< protein structure>": 19 chars
ProToken 序列:          258 个 CJK 字符
其余 tag 和换行:         ~60 chars
总字符数:               ≈ 860 个字符
```

---

### E.8 Step 7：LLaMA-3 分词 → input_ids

```python
tokenizer = AutoTokenizer.from_pretrained("./model/ProtTeX")

input_ids = tokenizer.encode(prompt_template, return_tensors="pt", add_special_tokens=True)
input_ids.shape  # (1, T_total)
```

**LLaMA-3 对 CJK 字符的分词规则**：

```
大多数 CJK 字符被 LLaMA-3 BPE 分词器分割为 2-3 个 sub-token：

例如 '囙' (Unicode: U+56D9, 对应氨基酸 PHE 'F')：
  → BPE 可能切割为 ['▁', '囙'] 或 ['囙'] （取决于训练词表）
  → 每个 CJK 字符平均约 2 个 sub-token

例如 'character_protoken[47]'（ProToken 字符）：
  → 同样约 2 个 sub-token

258 个 AA 字符 × 2 sub-token ≈ 516 个 token
258 个 ProToken 字符 × 2 sub-token ≈ 516 个 token
用户提示文本 ≈ 40 个 token
Special tokens + headers ≈ 20 个 token

T_total ≈ 516 + 516 + 40 + 20 = 1092 个 token

input_ids.shape ≈ (1, 1092)
```

注意：这比 Prot2Chat 的 285 个 token 多得多，因为：
- ProtTeX 同时传递氨基酸序列（258 个字符）和结构 token（258 个字符）
- 每个 CJK 字符约 2 个 sub-token
- **优点**：不需要任何特殊的多模态注入机制，纯文本处理
- **缺点**：输入序列较长，占用更多 context window

---

### E.9 Step 8：LLaMA-3 前向传播 → 自回归生成

```python
model = AutoModelForCausalLM.from_pretrained("./model/ProtTeX",
                                              device_map="auto",
                                              torch_dtype=torch.bfloat16)

output_ids = model.generate(
    input_ids=input_ids,        # (1, 1092)
    max_new_tokens=1024,        # 生成至多 1024 个 token
    do_sample=False,            # greedy decoding（推理时确定性）
    pad_token_id=tokenizer.eos_token_id,
    eos_token_id=tokenizer.eos_token_id,
)
```

LLaMA-3 内部结构（与 Prot2Chat 完全相同，但输入序列更长）：

```
模型参数：LLaMA-3-8B（或相近架构）
  层数：32 个 Transformer block
  hidden_dim：4096
  num_heads：32（Q 头），8（K/V 头，GQA）
  FFN 中间维度：14336（SwiGLU）
  词表大小：128256

输入 (1, 1092) 的处理：

  Prefill 阶段（1 次前向传播）：
    embed_tokens: (1, 1092) → (1, 1092, 4096)
    
    第 1 层 Transformer:
      Self-Attention（GQA，因果 mask）：
        Q: (1, 1092, 4096)  ← 32 个头 × 128 维
        K: (1, 1092, 1024)  ← 8 个头 × 128 维（GQA 共享）
        V: (1, 1092, 1024)  ← 8 个头 × 128 维
        attn: (1, 1092, 1092) 下三角 mask
        out: (1, 1092, 4096)
      
      FFN（SwiGLU）：
        gate: (1, 1092, 14336)
        up:   (1, 1092, 14336)
        down: (1, 1092, 4096)
    
    第 2-32 层：同上
    lm_head: (4096, 128256)
    logits: (1, 1092, 128256)
    next_token_id = argmax(logits[0, -1, :])  ← 取最后位置
  
  Decode 阶段（逐步生成）：
    每步：(1, 1, 4096) new embedding → KV-cache → 新 token
    至多 1024 步
    
    output_ids.shape ≈ (1, 1092 + 生成的token数)
    生成的新 token 数 ≈ 60-150（一段功能描述）
```

#### E.9.1 解码输出

```python
generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

# 提取回答部分（去掉 input 对应的文本）
input_decoded = tokenizer.decode(input_ids[0], skip_special_tokens=True)
response = generated_text[len(input_decoded):].strip()

# 示例输出（基于 ProtTeX 论文中类似蛋白质的典型输出）：
# "The provided protein structure has been assessed, and it is likely to play a role 
#  in 3'-5'-RNA exonuclease activity, nucleic acid binding according to its structural 
#  characteristics."
#
# 对于 MIOX（如果模型训练时包含此类蛋白质的数据），预期输出可能为：
# "The protein structure suggests it is involved in oxidation-reduction processes, 
#  specifically catalyzing the oxidation of myo-inositol. The binuclear metal center 
#  architecture is consistent with non-heme iron-dependent oxygenase activity."
```

---

### E.10 完整数据流形状总结（MIOX step4.pdb，功能推理任务）

```
cot_example/step4.pdb（258残基的MIOX backbone scaffold）
                │
                │ biotite / data/pipeline.py
                ▼
┌──────────────────────────────────────────────────────────┐
│             PDB 特征提取（pad 到 NRES=1024）               │
│                                                          │
│  seq_mask:                    (1024,)                   │
│  aatype:                      (1024,)                   │
│  residue_index:               (1024,)                   │
│  template_all_atom_positions: (1024, 37, 3)             │ ← 456 KB
│  torsion_angles_sin_cos:      (1024, 3, 2)              │
└──────────────────────────────┬───────────────────────────┘
                               │ jax.jit + vmap + pmap
                               ▼
┌──────────────────────────────────────────────────────────┐
│           VQ_Encoder（JAX/Flax，bfloat16）               │
│                                                          │
│  Feature_Initializer:                                    │
│    torsion (1024,9) → Dense → single (1024, 256)        │
│    rel_pos (1024,1024,64) → Dense → pair (1024,1024,128)│ ← 256 MB
│    + Cβ 距离图 (1024,1024,36) → pair (1024,1024,128)   │
│                                                          │
│  2× Evoformer (pair update):   single+pair 联合更新      │
│  4× SelfResidualTransformer:   single (1024, 256)       │
│  2× co-Evoformer:              single+pair 联合更新      │
│  StructureModule (IPA × 8):    → esm_single (1024, 256) │
│                                                          │
│  final_single_activations:     (1024, 256)              │
└──────────────────────────────┬───────────────────────────┘
                               │ project_in: Dense(256→12)
                               ▼
                          (1024, 12)  ← L2归一化后
                               │
                               │ VQTokenizer
                               │ 与 codebook (512, 12) 算距离
                               ▼
                          (1024,) encoding_indices  ← 整数 [0, 511]
                               │
                               │ 取前 258 个（seq_len_tmp=258）
                               ▼
                          (258,)  [47, 312, 89, 201, ...]
                               │
               ┌───────────────┴────────────────┐
               │ character_protoken (512 CJK字符) │ character_aa_dict
               ▼                                 ▼
  258个ProToken CJK字符                   258个AA CJK字符
  "緗晙晋晧晋曘晥晉..."                  "囙囶団图囸囷囦囵囩囩囡..."
               │                                 │
               └───────────────┬────────────────┘
                               │ 拼入 prompt template
                               ▼
        ┌──────────────────────────────────────────────────┐
        │  <|header|>user<|header|>\n\n                    │
        │  Considering the protein structure above...       │
        │  < protein sequence>囙囶団图...(258字符)</ prot>  │
        │  < protein structure>緗晙晋晧...(258字符)</ prot> │
        │  <|eot_id|><|header|>assistant<|header|>\n\n     │
        └──────────────────────────────────────────────────┘
                               │ tokenizer.encode
                               ▼
                         (1, 1092)  input_ids
                               │
                               │ LLaMA-3（32层 Transformer）
                               │ embed_tokens: (1, 1092, 4096)
                               │ 32× [Self-Attention + FFN]
                               │ lm_head: (1, 1092, 128256)
                               │ argmax → 自回归生成
                               ▼
                          生成的 token IDs (~60-150个)
                               │ tokenizer.decode
                               ▼
        "The protein structure suggests involvement in oxidative..."
```

---

### E.11 关键数字汇总（MIOX step4.pdb 实例，功能推理）

| 位置 | 张量名 | 精确形状 | 数据类型 | 说明 |
|------|--------|----------|---------|------|
| PDB 骨架坐标 | `template_all_atom_positions` | `(1024, 37, 3)` | float32 | pad 到 NRES=1024 |
| 氨基酸类型 | `aatype` | `(1024,)` | int32 | 真实 258 + padding 766 |
| 有效残基 mask | `seq_mask` | `(1024,)` | float32 | 前 258 为 1.0 |
| 初始 single 表示 | `single_activations_init` | `(1024, 256)` | bfloat16 | 来自二面角特征 |
| 初始 pair 表示 | `pair_activations_init` | `(1024, 1024, 128)` | bfloat16 | 来自相对位置+Cβ距离 |
| Evoformer 输出 | `final_single_activations` | `(1024, 256)` | bfloat16 | 结构感知的残基表示 |
| project_in 输出 | `single_act_project_in` | `(1024, 12)` | bfloat16 | 压缩到 VQ 维度 |
| VQ codebook | `codebook` | `(512, 12)` | float32 | 512 个 12 维结构原型 |
| 距离矩阵 | `distances` | `(1024, 512)` | float32 | 每残基到每个 codebook 的距离 |
| ProToken 整数序列 | `encoding_indices` | `(1024,)` | int32 | 整数 ∈ [0, 511] |
| 有效 ProToken | `vq_indexes` | `(258,)` | int32 | 取前 258 个真实残基 |
| ProToken 字符串 | `input_protoken` | 258 个 CJK 字符 | str | 结构 token 文本化 |
| AA 字符串 | `input_aatoken` | 258 个 CJK 字符 | str | 序列 token 文本化 |
| LLM 输入 | `input_ids` | `(1, 1092)` | int32 | 含两段 CJK + 文本 |
| LLM 输出 | `output_ids` | `(1, ~1150)` | int32 | ~60 个新 token |

---

### E.12 ProtTeX vs Prot2Chat：两种范式的对比（以 MIOX 为例）

| 维度 | Prot2Chat | ProtTeX |
|------|-----------|---------|
| 结构编码器 | ProteinMPNN（图神经网络） | ProToken VQ-VAE（Evoformer+IPA+VQ） |
| 蛋白质表示 | 连续向量 [258, 1152] | 离散整数序列 [258,] ∈ [0, 511] |
| 注入 LLM 方式 | Adapter cross-attn → prepend 256 个向量 | 字符映射 → 文本字符串拼入 prompt |
| LLM 输入 token 数 | 285（=256蛋白+29文本） | 1092（=516+516+60）|
| 多模态工程复杂度 | 高（需要 Adapter 模块） | 低（纯文本操作） |
| 结构信息密度 | 1152×258=297K 浮点数 | 258 个整数（高度压缩） |
| 训练门槛 | 需训练 LoRA + Adapter | 仅需标准 LLM SFT |
| 推理框架 | PyTorch（LLaMA）+ 9个 MPNN 模型 | JAX（ProToken）+ PyTorch（LLaMA）|
| 适用任务 | 结构问答（开放问题） | 函数预测/结构生成/可控设计 |
