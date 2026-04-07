# Prot2Chat 完全初学者指南（完整扩展版）

> **适合人群：** 对蛋白质结构建模接触不多、刚开始读多模态深度学习代码、想把 Prot2Chat 的输入、输出、架构、训练、推理、源码主路径一次看透的读者。
>
> **阅读建议：** 不要跳读。这份指南的逻辑是"先建立直觉，再学公式，再看代码，再看 shape"。每一节都依赖上一节建立的概念。
>
> **读完之后，你应该能清楚回答以下问题：**
> 1. PDB 文件到底是什么，里面存了什么
> 2. ProteinMPNN 为什么能从结构提取有意义的特征
> 3. 为什么用 9 个模型 ensemble，128 × 9 = 1152 从哪里来
> 4. Adapter 的 cross-attention 在"问"结构什么问题
> 5. LoRA 的数学是什么，为什么只微调 q_proj 和 v_proj
> 6. 训练时 loss 是怎么算的，为什么要 mask 掉 question 部分
> 7. 推理时 demo.py 的每一步操作了什么张量，shape 如何变化
> 8. 代码里有哪些实际的坑和已知问题

---

## 目录

### 第一部分：背景与直觉建立
- [1. 蛋白质是什么？为什么需要 AI 来理解它？](#1-蛋白质是什么为什么需要-ai-来理解它)
- [2. Prot2Chat 解决什么任务？](#2-prot2chat-解决什么任务)
- [3. 系统整体架构一览](#3-系统整体架构一览)
- [4. 文件结构：你在看哪几类文件](#4-文件结构你在看哪几类文件)

### 第二部分：蛋白质结构表示（ProteinMPNN Ensemble）
- [5. PDB 文件详解：从原子坐标到残基序列](#5-pdb-文件详解从原子坐标到残基序列)
- [6. preprocess.py 详解：PDB → 1152 维向量](#6-preprocesspy-详解pdb--1152-维向量)
- [7. ProteinMPNN 架构深度解析](#7-proteinmpnn-架构深度解析)
- [8. ProteinFeatures：边特征的计算（416 维）](#8-proteinfeatures边特征的计算416-维)
- [9. EncLayer：消息传递的细节](#9-enclayer消息传递的细节)
- [10. DecLayer：自回归解码器层](#10-declayer自回归解码器层)
- [11. 9 模型 Ensemble：为什么是 9 个，1152 从哪来](#11-9-模型-ensemble为什么是-9-个1152-从哪来)

### 第三部分：Adapter（跨模态桥接器）
- [12. Adapter 存在的理由：为什么不直接把蛋白 embedding 拼到文本后面](#12-adapter-存在的理由为什么不直接把蛋白-embedding-拼到文本后面)
- [13. DynamicPositionalEncoding：正弦位置编码的数学](#13-dynamicpositionalencoding正弦位置编码的数学)
- [14. ProteinStructureSequenceAdapter 完整前向传播（含每步 shape）](#14-proteinstructuresequenceadapter-完整前向传播含每步-shape)
- [15. question_proj 让 Adapter "知道"在问什么](#15-question_proj-让-adapter-知道在问什么)
- [16. Cross-Attention 为什么比 Mean Pooling 更好](#16-cross-attention-为什么比-mean-pooling-更好)

### 第四部分：大语言模型（LLaMA-3-8B-Instruct + LoRA）
- [17. LLaMA-3-8B-Instruct 架构详解](#17-llama-3-8b-instruct-架构详解)
- [18. GQA（Grouped Query Attention）是什么，为什么要用它](#18-gqagrouped-query-attention是什么为什么要用它)
- [19. RoPE（旋转位置编码）简介](#19-rope旋转位置编码简介)
- [20. LoRA 数学原理：BA + alpha/r 缩放](#20-lora-数学原理ba--alphar-缩放)
- [21. Prot2Chat 的 LoRA 配置详解](#21-prot2chat-的-lora-配置详解)

### 第五部分：训练流程
- [22. 数据集格式与 MultiModalDataset](#22-数据集格式与-multimodaldataset)
- [23. 训练步骤完整追踪（含每步 shape 和 loss 计算）](#23-训练步骤完整追踪含每步-shape-和-loss-计算)
- [24. 优化器、AMP 混合精度和梯度累积](#24-优化器amp-混合精度和梯度累积)
- [25. Checkpoint 策略](#25-checkpoint-策略)

### 第六部分：推理流程
- [26. demo.py 6 步推理完整追踪](#26-demopy-6-步推理完整追踪)
- [27. Flask Web 服务器](#27-flask-web-服务器)

### 第七部分：参考与速查
- [28. 张量形状速查表](#28-张量形状速查表)
- [29. 常见误区（初学者必读）](#29-常见误区初学者必读)
- [30. 已知问题与代码 Bug](#30-已知问题与代码-bug)
- [31. 源码阅读顺序建议](#31-源码阅读顺序建议)
- [32. 总结：Prot2Chat 方法论的价值与局限](#32-总结prot2chat-方法论的价值与局限)

---

## 1. 蛋白质是什么？为什么需要 AI 来理解它？

### 1.1 从氨基酸到蛋白质：最短的生化入门

如果你完全没有生化背景，先花 2 分钟建立基本图像：

**蛋白质是由氨基酸串成的长链分子。**

- 自然界中有 20 种氨基酸（Ala, Gly, Val, ... 缩写为一个字母 A, G, V, ...）
- 一条蛋白质序列就是这 20 个字母的字符串，例如 "MKVAVLGAAGGIGQALALLLKSL..."
- 这条链在空间中折叠成特定的 3D 形状，这个形状决定蛋白质的功能

**每个氨基酸（残基）的骨架原子有 4 个：**

```
N  - CA - C  - O
      |
      CB（侧链起点，甘氨酸没有 CB）
```

- N：氨基氮
- CA：α碳（中心碳，每个残基都有）
- C：羰基碳
- O：羰基氧
- CB：侧链第一个碳

一个包含 L 个残基的蛋白质，骨架就有 L × 4 个原子，坐标矩阵形状为 `[L, 4, 3]`（L 个残基，4 个骨架原子，xyz 三个坐标）。

### 1.2 PDB 文件：存储蛋白质结构的标准格式

PDB（Protein Data Bank）格式是存储蛋白质三维坐标的标准文本格式，每个 ATOM 记录一行：

```
ATOM      1  N   MET A   1      11.104  12.345   8.901  1.00 25.30           N
ATOM      2  CA  MET A   1      11.952  12.178   9.103  1.00 25.30           C
ATOM      3  C   MET A   1      13.215  12.967   8.894  1.00 25.30           C
ATOM      4  O   MET A   1      13.289  14.181   9.087  1.00 25.30           O
...
```

字段含义：
- 第 3 列：原子名称（N、CA、C、O、CB 等）
- 第 4 列：残基名称（MET、ALA、GLY 等）
- 第 5 列：链 ID（A、B 等）
- 第 6 列：残基编号
- 第 7-9 列：x, y, z 坐标（单位 Angstrom，1 Å = 0.1 nm）

样本文件 `O58276.pdb`：321 个残基，2658 条 ATOM 记录（约 321 × 8 个原子，包含侧链）。

### 1.3 为什么蛋白质理解很难？

1. **序列→结构关系极复杂**：同样长度的序列，折叠方式天差地别
2. **结构→功能关系是多对多的**：相似结构可能功能不同，相似功能可能结构不同
3. **功能是多维的**：酶活性、结合配体、亚细胞定位、参与的生物过程……
4. **语言描述是非结构化的**：功能描述存在于 UniProt 注释文本，格式各异

Prot2Chat 的目标就是：**给定一个蛋白质 PDB + 一个自然语言问题，用自然语言回答**。


---

## 2. Prot2Chat 解决什么任务？

### 2.1 任务定义

```
输入：
  - 一个 PDB 文件（蛋白质三维结构）
  - 一个自然语言问题

输出：
  - 一段自然语言回答
```

### 2.2 实际问题类型

从 `QA_data/test.json`（5383 条数据）可以看到，任务类型包括：

| 任务类型 | 示例问题 |
|---------|--------|
| 功能预测 | "What is the molecular function of this protein?" |
| 亚细胞定位 | "Where is this protein located in the cell?" |
| 生物过程 | "What biological process does this protein participate in?" |
| 结构域识别 | "What domains does this protein contain?" |

### 2.3 为什么不只用序列？

既然 PDB 里包含序列信息，为什么要用三维结构而不是直接输入氨基酸序列？

**因为结构含有序列没有的信息：**

- **空间邻居**：序列上相距很远的两个残基，在空间上可能非常近（形成活性位点）
- **二级结构**：alpha 螺旋、beta 折叠的空间模式
- **几何约束**：原子间距离、二面角等
- **进化保守性**：ProteinMPNN 在大量蛋白质上训练，能识别功能性几何模式

ProteinMPNN 的消息传递图是基于空间邻近性（K=48 个最近邻）构建的，不是基于序列相邻性。

---

## 3. 系统整体架构一览

### 3.1 三段式架构

```
┌──────────────────────────────────────────────────────────────────┐
│                    Prot2Chat 整体架构                              │
└──────────────────────────────────────────────────────────────────┘

   PDB 文件
      │
      ▼
┌─────────────────────────────────────────────────────┐
│           ProteinMPNN Ensemble (9 个模型)            │
│                                                      │
│  Model 1 (vanilla v_48_002) ──→ h_V [1, L, 128]     │
│  Model 2 (vanilla v_48_010) ──→ h_V [1, L, 128]     │
│  Model 3 (vanilla v_48_020) ──→ h_V [1, L, 128]     │
│  Model 4 (vanilla v_48_030) ──→ h_V [1, L, 128]     │
│  Model 5 (soluble v_48_010) ──→ h_V [1, L, 128]     │
│  Model 6 (soluble v_48_020) ──→ h_V [1, L, 128]     │
│  Model 7 (CA-only v_48_002) ──→ h_V [1, L, 128]     │
│  Model 8 (CA-only v_48_010) ──→ h_V [1, L, 128]     │
│  Model 9 (CA-only v_48_020) ──→ h_V [1, L, 128]     │
│                                                      │
│  torch.cat(dim=-1) ─────────→ [1, L, 1152]          │
│  squeeze(0) ────────────────→ [L, 1152]  (CPU)      │
└─────────────────────────────────────────────────────┘
      │  [L, 1152]
      │  pad/truncate → [1, 512, 1152]
      ▼
┌─────────────────────────────────────────────────────┐
│       ProteinStructureSequenceAdapter                │
│                                                      │
│  protein_vector [1, 512, 1152]                       │
│  question_hidden_state [1, 4096]  ←──────────┐      │
│          │                                    │      │
│  linear_proj(1152→4096)                       │      │
│  + sinusoidal PE                              │      │
│  → x_pos [1, 512, 4096]                       │      │
│                                               │      │
│  learnable_queries [256, 4096]                │      │
│  + question_proj(h_state) ────────────────────┘      │
│  + strided PE                                        │
│  → queries_pos [1, 256, 4096]                        │
│                                                      │
│  MultiheadAttention(Q=queries, K=V=x_pos)            │
│  → attn_output [1, 256, 4096]                        │
│                                                      │
│  output_proj(4096→4096)                              │
│  → protein_prefix [1, 256, 4096]                     │
└─────────────────────────────────────────────────────┘
      │  [1, 256, 4096]
      ▼
┌─────────────────────────────────────────────────────┐
│       LLaMA-3-8B-Instruct + LoRA                     │
│                                                      │
│  embed_tokens(question) → [1, T, 4096]              │
│                                                      │
│  cat([protein_prefix, text_embed], dim=1)            │
│  → [1, 256+T, 4096]                                 │
│                                                      │
│  32× Transformer Layers                              │
│  (LoRA on q_proj, v_proj in all 32 layers)           │
│                                                      │
│  model.generate() → token ids → decode               │
│  → answer string                                     │
└─────────────────────────────────────────────────────┘
```

### 3.2 三个模块的职责分工

| 模块 | 职责 | 可训练参数 |
|------|------|---------|
| ProteinMPNN × 9 | 提取蛋白质结构特征 | 冻结（预训练权重） |
| Adapter | 把 1152 维特征翻译成 LLM 可理解的 256 个 token | 全部可训练 |
| LLaMA-3 + LoRA | 基于蛋白 prefix + 问题生成回答 | 只有 LoRA 层（q_proj, v_proj）可训练 |

---

## 4. 文件结构：你在看哪几类文件

```
prot2chat/
├── demo.py                          # 推理入口 + Flask Web 服务器（366 行）
│                                    # 重点：initialize_models(), generate_answer()
├── preprocess.py                    # PDB → MPNN embedding（375 行）
│                                    # 重点：get_mpnn_emb(), process_mpnn_embedding_fn()
├── adapt_train_v.py                 # 训练脚本（436 行）
│                                    # 重点：MultiModalDataset, training loop
│
├── ProteinMPNN/
│   ├── protein_mpnn_utils.py        # MPNN 全部实现（~1230 行）
│   │   重点类：ProteinMPNN, ProteinFeatures, CA_ProteinFeatures
│   │           EncLayer, DecLayer, PositionWiseFeedForward
│   ├── protein_mpnn_utilsmodify.py  # 实验性变体（未使用，可忽略）
│   ├── vanilla_model_weights/       # v_48_002.pt, v_48_010.pt, v_48_020.pt, v_48_030.pt
│   ├── soluble_model_weights/       # v_48_010.pt, v_48_020.pt（溶解性训练数据）
│   └── ca_model_weights/            # v_48_002.pt, v_48_010.pt, v_48_020.pt（仅 CA 原子）
│
├── base_model/                      # LLaMA-3-8B-Instruct
│   ├── config.json                  # 模型超参数
│   ├── tokenizer*.json              # 分词器
│   └── model-000[1-9]-of-00009.safetensors  # 9 个权重分片，总计 ~16GB
│
├── lora_wight/                      # 注意：typo，应为 lora_weight
│   └── lora_weights_1_400000.pth/
│       ├── adapter_config.json      # LoRA 超参数
│       └── adapter_model.safetensors  # LoRA 权重 (~22MB)
│
├── adapter_weight/                  # Cross-attention adapter 检查点
│   └── *.pth                        # 包含 adapter 参数 + optimizer state (~1.3GB)
│
├── QA_data/
│   └── test.json                    # 5383 条 QA 数据
│
└── pdbs/                            # 4 个样本 PDB 文件（用于测试）
    └── O58276.pdb                   # 321 残基，2658 条 ATOM 记录
```

### 4.1 建议阅读顺序

```
阶段 1（理解数据格式）：
  QA_data/test.json → pdbs/O58276.pdb

阶段 2（理解特征提取）：
  ProteinMPNN/protein_mpnn_utils.py（先看 ProteinFeatures, 再看 EncLayer）
  preprocess.py（看 load_structure, extract_coords, process_mpnn_embedding_fn）

阶段 3（理解 Adapter）：
  adapt_train_v.py 中的 ProteinStructureSequenceAdapter 类定义

阶段 4（理解训练）：
  adapt_train_v.py 中的 MultiModalDataset 和主训练循环

阶段 5（理解推理）：
  demo.py 中的 initialize_models() 和 generate_answer()
```

---

## 5. PDB 文件详解：从原子坐标到残基序列

### 5.1 preprocess.py 的数据加载流程

```python
# preprocess.py 主要调用链（简化版）

def get_mpnn_emb(file_name):
    # 公开 API，返回 [L, 1152] CPU tensor
    return process_mpnn_embedding_fn(file_name)

def process_mpnn_embedding_fn(file_name):
    # Step 1: 读取 PDB 文件
    structure = load_structure(file_name)      # biotite AtomArray 对象

    # Step 2: 提取坐标和序列
    coords, seq = extract_coords_from_structure(structure)
    # coords: [L, 4, 3]  (L残基 × 4骨架原子 × xyz坐标)
    # seq: string, 长度 L，如 "MKVAVLGAAGG..."

    # Step 3-9: 在 9 个 ProteinMPNN 模型上分别前向传播
    # 每个模型返回 h_V: [1, L, 128]
    # 拼接后返回: [L, 1152]
```

### 5.2 load_structure() 详解

```python
def load_structure(fpath, chain=None):
    # 使用 biotite 库加载 PDB
    parser = PDBFile.read(fpath)
    structure = parser.get_structure()

    # 关键步骤：只保留骨架原子 N, CA, C, O
    backbone_atoms = ["N", "CA", "C", "O"]
    mask = np.isin(structure.atom_name, backbone_atoms)
    structure = structure[mask]

    # 断言只有单链！
    all_chains = biotite.structure.get_chains(structure)
    assert len(all_chains) == 1, "Only single-chain proteins supported!"

    return structure
```

**重要限制：** Prot2Chat 只支持单链蛋白质。如果 PDB 有多链（如抗体的轻链+重链），会直接报错。

### 5.3 extract_coords_from_structure() 详解

```python
def extract_coords_from_structure(structure):
    # 返回 (coords, seq)
    # coords: np.array [L, 4, 3]
    # seq: str, 长度 L

    # 使用 biotite 提取序列（one-letter code）
    seq = ''.join([biotite.structure.info.one_letter_code(r)
                   for r in biotite.structure.get_residues(structure)])

    # 逐残基提取 N, CA, C, O 坐标
    coords = get_atom_coords_residuewise(
        ["N", "CA", "C", "O"], structure
    )
    # 返回 coords [L, 4, 3], seq (string)
    return coords, seq
```

### 5.4 坐标矩阵的含义

对于 O58276.pdb（321 个残基）：

```
coords.shape = [321, 4, 3]

coords[0]  = 第 1 个残基（MET）的 4 个骨架原子坐标
coords[0][0] = N 原子的 [x, y, z]
coords[0][1] = CA 原子的 [x, y, z]  ← 最重要，CA-only 模型只用这个
coords[0][2] = C 原子的 [x, y, z]
coords[0][3] = O 原子的 [x, y, z]
```

---

## 6. preprocess.py 详解：PDB → 1152 维向量

### 6.1 process_mpnn_embedding_fn 的完整流程

在 preprocess.py 中，有 9 个 ProteinMPNN 模型在**模块导入时**就已经加载完毕（模块级代码，不在函数里）：

```python
# preprocess.py 顶层（模块级，import 时执行）
model_vanilla_1 = ProteinMPNN(...)  # v_48_002
model_vanilla_2 = ProteinMPNN(...)  # v_48_010
model_vanilla_3 = ProteinMPNN(...)  # v_48_020
model_vanilla_4 = ProteinMPNN(...)  # v_48_030
model_soluble_1 = ProteinMPNN(...)  # soluble v_48_010
model_soluble_2 = ProteinMPNN(...)  # soluble v_48_020
model_ca_1      = ProteinMPNN(...)  # CA-only v_48_002
model_ca_2      = ProteinMPNN(...)  # CA-only v_48_010
model_ca_3      = ProteinMPNN(...)  # CA-only v_48_020
```

**这意味着什么？** 只要你在任何地方写 `import preprocess`，9 个模型就会立即被加载到内存（或 GPU）。这会带来一个坑（见第 30 节的已知问题）。

### 6.2 每个模型的前向传播

对于每个模型，process_mpnn_embedding_fn 做以下操作：

```python
# 准备输入（以全骨架模型为例）
X = torch.tensor(coords).unsqueeze(0)  # [1, L, 4, 3]
S = torch.tensor(seq_one_hot).unsqueeze(0)  # [1, L]  (整数编码)

# 重要：添加随机噪声！没有固定随机种子！
randn = torch.randn(chain_M.shape)  # 随机噪声

# 前向传播
log_probs, h_V = model(X, S, mask, chain_M, randn, chain_encoding_all)
# log_probs: [L, 21]  (21 个氨基酸的对数概率，主要供序列设计用)
# h_V: [1, L, 128]    (节点隐状态，这才是我们要的特征)
```

注意：**随机噪声没有固定种子**，每次调用结果略有不同（非确定性）。

### 6.3 9 个 h_V 的拼接

```python
all_h_V = []
for model in [model_vanilla_1, ..., model_ca_3]:
    _, h_V = model(...)  # [1, L, 128]
    all_h_V.append(h_V)

# 沿最后一维拼接
combined = torch.cat(all_h_V, dim=-1)  # [1, L, 9*128] = [1, L, 1152]
combined = combined.squeeze(0).cpu()   # [L, 1152]

return combined  # 这就是 get_mpnn_emb() 的返回值
```

---

## 7. ProteinMPNN 架构深度解析

### 7.1 什么是 ProteinMPNN？

ProteinMPNN（Protein Message Passing Neural Network）是 2022 年 David Baker 实验室发表的蛋白质序列设计模型。

**原始用途：** 给定蛋白质骨架结构，设计合适的氨基酸序列（逆折叠问题）。

**Prot2Chat 的用途：** 不用它的序列设计功能，只用它的**编码器**产生的节点隐状态 `h_V`，作为蛋白质的结构特征表示。

类比：就像用 ResNet 做图像分类时，取最后一层 pooling 之前的特征图，用于其他任务。

### 7.2 ProteinMPNN 的超参数（全部 9 个模型相同）

```python
ProteinMPNN(
    num_letters=21,        # 氨基酸词表大小（20种+未知）
    node_features=128,     # 节点隐状态维度
    edge_features=128,     # 边隐状态维度
    hidden_dim=128,        # 隐藏层维度（等于 node/edge_features）
    num_encoder_layers=3,  # 编码器层数
    num_decoder_layers=3,  # 解码器层数
    k_neighbors=48,        # 每个残基的 K 最近邻
    augment_eps=0.0        # 推理时不加噪（噪声在调用时手动加）
)
```

### 7.3 ProteinMPNN 的图结构

ProteinMPNN 把蛋白质建模为**k-NN 图**：

```
    残基 i
   /  |  \
  /   |   \
j1   j2 ... jK    ← 空间上最近的 K=48 个邻居残基
```

- **节点** = 残基（amino acid residue）
- **边** = 两个空间上相邻的残基之间的连接
- **消息传递** = 每个残基收集来自 K 个邻居的信息，更新自己的表示

这和序列模型（Transformer, RNN）的根本区别在于：**图的连接基于三维空间距离，不是序列顺序**。

### 7.4 ProteinMPNN 前向传播概览

```
输入：
  X: 坐标 [B, L, 4, 3]    (B=batch, L=残基数, 4骨架原子, xyz)
  S: 序列 [B, L]           (整数，0-20)

Step 1: ProteinFeatures(X) 构建边特征
        → h_V_init [B, L, 128]  (节点初始特征，来自序列嵌入 W_s(S))
        → h_E_init [B, L, K, 128]  (边初始特征，来自几何特征)

Step 2: 3 × EncLayer（编码器）
        → 更新后的 h_V [B, L, 128]
        → 更新后的 h_E [B, L, K, 128]

Step 3: 3 × DecLayer（解码器，自回归）
        → 最终 h_V [B, L, 128]

输出：
  log_probs [L, 21]   (序列设计用)
  h_V [B, L, 128]     (我们真正需要的，结构特征)
```

### 7.5 全骨架模型 vs CA-only 模型的差异

| 特性 | 全骨架模型（vanilla/soluble）| CA-only 模型 |
|------|---------------------------|------------|
| 使用的坐标 | N + CA + C + O（全骨架）| 只用 CA |
| 特征类 | ProteinFeatures | CA_ProteinFeatures |
| 节点初始特征 | h_V = W_s(S)（序列嵌入）| h_V = zeros（纯结构）|
| 边特征维度 | 416 → 128 | ~167 → 128 |
| 方向信息 | 25 组 RBF（含交叉对）| 9 组 RBF + 7 维方向 |

**CA-only 模型的意义：** 它不看序列，只看 CA 原子的空间排布，提供纯粹的"形状信息"，与全骨架模型互补。

---

## 8. ProteinFeatures：边特征的计算（416 维）

这是 ProteinMPNN 中最数学密集的部分，但概念其实很直观。

### 8.1 直觉：为什么用 RBF 核？

**问题：** 如何把两个原子之间的距离（一个标量，比如 8.3 Å）变成一个向量表示？

**答：** 使用径向基函数（Radial Basis Function, RBF）

RBF 就像一排"距离传感器"，每个传感器对特定距离最敏感：

```
传感器 1: 对 2 Å 最敏感，偏离就衰减
传感器 2: 对 4 Å 最敏感，偏离就衰减
传感器 3: 对 6 Å 最敏感，偏离就衰减
...
传感器 16: 对 22 Å 最敏感，偏离就衰减

RBF 输出 = [sensor1(d), sensor2(d), ..., sensor16(d)]  ← 16维向量
```

数学形式：
```
RBF_k(d) = exp(-((d - mu_k) / sigma)^2)

其中 mu_k 是第 k 个 bin 的中心，sigma 是带宽
```

### 8.2 25 组 RBF 的来源

ProteinFeatures 考虑了 **5 种骨架原子** 之间的 **所有两两组合**：

```
原子类型：N, CA, C, O, CB（虚拟β碳，甘氨酸用CA代替）

所有两两对（包括自对）= 5×5 = 25 种距离
  (N-N, N-CA, N-C, N-O, N-CB,
   CA-N, CA-CA, CA-C, CA-O, CA-CB,
   C-N, C-CA, C-C, C-O, C-CB,
   O-N, O-CA, O-C, O-O, O-CB,
   CB-N, CB-CA, CB-C, CB-O, CB-CB)

每组 RBF: 16 个 bin
总边特征维度: 25 × 16 = 400 维
```

### 8.3 位置编码（16 维）

除了距离信息，还要告诉模型两个残基在序列中的相对位置：

```python
# 位置编码（简化）
d_i_j = residue_j_index - residue_i_index  # 整数，如 +3, -5, +48

# 用 sin/cos 的位置编码映射到 16 维向量
pe = positional_embeddings(d_i_j)  # [16 维]
```

### 8.4 完整边特征维度

```
全骨架模型的边特征：
  25 组 RBF × 16 bins = 400 维
  + 位置编码              = 16 维
  总计                   = 416 维

Linear(416, 128) + LayerNorm → h_E [B, L, K, 128]  （K=48）
```

### 8.5 CA-only 模型（CA_ProteinFeatures）

```
CA-only 模型的边特征：
  9 组 RBF × 16 bins = 144 维
  + 7 维方向特征         （CA-CA 单位向量等）
  + 位置编码            = 16 维
  总计                 ≈ 167 维

Linear(167, 128) + LayerNorm → h_E [B, L, K, 128]
```

CA-only 模型的节点初始特征是全零向量（因为没有序列信息）：

```python
h_V = torch.zeros(batch_size, L, hidden_dim)  # [B, L, 128]
```

---

## 9. EncLayer：消息传递的细节

### 9.1 EncLayer 做什么

EncLayer 是编码器的核心计算单元，每次调用都会：
1. 让每个节点（残基）**收集来自 K=48 个邻居的消息**，更新自己的节点特征 h_V
2. 同时**更新边特征** h_E

这种同时更新节点和边的操作，使得模型可以捕捉高阶的几何关系。

### 9.2 EncLayer 的完整计算（逐步追踪）

以一个简化的单残基为例，设 hidden_dim=128, K=48：

```
输入：
  h_V: [B, L, 128]      当前节点特征
  h_E: [B, L, K, 128]   当前边特征
  E_idx: [B, L, K]      每个节点的 K 个邻居索引

Step 1: gather_nodes(h_V, E_idx)
  → h_V_neighbors: [B, L, K, 128]
  含义：把每个节点的 K 个邻居的节点特征聚合过来

Step 2: 构建消息输入（节点更新）
  h_EV = cat([h_V_neighbors, h_E], dim=-1)  → [B, L, K, 256]
  注意：节点自身特征 h_V[i] 需要 expand，与每条边的信息拼接

Step 3: 3-linear GELU MLP（节点更新）
  MLP_V: Linear(256+128, 128) → GELU → Linear(128, 128) → GELU → Linear(128, 128)
  即 W1(dim_in→hidden), W2(hidden→hidden), W3(hidden→hidden_out)
  消息 m_V = mean(MLP_V(h_EV)) over K 个邻居  → [B, L, 128]

  具体实现（来自源码 W1/W2/W3 命名）：
  gate = sigmoid(W1(h_EV))
  value = W3(GELU(W2(h_EV)))
  message = gate * value    # 门控 MLP
  h_V_update = mean(message, dim=-2)  # [B, L, 128]

Step 4: PositionWiseFeedForward（节点）
  h_V_new = LayerNorm(h_V + h_V_update)  # 残差连接 + LayerNorm
  h_V_new = LayerNorm(h_V_new + FFN(h_V_new))  # FFN + 残差 + LayerNorm
  FFN: Linear(128, 512) → GELU → Linear(512, 128)  （4x expansion）

Step 5: 3-linear GELU MLP（边更新，独立的 W11/W12/W13）
  重新聚合：h_V_j_new = gather_nodes(h_V_new, E_idx)  → [B, L, K, 128]
  边输入 = cat([h_V[i], h_V_j_new, h_E], dim=-1)   → [B, L, K, 128*3]
  gate_E = sigmoid(W11(edge_input))
  value_E = W13(GELU(W12(edge_input)))
  h_E_update = gate_E * value_E  → [B, L, K, 128]

Step 6: PositionWiseFeedForward（边）
  h_E_new = LayerNorm(h_E + h_E_update)
  h_E_new = LayerNorm(h_E_new + FFN(h_E_new))

输出：
  h_V: [B, L, 128]
  h_E: [B, L, K, 128]
```

### 9.3 scale=30 是什么

在节点更新的 MLP 中，消息求和（或均值）之后要除以 scale=30：

```python
h_message = scatter_mean(messages) / 30.0
```

这是一个经验性的归一化系数，防止 K=48 个邻居的消息相加导致数值过大。类似于 Attention 中除以 sqrt(d_k)。

### 9.4 gather_edges 和 gather_nodes

这是 ProteinMPNN 里反复出现的工具函数：

```python
def gather_nodes(nodes, neighbor_idx):
    # nodes: [B, L, dim]
    # neighbor_idx: [B, L, K]
    # 返回: [B, L, K, dim]  （每个节点的 K 个邻居的特征）
    flat_idx = neighbor_idx.view(B, L*K)
    neighbors = nodes.gather(1, flat_idx.unsqueeze(-1).expand(-1,-1,dim))
    return neighbors.view(B, L, K, dim)

def gather_edges(edges, neighbor_idx):
    # edges: [B, L, L, dim]  （完整邻接矩阵）
    # neighbor_idx: [B, L, K]
    # 返回: [B, L, K, dim]  （只保留 K 个邻居的边）
```

---

## 10. DecLayer：自回归解码器层

### 10.1 DecLayer vs EncLayer

| 特性 | EncLayer | DecLayer |
|------|---------|---------|
| 更新对象 | 节点 + 边 | 只更新节点 |
| MLP 数量 | 2 套（节点 + 边）| 1 套 |
| LayerNorm 数量 | 3 个 | 2 个 |
| 自回归掩码 | 无 | 有（只能看到"已生成"的残基）|

### 10.2 自回归掩码

在序列设计任务中，解码是逐残基进行的：

```
位置 0：已知
位置 1：已知
位置 2：正在预测  ← 不能看后面
位置 3：未知（被掩码）
...
```

掩码通过 `chain_mask` 参数控制。但在 Prot2Chat 的**特征提取**用途中，所有位置都是"已知"的，掩码主要是形式上的。

### 10.3 ProteinMPNN 整体前向传播的输出

```python
def forward(self, X, S, mask, chain_M, randn, chain_encoding_all):
    # ... encoder layers ...
    # ... decoder layers ...

    # 最终输出
    logits = self.W_out(h_V)   # [B, L, 21]  softmax → 序列概率
    log_probs = F.log_softmax(logits, dim=-1)  # [L, 21]

    return log_probs, h_V  # h_V: [B, L, 128]
```

Prot2Chat 只使用 `h_V`，忽略 `log_probs`。

---

## 11. 9 模型 Ensemble：为什么是 9 个，1152 从哪来

### 11.1 9 个模型的详细列表

```
模型编号  类型      权重文件        训练数据特点
-------  -------  ----------     ----------------
1        vanilla  v_48_002.pt    标准训练集，较小 noise
2        vanilla  v_48_010.pt    标准训练集，中等 noise
3        vanilla  v_48_020.pt    标准训练集，较大 noise
4        vanilla  v_48_030.pt    标准训练集，最大 noise
5        soluble  v_48_010.pt    可溶性蛋白子集
6        soluble  v_48_020.pt    可溶性蛋白子集
7        CA-only  v_48_002.pt    纯 CA 坐标，无序列信息
8        CA-only  v_48_010.pt    纯 CA 坐标，无序列信息
9        CA-only  v_48_020.pt    纯 CA 坐标，无序列信息
```

权重文件名中的 `002/010/020/030` 对应不同的噪声增强强度（0.02 Å, 0.10 Å, 0.20 Å, 0.30 Å）。

### 11.2 1152 维的由来

```
9 个模型 × 每个模型 128 维节点特征 = 9 × 128 = 1152 维

具体操作：
  model_1_h_V: [1, L, 128]
  model_2_h_V: [1, L, 128]
  ...
  model_9_h_V: [1, L, 128]

  torch.cat([h_V_1, h_V_2, ..., h_V_9], dim=-1)
  → [1, L, 1152]

  .squeeze(0).cpu()
  → [L, 1152]
```

### 11.3 为什么用 ensemble 而不是单个更大的模型？

**答：** 不同的模型捕捉蛋白质的不同"视角"：

1. **不同噪声强度**：v_48_002 在精确坐标上训练，v_48_030 在加了更多噪声的坐标上训练，对实验误差的鲁棒性不同
2. **可溶性 vs 全蛋白**：soluble 模型更擅长捕捉可溶性蛋白的特性
3. **全骨架 vs CA-only**：全骨架包含更多几何信息，CA-only 提供纯形状信息

类比：就像用红绿蓝三个滤镜各拍一张照片，叠加在一起比单张更完整。

### 11.4 为什么是 128 × 9 = 1152 而不是 mean？

如果取 mean，9 个视角的独特信息会被平均掉（可能互相抵消）。拼接（concatenation）保留了每个模型的完整输出，让下游的 Adapter 自己学习如何利用这 9 个维度块。

---

## 12. Adapter 存在的理由：为什么不直接把蛋白 embedding 拼到文本后面

### 12.1 朴素方案的问题

最简单的方案是：直接把 [L, 1152] 的蛋白特征，经过一个线性层映射到 4096 维，然后拼到文本 token 的 embedding 之前。

这样做有三个问题：

1. **长度问题**：L 最大 512（截断后），拼接后序列长度是 512+T，很长，计算代价大
2. **维度对齐问题**：需要把每个位置的 1152 维映射到 4096 维，但 512 个位置的意义完全依赖蛋白质的长度，对 LLM 来说没有固定的语义
3. **问题无关性**：无论问的是"功能"还是"定位"，蛋白质的哪些残基最重要是不同的

### 12.2 Adapter 的核心思路：压缩到固定长度 + 问题感知

Adapter 做了两件事：
1. **固定长度压缩**：把可变长的 [L, 1152] 压缩成固定 [256, 4096]，即 256 个"蛋白质摘要 token"
2. **问题感知**：通过 question_proj，让查询向量（learnable_queries）在问不同问题时"关注"蛋白质的不同部分

类比：Adapter 就像一个懂得"按问题检索"的摘要员——问"功能"时关注活性位点，问"定位"时关注信号肽序列。

---

## 13. DynamicPositionalEncoding：正弦位置编码的数学

### 13.1 什么是位置编码？

Transformer 的自注意力本身不知道"第一个 token" vs "第 100 个 token"的区别（它是排列不变的）。位置编码给每个位置添加一个独特的"位置信号"。

### 13.2 正弦位置编码公式

```
对于位置 pos（0-indexed），维度索引 i（0 ~ d_model/2 - 1）：

PE[pos, 2i]   = sin(pos / 10000^(2i / d_model))
PE[pos, 2i+1] = cos(pos / 10000^(2i / d_model))
```

直觉：不同频率的正弦波组合，确保每个位置有唯一的"指纹"：
- 低维度（小 i）：变化快，区分相邻位置
- 高维度（大 i）：变化慢，区分远距离位置

### 13.3 代码实现

```python
class DynamicPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        # 计算 PE 矩阵
        pe = torch.zeros(max_len, d_model)          # [512, 4096]
        position = torch.arange(0, max_len).float()  # [512]
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * -(math.log(10000.0) / d_model)
        )  # [2048]  (d_model/2 个频率)

        pe[:, 0::2] = torch.sin(position.unsqueeze(1) * div_term)
        pe[:, 1::2] = torch.cos(position.unsqueeze(1) * div_term)

        pe = pe.unsqueeze(0)  # [1, 512, 4096]
        self.register_buffer('pe', pe)  # 注册为 buffer，不参与梯度

    def forward(self, x):
        # x: [B, L, d_model]
        # 加上位置编码（广播）
        return x + self.pe[:, :x.size(1), :]
```

### 13.4 Adapter 中的 PE 使用方式

```python
# 蛋白质特征的 PE：直接用 pe[0, 0:512, :]
x = x + self.pe[:, :512, :]

# query 的 PE：用 strided PE pe[0, 0:512:2, :]（每隔一个）
# 这样 256 个 query 的 PE 来自 PE[0], PE[2], PE[4], ..., PE[510]
# 在 512 个蛋白质位置中"均匀采样"
queries = queries + self.pe[:, 0:512:2, :]   # [1, 256, 4096]
```

这个 stride=2 的位置编码设计，让 query 的位置信号均匀分布在蛋白质的全长范围内。

---

## 14. ProteinStructureSequenceAdapter 完整前向传播（含每步 shape）

这是整个系统中最关键的模块。我们逐步追踪一条数据的每一步变换。

### 14.1 输入

```
protein_vector:           [B=1, max_len=512, 1152]
h_state (question):       [B=1, 4096]
```

### 14.2 完整 10 步前向传播

```
======================================================
Step 1: linear_proj（维度提升）
======================================================
  输入:  [1, 512, 1152]
  操作:  Linear(1152, 4096)
  输出:  [1, 512, 4096]
  含义:  把 MPNN 的 1152 维特征映射到 LLM 的隐藏维度 4096

======================================================
Step 2: layer_norm1（归一化）
======================================================
  输入:  [1, 512, 4096]
  操作:  LayerNorm(4096)
  输出:  [1, 512, 4096]
  含义:  稳定训练，防止特征尺度差异

======================================================
Step 3: 加上正弦位置编码
======================================================
  PE:   [1, 512, 4096]  (DynamicPositionalEncoding 的 buffer)
  操作:  x = x + PE
  输出:  x_pos_encoded: [1, 512, 4096]
  含义:  让每个蛋白质"位置"（残基）有区分度

======================================================
Step 4: learnable_queries（可学习的查询）
======================================================
  queries:  Parameter [256, 4096]  (随机初始化，通过训练学习)
  操作:  queries.unsqueeze(0).expand(B, -1, -1)
  输出:  [1, 256, 4096]
  含义:  256 个可学习的"问题"，会通过 cross-attention 查询蛋白质

======================================================
Step 5: question_proj（问题感知）
======================================================
  h_state:  [1, 4096]
  操作:  question_proj = Linear(4096, 4096)
         h_state_proj = question_proj(h_state)  → [1, 4096]

  训练时（modifyProteinStructureSequenceAdapter）：
    queries += h_state_proj.unsqueeze(1)  # [1, 1, 4096] 广播 → [1, 256, 4096]

  推理时（ProteinStructureSequenceAdapter）：
    queries += h_state_proj  # [1, 4096] 直接广播 → [1, 256, 4096]

  注意：这两种写法在 unsqueeze(1) 是否存在上有差异，但最终效果相同（广播结果一样）

  含义:  把问题的语义"注入"到所有 256 个 query 中
         → 问不同问题时，query 的初始值不同
         → cross-attention 的"注意力焦点"不同

======================================================
Step 6: layer_norm2
======================================================
  操作:  LayerNorm(4096)
  输出:  [1, 256, 4096]

======================================================
Step 7: 加上 strided 位置编码
======================================================
  PE strided: pe[0, 0:512:2, :] → [1, 256, 4096]
  操作:  queries = queries + PE_strided
  输出:  queries_pos_encoded: [1, 256, 4096]

======================================================
Step 8: cross_attention（核心操作！）
======================================================
  操作:  MultiheadAttention(embed_dim=4096, num_heads=16, batch_first=True)

  Q = queries_pos_encoded:   [1, 256, 4096]
  K = V = x_pos_encoded:     [1, 512, 4096]

  内部计算：
    每个 head 的维度 = 4096 / 16 = 256
    Q_proj: [1, 256, 256]  (per head)
    K_proj: [1, 512, 256]  (per head)
    V_proj: [1, 512, 256]  (per head)

    Attention(Q, K, V) = softmax(QK^T / sqrt(256)) * V
    QK^T: [1, 256, 512]   ← 256 个 query 分别对 512 个蛋白质位置打分
    softmax: [1, 256, 512] ← 每个 query 的"注意力权重"
    * V: [1, 256, 256]     ← 加权聚合

    拼接 16 个 head: [1, 256, 4096]

  输出: attn_output: [1, 256, 4096]

  含义：
    每个 query（共 256 个）都在问：
    "我关注的是哪些残基？把这些残基的信息聚合给我。"
    由于 queries 包含了问题信息（step 5），不同问题的 query
    会关注不同的残基 → 问题感知的蛋白质摘要

======================================================
Step 9: layer_norm3 + 残差连接
======================================================
  输出: [1, 256, 4096]

======================================================
Step 10: output_proj
======================================================
  操作:  Linear(4096, 4096)
  输出:  [1, 256, 4096]

======================================================
最终输出：256 个"蛋白质前缀 token"
  shape: [1, 256, 4096]
  含义：256 个固定长度的 token，编码了与当前问题相关的蛋白质信息
        这些 token 的维度与 LLaMA 的 token embedding 维度相同（4096）
======================================================
```

### 14.3 Adapter 的可学习参数

```
名称                    维度                  参数量
-----------------      ----------------      ----------
linear_proj.weight      [4096, 1152]          4,718,592
linear_proj.bias        [4096]                4,096
learnable_queries       [256, 4096]           1,048,576
question_proj.weight    [4096, 4096]          16,777,216
question_proj.bias      [4096]                4,096
output_proj.weight      [4096, 4096]          16,777,216
output_proj.bias        [4096]                4,096
cross_attention params  ~4×4096×4096×4=268M   很多
LayerNorm × 3          3×4096×2              24,576

总计约：~300MB
```

---

## 15. question_proj 让 Adapter "知道"在问什么

### 15.1 问题感知的动机

假设没有 question_proj：

```
learnable_queries [256, 4096]：固定的，与问题无关
→ cross-attention 每次都用相同的 256 个 query 查询蛋白质
→ 无论问"功能"还是"定位"，提取的蛋白质信息都一样
→ 问题对蛋白质信息提取没有任何引导作用
```

有了 question_proj：

```
问题 Q1: "What is the molecular function?"
  h_state_Q1 = LLaMA最后一层对"Q1"的表示 [1, 4096]
  queries_Q1 = base_queries + question_proj(h_state_Q1)  [1, 256, 4096]
  → cross-attention 的 query 偏向"功能相关"的残基
  → 提取活性位点附近的特征

问题 Q2: "Where is this protein located?"
  h_state_Q2 = LLaMA最后一层对"Q2"的表示 [1, 4096]
  queries_Q2 = base_queries + question_proj(h_state_Q2)  [1, 256, 4096]
  → cross-attention 的 query 偏向"定位信号"相关的残基
  → 提取 N 端信号肽附近的特征
```

### 15.2 h_state 的含义

h_state 是 LLaMA-3 对问题文本（`"Human: {question}
Assistant: "`）前向传播后，**最后一层（第 32 层）的最后一个 token 的隐状态**。

```python
outputs = model(input_ids, output_hidden_states=True)
h_state = outputs.hidden_states[-1][:, -1, :]  # [1, 4096]
```

- `hidden_states[-1]`：第 32 层（最后一层）的隐状态，shape [1, T, 4096]
- `[:, -1, :]`：取最后一个 token（`":"` 的位置）的隐状态

这个向量"压缩"了整个问题的语义（通过 32 层 Transformer 的处理），是 LLaMA 在"看完问题、准备回答"时的内部状态。

---

## 16. Cross-Attention 为什么比 Mean Pooling 更好

### 16.1 Mean Pooling 的缺陷

```python
# 朴素方案：对所有残基取平均
protein_vec = h_V.mean(dim=1)  # [B, 1, 4096]  （只有 1 个 token）
```

问题：
1. **信息损失**：所有残基的信息被平均到一个向量，局部结构信息消失
2. **问题无关**：不管问什么，提取的特征都一样
3. **长度信息丢失**：100 残基和 500 残基的蛋白质，mean pooling 后一样大

### 16.2 Cross-Attention 的优势

```python
# Cross-Attention 方案
# Q: [B, 256, 4096]  ← 由问题初始化的 256 个 query
# K=V: [B, 512, 4096]  ← 所有残基的特征

attn_output = cross_attention(Q, K, V)
# 每个 query 自适应地"选择"关注哪些残基
# 输出 256 个各有侧重的"蛋白质摘要"
```

1. **256 个 token**：比 1 个 token 保留了更多信息
2. **可选择性**：每个 query 通过注意力权重选择最相关的残基
3. **问题感知**：不同问题 → 不同 query 初值 → 关注不同残基

### 16.3 可视化对比

```
Mean Pooling:
  残基1 [4096] ─┐
  残基2 [4096] ─┤─→ mean → [4096]  (1个token，全部信息均摊)
  ...           ─┤
  残基L [4096] ─┘

Cross-Attention (简化为 2 个 query):
  Q1 [4096]: 问题"功能"相关 ─→ 高权重: 残基25, 47, 89 ─→ output1 [4096]
  Q2 [4096]: 问题"折叠"相关 ─→ 高权重: 残基1-20(N端) ─→ output2 [4096]
```

---

## 17. LLaMA-3-8B-Instruct 架构详解

### 17.1 LLaMA-3 的超参数（来自 base_model/config.json）

```json
{
  "architectures": ["LlamaForCausalLM"],
  "hidden_size": 4096,
  "num_hidden_layers": 32,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "intermediate_size": 14336,
  "max_position_embeddings": 8192,
  "rope_theta": 500000.0,
  "vocab_size": 128256,
  "torch_dtype": "bfloat16"
}
```

### 17.2 标准 Transformer vs LLaMA-3 的差异

LLaMA-3 在标准 GPT-2 风格 Transformer 基础上有三个主要改动：

| 特性 | 标准 GPT-2 | LLaMA-3 |
|------|-----------|---------|
| 归一化 | LayerNorm | RMSNorm（更高效）|
| 位置编码 | 固定 sin/cos PE | RoPE（旋转位置编码）|
| Attention | MHA（标准多头）| GQA（分组查询注意力）|
| FFN 激活 | GELU | SwiGLU (SiLU gate) |
| FFN 结构 | 2 个线性 + 激活 | 3 个线性（门控）|

### 17.3 FFN 结构（SwiGLU）

```python
# 标准 FFN:
x = Linear(4096, 16384)(x)
x = GELU(x)
x = Linear(16384, 4096)(x)

# LLaMA-3 的 SwiGLU FFN:
# intermediate_size = 14336 ≈ 3.5 × 4096
gate = Linear(4096, 14336)(x)   # 门控
up   = Linear(4096, 14336)(x)   # 值
x    = SiLU(gate) * up          # 门控乘法
x    = Linear(14336, 4096)(x)   # 投影回去

# 参数量比较（3层 vs 2层，但 intermediate_size 更小）
# 14336 vs 16384，减少约 12% 参数，但非线性更丰富
```

### 17.4 RMSNorm

LLaMA-3 用 RMSNorm 替代 LayerNorm：

```python
# LayerNorm: 计算均值和方差
x_norm = (x - mean(x)) / sqrt(var(x) + eps) * gamma + beta

# RMSNorm: 只计算 RMS（均方根），更快
rms = sqrt(mean(x^2) + eps)
x_norm = x / rms * gamma  # 没有 beta
```

RMSNorm 省去了均值计算，在长序列上有约 15% 的速度提升。

### 17.5 权重分片

LLaMA-3-8B 的权重太大（~16GB），分成 9 个 safetensors 文件：

```
model-00001-of-00009.safetensors  (~1.8GB each)
model-00002-of-00009.safetensors
...
model-00009-of-00009.safetensors
```

加载时 HuggingFace 会自动合并。

---

## 18. GQA（Grouped Query Attention）是什么，为什么要用它

### 18.1 标准 MHA 的问题

```
LLaMA-3-8B 参数：
  hidden_size = 4096
  num_heads = 32
  head_dim = 128

标准 MHA（Multi-Head Attention）：
  Q 头数 = 32
  K 头数 = 32
  V 头数 = 32

KV Cache 大小（推理时）：
  每层 = 2（K+V）× 32 heads × 128 dim = 8192 个 float
  32 层 = 262,144 个 float
  对于 8192 个 token = 2,147,483,648 个 float（~8GB fp32）

→ KV Cache 是推理内存的主要瓶颈
```

### 18.2 GQA 的解决方案

```
GQA（Grouped Query Attention）：
  Q 头数 = 32（不变）
  K 头数 = 8（减少 4 倍！）
  V 头数 = 8

分组规则：4 个 Q 头共享 1 个 K/V 头

KV Cache 大小（GQA）：
  每层 = 2 × 8 heads × 128 dim = 2048 个 float
  减少到 MHA 的 1/4 = 原来 ~2GB 变成 ~0.5GB

Q: head0, head1, head2, head3  → 共享 KV head 0
Q: head4, head5, head6, head7  → 共享 KV head 1
...
Q: head28, head29, head30, head31 → 共享 KV head 7
```

### 18.3 GQA 的计算

```python
# GQA forward pass（简化版）
B, T, C = x.shape

# Q: 32 heads
q = q_proj(x).view(B, T, 32, 128).transpose(1, 2)  # [B, 32, T, 128]

# K, V: 8 heads
k = k_proj(x).view(B, T, 8, 128).transpose(1, 2)   # [B, 8, T, 128]
v = v_proj(x).view(B, T, 8, 128).transpose(1, 2)   # [B, 8, T, 128]

# 复制 K, V 使每组 4 个 Q 都能看到对应的 K/V
k = k.repeat_interleave(4, dim=1)   # [B, 32, T, 128]
v = v.repeat_interleave(4, dim=1)   # [B, 32, T, 128]

# 标准 attention
attn = (q @ k.transpose(-2, -1)) / sqrt(128)
attn = softmax(attn + causal_mask)
output = attn @ v  # [B, 32, T, 128]
output = output.transpose(1, 2).contiguous().view(B, T, 4096)
output = o_proj(output)
```

### 18.4 GQA 的 trade-off

| | MHA | GQA |
|--|-----|-----|
| 模型质量 | 最好 | 接近 MHA |
| KV Cache 大小 | 100% | 25% |
| 推理速度 | 慢 | 快（KV Cache 更小，带宽瓶颈更低）|

---

## 19. RoPE（旋转位置编码）简介

### 19.1 为什么需要位置编码

Transformer 的注意力是"位置不变"的——如果打乱序列顺序，注意力权重（忽略位置编码）完全不变。位置编码让模型知道 token 之间的相对位置。

### 19.2 RoPE 的核心思路

RoPE 不是在 embedding 上加位置信号，而是**旋转 Q 和 K**：

```
对于位置 m 的 Query 向量 q：
  旋转后的 q_m = R(m) × q

对于位置 n 的 Key 向量 k：
  旋转后的 k_n = R(n) × k

旋转后的内积：
  <q_m, k_n> = <R(m)q, R(n)k> = q^T R(n-m)^T k
             = q^T R(m-n) k

含义：注意力得分只依赖相对位置 (m-n)，而不是绝对位置
```

RoPE 可以外推到训练时没见过的长度（LLaMA-3 设置 `rope_theta=500000` 就是为了更好的长序列外推）。

---

## 20. LoRA 数学原理：BA + alpha/r 缩放

### 20.1 全量微调的问题

LLaMA-3-8B 有 80 亿参数（~30GB fp32）。全量微调：
- 显存占用：模型参数 + 梯度 + 优化器状态 ≈ 4× 模型大小 = ~120GB
- 只有极少数机构能负担

### 20.2 LoRA 的核心数学

LoRA（Low-Rank Adaptation）的关键洞察：

**预训练模型的参数更新量 ΔW 是低秩的。**

```
原始权重矩阵 W ∈ R^(d_out × d_in)
微调后: W' = W + ΔW

LoRA 假设 ΔW ≈ B × A
  A ∈ R^(r × d_in)    r 远小于 d_in 和 d_out
  B ∈ R^(d_out × r)

所以 W' = W + B × A

初始化：
  A: 随机正态分布（kaiming uniform）
  B: 全零（确保训练开始时 ΔW = 0）
```

### 20.3 alpha/r 缩放

```
实际应用时，还有一个缩放因子：
W' = W + (alpha/r) × B × A

其中：
  alpha: LoRA alpha 超参数（Prot2Chat 中 = 16）
  r: LoRA rank（Prot2Chat 中 = 8）
  缩放因子 = alpha / r = 16 / 8 = 2.0

含义：
  这个缩放因子相当于调整 LoRA 更新的学习率
  当 alpha = r 时，缩放 = 1（标准设置）
  当 alpha > r 时，缩放 > 1（增强 LoRA 的影响）
  Prot2Chat 用 alpha=16, r=8，缩放=2，适度增强 LoRA 的影响
```

### 20.4 LoRA 的参数量对比

```
原始 q_proj 的参数量：
  LLaMA-3-8B: hidden_size = 4096
  q_proj: W ∈ R^(4096 × 4096) = 16,777,216 个参数

LoRA 的参数量（r=8）：
  A: R^(8 × 4096) = 32,768 个参数
  B: R^(4096 × 8) = 32,768 个参数
  总计: 65,536 = 0.39% 的原始参数

所有 32 层的 q_proj + v_proj LoRA 参数总量：
  32 layers × 2 projections × 65,536 ≈ 4,194,304
  约 4M 参数，~16MB（fp32）
```

实际 LoRA adapter 文件 ~22MB，包含偏置等少量额外参数。

---

## 21. Prot2Chat 的 LoRA 配置详解

### 21.1 adapter_config.json

```json
{
  "peft_type": "LORA",
  "r": 8,
  "lora_alpha": 16,
  "lora_dropout": 0.1,
  "target_modules": ["v_proj", "q_proj"],
  "bias": "none"
}
```

### 21.2 为什么只微调 q_proj 和 v_proj，不微调 k_proj 和 o_proj？

这是一个经验性选择，也是 LoRA 原始论文中的推荐配置之一：

- **q_proj（查询投影）**：决定"在找什么"，对任务适配最重要
- **v_proj（值投影）**：决定"提取什么信息"，对知识注入很重要
- **k_proj（键投影）**：与 q_proj 对称，微调一个通常就够了
- **o_proj（输出投影）**：相当于 FFN 的一部分，微调效果有限

不微调 MLP 层（gate_proj, up_proj, down_proj）是因为蛋白质相关知识主要存储在注意力机制中（通过 q/v 的适配就能访问）。

### 21.3 LoRA dropout = 0.1

在训练时，LoRA 的输出有 10% 的概率被随机置零（dropout）。这是防止过拟合的标准正则化手段。推理时 dropout 自动关闭。

### 21.4 LoRA 的存储位置

```
lora_wight/lora_weights_1_400000.pth/
  ├── adapter_config.json         ← LoRA 超参数配置
  └── adapter_model.safetensors   ← LoRA 的 A、B 矩阵权重（~22MB）

目录名 "lora_wight" 是一个 typo（应为 "lora_weight"），
文件名 "lora_weights_1_400000.pth" 中的 400000 表示训练步数。
```

---

## 22. 数据集格式与 MultiModalDataset

### 22.1 test.json 的格式

```json
[
  {
    "pdb": "O58276.pdb",
    "primaryAccession": "O58276",
    "conversations": [
      [
        "What is the molecular function of this protein?",
        "This protein functions as a hydrolase, specifically..."
      ],
      [
        "Where is this protein located in the cell?",
        "This protein is found in the cytoplasm..."
      ]
    ]
  },
  ...
]
```

总计 5383 条记录（蛋白质），每个蛋白质有多个 QA 对。

### 22.2 MultiModalDataset 的处理逻辑

```python
class MultiModalDataset(Dataset):
    def __init__(self, json_file, tokenizer, max_length=1024):
        # 展开所有 QA 对：
        # {pdb: "A.pdb", q: "...", a: "..."} × 总 QA 对数
        self.data = self._load_and_flatten(json_file)

    def __getitem__(self, idx):
        item = self.data[idx]
        pdb_path = item['pdb']
        question = item['q']
        answer = item['a']

        # ============================================
        # 构建两个文本
        # ============================================

        # 文本 1：只有问题（用于获取 h_state）
        q_text = f"Human: {question}\nAssistant: "

        # 文本 2：完整 QA（用于计算 loss）
        full_text = f"Human: {question}\nAssistant: {answer}<|end_of_text|>\n"

        # ============================================
        # 分词
        # ============================================
        # 问题部分
        q_tokens = tokenizer(
            q_text,
            max_length=max_length,
            truncation=True,
            return_tensors="pt"
        )
        p_input_ids = q_tokens['input_ids']        # [1, T_q]
        p_attention_mask = q_tokens['attention_mask']  # [1, T_q]

        # 完整 QA
        full_tokens = tokenizer(
            full_text,
            max_length=max_length,
            truncation=True,
            padding='max_length',
            return_tensors="pt"
        )
        input_ids = full_tokens['input_ids']           # [1, 1024]
        attention_mask = full_tokens['attention_mask'] # [1, 1024]

        # ============================================
        # target_mask：只在回答 token 上计算 loss
        # ============================================
        # 问题长度
        q_len = p_input_ids.shape[1]
        # 答案长度 = 总长度 - 问题长度
        a_len = input_ids.shape[1] - q_len

        target_mask = torch.zeros_like(input_ids)
        # 只有回答部分（排除最后一个 EOS token）设为 1
        target_mask[:, q_len : q_len + a_len - 1] = 1

        return {
            'pdb_path': pdb_path,
            'p_input_ids': p_input_ids,
            'p_attention_mask': p_attention_mask,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'target_mask': target_mask
        }
```

### 22.3 为什么要分 p_input_ids 和 input_ids？

- `p_input_ids`（只含问题）：用于从 LLaMA 提取 h_state（问题的语义表示）
  - 这一步只做 forward pass，不计算 loss
  - h_state = last layer, last token hidden state

- `input_ids`（完整 QA）：用于训练 LLaMA 生成回答
  - labels 中，问题部分设为 -100（ignore），只训练回答部分

---

## 23. 训练步骤完整追踪（含每步 shape 和 loss 计算）

### 23.1 完整训练步骤

假设 batch_size=1，蛋白质有 321 个残基，问题 T_q=50 个 token，完整 QA T=200 个 token。

```
=====================================
Step 1: 获取问题的隐状态 h_state
=====================================
  输入: p_input_ids [1, T_q=50]
  
  操作（冻结的 LLaMA forward pass）：
    outputs = llama(p_input_ids, output_hidden_states=True)
    # outputs.hidden_states: tuple of (33 tensors)
    # hidden_states[0]: [1, 50, 4096]  (embedding层输出)
    # hidden_states[1]: [1, 50, 4096]  (第1层输出)
    # ...
    # hidden_states[32]: [1, 50, 4096] (第32层输出)
    
    h_state = outputs.hidden_states[-1][:, -1, :]
    # [-1]: 第32层
    # [:, -1, :]: 最后一个token（":" 后面的位置）
    # 形状: [1, 4096]

注意：这里的 LLaMA 是冻结的，只做前向传播，不计算梯度。

=====================================
Step 2: 加载蛋白质 MPNN embedding
=====================================
  操作:
    mpnn_emb = preprocess.get_mpnn_emb(pdb_path)   # [321, 1152]
    mpnn_emb = mpnn_emb.unsqueeze(0)                # [1, 321, 1152]

  Pad/Truncate 到 max_len=512:
    if L < 512:
        # 在序列末尾补零
        pad = torch.zeros(1, 512-L, 1152)
        mpnn_emb = torch.cat([mpnn_emb, pad], dim=1)  # [1, 512, 1152]
    else:
        mpnn_emb = mpnn_emb[:, :512, :]  # 截断

  最终: batch_mpnn [1, 512, 1152]

=====================================
Step 3: Adapter 前向传播（AMP fp16）
=====================================
  with torch.cuda.amp.autocast(dtype=torch.float16):
    adapter_outputs = adapter(batch_mpnn, h_state)
    # [1, 512, 1152] + [1, 4096] → [1, 256, 4096]

=====================================
Step 4: 文本 embedding
=====================================
  inputs_embeds = llama.model.embed_tokens(input_ids)
  # input_ids: [1, 1024]
  # inputs_embeds: [1, 1024, 4096]

=====================================
Step 5: 拼接蛋白质前缀 + 文本
=====================================
  combined_embeds = torch.cat([adapter_outputs, inputs_embeds], dim=1)
  # adapter_outputs: [1, 256, 4096]
  # inputs_embeds:   [1, 1024, 4096]
  # combined:        [1, 1280, 4096]

  # 注意力掩码也要扩展
  protein_attn_mask = torch.ones(1, 256)  # 蛋白质前缀全部可见
  combined_attn = torch.cat([protein_attn_mask, attention_mask], dim=1)
  # combined_attn: [1, 1280]

=====================================
Step 6: 构建 labels
=====================================
  labels = torch.where(
      target_mask == 1,     # 只在回答 token 位置
      input_ids,            # 用真实 token id
      torch.tensor(-100)    # 其他位置用 -100（loss 中被忽略）
  )
  # labels: [1, 1024]  (大部分是 -100)

=====================================
Step 7: LLaMA 前向传播（计算 logits）
=====================================
  with torch.cuda.amp.autocast(dtype=torch.float16):
    outputs = llama(
        inputs_embeds=combined_embeds,  # [1, 1280, 4096]
        attention_mask=combined_attn,    # [1, 1280]
    )
    logits = outputs.logits  # [1, 1280, 128256]

=====================================
Step 8: 切掉蛋白质前缀的 logits
=====================================
  # 蛋白质前缀占了前 256 个位置，对应的 logit 没有 label
  text_logits = logits[:, 256:, :]  # [1, 1024, 128256]

=====================================
Step 9: 移位（next-token prediction）
=====================================
  # 标准 CLM（Causal Language Modeling）的移位操作：
  # logit[t] 预测的是 token[t+1]
  shift_logits = text_logits[:, :-1, :].contiguous()  # [1, 1023, 128256]
  shift_labels = labels[:, 1:].contiguous()            # [1, 1023]

=====================================
Step 10: 计算 Cross-Entropy Loss
=====================================
  loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
  loss = loss_fn(
      shift_logits.view(-1, 128256),  # [1023, 128256]
      shift_labels.view(-1)           # [1023]
  )
  # 注意：-100 的位置（问题 token）在 loss 中被忽略
  # 只有回答 token 对 loss 有贡献

=====================================
Step 11: 反向传播（AMP）
=====================================
  scaler.scale(loss).backward()

=====================================
Step 12: 梯度累积（每 16 步更新一次）
=====================================
  if (step + 1) % 16 == 0:
      scaler.step(optimizer)
      scaler.update()
      optimizer.zero_grad()
```

### 23.2 梯度流动：哪些参数在更新？

```
frozen（不更新）：
  ProteinMPNN × 9                    全部冻结
  LLaMA-3 的所有非 LoRA 参数         冻结（W_q, W_k, W_v, W_o, FFN 等原始权重）

trainable（参与梯度更新）：
  ProteinStructureSequenceAdapter    全部参数（~300MB）
  LLaMA-3 LoRA A 矩阵 × 64          32层 × q_proj + v_proj
  LLaMA-3 LoRA B 矩阵 × 64          32层 × q_proj + v_proj
```

---

## 24. 优化器、AMP 混合精度和梯度累积

### 24.1 优化器设置

```python
optimizer = torch.optim.Adam(
    list(adapter.parameters()) + list(llama.parameters()),
    lr=0.0001
)
# 注意：llama.parameters() 包含 LoRA 参数（因为 requires_grad=True）
# 但冻结的参数（requires_grad=False）不包含在 Adam 的参数组里
```

### 24.2 AMP 混合精度

```python
scaler = torch.cuda.amp.GradScaler()

# 前向传播用 fp16
with torch.cuda.amp.autocast(dtype=torch.float16):
    adapter_outputs = adapter(batch_mpnn, h_state)
    logits = llama(inputs_embeds=combined)

# 反向传播：scaler 把梯度从 fp16 还原成 fp32，再更新
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

**为什么用 AMP？**
- fp16 矩阵乘法是 fp32 的 2-4 倍快（A100/H100 有专用 fp16 硬件）
- 内存减半（fp32 → fp16）
- GradScaler 防止 fp16 梯度下溢（乘以一个大数，再缩小回来）

### 24.3 梯度累积（gradient accumulation = 16）

```python
# 每 16 个样本才做一次参数更新
# 相当于 effective_batch_size = 1 × 16 = 16

for step, batch in enumerate(dataloader):
    loss = forward_pass(batch)
    scaler.scale(loss).backward()  # 每步都反向传播

    if (step + 1) % 16 == 0:      # 每 16 步才更新参数
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
```

**为什么需要梯度累积？**
- 实际 batch_size=1（每次只处理 1 个 PDB）
- 因为蛋白质 embedding 需要逐个调用 preprocess（慢），无法真正 batch
- 梯度累积模拟了大 batch 的效果，稳定训练

### 24.4 注意：config 声明 bfloat16 但加载时是 float32

```python
# config.json 中：
# "torch_dtype": "bfloat16"

# 但 demo.py 中：
model = AutoModelForCausalLM.from_pretrained(
    "base_model/",
    # 没有指定 torch_dtype
    # 默认加载为 float32！
)
# 后果：~30GB VRAM/RAM（fp32）而不是 ~16GB（bf16）
```

如果显存有限，可以手动指定：
```python
model = AutoModelForCausalLM.from_pretrained(
    "base_model/",
    torch_dtype=torch.bfloat16  # 或 torch.float16
)
```

---

## 25. Checkpoint 策略

### 25.1 检查点保存时机

```python
# 每 10,000 步：
if step % 10000 == 0:
    # 保存 Adapter
    torch.save({
        'adapter_state_dict': adapter.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'step': step,
        'epoch': epoch
    }, f"adapter_weight/adapter_{step}.pth")

    # 保存 LoRA（通过 PEFT 的标准接口）
    model.save_pretrained(f"lora_wight/lora_weights_{epoch}_{step}.pth")

    # 记录 loss
    with open("trainloss.txt", "a") as f:
        f.write(f"step={step}, loss={loss:.4f}\n")
```

### 25.2 每 20,000 步验证

```python
if step % 20000 == 0:
    # 在验证集上评估（最多 5000 个样本）
    val_loss = validate(model, adapter, val_loader, max_batches=5000)
    with open("valid.txt", "a") as f:
        f.write(f"step={step}, val_loss={val_loss:.4f}\n")
```

### 25.3 随 repo 提供的检查点

```
Step 400,000, Epoch 1 的检查点（训练集第 1 轮第 400,000 步）：

lora_wight/lora_weights_1_400000.pth/   ← LoRA 权重 (~22MB)
adapter_weight/                          ← Adapter 权重 + optimizer state (~1.3GB，含 optimizer state)

注意：1.3GB 包含了 Adam optimizer 的一阶矩和二阶矩（每个参数存 2 个副本），
     纯模型参数约 300-400MB。
```

---

## 26. demo.py 6 步推理完整追踪

### 26.1 initialize_models() 初始化

```python
def initialize_models():
    global model, tokenizer, adapter

    # Step 1: 加载 LLaMA-3-8B-Instruct
    tokenizer = AutoTokenizer.from_pretrained("base_model/")
    model = AutoModelForCausalLM.from_pretrained("base_model/")
    # 注意：加载为 float32（~30GB）

    # Step 2: 应用 LoRA
    model = PeftModel.from_pretrained(
        model,
        "lora_wight/lora_weights_1_400000.pth/"
    )
    # PEFT 自动读取 adapter_config.json，把 LoRA A/B 注入到
    # model 的第 1-32 层的 q_proj 和 v_proj 中

    # Step 3: 加载 Adapter
    adapter = ProteinStructureSequenceAdapter(...)
    ckpt = torch.load("adapter_weight/xxx.pth")
    adapter.load_state_dict(ckpt['adapter_state_dict'])
    adapter.eval()

    # Step 4: 设置模型为推理模式
    model.eval()
    # (LoRA dropout 在 eval() 后自动关闭)
```

### 26.2 generate_answer(pdb_path, question) 完整 6 步

```python
def generate_answer(pdb_path, question):

    # ====================================================
    # Step 1: PDB → protein_vector
    # ====================================================
    protein_emb = preprocess.get_mpnn_emb(pdb_path)   # [L, 1152]
    protein_emb = protein_emb.unsqueeze(0)             # [1, L, 1152]

    # Pad 或 Truncate 到 max_len=512
    L = protein_emb.shape[1]
    if L < 512:
        pad = torch.zeros(1, 512 - L, 1152)
        protein_emb = torch.cat([protein_emb, pad], dim=1)
    else:
        protein_emb = protein_emb[:, :512, :]

    protein_vector = protein_emb.to(device)  # [1, 512, 1152]

    # ====================================================
    # Step 2: question → question_hidden_state (h_state)
    # ====================================================
    # 格式化 prompt
    q_text = f"Human: {question}\nAssistant: "

    # 分词
    inputs = tokenizer(q_text, return_tensors="pt")
    input_ids = inputs['input_ids'].to(device)  # [1, T_q]

    # LLaMA 前向传播（不计算梯度）
    with torch.no_grad():
        outputs = model(input_ids, output_hidden_states=True)

    # 提取最后一层、最后一个 token 的隐状态
    h_state = outputs.hidden_states[-1][:, -1, :]  # [1, 4096]

    # ====================================================
    # Step 3: Adapter 前向传播
    # ====================================================
    with torch.no_grad():
        protein_prefix = adapter(protein_vector, h_state)
        # protein_vector: [1, 512, 1152]
        # h_state:        [1, 4096]
        # → protein_prefix: [1, 256, 4096]

    # ====================================================
    # Step 4: 文本 embedding
    # ====================================================
    text_embeds = model.model.embed_tokens(input_ids)  # [1, T_q, 4096]

    # ====================================================
    # Step 5: 拼接 + 生成
    # ====================================================
    combined = torch.cat([protein_prefix, text_embeds], dim=1)
    # [1, 256 + T_q, 4096]

    # 生成
    with torch.no_grad():
        output_ids = model.generate(
            inputs_embeds=combined,
            max_new_tokens=128,
            # 使用 greedy 或 sampling
        )
    # output_ids: [1, 256 + T_q + 128]  (输入 + 生成的 token)

    # ====================================================
    # Step 6: 后处理
    # ====================================================
    # 解码生成的 token ids
    output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # 提取 "Assistant:" 之后的部分
    if "Assistant:" in output_text:
        answer = output_text.split("Assistant:")[-1].strip()
    else:
        answer = output_text.strip()

    return answer
```

### 26.3 shape 总结图

```
PDB 文件
    │
    ▼
[L, 1152] → unsqueeze+pad → [1, 512, 1152]
                                    │
                                    │ protein_vector
                                    ▼
                            ┌───────────────────┐
question                    │                   │
    │                       │     Adapter       │
    ▼                       │                   │
[1, T_q] → LLaMA embed      │  cross-attention  │
         → [1, T_q, 4096]   │                   │
              │             └───────────────────┘
              │                        │
question text │             [1, 256, 4096] protein_prefix
              │                        │
              └─────────cat────────────┘
                          │
                  [1, 256+T_q, 4096]
                          │
                    LLaMA generate
                          │
                    token ids → decode
                          │
                       answer string
```

---

## 27. Flask Web 服务器

### 27.1 路由结构

```python
# demo.py 中的 Flask 路由

@app.route('/')
def index():
    # 返回 HTML 页面

@app.route('/upload_and_predict', methods=['POST'])
def upload_and_predict():
    # 接收上传的 PDB 文件 + 问题
    pdb_file = request.files['pdb']
    question = request.form.get('question')

    # 保存 PDB 文件
    filename = pdb_file.filename          # ← 安全风险！未验证文件名！
    pdb_path = os.path.join('temp/', filename)
    pdb_file.save(pdb_path)

    # 调用推理
    answer = generate_answer(pdb_path, question)
    return jsonify({'answer': answer})
```

### 27.2 安全警告

`temp/` 目录保存上传文件时使用了用户提供的文件名（`pdb_file.filename`），没有进行路径清洗（sanitization）。这意味着攻击者可以上传文件名如 `../../etc/passwd` 来写入任意位置（路径遍历攻击）。

**修复方法：**
```python
from werkzeug.utils import secure_filename
filename = secure_filename(pdb_file.filename)
```

这是代码中的一个已知安全问题（见第 30 节）。

---

## 28. 张量形状速查表

这是整个 Prot2Chat 系统中所有关键张量的形状汇总。每次读代码感到迷茫时，回来查这张表。

### 28.1 ProteinMPNN 相关

```
符号说明：
  B = batch size（训练/推理时通常为 1）
  L = 残基数（对于 O58276.pdb，L=321）
  K = K 最近邻数 = 48
  h = hidden_dim = 128
  E = edge_features（全骨架 416，CA-only ~167）

张量名                          形状                    含义
--------------                 -------                 -------
coords（原始坐标）               [B, L, 4, 3]            L个残基 × 4骨架原子 × xyz
S（序列整数编码）                 [B, L]                  每个残基的氨基酸编号（0-20）
h_V_init（节点初始特征）          [B, L, 128]             来自序列嵌入 W_s(S)
h_E_init（边初始特征）           [B, L, 48, 128]         经 Linear(416,128) 的边特征
E_idx（邻居索引）                [B, L, 48]              每个节点的48个邻居的索引
h_V（编码器输出，每个模型）        [1, L, 128]             ProteinMPNN 每个模型的节点特征
9个h_V拼接后                   [1, L, 1152]            = [1, L, 9×128]
get_mpnn_emb() 返回             [L, 1152]               CPU tensor，压缩后
pad/truncate 后                 [1, 512, 1152]          max_len=512
```

### 28.2 Adapter 相关

```
张量名                          形状                    含义
--------------                 -------                 -------
protein_vector（输入）           [1, 512, 1152]          Adapter 的蛋白质输入
h_state（问题隐状态输入）          [1, 4096]               LLaMA最后层最后token的隐状态
Step 1 linear_proj 输出         [1, 512, 4096]          维度提升
DynamicPositionalEncoding PE   [1, 512, 4096]          正弦位置编码 buffer
x_pos_encoded                  [1, 512, 4096]          加上 PE 后的蛋白质特征
learnable_queries（参数）        [256, 4096]             可学习查询向量
queries (expanded)             [1, 256, 4096]          batch 维度扩展后
question_proj 输出              [1, 4096]               问题投影
queries + question_proj        [1, 256, 4096]          问题感知的 queries
queries_pos_encoded            [1, 256, 4096]          加上 strided PE 后
Attention Q                    [1, 256, 4096]          跨注意力的 Query
Attention K                    [1, 512, 4096]          跨注意力的 Key（=蛋白质特征）
Attention V                    [1, 512, 4096]          跨注意力的 Value（=蛋白质特征）
QK^T 注意力权重                 [1, 16, 256, 512]       16个head × 256查询 × 512蛋白位置
attn_output                    [1, 256, 4096]          跨注意力输出
protein_prefix（最终输出）        [1, 256, 4096]          256个蛋白质前缀token
```

### 28.3 LLaMA + 训练 相关

```
张量名                          形状                    含义
--------------                 -------                 -------
input_ids（完整QA）              [1, 1024]               文本 token id（max_length=1024）
attention_mask                  [1, 1024]               1=有效，0=padding
p_input_ids（仅问题）            [1, T_q]                问题的 token id（T_q可变）
target_mask                    [1, 1024]               1=回答部分，0=问题/padding
inputs_embeds                  [1, 1024, 4096]         文本的 embedding
combined_embeds                [1, 1280, 4096]         protein_prefix + inputs_embeds
combined_attn_mask             [1, 1280]               拼接后的注意力掩码
logits                         [1, 1280, 128256]       LLaMA 输出 logits（全词表）
text_logits（切掉蛋白前缀）        [1, 1024, 128256]       只保留文本位置的 logits
shift_logits                   [1, 1023, 128256]       移位后的 logits（预测下一个）
shift_labels                   [1, 1023]               移位后的 labels（-100忽略）
loss                           scalar                  CrossEntropy 标量

LoRA A 矩阵（每层每个投影）        [8, 4096]               r=8, in_features=4096
LoRA B 矩阵（每层每个投影）        [4096, 8]               out_features=4096, r=8
LoRA ΔW = B×A × (alpha/r)      [4096, 4096]            有效权重更新（等效大小）
```

### 28.4 维度拆解对照

```
关键维度数值一览：
  4096 = LLaMA-3-8B 的 hidden_size
  128  = ProteinMPNN 的 hidden_dim = head_dim（LLaMA）
  1152 = 9 × 128（9个MPNN模型的拼接）
  512  = Adapter 最大处理长度（蛋白质截断到512残基）
  256  = Adapter 输出的"蛋白质前缀 token"数量
  32   = LLaMA 的 num_attention_heads
  8    = LLaMA 的 num_key_value_heads（GQA）
  8    = LoRA rank r
  16   = LoRA alpha
  2.0  = LoRA 缩放因子 = alpha/r = 16/8
  128256 = LLaMA 词表大小
  14336 = LLaMA FFN intermediate_size（≈ 3.5 × 4096）
  8192 = LLaMA 最大位置编码长度
  48   = ProteinMPNN K 近邻数
  416  = 全骨架边特征维度（25×16 + 16）
```

---

## 29. 常见误区（初学者必读）

### 误区 1：以为 ProteinMPNN 是用来"生成序列"的

**错误理解：** Prot2Chat 用 ProteinMPNN 来预测蛋白质序列。

**正确理解：** Prot2Chat 不用 ProteinMPNN 生成任何序列。它只借用 ProteinMPNN 编码器产生的节点隐状态 `h_V`，作为蛋白质的几何特征表示。`log_probs`（序列设计的主要输出）在 Prot2Chat 中被直接丢弃。

ProteinMPNN 的真正作用：**训练好的编码器权重**包含了对蛋白质几何模式的深层理解，提取出的 `h_V` 是这种理解的浓缩。

### 误区 2：以为 1152 是某个模型的隐藏维度

**错误理解：** Prot2Chat 的蛋白质模型 hidden_dim = 1152。

**正确理解：** 1152 = 9 × 128。每个 ProteinMPNN 模型的 hidden_dim = 128，把 9 个模型的输出**拼接**（cat）得到 1152。不存在 hidden_dim=1152 的单一模型。

### 误区 3：以为 LLaMA 在"读" PDB 文件

**错误理解：** LLaMA 的输入包含了蛋白质序列或结构文本描述。

**正确理解：** LLaMA 的输入是 **embedding 级别的向量**，不是文本。256 个蛋白质前缀 token 是 Adapter 输出的连续向量，LLaMA 从来没有"看到"过任何氨基酸字母或坐标数字。这就是"多模态 prefix"的本质。

### 误区 4：以为 LoRA 修改了原始权重

**错误理解：** LoRA 训练后，原始 LLaMA 权重被修改了。

**正确理解：** 原始权重 W 不变。LoRA 只添加了一个低秩矩阵 ΔW = B×A×(alpha/r)，在推理时动态加到 W 上。如果想"去除" LoRA，只要把 B 或 A 重置为零即可，原始模型完全不受影响。

这就是为什么 LoRA 文件只有 ~22MB，而 LLaMA 原始权重是 ~16GB。

### 误区 5：以为 cross-attention 的 K/V 是文本

**错误理解：** Adapter 的 cross-attention 中，Query 是蛋白质，K/V 是文本。

**正确理解：** 完全相反。
```
Q = queries（由蛋白质问题初始化的可学习向量）
K = V = 蛋白质特征（x_pos_encoded，来自 ProteinMPNN）
```
Query 向量代表"我想知道什么"，K/V 是蛋白质的残基特征，Attention 的结果是"从蛋白质中提取的与问题相关的信息"。

### 误区 6：以为固定 256 个 prefix token 会丢失长蛋白质的信息

**疑问：** 一个 1000 个残基的蛋白质，pad/truncate 到 512，再压缩到 256 个 token，信息不会大量丢失吗？

**回答：** 确实是 trade-off，但：
1. 截断 512 是硬限制，超过 512 的残基完全丢失
2. 512 → 256 的压缩通过 cross-attention 实现，模型学会了如何选择性地保留关键信息
3. 256 个 token 远比单个 mean-pooling 向量信息丰富
4. 对于大多数功能注释任务，关键功能位点往往集中在少数残基上，256 个查询足够覆盖

### 误区 7：以为 h_state 是问题的 embedding

**误解：** h_state = tokenizer 输出的词嵌入（embedding 层）。

**正确：** h_state 是经过 **32 层 Transformer** 处理后，最后一层最后一个位置的隐状态。这已经包含了全局的语义理解，不只是词级别的特征。h_state 是 LLaMA 在"阅读完整个问题后，准备回答时"的内部状态表示。

### 误区 8：以为 target_mask 只是 padding mask

**误解：** target_mask 只是把 padding 位置设为 -100。

**正确：** target_mask 会把**问题部分和 padding 部分都设为 -100**，只有**回答部分**的 token 才参与 loss 计算。这确保模型只学习"如何回答"，而不是学习重复输入的问题。

---

## 30. 已知问题与代码 Bug

### 问题 1：9 个 MPNN 模型在 import 时加载（模块级代码）

**位置：** `preprocess.py` 顶层（模块全局代码）

**症状：** `import preprocess` 会立即在 CPU（或 GPU）上加载 9 个 ProteinMPNN 模型，占用大量内存。

**影响：** `demo.py` 里的 `--gpu` 参数只对 LLaMA 有效，preprocess 的 9 个模型总是在 CPU 上（或按顶层代码的默认设备）加载。无法通过命令行参数控制这 9 个模型的设备。

**修复方向：** 把模型加载移进函数里，或用 `functools.lru_cache` 懒加载。

### 问题 2：无随机种子 = 非确定性推理

**位置：** `preprocess.py` → `process_mpnn_embedding_fn()`

```python
randn = torch.randn(chain_M.shape)  # 没有固定 seed！
```

**症状：** 对同一个 PDB 文件，每次调用 `get_mpnn_emb()` 返回的 embedding 略有不同，导致每次推理的答案可能不完全一样。

**修复：** 在调用前固定种子：
```python
torch.manual_seed(42)
randn = torch.randn(chain_M.shape)
```

### 问题 3：adapt_train_v.py 缺少顶层 import

**位置：** `adapt_train_v.py` 开头

**症状：** 直接运行 `python adapt_train_v.py` 会因为缺少 import 语句而报错（如 `NameError: name 'nn' is not defined`）。

**修复：** 手动补充缺失的 import：
```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
```

### 问题 4：只支持单链蛋白质

**位置：** `preprocess.py` → `load_structure()`

```python
assert len(all_chains) == 1, "Only single-chain proteins supported!"
```

**影响：** 抗体（轻链+重链）、蛋白质复合物等多链蛋白质无法处理。对于只有单链的蛋白质（大多数酶）没有问题。

### 问题 5：超过 512 残基的蛋白质会被硬截断

**位置：** `demo.py` 和 `adapt_train_v.py` 中的 pad/truncate 逻辑

```python
if L > 512:
    protein_emb = protein_emb[:, :512, :]  # 直接切掉后面的残基！
```

**影响：** 对于 513+ 残基的蛋白质，后半段结构信息完全丢失。LLaMA-3 支持 8192 个 token，但 Adapter 的 max_len 限制为 512。

### 问题 6：config 声明 bfloat16，demo.py 加载为 float32

**位置：** `demo.py` → `initialize_models()`

```python
model = AutoModelForCausalLM.from_pretrained("base_model/")
# 没有指定 torch_dtype，默认 float32
```

**影响：** LLaMA-3-8B 的 float32 版本约占 30GB VRAM/RAM，需要高端 GPU（如 A100 80GB）才能运行。

**修复：**
```python
model = AutoModelForCausalLM.from_pretrained(
    "base_model/",
    torch_dtype=torch.bfloat16
)
# bfloat16 版本约 16GB
```

### 问题 7：训练与推理的 Adapter 实现不一致

**位置：**
- 训练（`adapt_train_v.py`）：`modifyProteinStructureSequenceAdapter`
- 推理（`demo.py`）：`ProteinStructureSequenceAdapter`

**差异点：**
```python
# 训练版（modifyProteinStructureSequenceAdapter）：
queries = queries + question_proj(h_state.unsqueeze(1))
# h_state: [B, 4096] → unsqueeze(1) → [B, 1, 4096] → 广播到 [B, 256, 4096]

# 推理版（ProteinStructureSequenceAdapter）：
queries = queries + question_proj(h_state)
# h_state: [B, 4096] → 直接广播到 [B, 256, 4096]
```

两种写法在 B=1 时数值相同（PyTorch 广播规则一致），但这种不一致会让读代码的人困惑。

### 问题 8：目录名 Typo

**位置：** `lora_wight/`（应为 `lora_weight/`）

这只是命名错误，不影响功能，但所有引用这个路径的代码都必须使用拼错的名字。

### 问题 9：Flask 路径遍历安全漏洞

**位置：** `demo.py` → `/upload_and_predict` 路由

```python
filename = pdb_file.filename  # 用户可控！
pdb_path = os.path.join('temp/', filename)  # 未经清洗！
pdb_file.save(pdb_path)  # 可能写入任意路径！
```

攻击示例：上传文件名为 `../../root/.ssh/authorized_keys` 的文件，就能覆盖 SSH 授权密钥。

**修复：** 使用 `werkzeug.utils.secure_filename()`。

---

## 31. 源码阅读顺序建议

### 31.1 第一轮：理解数据和任务（1-2 小时）

```
1. QA_data/test.json
   → 打开看几条数据，理解输入输出格式
   → 注意 conversations 是 [[q,a], [q,a], ...] 的列表

2. pdbs/O58276.pdb
   → 用文本编辑器打开，看 ATOM 记录
   → 数一数有多少行（2658行），对应多少残基（321个）
```

### 31.2 第二轮：理解预处理（2-3 小时）

```
3. preprocess.py：从上到下阅读
   重点关注：
   - 顶层的 9 个模型加载（理解为什么有 import 时的副作用）
   - load_structure() 和 extract_coords_from_structure()
   - process_mpnn_embedding_fn() 的拼接逻辑

4. ProteinMPNN/protein_mpnn_utils.py：选读
   必看：
   - ProteinFeatures.__init__() 和 forward()（理解边特征计算）
   - EncLayer.forward()（理解消息传递）
   可略过：
   - DecLayer（Prot2Chat 的 h_V 在 EncLayer 之后已经够用，DecLayer 是用于序列设计的）
```

### 31.3 第三轮：理解 Adapter（1-2 小时）

```
5. adapt_train_v.py 中的 Adapter 类定义
   重点：
   - __init__() 看清楚所有组件
   - forward() 逐行追踪 shape 变化
   - 对照本文档的"完整前向传播"一节
```

### 31.4 第四轮：理解训练（2-3 小时）

```
6. adapt_train_v.py 的 MultiModalDataset
   重点：
   - __getitem__() 看清楚 p_input_ids vs input_ids 的区别
   - target_mask 是怎么算的

7. adapt_train_v.py 的训练循环（main 函数）
   重点：
   - h_state 的提取
   - Adapter 调用
   - combine 和 label 的构建
   - loss 计算（shift + CrossEntropy）
   - scaler.scale().backward() 和梯度累积
```

### 31.5 第五轮：理解推理（1 小时）

```
8. demo.py 的 initialize_models()
9. demo.py 的 generate_answer()
   对照本文档的"6 步推理"一节，把每步的 shape 写下来
```

### 31.6 阅读时的调试建议

在关键位置添加 print：

```python
# 理解 shape 最好的方式：
print(f"h_V.shape = {h_V.shape}")  # 加在 ProteinMPNN forward() 后
print(f"combined.shape = {combined.shape}")  # 加在 cat 之后
print(f"loss = {loss.item():.4f}")  # 加在 loss 之后
```

---

## 32. 总结：Prot2Chat 方法论的价值与局限

### 32.1 这个方法最值得借鉴的部分

**1. Protein-LLM Bridging 的通用范式**

```
任何结构特征  →  Adapter（cross-attention + learnable queries）  →  LLM prefix
```

这个模式不只适用于 ProteinMPNN，可以替换为任何蛋白质编码器（ESM-2、GearNet、AlphaFold2 的 Evoformer 等）。

**2. 问题感知的特征提取**

question_proj 把问题的语义注入到 Adapter 的 query 中，是一个简单但有效的设计。与其说是"把蛋白质表示喂给 LLM"，不如说是"让 LLM 的问题引导蛋白质特征提取"。

**3. 9 模型 Ensemble 的低成本多样性**

不需要更复杂的架构，只需要把不同训练配置（噪声强度、训练数据子集、输入模态）的模型输出拼接，就能获得显著更丰富的特征表示。

**4. LoRA + Adapter 的参数效率**

总可训练参数 ≈ Adapter (~300MB) + LoRA (~22MB)，在冻结 LLaMA（~16GB）的情况下完成训练，显存友好。

### 32.2 局限性

**1. 单链限制**
只支持单链蛋白质，无法处理蛋白质复合物、抗体、多聚体。

**2. 512 残基截断**
长蛋白质（>512 残基）的后半段信息完全丢失。对于有超长功能域的蛋白质可能有问题。

**3. 非确定性**
随机噪声没有固定种子，每次推理结果略有不同。在需要可重复性的科学场景中是缺陷。

**4. 训练数据规模**
只有 5383 个蛋白质的 QA 数据（UniProt 的一个小子集），覆盖的功能注释类型有限。

**5. 高显存需求**
float32 加载需要约 30GB，限制了在普通 GPU 上的可用性。

### 32.3 如果你要在 COT enzyme design 中借鉴 Prot2Chat

**可以直接借鉴：**
- Adapter 的 cross-attention 架构（问题感知的蛋白质信息提取）
- 9 模型 ensemble 的特征提取思路（可以只用 vanilla 的 4 个，节省计算）
- 训练时的 target_mask 设计（只在答案部分计算 loss）
- AMP + 梯度累积的训练技巧

**需要修改的部分：**
- 如果你的蛋白质有多链（酶+底物的 complex），需要修改 preprocess.py
- 如果你关注催化机制，需要专注于活性位点的特征提取（可能需要 pocket-aware 的特征）
- 如果需要确定性结果，需要固定随机种子

**不建议直接复用的部分：**
- adapt_train_v.py（有 import 缺失问题，需要重写训练脚本）
- Flask 服务器（有安全问题，生产部署需要重写）

---

## 附录 A：完整架构参数总结

```
=====================================
ProteinMPNN（每个模型）
=====================================
hidden_dim:          128
num_encoder_layers:  3
num_decoder_layers:  3
k_neighbors:         48
全骨架边特征:         416 → Linear(416, 128) → 128
CA-only 边特征:       ~167 → Linear(167, 128) → 128
每个模型输出 h_V:     [B, L, 128]
9模型拼接:           [B, L, 1152]

=====================================
ProteinStructureSequenceAdapter
=====================================
input_protein_dim:   1152
max_protein_len:     512
hidden_dim:          4096（= LLaMA hidden_size）
num_queries:         256
num_heads:           16
PE:                  sinusoidal，max_len=512，d_model=4096
参数量:              ~300MB

=====================================
LLaMA-3-8B-Instruct
=====================================
hidden_size:         4096
num_hidden_layers:   32
num_attention_heads: 32（Q heads）
num_kv_heads:        8（K/V heads，GQA）
head_dim:            128
intermediate_size:   14336（SwiGLU FFN）
vocab_size:          128256
max_position_embeddings: 8192
rope_theta:          500000.0
normalization:       RMSNorm
总参数量:            ~8B（~30GB fp32，~16GB bf16）

=====================================
LoRA
=====================================
r (rank):            8
alpha:               16
scale:               alpha/r = 2.0
target_modules:      ["q_proj", "v_proj"]
dropout:             0.1
layers:              all 32 layers
A shape:             [8, 4096]（per projection）
B shape:             [4096, 8]（per projection）
total LoRA params:   ~4M（~22MB including overhead）

=====================================
训练超参数
=====================================
batch_size:          1
gradient_accumulation: 16
effective_batch:     16
optimizer:           Adam, lr=0.0001
precision:           fp16 AMP
epochs:              2
checkpoint:          每 10,000 步保存
validation:          每 20,000 步（最多 5000 batch）
```

## 附录 B：关键代码片段速查

### B.1 获取 MPNN embedding

```python
# preprocess.py
import preprocess

emb = preprocess.get_mpnn_emb("path/to/protein.pdb")
# 返回: [L, 1152]  CPU tensor
# 非确定性（每次调用可能略有不同）
```

### B.2 提取 LLaMA 的问题隐状态

```python
q_text = f"Human: {question}\nAssistant: "
inputs = tokenizer(q_text, return_tensors="pt")
with torch.no_grad():
    outputs = model(inputs['input_ids'], output_hidden_states=True)
h_state = outputs.hidden_states[-1][:, -1, :]  # [1, 4096]
```

### B.3 Adapter 调用

```python
# protein_vector: [1, 512, 1152]
# h_state: [1, 4096]
protein_prefix = adapter(protein_vector, h_state)  # [1, 256, 4096]
```

### B.4 拼接 + 生成

```python
text_embeds = model.model.embed_tokens(input_ids)  # [1, T, 4096]
combined = torch.cat([protein_prefix, text_embeds], dim=1)  # [1, 256+T, 4096]
output_ids = model.generate(inputs_embeds=combined, max_new_tokens=128)
```

### B.5 Loss 计算（训练）

```python
# logits: [B, 256+T, vocab]
text_logits = logits[:, 256:, :]          # [B, T, vocab]
shift_logits = text_logits[:, :-1, :]     # [B, T-1, vocab]
shift_labels = labels[:, 1:]              # [B, T-1]
loss = F.cross_entropy(
    shift_logits.reshape(-1, vocab_size),
    shift_labels.reshape(-1),
    ignore_index=-100
)
```

---

## 附录 C：调试 Checklist

如果你在运行 Prot2Chat 时遇到问题，按以下顺序检查：

```
□ 1. 检查 PDB 文件是否单链
   python3 -c "
   from biotite.structure.io.pdb import PDBFile
   import biotite.structure as struc
   f = PDBFile.read('your.pdb')
   s = f.get_structure()
   print(struc.get_chains(s))
   "

□ 2. 检查残基数量
   python3 -c "
   import preprocess
   emb = preprocess.get_mpnn_emb('your.pdb')
   print(f'L={emb.shape[0]}, emb.shape={emb.shape}')
   "

□ 3. 检查 Adapter 输出
   prefix = adapter(protein_vector, h_state)
   print(f'prefix.shape={prefix.shape}')  # 期望 [1, 256, 4096]

□ 4. 检查 combined 的形状
   print(f'combined.shape={combined.shape}')  # 期望 [1, 256+T, 4096]

□ 5. 如果 OOM（显存不足），尝试
   model = AutoModelForCausalLM.from_pretrained(
       "base_model/", torch_dtype=torch.bfloat16
   )

□ 6. 如果 loss=nan，检查
   - AMP 是否正确配置（GradScaler 初始 scale 太大）
   - 输入是否有 NaN（如 PDB 缺失坐标）
```

---

> **写在最后：** Prot2Chat 是一个很好的"蛋白质 + LLM"的入门案例。它的架构不是最先进的，代码有一些粗糙的地方，但其核心设计——**用预训练结构编码器 + 轻量 adapter 桥接蛋白质和语言**——代表了一类非常实用的多模态方法论。理解了 Prot2Chat，你就掌握了这类系统的基本构件，可以在此基础上构建更强大的蛋白质 AI 工具。
>
> 祝阅读顺利！

---

## 附录 D：完整推理实例逐步追踪（MIOX 双铁酶，真实尺寸）

> 本附录以 **真实蛋白质** 为例，从 PDB 文件到最终文本答案，逐步追踪每一个中间张量的**精确形状**和**实际数值**。
>
> **实例蛋白质**：MIOX（myo-inositol oxygenase）双铁酶 backbone scaffold，来自 `cot_example/step4.pdb`
> - 真实残基数：**L = 258**
> - 氨基酸序列：`FRNYTSGPLLDRVFTTYKLMHTHQTVDFVSRKRIQYGSFSYKKMTIMEAVGMLDDLVDESDPDVDFPNSFHAFQTAEGIRKAHPDKDWFHLVGLLHDLGKIMALWGEPQWAVVGDTFPVGCRPQASVVFCDSTFQDNPDLQDPRYSTELGMYQPHCGLENVLMSWGHDEYLYQMMKFNKFSLPSEAFYMIRFHSFYPWHTGGDYRQLCSQQDLDMLPWVQEFNKFDLYTKCPDLPDVESLRPYYQGLIDKYCPGTLSW`
>
> **提问**：`"What are the key catalytic residues in this MIOX diiron enzyme and how do they coordinate the iron center?"`

---

### D.1 输入准备

```
输入文件：cot_example/step4.pdb
提问文本："What are the key catalytic residues in this MIOX diiron enzyme and how do they coordinate the iron center?"
```

`step4.pdb` 的关键行示意（每个残基有 N、CA、C、O 四列原子记录）：

```
ATOM      1  N   PHE A   1       3.287  14.512  -2.141  1.00  0.00           N  
ATOM      2  CA  PHE A   1       2.001  13.891  -2.522  1.00  0.00           C  
ATOM      3  C   PHE A   1       1.078  14.803  -3.310  1.00  0.00           C  
ATOM      4  O   PHE A   1       1.421  15.982  -3.498  1.00  0.00           O  
ATOM      5  N   ARG A   2       ...
...（共 258 × 4 = 1032 行 ATOM 记录）
```

---

### D.2 Step 1：PDB → ProteinMPNN 九模型 Ensemble → [258, 1152]

#### D.2.1 PDB 解析（preprocess.py `load_coords`）

```python
# biotite 读取 PDB，提取每个残基的 N/CA/C/O 原子坐标
structure = load_structure("step4.pdb")
result = extract_coords_from_structure(structure)

result["coords"].shape  # (258, 4, 3)  ← 258 个残基 × 4 个骨架原子 × 3D 坐标 (Å)
result["seq"]           # "FRNYTSGPLLDRVFTTYKLM..."  (长度 258 的字符串)
```

对应的四个骨架原子的坐标（示意，第 1 个残基 PHE）：

```
N  坐标: (3.287, 14.512, -2.141)  ← α-amino 氮
CA 坐标: (2.001, 13.891, -2.522)  ← α-碳（手性中心）
C  坐标: (1.078, 14.803, -3.310)  ← 羰基碳
O  坐标: (1.421, 15.982, -3.498)  ← 羰基氧
```

所以 `coords` 的整体形状是 `(258, 4, 3)`：258 个残基，每个残基 4 个原子，每个原子 xyz 三坐标。

#### D.2.2 tied_featurize：构建 ProteinMPNN 输入特征

```python
# 内部转换为 ProteinMPNN 期望的格式
# 输入：coords (258, 4, 3), seq "FRNYT..."
# 输出（关键张量）：

X.shape             # (1, 258, 4, 3)   ← 原子坐标，加了 batch 维度
S.shape             # (1, 258)          ← 氨基酸类型（整数编码），(0=A, 17=Y, ...)
mask.shape          # (1, 258)          ← 残基 mask，全 1（无缺失残基）
residue_idx.shape   # (1, 258)          ← 残基编号 [1, 2, ..., 258]
chain_encoding.shape # (1, 258)         ← 链编码，全 0（单链）
randn_1.shape       # (1, 258)          ← 随机噪声（用于 dropout 等效果）

# CA-only 版本（model_7/8/9 使用）
X_caa.shape         # (1, 258, 1, 3)   ← 只保留 CA 原子
```

#### D.2.3 九模型分别前向传播

每个 ProteinMPNN 模型（hidden_dim=128，num_layers=3）独立对同一条蛋白质进行编码：

```python
# 6个全原子模型（使用 X: N/CA/C/O）
_, mpnn_emb11 = model_1(X, S, mask, chain_M, residue_idx, chain_enc, randn)
# shape: (1, 258, 128)

_, mpnn_emb12 = model_2(...)  # (1, 258, 128)   ← 不同噪声水平 v_48_010
_, mpnn_emb13 = model_3(...)  # (1, 258, 128)   ← v_48_020
_, mpnn_emb14 = model_4(...)  # (1, 258, 128)   ← v_48_030
_, mpnn_emb15 = model_5(...)  # (1, 258, 128)   ← 可溶蛋白 v_48_010
_, mpnn_emb16 = model_6(...)  # (1, 258, 128)   ← 可溶蛋白 v_48_020

# 3个 CA-only 模型（使用 X_caa: 只有 CA）
_, mpnn_emb17 = model_7(X_caa, ...)  # (1, 258, 128)   ← CA v_48_002
_, mpnn_emb18 = model_8(X_caa, ...)  # (1, 258, 128)   ← CA v_48_010
_, mpnn_emb19 = model_9(X_caa, ...)  # (1, 258, 128)   ← CA v_48_020
```

**内部细节（以 model_1 为例）**：ProteinMPNN 是图神经网络，K=48 近邻：
- Edge features：每条边 (i→j) 的特征维度 = 128（含距离、方向、二面角等）
- Node update：3 层 encoder，每层做消息传递
- 输出 `mpnn_emb`：decoder 中间层的每残基 128 维表示

#### D.2.4 拼接 Ensemble

```python
mpnn_emb1 = torch.cat([
    mpnn_emb11, mpnn_emb12, mpnn_emb13,
    mpnn_emb14, mpnn_emb15, mpnn_emb16,
    mpnn_emb17, mpnn_emb18, mpnn_emb19
], dim=-1)  # 在最后一维拼接

# 结果 shape：(1, 258, 128×9) = (1, 258, 1152)
# 然后 .view(-1, 1152) 移除 batch 维度，.cpu()
# 最终：(258, 1152)
```

`get_mpnn_emb("step4.pdb")` 的**最终输出**：

```
protein_emb.shape = (258, 1152)

# 示意：第 1 残基（PHE）的完整 1152 维 embedding（截断显示前 8 维）：
protein_emb[0] ≈ [-0.412, 0.837, -0.051, 1.293, -0.774, 0.381, -0.129, 0.956, ...]
#                 ← model_1 的 128 维 →    ← model_2 的 128 维 →    ...

# 示意：第 258 残基（TRP）的 embedding：
protein_emb[257] ≈ [0.224, -0.618, 1.047, -0.392, ...]

# 第 1~7 个残基（F-R-N-Y-T-S-G）的汇总（注意序列从 PHE 开始）：
# PHE (F): protein_emb[0]    - 芳香族残基
# ARG (R): protein_emb[1]    - 带正电荷
# ASN (N): protein_emb[2]    - 极性不带电
# TYR (Y): protein_emb[3]    - 酚羟基
# THR (T): protein_emb[4]    - 羟基
# SER (S): protein_emb[5]    - 短侧链羟基  
# GLY (G): protein_emb[6]    - 无侧链，最灵活
```

---

### D.3 Step 2：Pad 到 max_len=512 → [1, 512, 1152]

```python
protein_emb = protein_emb.unsqueeze(0)  # (258, 1152) → (1, 258, 1152)

# L=258 < max_len=512，需要 padding
padding_length = 512 - 258  # = 254
padding = torch.zeros((1, 254, 1152))   # 全零填充

protein_vector = torch.cat([protein_emb, padding], dim=1)
# (1, 258, 1152) + (1, 254, 1152) → (1, 512, 1152)

# protein_vector[0, 0:258, :]  ← 真实 MIOX 蛋白质的 1152 维特征
# protein_vector[0, 258:512, :] ← 全零（无语义，后续 cross-attention 会"注意到"它们很弱）
```

此时内存占用：
```
1 × 512 × 1152 × 4 bytes (float32) = 2,359,296 bytes ≈ 2.25 MB
```

---

### D.4 Step 3：问题文本 → question_hidden_state → [1, 4096]

```python
question = "What are the key catalytic residues in this MIOX diiron enzyme and how do they coordinate the iron center?"
q_text = f"Human: {question}\nAssistant: "
# q_text = "Human: What are the key catalytic residues in this MIOX diiron enzyme and how do they coordinate the iron center?\nAssistant: "
```

#### D.4.1 分词

```python
inputs = tokenizer(q_text, return_tensors="pt")
inputs.input_ids.shape  # (1, T_q)

# LLaMA-3 的 tokenizer 对这段文本的分词结果（实际 token 数）：
# "Human"→1, ":"→1, "▁What"→1, "▁are"→1, "▁the"→1, "▁key"→1, "▁cat"→1, "alytic"→1,
# "▁residues"→1, "▁in"→1, "▁this"→1, "▁MI"→1, "OX"→1, "▁di"→1, "iron"→1, "▁enzyme"→1,
# "▁and"→1, "▁how"→1, "▁do"→1, "▁they"→1, "▁coordinate"→1, "▁the"→1, "▁iron"→1,
# "▁center"→1, "?"→1, "\n"→1, "Assistant"→1, ":"→1, "▁"→1
# 合计：T_q ≈ 29 个 token

# input_ids 示意（LLaMA-3 词表大小 128,256）：
# input_ids[0] = [128000, 39452, 25, 3639, 527, 279, 1401, 37587, ...]
#                 ← BOS →  H-u-m-a-n-:  W-h-a-t  a-r-e   t-h-e    k-e-y
```

具体数值（仅供示意，实际 token ID 取决于 LLaMA-3 词表）：

```
token[0]  = 128000  ← <|begin_of_text|>（BOS token）
token[1]  = 39452   ← "Human"
token[2]  = 25      ← ":"
token[3]  = 3639    ← " What"
...
token[28] = 25      ← ":"（"Assistant:"的":"）

T_q = 29
input_ids.shape = (1, 29)
attention_mask.shape = (1, 29)  # 全 1（无 padding）
```

#### D.4.2 LLaMA 前向传播提取 h_state

```python
with torch.no_grad():
    outputs = model(input_ids, attention_mask=attention_mask, output_hidden_states=True)
    # outputs.hidden_states 是一个 tuple，包含 33 个张量：
    # hidden_states[0]:  (1, 29, 4096)  ← token embedding 层输出（第 0 层）
    # hidden_states[1]:  (1, 29, 4096)  ← 第 1 个 Transformer block 输出
    # ...
    # hidden_states[32]: (1, 29, 4096)  ← 第 32 个 Transformer block 输出（最后一层）

h_state = outputs.hidden_states[-1][:, -1, :]
# hidden_states[-1]:      (1, 29, 4096)
# [:, -1, :]:             取最后一个 token（"Assistant:" 的 ":"）的隐状态
# h_state.shape =         (1, 4096)

# 注意：这里取的是 token[-1]（下标 28），即 "Assistant:" 中的 ":"
# 这个 token 的隐状态"看到了"整个问题序列（因为 LLaMA 用因果注意力，最后一个 token 能看到所有之前的 token）
# 所以 h_state 是一个"问题摘要向量"

# 示意数值（实际值取决于模型权重）：
h_state[0, :8] ≈ [0.034, -0.891, 1.247, 0.062, -0.431, 0.778, -1.092, 0.215]
# ← 这个 4096 维向量编码了"问题是关于催化残基和铁中心配位的"这一语义
```

---

### D.5 Step 4：Adapter 完整前向传播 → [1, 256, 4096]

```python
with torch.no_grad():
    protein_prefix = adapter(protein_vector, h_state)
    # 输入：protein_vector (1, 512, 1152)，h_state (1, 4096)
    # 输出：protein_prefix (1, 256, 4096)
```

Adapter 内部的 10 个步骤，每步的精确 shape：

```
======================================================
  Sub-step 1: Padding 确认
======================================================
  输入 x: (1, 512, 1152)
  seq_len=512 = max_len，无需额外 pad/truncate
  x 不变: (1, 512, 1152)

======================================================
  Sub-step 2: linear_proj (Linear 1152 → 4096)
======================================================
  输入:  (1, 512, 1152)
  权重:  W_proj.shape = (1152, 4096)，b_proj.shape = (4096,)
  计算:  x_proj = x @ W_proj.T + b_proj  (broadcasting)
  输出:  x_proj.shape = (1, 512, 4096)

  示意：前 3 个残基（PHE, ARG, ASN）的前 4 个维度投影后：
  x_proj[0, 0, :4] ≈ [-0.231, 1.042, -0.719, 0.381]   ← PHE (F) 投影
  x_proj[0, 1, :4] ≈ [ 0.874, -0.512, 1.123, -0.298]  ← ARG (R) 投影
  x_proj[0, 2, :4] ≈ [-0.156,  0.743, 0.891, -0.467]  ← ASN (N) 投影
  x_proj[0, 258:, :4] = [0, 0, 0, 0]                   ← padding 位置全零

======================================================
  Sub-step 3: layer_norm1 (LayerNorm 4096)
======================================================
  输入:  (1, 512, 4096)
  操作:  对最后一维做归一化，使均值≈0，方差≈1
  输出:  x_proj = layer_norm1(x_proj)
  shape: (1, 512, 4096)  ← 不变

======================================================
  Sub-step 4: 加位置编码 (DynamicPositionalEncoding)
======================================================
  PE buffer: (1, 512, 4096)  ← 正弦/余弦位置编码，预计算并注册为 buffer
  
  PE[0, i, 2k]   = sin(i / 10000^(2k/4096))   ← 偶数维度
  PE[0, i, 2k+1] = cos(i / 10000^(2k/4096))   ← 奇数维度
  
  示意：PE[0, 0, :4]（第 0 个位置，前 4 维）：
  PE[0, 0, 0] = sin(0/1)     = 0.000
  PE[0, 0, 1] = cos(0/1)     = 1.000
  PE[0, 0, 2] = sin(0/1.006) = 0.000
  PE[0, 0, 3] = cos(0/1.006) = 1.000
  
  PE[0, 5, :4]（第 5 个位置，GLY 的位置编码）：
  PE[0, 5, 0] = sin(5/1)     = -0.959
  PE[0, 5, 1] = cos(5/1)     =  0.284
  
  x_pos_encoded = x_proj + PE[:, :512, :]
  x_pos_encoded.shape = (1, 512, 4096)
  
  物理意义：每个残基的表示里现在包含了"它在序列中的第几位"这一信息
  - PHE 在位置 0：其 PE 是 [sin(0), cos(0), ...]
  - TRP 在位置 257（倒数第一个真实残基）：其 PE 完全不同于 PHE

======================================================
  Sub-step 5: 准备 queries（可学习查询）
======================================================
  learnable_queries: Parameter of shape (256, 4096)  ← 训练中学到的 256 个查询向量
  
  queries = learnable_queries.unsqueeze(0).expand(1, -1, -1)
  queries.shape = (1, 256, 4096)
  
  示意（第 0 个 query 的前 4 维，训练后的学习值）：
  queries[0, 0, :4] ≈ [0.147, -0.893, 0.521, -0.274]
  queries[0, 1, :4] ≈ [-0.372, 0.618, -0.831, 0.496]
  
  这 256 个 query 在训练中学会了"如何聚合蛋白质特征"

======================================================
  Sub-step 6: question_proj 注入问题信息
======================================================
  h_state: (1, 4096)  ← 来自 D.4.2，编码了"催化残基+铁中心配位"的语义
  
  h_state_proj = question_proj(h_state)  # Linear(4096, 4096)
  h_state_proj.shape = (1, 4096)
  
  推理时（ProteinStructureSequenceAdapter.forward）：
    queries += h_state_proj          # (1, 4096) 广播 → (1, 256, 4096)
    # 等效于：每个 query 都加上问题向量
    queries.shape = (1, 256, 4096)
  
  含义：
    原来的 256 个 query 都是通用的"蛋白质查询"
    现在加上了"关于铁中心配位"的语义，query 就变成了"关注和铁配位相关的残基"

======================================================
  Sub-step 7: layer_norm2 + strided 位置编码
======================================================
  queries = layer_norm2(queries)   # (1, 256, 4096)
  
  PE_strided = PE[:, 0:512:2, :]  # 每隔一个取：PE[0], PE[2], ..., PE[510]
  PE_strided.shape = (1, 256, 4096)  # ← 恰好 256 个位置
  
  queries_pos_encoded = queries + PE_strided
  queries_pos_encoded.shape = (1, 256, 4096)
  
  设计意图：256 个 query 的位置编码均匀采样自 512 个蛋白质位置
  → query[0] 的位置感类似残基 0（N 端）
  → query[255] 的位置感类似残基 510（接近 C 端）
  → 粗略地让不同 query "优先关注"不同区域的残基

======================================================
  Sub-step 8: Cross-Attention（核心操作）
======================================================
  Q = queries_pos_encoded:  (1, 256, 4096)   ← 256 个问题感知的查询向量
  K = V = x_pos_encoded:   (1, 512, 4096)   ← 512 个蛋白质残基的特征向量
  
  MultiheadAttention(embed_dim=4096, num_heads=16, batch_first=True)
  每个 head 的 key_dim = 4096 / 16 = 256
  
  内部计算（以第 0 个 head 为例）：
    Q_h = Q @ W_Q[:, 0*256:1*256]    → (1, 256, 256)
    K_h = K @ W_K[:, 0*256:1*256]    → (1, 512, 256)
    V_h = V @ W_V[:, 0*256:1*256]    → (1, 512, 256)
    
    Attn_h = softmax(Q_h @ K_h.T / sqrt(256))   → (1, 256, 512)
    # Attn_h[0, q, r] = query q 对残基 r 的注意力权重
    
    # 关键：由于 query 包含了"铁配位"的语义，
    # 铁配位相关残基（如 ASP, HIS）的权重应该更高
    # 示意（实际值依赖训练权重）：
    # Attn_h[0, 0, :]：第 0 个 query 对 258 个真实残基的权重（512 中前 258 个非零）
    # 其中配位残基位置（如 ASP 在位置 60，HIS 在位置 100）权重可能较高
    
    out_h = Attn_h @ V_h             → (1, 256, 256)
  
  拼接 16 个 head：
    attn_output.shape = (1, 256, 4096)
  
  物理意义：
    attn_output[0, q, :] = 第 q 个 query 聚合了 258 个蛋白质残基（按注意力权重加权）
    后 254 个 padding 残基（全零）贡献很小（但不是严格为零）
    → 输出是 256 个"蛋白质摘要向量"，每个向量都对"铁配位"问题有意识地聚合

======================================================
  Sub-step 9: layer_norm3
======================================================
  attn_output = layer_norm3(attn_output)
  attn_output.shape = (1, 256, 4096)

======================================================
  Sub-step 10: output_proj (Linear 4096 → 4096)
======================================================
  output = output_proj(attn_output)   # Linear(4096, 4096)
  output.shape = (1, 256, 4096)
```

**Adapter 最终输出**：

```
protein_prefix.shape = (1, 256, 4096)

# 256 个蛋白质摘要向量，每个 4096 维
# 这些向量即将被拼接到文本 embedding 序列的最前面
# 作为 LLaMA 的"上下文前缀"（prefix）
```

---

### D.6 Step 5：文本 Embedding → [1, 29, 4096]

```python
# 使用 LLaMA 的 embed_tokens 层将 token ID 转为 embedding
inputs_embeds = model.base_model.model.model.embed_tokens(input_ids)
# input_ids.shape = (1, 29)
# embed_tokens: Embedding(128256, 4096)  ← LLaMA-3 词表大小 128256，embedding 维度 4096

inputs_embeds.shape  # (1, 29, 4096)

# 示意：前 3 个 token 的 embedding
# token[0] = 128000（BOS token "<|begin_of_text|>"）
#   embeds[0, 0, :4] ≈ [-0.021, 0.003, -0.008, 0.015]  ← BOS 的固定嵌入
# token[1] = 39452（"Human"）
#   embeds[0, 1, :4] ≈ [0.134, -0.247, 0.391, -0.082]
# token[2] = 25（":"）
#   embeds[0, 2, :4] ≈ [-0.052, 0.183, -0.216, 0.074]
```

---

### D.7 Step 6：拼接 → [1, 285, 4096] → LLaMA.generate()

```python
# 拼接：蛋白质前缀 + 文本 embedding
combined_embeds = torch.cat([protein_prefix, inputs_embeds], dim=1)
# (1, 256, 4096) + (1, 29, 4096) → (1, 285, 4096)

# 注意力 mask：蛋白质前缀全部可见，文本部分也全部可见
combined_attention_mask = torch.cat([
    torch.ones(1, 256),   # 蛋白质部分：全 1
    inputs.attention_mask  # 文本部分：全 1（无 padding）
], dim=1)
# combined_attention_mask.shape = (1, 285)，全部为 1

# LLaMA 看到的序列结构（按位置）：
# 位置 0-255:   protein_prefix[0, 0:256, :] ← 蛋白质信息，通过 cross-attention 从 1152 维提取
# 位置 256-284: text embeds → "Human: What are ... iron center?\nAssistant: "
```

#### D.7.1 generate() 内部的自回归过程

```python
with torch.no_grad():
    generated_ids = model.generate(
        inputs_embeds=combined_embeds,    # (1, 285, 4096)
        attention_mask=combined_attention_mask,  # (1, 285)
        pad_token_id=tokenizer.eos_token_id,
        max_new_tokens=128
    )
```

LLaMA-3 的自回归生成过程（逐步追踪）：

```
【Prefill 阶段（1 次前向传播，处理全部 285 个 token）】

输入：inputs_embeds (1, 285, 4096)
  ↓  RMSNorm + Rotary Embedding（RoPE）
  第 1 层 Transformer block:
    Self-Attention（GQA，8个 K/V 头，32个 Q 头）
      Q: Linear(4096, 4096) → (1, 285, 4096)
      K: Linear(4096, 1024) → (1, 285, 1024)  ← GQA: K/V 头数=8，维度=128×8=1024
      V: Linear(4096, 1024) → (1, 285, 1024)
      
      RoPE 旋转位置编码应用于 Q 和 K
      因果 Attention Mask：[285, 285] 下三角矩阵（每个 token 只能看之前的 token）
      
      # 关键：位置 256（"Human"）这个 token 的注意力：
      # 它能看到位置 0-256，即全部 256 个蛋白质 token + 自身
      # → LLaMA 在理解文本的同时，也"看到了"蛋白质信息
      
    FFN（SwiGLU）：
      gate_proj: (4096, 14336)
      up_proj:   (4096, 14336)
      down_proj: (14336, 4096)
  
  第 2-32 层：同上（共 32 层）
  最终输出: hidden_states (1, 285, 4096)
  语言模型头: lm_head (4096, 128256)
  logits: (1, 285, 128256)
  next_token_logits = logits[0, -1, :]  # 取最后一个位置的 logit
  next_token_id = argmax(next_token_logits)  # greedy decoding

【Decode 阶段（逐 token 生成）】

每次生成 1 个新 token，利用 KV-cache 避免重复计算：

  Step 1: next_token_id → embed → (1, 1, 4096)
    append to KV-cache → attention over 286 tokens now
    → 生成 token #287（第 1 个回答 token）
    例如：token_id = 791（"The"）

  Step 2: → 生成 token #288
    例如：token_id = 1401（" key"）

  Step 3: → 生成 token #289
    例如：token_id = 37587（" catalytic"）

  ...（最多 128 步）

  最终 generated_ids 包含输入 token ID（实际上是 embed 输入，无 ID）+ 新生成的 token ID
  注：当使用 inputs_embeds 而非 input_ids 时，generate() 直接返回新生成的 token IDs
  generated_ids.shape ≈ (1, 128)  ← 至多 128 个新生成的 token
```

---

### D.8 Step 7：后处理解码 → 最终答案字符串

```python
response = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
# 生成的 token IDs 解码为文本
# 示例输出（基于模型推理的预期结果）：
# "The key catalytic residues in the MIOX diiron enzyme are the iron-coordinating 
#  amino acids that form the binuclear iron center. These include two aspartate 
#  residues and one histidine residue that directly coordinate the iron atoms through 
#  their carboxylate and imidazole groups respectively..."

# 如果生成文本包含 "Assistant:"，提取其后内容
if "Assistant:" in response:
    answer = response.split("Assistant:")[-1].strip()
```

---

### D.9 完整数据流形状总结图（MIOX 实例）

```
                      ┌────────────────────────────────────────────┐
                      │  cot_example/step4.pdb (258 残基的 MIOX)   │
                      └────────────────────────────────────────────┘
                                         │
                            ┌────────────┘ biotite 解析
                            ▼
                      (258, 4, 3)  ← coords [N, CA, C, O] × 3D
                            │
                  ┌─────────┴─────────────────────────────────┐
                  │      9个 ProteinMPNN 模型 (各输出 128 维)  │
                  │  model_1: (1, 258, 128)                   │
                  │  model_2: (1, 258, 128)                   │
                  │  ...                                       │
                  │  model_9: (1, 258, 128)                   │
                  └────────────────┬──────────────────────────┘
                                   │ torch.cat(dim=-1)
                                   ▼
                             (258, 1152)  ← ensemble embedding
                                   │
                            unsqueeze(0) + pad(254行零)
                                   ▼
                           (1, 512, 1152)  ← protein_vector
                                   │
                  ┌────────────────┼────────────────────────────────────┐
                  │                │                                    │
                  │                │     ┌──────────────────────────┐   │
                  │          "What are..."                           │   │
                  │                │     │  tokenizer → (1, 29)     │   │
                  │                │     │                           │   │
                  │                │     │  LLaMA forward            │   │
                  │                │     │  (1, 29, 4096) hidden     │   │
                  │                │     │  h_state = [-1] token     │   │
                  │                │     │  (1, 4096)                │   │
                  │                │     └──────────┬────────────────┘   │
                  │                │               │                    │
                  ▼                ▼               ▼                    │
    ┌─────────────────────────────────────────────────────┐             │
    │            ProteinStructureSequenceAdapter          │             │
    │                                                     │             │
    │  x:      (1, 512, 1152)                             │             │
    │  h_state:(1, 4096)                                  │             │
    │                                                     │             │
    │  linear_proj:    (1, 512, 4096)                     │             │
    │  + PE:           (1, 512, 4096)                     │             │
    │  queries (256):  (1, 256, 4096) + h_state 注入      │             │
    │  cross-attention Q:(1,256,4096) × K/V:(1,512,4096) │             │
    │  attn_output:    (1, 256, 4096)                     │             │
    │  output_proj:    (1, 256, 4096) ← protein_prefix   │             │
    └─────────────────────┬───────────────────────────────┘             │
                          │                                             │
              protein_prefix (1, 256, 4096)   text_embeds (1, 29, 4096) │
                          │                       │                      │
                          └──────────cat──────────┘                      │
                                      │                                  │
                          combined (1, 285, 4096)                        │
                                      │                                  │
                             LLaMA-3-8B 32 层 Transformer                │
                             (因果注意力: 285 个位置互相可见)              │
                                      │                                  │
                                  自回归生成（最多 128 步）               │
                                      │                                  │
                            generated_ids (1, ≤128)                     │
                                      │                                  │
                               tokenizer.decode                          │
                                      │                                  │
                              "The key catalytic residues..."            │
```

---

### D.10 关键数字汇总（MIOX step4.pdb 实例）

| 位置 | 张量名 | 精确形状 | 说明 |
|------|--------|----------|------|
| PDB 骨架坐标 | `coords` | `(258, 4, 3)` | 258 残基 × N/CA/C/O × xyz |
| 单个 MPNN 输出 | `mpnn_emb_i` | `(1, 258, 128)` | 128 维 per-residue 特征 |
| Ensemble 拼接 | `mpnn_emb1` | `(1, 258, 1152)` | 9×128=1152 |
| preprocess 输出 | `protein_emb` | `(258, 1152)` | 去掉 batch dim |
| Pad 后 | `protein_vector` | `(1, 512, 1152)` | pad 了 254 行零 |
| 问题 token | `input_ids` | `(1, 29)` | T_q=29 |
| 问题隐状态 | `h_state` | `(1, 4096)` | 最后一层最后一个 token |
| Adapter 线性投影 | `x_proj` | `(1, 512, 4096)` | 1152→4096 |
| Adapter 查询向量 | `queries` | `(1, 256, 4096)` | 256 个可学习查询 |
| Cross-Attn 输出 | `attn_output` | `(1, 256, 4096)` | 蛋白质摘要 |
| Adapter 输出 | `protein_prefix` | `(1, 256, 4096)` | 最终蛋白质前缀 |
| 文本 Embedding | `text_embeds` | `(1, 29, 4096)` | 词表 embedding 查找 |
| 拼接输入 | `combined` | `(1, 285, 4096)` | 256+29=285 |
| 生成的 token | `generated_ids` | `(1, ≤128)` | 最多 128 个新 token |

总计：**输入 258 个残基，最终在 285 个 token 的上下文窗口内生成最多 128 个回答 token**。

*最后更新：2026-04-05*
*文档版本：完整扩展版 v1.0*
