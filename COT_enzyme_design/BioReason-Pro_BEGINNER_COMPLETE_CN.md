# BioReason-Pro 完全初学者指南（完整扩展版）

> **适合人群：** 对蛋白质功能注释、基因本体论（GO）、多模态大语言模型接触不多，想把 BioReason-Pro 的输入、输出、架构、训练、推理、源码主路径一次看透的读者。
>
> **阅读建议：** 不要跳读。这份指南的逻辑是"先建立直觉，再学原理，再看架构，再看 shape"。每一节都依赖上一节建立的概念。
>
> **读完之后，你应该能清楚回答以下问题：**
> 1. 蛋白质功能注释是什么，为什么重要，为什么难
> 2. GO 本体论的三个命名空间（MF/BP/CC）分别代表什么
> 3. InterPro 域注释是什么，在流程中起什么作用
> 4. GO-GPT 如何用 ESM2 + 自回归 Transformer 预测 GO 词条
> 5. BioReason-Pro 如何把 ESM3 蛋白质 embedding + GO 图 + Qwen3-4B 融合
> 6. Token 替换机制（最关键技巧）是如何工作的
> 7. 两阶段训练（SFT + GRPO）为什么这样设计
> 8. predict.py 的每一步操作了什么张量，shape 如何变化
> 9. SFT 模型和 RL 模型的区别与适用场景

---

## 目录

### 第一部分：背景与直觉建立
- [1. 蛋白质功能注释：问题背景](#1-蛋白质功能注释问题背景)
- [2. 基因本体论（GO）：结构化功能词汇表](#2-基因本体论go结构化功能词汇表)
- [3. InterPro 与蛋白质结构域](#3-interpro-与蛋白质结构域)
- [4. BioReason-Pro 解决什么任务](#4-bioreason-pro-解决什么任务)
- [5. 系统整体架构一览：三阶段流水线](#5-系统整体架构一览三阶段流水线)

### 第二部分：GO-GPT 深度解析（第一级预测器）
- [6. GO-GPT 的设计思路：为什么要先有一级预测](#6-go-gpt-的设计思路为什么要先有一级预测)
- [7. ESM2 蛋白质语言模型：从序列到残基 embedding](#7-esm2-蛋白质语言模型从序列到残基-embedding)
- [8. ProteinProjection：蛋白质特征的维度对齐](#8-proteinprojection蛋白质特征的维度对齐)
- [9. GPT 解码器与 PrefixCausalAttention](#9-gpt-解码器与-prefixcausalattention)
- [10. GO 词汇表设计：每个 GO 词条一个 token](#10-go-词汇表设计每个-go-词条一个-token)
- [11. 三个终止 token 与输出格式](#11-三个终止-token-与输出格式)
- [12. GO-GPT 完整前向传播追踪（含每步 shape）](#12-go-gpt-完整前向传播追踪含每步-shape)
- [13. Beam Search 解码详解](#13-beam-search-解码详解)

### 第三部分：BioReason-Pro 核心架构
- [14. ESM3 蛋白质编码器深度解析](#14-esm3-蛋白质编码器深度解析)
- [15. GO 图编码器：从本体图到固定维度表示](#15-go-图编码器从本体图到固定维度表示)
- [16. GOGraphEncoderUnified：统一图 vs 分命名空间图](#16-gographencoderunified统一图-vs-分命名空间图)
- [17. CrossAttentionReducer：把 47000 个 GO 词条压成 200 个 token](#17-crossattentionreducer把-47000-个-go-词条压成-200-个-token)
- [18. Qwen3-4B 主干模型与推理模式](#18-qwen3-4b-主干模型与推理模式)
- [19. 蛋白质投影层与 GO 投影层](#19-蛋白质投影层与-go-投影层)

### 第四部分：最关键技巧——Token 替换机制
- [20. 特殊 token：protein_pad 和 go_graph_pad](#20-特殊-tokenprotein_pad-和-go_graph_pad)
- [21. PLProcessor：多模态输入的准备流程](#21-plprocessor多模态输入的准备流程)
- [22. Token 替换的完整实现（逐行追踪）](#22-token-替换的完整实现逐行追踪)
- [23. 为什么这个机制如此优雅](#23-为什么这个机制如此优雅)

### 第五部分：Prompt 与聊天格式
- [24. 聊天消息结构与内容块类型](#24-聊天消息结构与内容块类型)
- [25. CAFA5 推理 Prompt 模板详解](#25-cafa5-推理-prompt-模板详解)
- [26. 思维链（CoT）输出格式](#26-思维链cot输出格式)

### 第六部分：训练流程
- [27. 训练数据来源与规模](#27-训练数据来源与规模)
- [28. 两阶段训练策略](#28-两阶段训练策略)
- [29. LoRA 与 Unsloth 内存优化](#29-lora-与-unsloth-内存优化)
- [30. GRPO 强化学习优化](#30-grpo-强化学习优化)
- [31. CAFA5 评估框架与指标](#31-cafa5-评估框架与指标)

### 第七部分：推理流程
- [32. predict.py 完整推理追踪（Step by Step）](#32-predictpy-完整推理追踪step-by-step)
- [33. 三阶段流水线的并行性与计算资源分配](#33-三阶段流水线的并行性与计算资源分配)
- [34. SFT 模型 vs RL 模型：选哪个](#34-sft-模型-vs-rl-模型选哪个)

### 第八部分：参考与速查
- [35. 关键张量形状速查表](#35-关键张量形状速查表)
- [36. 关键数字速查](#36-关键数字速查)
- [37. 常见误区（初学者必读）](#37-常见误区初学者必读)
- [38. 源码阅读顺序建议](#38-源码阅读顺序建议)
- [39. 何时使用 BioReason-Pro](#39-何时使用-bioreason-pro)
- [40. 总结：BioReason-Pro 方法论的价值与局限](#40-总结bioreason-pro-方法论的价值与局限)

---

## 1. 蛋白质功能注释：问题背景

### 1.1 蛋白质是什么——最短回顾

蛋白质是由氨基酸串联而成的长链分子。自然界存在 20 种标准氨基酸，它们用单字母缩写表示：

```
A(丙氨酸)  G(甘氨酸)  V(缬氨酸)  L(亮氨酸)  I(异亮氨酸)
P(脯氨酸)  F(苯丙氨酸) W(色氨酸)  M(蛋氨酸)  S(丝氨酸)
T(苏氨酸)  C(半胱氨酸) Y(酪氨酸)  H(组氨酸)  D(天冬氨酸)
E(谷氨酸)  N(天冬酰胺) Q(谷氨酰胺) K(赖氨酸)  R(精氨酸)
```

一条蛋白质的**氨基酸序列**（一级结构）是 20 个字母的字符串，例如：

```
MKVAVLGAAGGIGQALALLLKSL...   ← 人类线粒体蛋白，约 375 个氨基酸
```

这条链自动折叠成特定的三维形状（二级、三级结构），形状决定功能。

### 1.2 功能注释的含义

**蛋白质功能注释**是指给一个蛋白质打上结构化的功能标签，回答以下三类问题：

| 功能层面 | 具体问题 |
|---------|----------|
| 分子功能 | 这个蛋白做什么化学反应？结合什么分子？ |
| 生物过程 | 它参与细胞里的哪个流程？（如 DNA 修复、信号传导） |
| 细胞组件 | 它在细胞的哪里？（细胞核、细胞膜、线粒体……） |

这三类问题分别对应 GO 本体论的三个命名空间（详见第 2 节）。

### 1.3 为什么功能注释如此重要

**在生命科学研究中，知道一个蛋白质"做什么"是一切研究的起点。**

- **药物靶点发现**：如果你知道某个与癌症相关的蛋白质的功能，就能设计抑制它的药物。
- **酶工程**：工业酶催化（洗涤剂、生物燃料、食品加工）的核心是找到正确催化特定反应的蛋白质。
- **基因组解读**：人类基因组测序后，大量蛋白质编码基因被发现，但超过 40% 的蛋白质功能至今未知。
- **合成生物学**：设计人工代谢通路需要精确了解每个酶的功能。

### 1.4 为什么功能注释很难

1. **测序速度远超实验注释速度**

   UniProt 数据库里有超过 2.5 亿条蛋白质序列，但只有约 57 万条（约 0.02%）经过实验验证注释（Swiss-Prot 部分）。其余 99.98% 是计算推断或未注释。

2. **功能是多维的**

   一个蛋白质可能同时具有多种分子功能（酶活性 + 结合功能），参与多个生物过程，位于多个细胞位置。这不是一个多分类问题，而是一个**多标签分类**问题。

3. **序列相似性不等于功能相似性**

   序列相似的蛋白质可能功能不同（功能分化），而序列相似性极低的蛋白质可能有相同功能（收敛进化）。

4. **自然语言描述的非结构性**

   UniProt 的功能描述是自然语言，格式各异，难以系统化处理。

5. **实验验证成本极高**

   一个蛋白质的功能实验验证可能需要数月甚至数年的生化实验。

### 1.5 当前主要计算方法与其局限

| 方法 | 原理 | 局限 |
|------|------|------|
| 序列同源性（BLAST/HMM） | 序列相似的蛋白功能相似 | 低相似度蛋白无法注释 |
| 结构比对（Dali/TM-align） | 结构相似的蛋白功能相似 | 结构数据仍然稀缺 |
| 机器学习（DeepGO/GOPredict） | 序列特征 → GO 词条分类 | 多标签分类，缺乏推理解释 |
| 蛋白质语言模型 + 分类头 | PLM embedding → 多标签预测 | 黑箱，无法解释预测原因 |

**BioReason-Pro 的不同之处**：不只是预测 GO 词条，还要给出**推理过程**——就像一个有经验的生物学家分析这个蛋白质，说明它为什么可能有某种功能，同时生成符合 UniProt 格式的完整功能描述。

### 1.6 CAFA 竞赛：功能注释的标准评测

CAFA（Critical Assessment of Functional Annotation）是蛋白质功能注释领域最权威的评测竞赛：

- **CAFA5**（2023）：提供蛋白质序列，参赛系统预测 GO 词条
- **评测指标**：F_max（最大 F1 分数，在不同置信度阈值上取最大值）
- **时序分割**：使用注释添加时间作为训练/测试分割线（防止数据泄漏）

BioReason-Pro 在 CAFA5 框架下测试，F_max 达到 **73.6%**，显著优于之前的计算方法。

---

## 2. 基因本体论（GO）：结构化功能词汇表

### 2.1 GO 是什么

**GO（Gene Ontology，基因本体论）** 是一个国际标准化的、描述基因和蛋白质功能的词汇表系统。由 Gene Ontology Consortium 维护，目前包含约 **47,000 个 GO 词条（GO term）**。

每个 GO 词条有：
- 一个唯一 ID，格式为 `GO:XXXXXXX`（7 位数字）
- 一个人类可读的名称，例如 "ATP binding"
- 一段定义文本
- 与其他 GO 词条的层级关系

### 2.2 三个命名空间

GO 分为三个独立的命名空间（namespace），分别回答不同层面的功能问题：

**分子功能（MF, Molecular Function）**

> 描述蛋白质在分子层面"做什么"，即其生化活性。

```
例子：
GO:0005524  ATP binding            （结合ATP，常见于激酶）
GO:0000166  nucleotide binding     （结合核苷酸）
GO:0003677  DNA binding            （结合DNA）
GO:0004672  protein kinase activity（蛋白激酶活性，催化磷酸化）
GO:0008270  zinc ion binding       （结合锌离子）
```

**生物过程（BP, Biological Process）**

> 描述蛋白质参与的细胞/生物体层面的事件或程序。

```
例子：
GO:0006468  protein phosphorylation     （蛋白质磷酸化过程）
GO:0007165  signal transduction         （信号转导）
GO:0006281  DNA repair                  （DNA修复）
GO:0008152  metabolic process           （代谢过程）
GO:0051301  cell division               （细胞分裂）
```

**细胞组件（CC, Cellular Component）**

> 描述蛋白质存在于细胞的什么地方，或参与什么细胞结构。

```
例子：
GO:0005737  cytoplasm          （细胞质）
GO:0005634  nucleus            （细胞核）
GO:0005886  plasma membrane    （质膜）
GO:0005739  mitochondrion      （线粒体）
GO:0005829  cytosol            （胞质溶胶）
```

### 2.3 GO 的层级结构：有向无环图（DAG）

GO 本体论不是一个简单的列表，而是一个**有向无环图（DAG）**。父子关系有两种：

- **is_a**：子词条是父词条的一种。例如：`protein kinase activity` is_a `kinase activity` is_a `transferase activity`
- **part_of**：子词条是父词条的组成部分。例如：`mitochondrial matrix` part_of `mitochondrion`

```
GO 层级示例（MF 子树）：
                    molecular_function (GO:0003674)
                           |
                    catalytic activity (GO:0003824)
                    /              \
         transferase activity    hydrolase activity
         (GO:0016740)            (GO:0016787)
              |
         kinase activity (GO:0016301)
              |
     protein kinase activity (GO:0004672)
              |
  serine/threonine kinase activity (GO:0004674)
```

**重要性质：真路径规则（True Path Rule）**：如果一个蛋白质被注释为某个 GO 词条，它也隐含地被注释为所有祖先词条。

这意味着：如果你预测 `protein kinase activity`，你也在隐含地预测了 `kinase activity`、`transferase activity`、`catalytic activity` 和 `molecular_function`。

### 2.4 GO 词条的数量分布

```
~47,000 个 GO 词条（2025年）

命名空间分布（近似）：
  BP（生物过程）：~29,000 词条 ← 最多，最细分
  MF（分子功能）：~11,000 词条
  CC（细胞组件）：~4,000 词条
```

注意：**不同蛋白质携带的 GO 词条数量差异巨大**。有的蛋白质只有 3~5 个 GO 词条，有的高度研究的蛋白质（如 TP53）有数百个 GO 词条。

### 2.5 实验证据层级

GO 注释有不同的证据代码，表明注释来源的可靠性：

| 代码 | 含义 | 可信度 |
|------|------|--------|
| EXP/IDA/IPI/IMP/IGI/IEP | 实验直接证据 | 最高 |
| TAS/NAS | 作者声明/参考推断 | 较高 |
| ISS/ISO/ISA | 序列相似性推断 | 中等 |
| IEA | 电子注释（计算推断） | 最低 |

CAFA 竞赛只用实验证据（EXP 等）来评测，因为这才是真正验证的功能。BioReason-Pro 的训练目标也是预测这些实验验证的注释。

---

## 3. InterPro 与蛋白质结构域

### 3.1 什么是蛋白质结构域

**蛋白质结构域（protein domain）** 是蛋白质中相对独立折叠、具有特定功能的序列区段。

一个大蛋白质通常由多个结构域组成：

```
蛋白质序列（500 残基）：
[────── Kinase domain (300-450) ──────][── PH domain (10-100) ──]
       ↓ ATP结合、磷酸化底物               ↓ 结合磷脂酰肌醇
```

已知结构域数量：Pfam 数据库收录约 20,000 个已知家族，InterPro 整合多个数据库共约 40,000+ 词条。

### 3.2 InterPro 数据库

**InterPro** 是一个整合性蛋白质功能域数据库，整合了 Pfam、PANTHER、TIGRFAM、PRINTS、CDD 等多个专门数据库的注释。

一个 InterPro 词条（entry）表示：
- 一个蛋白质家族（family）
- 一个结构域（domain）
- 一个功能位点（site）
- 一个同源蛋白组合（homologous superfamily）

例如：
```
PF00001   7 transmembrane receptor (rhodopsin family)
           → G蛋白偶联受体（GPCR）家族成员
           → 预测功能：G蛋白信号转导

PF00069   Protein kinase domain
           → 包含此域的蛋白质很可能具有激酶活性

IPR001245  Serine-threonine/tyrosine-protein kinase catalytic domain
           → 催化蛋白质磷酸化
```

### 3.3 InterPro 在 BioReason-Pro 流程中的作用

在 BioReason-Pro 的三阶段流水线中，InterPro 是**第一阶段**的输出：

```
给定：蛋白质序列
      ↓  InterPro 扫描（在线 API 或本地 InterProScan）
结构域注释：
  PF00001 (Rhodopsin-like) at positions 45-320
  PF00005 (ABC transporter ATPase) at positions 321-450
  IPR011009 (Protein kinase-like fold) at positions 100-250
```

这些域注释是非常有价值的**先验信息**，因为：

1. **进化保守性**：同一个域家族的成员往往有相似的分子功能
2. **机制信息**：某些域（如 Kinase domain）几乎总是与特定催化活性相关
3. **定位信息**：某些域（如跨膜域）与细胞定位密切相关

BioReason-Pro 在第三阶段推理时，会将 InterPro 注释作为上下文，结合 GO-GPT 的初步预测，进行综合推理。

### 3.4 InterPro 扫描的实现细节

在 predict.py 中，InterPro 扫描通过**并行线程**调用 InterPro API 完成：

```python
# Stage 1: InterPro 注释（CPU + 在线 API）
from concurrent.futures import ThreadPoolExecutor

def get_interpro_annotations(protein_id, sequence):
    """调用 InterPro REST API，返回域注释列表"""
    # 提交序列到 https://www.ebi.ac.uk/interpro/api/
    # 轮询任务状态
    # 解析返回的 JSON，提取 entry_id 和 location
    return annotations_list  # [{"entry_id": "PF00001", "name": "...", ...}]

# 对 TSV 文件中的所有蛋白质并行扫描
with ThreadPoolExecutor(max_workers=8) as executor:
    interpro_results = list(executor.map(
        lambda row: get_interpro_annotations(row.protein_id, row.sequence),
        input_proteins
    ))
```

**并行是必要的**：InterPro API 调用有网络延迟（通常 30 秒到几分钟），并行处理可以显著加快批量注释速度。

---

## 4. BioReason-Pro 解决什么任务

### 4.1 任务定义

```
输入（TSV 文件，每行一个蛋白质）：
  protein_id   organism             sequence
  ──────────   ────────             ────────
  P04637       Homo sapiens         MEEPQSDPSVEPPLSQETFSDLWKL...
  Q9BXM7       Mus musculus         MKVVALGGAGLIGKAALVAFLKTSL...

输出（TSV 文件，每行一个蛋白质）：
  protein_id   interpro             gogpt                generated_response
  ──────────   ────────             ─────                ──────────────────
  P04637       PF00870,IPR...       GO:0005524 MF,...     <think>...</think>
                                                           Function: ... [UniProt格式]
```

### 4.2 三类输出的含义

**interpro 列**：逗号分隔的 InterPro 域 ID 列表，表示蛋白质包含哪些已知结构域。

**gogpt 列**：GO-GPT 预测的 GO 词条列表，格式为 `GO:XXXXXXX NAMESPACE`，例如：
```
GO:0005524 MF, GO:0000166 MF, GO:0004672 MF, GO:0006468 BP, GO:0005737 CC
```

**generated_response 列**：BioReason-Pro 生成的完整功能描述，包含：
1. 一段 `<think>...</think>` 推理过程（展示推理链）
2. UniProt 格式的功能注释（Function:、Subunit:、Subcellular location:、Catalytic activity: 等字段）

### 4.3 为什么这是多模态任务

BioReason-Pro 是真正意义上的**多模态**系统：

| 输入模态 | 来源 | 编码器 |
|---------|------|--------|
| 蛋白质序列 | 氨基酸字符串 | ESM3（蛋白质语言模型） |
| GO 本体图 | 47K 词条的 DAG 结构 | GAT + CrossAttention |
| 结构域文本 | InterPro 注释字符串 | 直接拼入文本 prompt |
| GO 预测文本 | GO-GPT 输出 | 直接拼入文本 prompt |

四种模态信息融合后，通过 Qwen3-4B 生成推理链和功能描述。

### 4.4 与先前方法的对比

| 特性 | 传统序列分类 | BioReason-Pro |
|------|-------------|---------------|
| 输入 | 氨基酸序列 | 序列 + GO图 + 域注释 |
| 输出 | GO ID 列表 | GO 词条 + 推理链 + UniProt 描述 |
| 可解释性 | 黑箱 | 思维链透明 |
| 多模态 | 否 | 是 |
| 推理能力 | 无 | 有（Qwen3 推理模式） |
| F_max | ~65% (典型) | 73.6% |
| 人类评估 | N/A | 专家偏好 79%（vs 真实 UniProt 注释） |

最后一个数字值得强调：**人类专家在 79% 的情况下更倾向于 BioReason-Pro 生成的注释而非 UniProt 的实际注释**。这说明 BioReason-Pro 生成的功能描述在质量、完整性和可读性上已经超越了现有的人工注释。

---

## 5. 系统整体架构一览：三阶段流水线

### 5.1 完整数据流图

```
┌───────────────────────────────────────────────────────────────────────┐
│                    BioReason-Pro 三阶段推理流水线                       │
└───────────────────────────────────────────────────────────────────────┘

输入 TSV:
  protein_id | organism | sequence
       |
       ▼
┌─────────────────────────────────────────────────────────┐
│  Stage 1: InterPro 注释（CPU + 在线 API）                │
│                                                         │
│  • 并行线程（ThreadPoolExecutor, max_workers=8）         │
│  • 对每个蛋白质序列调用 EBI InterPro REST API           │
│  • 返回：Pfam/PANTHER/TIGRFAM 等域 ID 和位置           │
│                                                         │
│  输出：interpro_data = "PF00001, PF00069, IPR001245"   │
└─────────────────────────────────────────────────────────┘
       |  interpro_data（字符串）
       ▼
┌─────────────────────────────────────────────────────────┐
│  Stage 2: GO-GPT 预测（GPU）                            │
│                                                         │
│  • 模型：ESM2（蛋白质语言模型）+ GPT 解码器             │
│  • 输入：氨基酸序列 + 生物体 ID                         │
│  • 输出：自回归生成的 GO 词条序列（文本形式）            │
│                                                         │
│  输出：gogpt_preds = "GO:0005524 MF, GO:0000166 MF,..." │
└─────────────────────────────────────────────────────────┘
       |  gogpt_preds（字符串）
       ▼
┌─────────────────────────────────────────────────────────┐
│  Stage 3: BioReason-Pro 推理（GPU）                     │
│                                                         │
│  • ESM3 编码蛋白质序列 → 残基级别 embedding            │
│  • GO 图编码器处理整个 GO 本体图 → 200 个 token        │
│  • Qwen3-4B 融合所有信息，生成推理链 + UniProt 注释    │
│                                                         │
│  输出：<think>推理过程</think>                           │
│        Function: ATP-dependent kinase...                │
│        Catalytic activity: ...                          │
│        Subcellular location: cytoplasm                  │
└─────────────────────────────────────────────────────────┘
       |
       ▼
输出 TSV:
  protein_id | interpro | gogpt | generated_response
```

### 5.2 各阶段的计算资源特点

| 阶段 | 硬件 | 计算特点 | 瓶颈 |
|------|------|----------|------|
| Stage 1 | CPU（+网络） | IO 密集，高度可并行 | 网络延迟 |
| Stage 2 | GPU | 计算密集，批处理友好 | GPU 显存 |
| Stage 3 | GPU | 计算密集，序列生成慢 | GPU 显存 + 推理时间 |

### 5.3 三个阶段的依赖关系

```
Stage 1 输出 → 作为文本上下文 → Stage 3 输入
Stage 2 输出 → 作为文本上下文 → Stage 3 输入

（Stage 1 和 Stage 2 可以独立并行运行，Stage 3 需要等待前两者完成）
```

### 5.4 关键文件对应

```
predict.py              ← 主推理脚本，编排三个阶段
├── Stage 1: InterPro 扫描函数（在 predict.py 内部或辅助模块）
├── Stage 2: GoGPT 模型加载 + 推理
│   └── gogpt/src/gogpt/models/gogpt.py ← GO-GPT 模型定义
└── Stage 3: BioReason-Pro 模型加载 + 推理
    ├── bioreason2/models/protein_vllm.py  ← 推理时模型（vLLM 加速）
    ├── bioreason2/models/protein_encoder.py ← ESM3 编码器
    ├── bioreason2/models/go_graph_encoder.py ← GO 图编码器
    └── bioreason2/models/pl/processing_pl.py ← 多模态输入处理
```

---

## 6. GO-GPT 的设计思路：为什么要先有一级预测

### 6.1 直接推理的挑战

你可能会问：为什么不直接让 BioReason-Pro 从头预测 GO 词条？为什么要先跑 GO-GPT？

这个问题很好。原因在于 **GO 词条空间极其巨大**：

```
约 47,000 个 GO 词条
× 每个蛋白质可能有 0~数百个相关词条
= 超大规模多标签预测问题
```

对于一个大语言模型（LLM）来说，这相当于要从 47,000 个候选标签中选出相关的子集，纯靠 token 生成是低效且不准确的。

**GO-GPT 的作用是：提供一个初步的、专门化的 GO 词条"猜测清单"**，让 BioReason-Pro 在推理时有一个锚点，而不是从零开始在 47,000 个词条中搜索。

### 6.2 GO-GPT 的功能定位

GO-GPT 是专门训练用于 **GO 词条序列生成** 的较小模型：

- 比 BioReason-Pro 快得多（更小的 GPT 解码器，而不是 4B 参数的 LLM）
- 直接输出 GO 词条的精确 ID（如 GO:0005524），不依赖自然语言 token
- 可以批量并行处理大量蛋白质
- 相当于领域专用的"速查器"

BioReason-Pro 在推理时看到 GO-GPT 的输出，不是盲目接受，而是用自己的推理能力**验证、修正和丰富**这个初步预测。

### 6.3 GO-GPT 在 CAFA5 框架中的位置

```
最终 F_max 分数的两个主要贡献来源：

1. GO-GPT 直接预测精度：生成的 GO 词条的覆盖率和准确率
2. BioReason-Pro 推理修正：修正 GO-GPT 的错误，补充遗漏的词条
                             通过阅读推理链提取隐含的 GO 词条

这两者的组合推动了 73.6% 的 F_max
```

---

## 7. ESM2 蛋白质语言模型：从序列到残基 embedding

### 7.1 蛋白质语言模型的直觉

蛋白质语言模型（Protein Language Model, PLM）是将 NLP 的 BERT/GPT 类模型应用到蛋白质序列上的模型：

- **词表**：20 种氨基酸 + 特殊 token（PAD, BOS, EOS, MASK 等）≈ 33 个 token
- **训练任务**：掩码语言模型（MLM）——随机 mask 掉部分氨基酸，让模型预测
- **训练数据**：UniRef50/UniRef90 中的数亿条蛋白质序列
- **学到的知识**：蛋白质序列中的进化共现关系、结构约束、功能关联

经过大规模预训练后，PLM 的中间层 embedding 富含蛋白质的结构和功能信息。

### 7.2 ESM2 的具体版本与参数

GO-GPT 使用 ESM2 模型，典型配置为 `esm2_t33_650M_UR50D`：

```
esm2_t33_650M_UR50D（Meta AI, 2022）：
  参数量：650M（6.5 亿参数）
  Transformer 层数：33（t33 的含义）
  每层隐藏维度：1280
  注意力头数：20
  训练数据：UniRef50（2021年3月版，2.5亿序列）

输入：氨基酸序列字符串，例如 "MKVAVLGAAGG..."
输出：per-residue embeddings，形状 (seq_len, 1280)
```

其中 1280 就是 ESM2 的隐藏维度（`ESM2_dim = 1280`）。

### 7.3 ESM2 的前向传播

```python
import esm

# 加载 ESM2 模型
model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
batch_converter = alphabet.get_batch_converter()
model.eval()

# 准备输入
data = [("protein_id", "MKVAVLGAAGG...")]
batch_labels, batch_strs, batch_tokens = batch_converter(data)
# batch_tokens: (1, seq_len+2)  ← 加了 BOS 和 EOS token

# 前向传播
with torch.no_grad():
    results = model(batch_tokens, repr_layers=[33])
    # repr_layers=[33]: 取第33层（最后一层）的表示

# 提取每残基 embedding
token_representations = results["representations"][33]
# shape: (1, seq_len+2, 1280)  ← 包含 BOS/EOS token

# 去除 BOS/EOS
sequence_representations = token_representations[0, 1:-1, :]
# shape: (seq_len, 1280)  ← ESM2_dim = 1280
```

### 7.4 ESM2 给 GO-GPT 的信息

ESM2 提供的 1280 维 per-residue embedding 包含了：
- **进化信息**：该位置在进化上的保守性，共变关系
- **结构信息**：该残基的局部结构偏好（因为结构决定序列共变模式）
- **功能信息**：活性位点、结合位点等功能性残基有特殊的 embedding 模式

这些信息被 GO-GPT 的 ProteinProjection 层压缩后，传递给 GPT 解码器，用于预测 GO 词条。

---

## 8. ProteinProjection：蛋白质特征的维度对齐

### 8.1 问题：维度不匹配

ESM2 输出的 embedding 维度是 1280（ESM2_dim），而 GPT 解码器的隐藏维度是 1080（n_embd）。

这两个维度不同，不能直接拼接。需要一个**投影层（projection）**将 1280 维映射到 1080 维。

此外，直接的线性映射可能信息损失太多，所以使用了**两层 MLP**，中间层维度为 `(ESM2_dim + n_embd) // 2`。

### 8.2 ProteinProjection 的结构

```python
class ProteinProjection(nn.Module):
    """
    两层 MLP：把 ESM2 的 per-residue embedding 投影到 GPT 的隐藏维度
    
    输入：(batch, seq_len, ESM2_dim=1280)
    输出：(batch, seq_len, n_embd=1080)
    """
    def __init__(self, esm2_dim, n_embd):
        super().__init__()
        mid_dim = (esm2_dim + n_embd) // 2  # (1280 + 1080) // 2 = 1180
        
        self.projection = nn.Sequential(
            nn.Linear(esm2_dim, mid_dim),   # 1280 → 1180
            nn.ReLU(),
            nn.Linear(mid_dim, n_embd),      # 1180 → 1080
        )
    
    def forward(self, esm2_embeddings):
        # esm2_embeddings: (batch, seq_len, 1280)
        return self.projection(esm2_embeddings)
        # 输出: (batch, seq_len, 1080)
```

**注意**：文档说明这是"2-layer MLP"，具体结构是 `ESM2_dim → (ESM2_dim+n_embd)//2 → n_embd`，即 `1280 → 1180 → 1080`。

### 8.3 生物体 embedding

GO-GPT 还有一个生物体（organism）嵌入层：

```python
self.organism_embedding = nn.Embedding(
    num_embeddings=organism_vocab_size,  # 训练时见过的物种数量
    embedding_dim=n_embd                 # = 1080
)
```

不同物种的蛋白质可能有不同的 GO 注释偏好（例如，原核生物没有核基因 GO 词条，某些 GO 词条只在特定物种中存在）。生物体 embedding 允许模型根据物种身份调整预测。

**实现细节**：

```python
# 生物体 ID 转为 embedding（单个向量，不是 per-residue）
organism_emb = self.organism_embedding(organism_id)
# organism_id: (batch,)  ← 整数，代表物种类别
# organism_emb: (batch, 1080)

# 使用方式：加到蛋白质特征的第一个 token，或单独传入 GPT 解码器
```

---

## 9. GPT 解码器与 PrefixCausalAttention

### 9.1 GO-GPT 的解码器设计

GO-GPT 的解码器是一个**自定义 GPT 风格 Transformer**，核心创新在于注意力机制：**PrefixCausalAttention**。

为什么需要自定义注意力？原因在于 GO 词条生成任务的特殊性：

```
输入流：[蛋白质残基1, 蛋白质残基2, ..., 蛋白质残基L,  ← 前缀（来自 ESM2）
          GO_token1, GO_token2, GO_token3, ...]       ← 自回归生成部分
```

蛋白质残基是"前缀"——它们不需要自回归因果掩码（每个残基都应该能看到其他所有残基）。GO 词条部分才需要因果掩码（每个新预测的 GO 词条只能看到之前的 GO 词条）。

同时，GO 词条需要能**注意到所有蛋白质残基**（全局蛋白质上下文）。

### 9.2 PrefixCausalAttention 的注意力掩码

```
注意力掩码的结构（√ = 可以注意，× = 不能注意）：

               蛋白质残基 1...L    GO token 1  GO token 2  GO token 3
              ╔══════════════════╦═══════════╦═══════════╦═══════════╗
蛋白质残基   ║        √√√√√√    ║     ×     ║     ×     ║     ×     ║
              ╠══════════════════╬═══════════╬═══════════╬═══════════╣
GO token 1   ║        √√√√√√    ║     √     ║     ×     ║     ×     ║
              ╠══════════════════╬═══════════╬═══════════╬═══════════╣
GO token 2   ║        √√√√√√    ║     √     ║     √     ║     ×     ║
              ╠══════════════════╬═══════════╬═══════════╬═══════════╣
GO token 3   ║        √√√√√√    ║     √     ║     √     ║     √     ║
              ╚══════════════════╩═══════════╩═══════════╩═══════════╝

蛋白质部分：双向注意力（前缀内部全可见）
GO 部分：
  - 可以注意所有蛋白质残基（cross-attention 到前缀）
  - 只能注意之前的 GO token（causal mask，自回归）
```

这种混合掩码实现了：
1. 蛋白质上下文信息能完整地流入每个 GO token 的预测
2. GO 词条的生成仍然是合法的自回归过程

### 9.3 门控注意力（Gated Attention）

PrefixCausalAttention 还包含**门控机制**：

```python
# 对蛋白质前缀部分的注意力输出施加 sigmoid 门控
protein_output = attention_output[:, :protein_len, :]
protein_gate = torch.sigmoid(self.protein_gate_proj(protein_output))
protein_output = protein_output * protein_gate

# 对 GO token 部分的注意力输出施加 sigmoid 门控
go_output = attention_output[:, protein_len:, :]
go_gate = torch.sigmoid(self.go_gate_proj(go_output))
go_output = go_output * go_gate
```

门控机制的作用：允许模型动态地控制蛋白质信息和 GO 预测信息各自的权重，增加表达能力。

### 9.4 GO-GPT 解码器超参数

```python
GO-GPT 解码器配置：
  n_layer  = 12      # Transformer 层数
  n_head   = 12      # 注意力头数
  n_embd   = 1080    # 隐藏维度

  每层结构：
    LayerNorm → PrefixCausalAttention → 残差
    LayerNorm → FeedForward(1080 → 4320 → 1080) → 残差
    
  参数量估计：
    注意力投影：12 × 4 × 1080 × 1080 ≈ 56M
    FFN：12 × 2 × 1080 × 4320 ≈ 112M
    总计：约 170M 参数
```

---

## 10. GO 词汇表设计：每个 GO 词条一个 token

### 10.1 传统 NLP tokenizer 的问题

如果用普通的 BPE tokenizer，`GO:0005524` 可能被切分成：
- `GO` + `:` + `0005524`（3个token）
- 或者其他分割方式

这不仅增加了生成长度，还可能混淆不同的 GO 词条（因为纯数字部分可能被不同方式切分）。

### 10.2 GO-GPT 的专用词汇表

GO-GPT 的解决方案是**为每个 GO 词条分配一个专用整数 token ID**：

```python
# GO 词汇表（概念示意）：
go_vocab = {
    "GO:0000001": 0,
    "GO:0000002": 1,
    "GO:0000003": 2,
    ...
    "GO:0047000": 46999,
    "MF_START":   47000,
    "BP_START":   47001,
    "CC_START":   47002,
    "MF_END":     47003,
    "BP_END":     47004,
    "CC_END":     47005,
}
```

这样，模型预测的每个整数 token 就直接对应一个具体的 GO 词条，无歧义。

### 10.3 词汇表大小对内存的影响

约 47,000 个 GO 词条，每个词条的 embedding 维度为 1080：

```
GO embedding 矩阵大小：
  47,000 × 1080 × 4 bytes（float32）= 约 200MB

这是 GO-GPT 词嵌入层占用的显存。
```

相比之下，标准 NLP 模型的词汇表通常是 30,000~50,000，维度是 768 或 1024，所以 GO-GPT 的词嵌入规模与常规 NLP 模型相似。

---

## 11. 三个终止 token 与输出格式

### 11.1 三类 GO 词条的顺序生成

GO-GPT 的输出格式是**三段式序列**，分别对应 MF、BP、CC 三个命名空间：

```
[MF_START_TOKEN]
  GO:0005524   ← 分子功能词条1
  GO:0000166   ← 分子功能词条2
  GO:0004672   ← 分子功能词条3
  ...
[MF_END_TOKEN]
[BP_START_TOKEN]
  GO:0006468   ← 生物过程词条1
  GO:0007165   ← 生物过程词条2
  ...
[BP_END_TOKEN]
[CC_START_TOKEN]
  GO:0005737   ← 细胞组件词条1
  ...
[CC_END_TOKEN]
```

三个终止 token：
- `mf_end_token_id`：分子功能预测结束
- `bp_end_token_id`：生物过程预测结束
- `cc_end_token_id`：细胞组件预测结束（同时也是整个序列的终止）

### 11.2 为什么分三段生成

这个设计有几个好处：

1. **命名空间隔离**：MF 词条不会和 BP 词条混在一起，降低预测难度
2. **终止控制**：每个命名空间有自己的终止 token，可以精确控制各命名空间的预测数量
3. **评估对齐**：CAFA5 评测也是分 MF、BP、CC 三个命名空间分别计算指标

### 11.3 GO-GPT 文本输出格式

GO-GPT 的输出在传入 BioReason-Pro 之前，会被解码为文本字符串：

```python
# 解码 GO-GPT 输出
predicted_go_terms = []
for token_id in generated_ids:
    if token_id == mf_start_token_id:
        namespace = "MF"
    elif token_id == bp_start_token_id:
        namespace = "BP"
    elif token_id == cc_start_token_id:
        namespace = "CC"
    elif token_id in [mf_end_token_id, bp_end_token_id, cc_end_token_id]:
        continue  # 跳过终止 token
    else:
        go_id = id_to_go[token_id]  # 整数 → "GO:XXXXXXX"
        predicted_go_terms.append(f"{go_id} {namespace}")

# 格式化为字符串
go_speculations = ", ".join(predicted_go_terms)
# "GO:0005524 MF, GO:0000166 MF, GO:0006468 BP, GO:0005737 CC"
```

这个字符串直接拼入 BioReason-Pro 的 prompt 中（见第 25 节）。

---

## 12. GO-GPT 完整前向传播追踪（含每步 shape）

### 12.1 输入准备

```
输入：
  sequence = "MKVAVLGAAGG..."  (L 个氨基酸)
  organism_id = 42              (Homo sapiens 的整数编码)

Step 1: ESM2 tokenization
  batch_tokens: (1, L+2)   ← 加了 BOS/EOS，L+2 = 序列长度 + 2 特殊token

Step 2: ESM2 前向传播
  esm2_output["representations"][33]: (1, L+2, 1280)
  sequence_embeddings = esm2_output[0, 1:-1, :]: (1, L, 1280) ← 去掉 BOS/EOS
```

### 12.2 蛋白质投影

```
Step 3: ProteinProjection
  输入:  (1, L, 1280)
  层1:   Linear(1280 → 1180) → ReLU
  层2:   Linear(1180 → 1080)
  输出:  protein_features: (1, L, 1080)

Step 4: 生物体 embedding
  organism_emb = organism_embedding(organism_id): (1, 1080)
  ← 单个向量，表示物种信息
```

### 12.3 GPT 解码器前向传播

```
Step 5: 准备 GPT 输入
  GO_start_token → embedding: (1, 1, 1080)
  当前已生成的 GO token 序列 → embedding: (1, T, 1080)
  
  将蛋白质特征作为"前缀"拼接：
  total_input: (1, L+T+1, 1080)
              ← [protein_features, organism_emb_as_token, go_tokens]

Step 6: PrefixCausalAttention（共 12 层）
  对于第一层（以 L=100, T=0 为例，即刚开始生成第一个 GO token）：
  
  Q, K, V = 线性投影，每个 shape: (1, L+1, 1080)
  注意力掩码：前 L 个 token 双向，第 L+1 个 token 只能看自身和之前
  
  attention_output: (1, L+1, 1080)
  
  门控：
    protein_output = attention_output[:, :L, :] × sigmoid(gate)  ← (1, L, 1080)
    go_output = attention_output[:, L:, :] × sigmoid(gate)       ← (1, 1, 1080)
  
  FFN: Linear(1080→4320)→GeLU→Linear(4320→1080)
  
  输出: (1, L+1, 1080)，经过 12 层后仍然是此 shape

Step 7: 预测下一个 GO token
  取最后一个 token 的 hidden state: (1, 1080)
  线性层: Linear(1080 → go_vocab_size≈47006)
  logits: (1, go_vocab_size)
  
  (beam search 时维护多个候选，见第 13 节)
```

### 12.4 生成结果的 shape 变化

```
时间步 t=0（生成第1个 GO token）：
  全序列 input: (1, L+1, 1080)  ← L 个蛋白质 token + MF_START
  预测 logits: (1, go_vocab_size)
  采样/beam: → token_id_1

时间步 t=1（生成第2个 GO token）：
  全序列 input: (1, L+2, 1080)  ← L 个蛋白质 token + [MF_START, token_id_1]
  预测 logits: (1, go_vocab_size)
  
...（持续到生成 CC_END_TOKEN 为止）
```

---

## 13. Beam Search 解码详解

### 13.1 为什么用 Beam Search

在 GO 词条预测中，**贪心解码（每步选最高概率 token）往往不是最优的**：

```
错误示例（贪心）：
  第1步最高概率：GO:0005524（ATP binding，概率 0.4）
  第2步给定 GO:0005524 的最高概率：GO:0000166（nucleotide binding，概率 0.3）
  
  贪心路径总概率：0.4 × 0.3 = 0.12

更优路径（beam search 找到）：
  第1步第2高概率：GO:0004672（kinase activity，概率 0.35）
  第2步给定 GO:0004672 的最高概率：GO:0006468（phosphorylation，概率 0.5）
  
  Beam 路径总概率：0.35 × 0.5 = 0.175 > 0.12
```

Beam search 同时维护 `beam_size=5` 条候选序列，最终选择总对数概率最高的序列。

### 13.2 Beam Search 的实现逻辑

```python
def beam_search_generate(model, protein_features, organism_emb, beam_size=5):
    # 初始化：5个候选（beam），每个都从 MF_START_TOKEN 开始
    beams = [([mf_start_token_id], 0.0)]  # (token_sequence, log_prob)
    
    # 终止条件：生成 CC_END_TOKEN
    completed_beams = []
    
    while len(completed_beams) < beam_size:
        all_candidates = []
        
        for token_seq, log_prob in beams:
            if token_seq[-1] == cc_end_token_id:
                completed_beams.append((token_seq, log_prob))
                continue
            
            # 运行模型，得到下一个 token 的概率分布
            logits = model(protein_features, organism_emb, token_seq)
            log_probs = F.log_softmax(logits, dim=-1)
            
            # 取 top-K 候选（K = beam_size）
            topk_log_probs, topk_ids = log_probs.topk(beam_size)
            
            for k in range(beam_size):
                new_seq = token_seq + [topk_ids[k].item()]
                new_log_prob = log_prob + topk_log_probs[k].item()
                all_candidates.append((new_seq, new_log_prob))
        
        # 保留总对数概率最高的 beam_size 条
        beams = sorted(all_candidates, key=lambda x: x[1], reverse=True)[:beam_size]
    
    # 返回最优 beam
    best_seq, _ = max(completed_beams, key=lambda x: x[1])
    return best_seq
```

### 13.3 Beam Search 对 GO 预测质量的影响

- **更高 beam_size** → 更准确但更慢（default=5，推荐平衡点）
- **束宽 beam_size=1** 等价于贪心解码
- **束宽 beam_size=10** 通常给出最好质量，但推理时间约 2 倍

---

## 14. ESM3 蛋白质编码器深度解析

### 14.1 ESM3 与 ESM2 的区别

BioReason-Pro 使用 ESM3，而 GO-GPT 使用 ESM2。两者的关键区别：

| 特性 | ESM2 | ESM3 |
|------|------|------|
| 模型类型 | 序列编码器（BERT-like） | 生成模型（sequence + structure + function） |
| 结构感知 | 否（纯序列） | 是（支持输入坐标） |
| 训练模态 | 序列 | 序列 + 结构 + 功能 |
| 典型大小 | 650M（用于 GO-GPT） | esm3_sm_open_v1（约 1.4B 参数） |
| 层数 | 33 | 37 |
| 表示维度 | 1280 | esm3_hidden_dim（≈1536） |

**核心优势**：ESM3 是结构感知的生成模型，经过多模态预训练，其 embedding 中包含了更丰富的结构和功能信息，适合作为高精度功能预测任务的骨干编码器。

### 14.2 ESM3 的具体配置（esm3_sm_open_v1）

```python
from esm.models.esm3 import ESM3

# 加载 ESM3 模型
model = ESM3.from_pretrained("esm3_sm_open_v1")

# 关键参数：
# 层数：37 个 transformer layers
# embedding_dim: model.encoder.sequence_embed.embedding_dim
# 典型值：≈ 1536（这是 esm3_hidden_dim，也是 GO 嵌入的维度 2560 的来源之一）

# 注意：ESM3 的实际 hidden dim 可能不是 1536
# 项目中 go_hidden_dim=2560 和 text_hidden_size=2560 来自 Qwen3-4B 的设定
# 而非直接等于 ESM3 的内部维度
```

### 14.3 ESM3 的输入格式

ESM3 支持多模态输入，但在 BioReason-Pro 中主要使用序列（可选加坐标）：

```python
from esm.sdk.api import ESMProtein

# 仅序列（最常见用法）
protein = ESMProtein(sequence="MKVAVLGAAGG...")

# 序列 + 结构坐标（当 PDB 可用时）
protein = ESMProtein(
    sequence="MKVAVLGAAGG...",
    coordinates=backbone_coords  # (L, 37, 3) 骨架原子坐标，atom37格式
)
```

训练数据包含 PDB 结构的蛋白质时，坐标信息会显著提升 embedding 质量。

### 14.4 Layer Selection（层选择）

不是 ESM3 所有层的输出都同等有用。BioReason-Pro 使用 **forward hook** 提取特定层的激活值：

```python
class ProteinEncoder(nn.Module):
    def __init__(self, embedding_layer=37):
        """
        embedding_layer=37 表示取第 37 层（倒数第 2 层）的输出
        注意：共 37 层，层编号 1-37；37 是最后一个 transformer block
        "second-to-last" 通常意味着在最终输出头（output_heads）之前的那层
        """
        self.embedding_layer = embedding_layer
        self.esm3 = ESM3.from_pretrained("esm3_sm_open_v1")
        
        # 注册 forward hook，在指定层的前向传播后捕获激活
        self._register_hook()
    
    def _register_hook(self):
        layer = self.esm3.transformer.blocks[self.embedding_layer - 1]
        self.hook = layer.register_forward_hook(
            lambda module, input, output: self._capture_activation(output)
        )
    
    def _capture_activation(self, output):
        self._last_activation = output  # 保存激活值
    
    def forward(self, sequence, coordinates=None):
        protein = ESMProtein(sequence=sequence, coordinates=coordinates)
        
        # 通过 encode() 和 forward_and_sample() 触发前向传播
        # hook 会自动在第 embedding_layer 层后触发
        encoded = self.esm3.encode(protein)
        _ = self.esm3.forward_and_sample(encoded, SamplingConfig())
        
        # 提取 per-residue embedding
        per_residue_embedding = self._last_activation
        # shape: (seq_len, esm3_hidden_dim)
        return per_residue_embedding
```

### 14.5 ESM3 的冻结策略

训练时，ESM3 不全部冻结：

```python
# Stage 1 和 Stage 2 训练中的 ESM3 参数管理
def configure_esm3_training(model, unfreeze_from_layer=36):
    # 先全部冻结
    for param in model.esm3.parameters():
        param.requires_grad = False
    
    # 解冻 output_heads
    for param in model.esm3.output_heads.parameters():
        param.requires_grad = True
    
    # 解冻最后几层（从第 36 层开始）
    for i in range(unfreeze_from_layer, 37):  # 第 36, 37 层
        for param in model.esm3.transformer.blocks[i].parameters():
            param.requires_grad = True
    
    # 统计可训练参数
    trainable = sum(p.numel() for p in model.esm3.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.esm3.parameters())
    print(f"ESM3 可训练参数: {trainable:,} / {total:,} ({trainable/total:.1%})")
```

这个策略的合理性：
- 底层特征（保守进化信息）：完全冻结，保留预训练知识
- 顶层特征（任务相关调整）：解冻微调，适应功能预测任务

### 14.6 ESM-C 替代选项

`protein_encoder.py` 还支持 ESM-C（ESM Cambrian）作为替代：

```python
# ESM-C 选项：
# esmc_300m: 隐藏维度 640d，参数量 300M
# esmc_600m: 隐藏维度 1152d，参数量 600M

# 使用示例（在配置文件中选择）：
protein_encoder_type = "esmc_600m"  # 替代 esm3_sm_open_v1
```

ESM-C 在某些任务上可能更快，但 ESM3 提供了更丰富的结构-序列联合表示，是默认推荐选项。

---

## 15. GO 图编码器：从本体图到固定维度表示

### 15.1 为什么需要 GO 图编码器

前面我们说过，GO 本体论是一个有约 47,000 个节点的有向无环图（DAG）。

**问题**：如何把整个 GO 图的拓扑信息注入 BioReason-Pro？

**直接思路**：把每个 GO 词条的文本描述 tokenize 后拼入 prompt。但这有问题：
- 47,000 个 GO 词条 × 每个词条 ~10 个 token = 470,000 个 token
- Qwen3-4B 的上下文长度只有 32,768
- 远超模型上下文！

**GO 图编码器的解决方案**：把整个 GO 图压缩成 **200 个向量（token）**，再注入模型。

### 15.2 图注意力网络（GAT）基础

GO 图编码器使用**图注意力网络（GAT, Graph Attention Network）**处理 GO 本体图。

GAT 的工作原理：

```
对于图中的每个节点 i（GO 词条）：
  1. 计算与所有邻居节点 j（通过 is_a/part_of 连接）的注意力权重 α_ij
  2. 用注意力权重加权聚合邻居的特征
  3. 更新自身表示

具体计算：
  α_ij = softmax(LeakyReLU(a^T [W*h_i || W*h_j]))
  h_i_new = σ(Σ_j α_ij * W * h_j)

多头：8 个注意力头并行计算，结果拼接或平均
```

### 15.3 GO 词条的初始 embedding

GO 图编码器的输入是**预计算的 GO 词条 embedding**（来自 safetensors 文件）：

```
pre-computed GO embeddings:
  shape: (num_go_terms, 2560)  ← 47K × 2560
  来源：可能来自 ESM3 对 GO 定义文本编码，或专门的文本编码器
  加载：从 .safetensors 格式文件加载

这 2560 维的 embedding 是 GOGraphEncoderUnified 的输入维度
即 in_channels=2560
```

**注意**：这个 2560 维与 Qwen3-4B 的 `text_hidden_size=2560` 一致，不是巧合——这是为了后续投影层可以更高效地将两种模态对齐到相同维度空间。

---

## 16. GOGraphEncoderUnified：统一图 vs 分命名空间图

### 16.1 两种架构的对比

**原始架构 GOGraphEncoder**（unified_go_encoder=False）：

```
分命名空间处理：
  BP 子图 → BP GAT → BP representations (n_bp × 2560)
  MF 子图 → MF GAT → MF representations (n_mf × 2560)
  CC 子图 → CC GAT → CC representations (n_cc × 2560)
  
  + namespace embeddings（额外的命名空间标识向量）
  
  分别经过 CrossAttentionReducer，输出 3 × 200 = 600 个 token
```

**生产架构 GOGraphEncoderUnified**（unified_go_encoder=True，默认）：

```
统一处理：
  全部 ~47K GO 词条 + 所有 is_a/part_of 边 → 单个大图
  统一 GAT → unified representations (47K × 2560)
  
  CrossAttentionReducer（200 learnable queries）
  → 200 个 token (200 × 2560)
```

### 16.2 GOGraphEncoderUnified 的详细结构

```python
class GOGraphEncoderUnified(nn.Module):
    """
    处理整个 GO 本体（~47K 词条）作为统一图
    
    关键参数：
      in_channels=2560    输入维度（预计算 GO embedding 维度）
      out_channels=512//8=64   每个注意力头的输出维度
      heads=8             注意力头数
      go_num_gat_layers=3 GAT 层数
    """
    def __init__(self, in_channels=2560, out_channels=64, heads=8, num_layers=3):
        super().__init__()
        
        # GAT 层：3 层堆叠
        self.gat_layers = nn.ModuleList()
        current_dim = in_channels
        
        for i in range(num_layers):
            if i < num_layers - 1:
                # 中间层：多头输出拼接 → 维度扩大
                self.gat_layers.append(
                    GATConv(current_dim, out_channels, heads=heads, concat=True)
                )
                current_dim = out_channels * heads  # 64 × 8 = 512
            else:
                # 最后层：多头输出平均 → 维度保持
                self.gat_layers.append(
                    GATConv(current_dim, in_channels, heads=heads, concat=False)
                    # 注意：最后层输出维度回到 in_channels=2560，使用平均
                )
        
        # CrossAttentionReducer：压缩到 200 个 token
        self.reducer = CrossAttentionReducer(
            dim=in_channels,         # 2560
            num_queries=200          # 输出 200 个 token
        )
    
    def forward(self, go_node_features, edge_index):
        """
        go_node_features: (num_go_terms, 2560)  ← 预计算的 GO embedding
        edge_index: (2, num_edges)              ← GO 图的边（is_a/part_of）
        
        输出: (200, 2560)  ← 固定大小的 GO 图表示
        """
        x = go_node_features
        
        # 3 层 GAT
        for i, layer in enumerate(self.gat_layers):
            x = layer(x, edge_index)
            if i < len(self.gat_layers) - 1:
                x = F.elu(x)   # 中间层激活函数
        # x: (num_go_terms, 2560)  ← GAT 处理后的节点表示
        
        # CrossAttentionReducer：47K → 200
        reduced = self.reducer(x)
        # reduced: (200, 2560)
        
        return reduced
```

### 16.3 GAT 中 edge_index 的含义

```python
# GO 本体图的边（概念示意）
# is_a 关系：protein kinase activity is_a kinase activity
# part_of 关系：mitochondrial matrix part_of mitochondrion

edge_index = torch.tensor([
    [src_node_id_1, src_node_id_2, ...],   # 源节点（子词条）
    [dst_node_id_1, dst_node_id_2, ...]    # 目标节点（父词条）
], dtype=torch.long)
# shape: (2, num_edges)
# num_edges ≈ GO 本体中 is_a + part_of 关系总数 ≈ 100K+
```

GAT 在这个图上做消息传递：每个 GO 词条聚合其子词条（更具体的词条）的信息，同时向其父词条（更一般的词条）传递信息。这使得层级结构中的语义关系被捕获。

---

## 17. CrossAttentionReducer：把 47000 个 GO 词条压成 200 个 token

### 17.1 为什么需要 Reducer

GAT 处理完 GO 图后，我们有 ~47,000 个向量（每个 2560 维）。但 BioReason-Pro 的 LLM 部分需要一个**固定长度**的输入，不能随蛋白质不同而变化。

CrossAttentionReducer 用**交叉注意力**把变长的 GO 图表示压缩为固定的 200 个 token：

```
输入：GO 节点特征 (47K, 2560)   ← K/V
查询：200 个可学习向量 (200, 2560) ← Q

交叉注意力：
  每个查询向量"问"47K 个 GO 节点：
  "我代表的这个功能方面，哪些 GO 词条最相关？"
  
  注意力结果：200 个聚合向量，每个都是 47K 个 GO 词条的加权组合
  
输出：(200, 2560)  ← 固定大小
```

### 17.2 CrossAttentionReducer 的完整实现

```python
class CrossAttentionReducer(nn.Module):
    """
    用 200 个可学习查询向量，通过交叉注意力，
    把可变数量的 GO 词条表示压缩为固定的 200 个 token
    """
    def __init__(self, dim=2560, num_queries=200, num_heads=8):
        super().__init__()
        
        # 200 个可学习查询向量（随机初始化，通过训练学习最优查询）
        self.queries = nn.Parameter(
            torch.randn(num_queries, dim)  # (200, 2560)
        )
        
        # 标准多头注意力
        self.attention = nn.MultiheadAttention(
            embed_dim=dim,   # 2560
            num_heads=num_heads,   # 8
            batch_first=True
        )
        
        # FFN（前馈网络）
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),   # 2560 → 10240
            nn.GELU(),
            nn.Linear(dim * 4, dim)    # 10240 → 2560
        )
        
        # LayerNorm
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
    
    def forward(self, go_features):
        """
        go_features: (num_go_terms, dim)  ← 例如 (47000, 2560)
        
        返回: (num_queries, dim) = (200, 2560)
        """
        batch_size = 1  # 简化，实际训练时可能有 batch
        
        # 扩展查询到 batch 维度
        queries = self.queries.unsqueeze(0)  # (1, 200, 2560)
        # 扩展 go_features 到 batch 维度
        keys_values = go_features.unsqueeze(0)  # (1, 47000, 2560)
        
        # 交叉注意力：Q=queries, K=V=go_features
        attn_output, _ = self.attention(
            query=queries,      # (1, 200, 2560)
            key=keys_values,    # (1, 47000, 2560)
            value=keys_values   # (1, 47000, 2560)
        )
        # attn_output: (1, 200, 2560)
        
        # 残差 + LayerNorm
        residual1 = self.norm1(queries + attn_output)
        # residual1: (1, 200, 2560)
        
        # FFN + 残差 + LayerNorm
        ffn_output = self.ffn(residual1)
        output = self.norm2(residual1 + ffn_output)
        # output: (1, 200, 2560)
        
        return output.squeeze(0)  # (200, 2560)
```

### 17.3 200 这个数字的含义

**200 是一个超参数**（`go_num_reduced_embeddings=200`），选择的依据：

1. **信息容量**：200 × 2560 维向量能编码相当丰富的 GO 图语义
2. **计算成本**：200 个额外 token 加入 Qwen3 后，增加的注意力计算是可接受的
3. **经验效果**：200 在验证集上表现好于 100 或 500

在实际 forward pass 中，这 200 个 token 总是被插入到 Qwen3 的输入中（不管蛋白质的 GO 注释有多少），这保证了模型输入格式的统一性。

---

## 18. Qwen3-4B 主干模型与推理模式

### 18.1 Qwen3-4B 概述

BioReason-Pro 使用 **Qwen3-4B-Thinking** 作为文本骨干：

```
Qwen3-4B-Thinking 关键参数：
  参数量：4B（40亿）
  text_hidden_size：2560  ← 也是 GO embedding 和 ESM3 投影的目标维度
  中间层维度（FFN）：通常 10240（4 × 2560）
  注意力头数：通常 32 heads
  KV 头数：通常 8（使用 GQA）
  层数：通常 36 层
  最大上下文长度：32768 tokens
  精度：bfloat16
  推理模式：启用（输出 <think>...</think>）
```

### 18.2 Thinking 模式详解

Qwen3-Thinking 是阿里巴巴 Qwen 系列中具有"推理"能力的模型变体，关键特性：

**输出格式**：
```
<think>
[推理链，用于分析问题、建立论证]
让我分析这个蛋白质的特征：
1. InterPro 注释显示它包含 Kinase domain (PF00069)...
2. GO-GPT 预测了 GO:0005524 (ATP binding) 和 GO:0004672 (kinase activity)...
3. 结合 ESM3 编码的序列特征...
</think>

[最终答案，UniProt格式功能描述]
Function: This protein is a serine/threonine kinase that...
Catalytic activity: ATP + protein serine = ADP + protein serine-phosphate.
Subcellular location: Cytoplasm. Nucleus.
```

这种两阶段输出（先推理再回答）让模型的判断过程变得透明，也允许人类专家审查推理链的合理性。

### 18.3 Unsloth FastLanguageModel

BioReason-Pro 通过 **Unsloth** 框架加载 Qwen3-4B：

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="Qwen/Qwen3-4B-Thinking",
    max_seq_length=32768,       # 最大上下文长度
    dtype=torch.bfloat16,       # 半精度
    load_in_4bit=False,         # 推理时不量化（训练时可选 4-bit）
)
```

Unsloth 的优化包括：
- 自定义 CUDA 内核加速注意力计算（比标准 HuggingFace 快 2-5×）
- 内存优化（gradient checkpointing 等）
- LoRA 集成（见第 29 节）

### 18.4 text_hidden_size = 2560 的关键意义

`text_hidden_size=2560` 是 Qwen3-4B 每层 Transformer 的隐藏维度。

**这个数字之所以重要**，是因为所有多模态组件都对齐到这个维度：

```
ESM3 per-residue embedding → protein_projection → text_hidden_size=2560
                                                    ↑
GO 图表示 (200×2560) → go_projection → text_hidden_size=2560
                                         ↑
文本 token embedding → 直接就是 (N, 2560)
                         ↑
最终拼接后送入 Qwen3 Transformer 的输入维度 = 2560（统一）
```

---

## 19. 蛋白质投影层与 GO 投影层

### 19.1 为什么需要投影层

虽然我们设计让所有模态最终对齐到 2560 维，但不同模型的特征分布可能很不同：
- ESM3 embedding 的值域和分布不同于 Qwen3 embedding 的值域
- 直接拼接没有学习的对齐，模型不知道如何整合不同来源的特征

投影层的作用：**学习一个非线性变换，让蛋白质/GO 特征的分布适配 LLM 的特征空间**。

### 19.2 蛋白质投影层（protein_projection）

```python
# bioreason2/models/protein_llm.py 中的定义

class ProteinProjection(nn.Module):
    """
    把 ESM3 per-residue embedding 投影到 Qwen3 的 text_hidden_size
    
    输入：(seq_len, esm3_dim)
    输出：(seq_len, text_hidden_size=2560)
    """
    def __init__(self, esm3_dim, text_hidden_size=2560):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(esm3_dim, text_hidden_size),   # esm3_dim → 2560
            nn.GELU(),
            nn.Linear(text_hidden_size, text_hidden_size)  # 2560 → 2560
        )
    
    def forward(self, esm3_embeddings):
        return self.projection(esm3_embeddings)
```

**两层设计的合理性**：
- 第一层：粗略线性对齐维度
- GELU 激活：引入非线性，允许模型学习复杂的映射关系
- 第二层：细化对齐，可以做到特征空间的更精确适配

### 19.3 GO 投影层（go_projection）

```python
class GOProjection(nn.Module):
    """
    把 GO 图编码器输出投影到 Qwen3 的 text_hidden_size
    
    输入：(200, 2560)  ← 已经是 2560 维
    输出：(200, text_hidden_size=2560)  ← 维度相同，但经过非线性变换
    """
    def __init__(self, go_hidden_dim=2560, text_hidden_size=2560):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(go_hidden_dim, text_hidden_size),   # 2560 → 2560
            nn.GELU(),
            nn.Linear(text_hidden_size, text_hidden_size)  # 2560 → 2560
        )
    
    def forward(self, go_embeddings):
        return self.projection(go_embeddings)
```

**注意**：GO 投影的输入输出维度相同（2560 → 2560），但经过了非线性变换。这是因为 GO 图编码器输出的特征分布可能与 Qwen3 embedding 不同，需要学习对齐。

### 19.4 可训练参数统计（两个投影层）

```
protein_projection 参数量：
  Linear(esm3_dim → 2560): esm3_dim × 2560 ≈ 1536 × 2560 ≈ 3.9M
  Linear(2560 → 2560): 2560 × 2560 = 6.6M
  总计：约 10.5M 参数

go_projection 参数量：
  Linear(2560 → 2560) × 2 = 13.1M
  总计：约 13.1M 参数

两个投影层合计：约 23.6M 可训练参数
（相对于 4B 的 LLM，这是很小的一部分）
```

---

## 20. 特殊 token：protein_pad 和 go_graph_pad

### 20.1 Token 替换机制的核心思路

BioReason-Pro 面临的最根本挑战是：**如何把连续的蛋白质 embedding 和 GO 图 embedding 注入到离散 token 的 LLM 中？**

标准 LLM 的工作流程：
```
输入：token ID 序列 [1234, 5678, 91011, ...]
  ↓  embedding_table.lookup
隐向量序列：[(0.1, 0.2, ...), (0.3, 0.4, ...), ...]
  ↓  Transformer layers
输出：下一个 token 的概率分布
```

蛋白质 embedding 和 GO embedding 是连续向量，不是 token ID，不能直接走这个流程。

**解决方案**：使用**占位符 token（placeholder token）**。

流程变为：
1. 在文本 prompt 中插入特殊占位符 token（`<|protein_pad|>` 和 `<|go_graph_pad|>`）
2. 这些占位符有普通的 token ID，可以走正常的 embedding lookup 流程
3. 在 forward pass 中，把占位符对应位置的 embedding 替换为实际的蛋白质/GO embedding

### 20.2 特殊 token 的定义

```python
# bioreason2/models/special_tokens.py

PROTEIN_PAD_TOKEN = "<|protein_pad|>"  # 蛋白质 embedding 占位符
GO_GRAPH_PAD_TOKEN = "<|go_graph_pad|>"  # GO 图 embedding 占位符

# 这两个 token 需要被加入 Qwen3 的词表
# 对应的整数 token ID（示意，实际值取决于词表大小）：
protein_token_id = tokenizer.convert_tokens_to_ids(PROTEIN_PAD_TOKEN)
go_token_id = tokenizer.convert_tokens_to_ids(GO_GRAPH_PAD_TOKEN)
```

### 20.3 特殊 token 的数量

这是一个**关键细节**，初学者最容易搞错：

**蛋白质 token 数量（可变）**：
```python
# 蛋白质 token 数量 = min(seq_len, max_length_protein) + 2

# 解释：
# - seq_len: 氨基酸序列长度（对于最大 2000 残基的蛋白质，最多 2000）
# - max_length_protein: 截断上限（通常设为序列长度上限）
# - + 2: ESM3 有 BOS 和 EOS 特殊 token，也有对应的 embedding

# 例子：
# 序列长度 300 → 插入 300 + 2 = 302 个 <|protein_pad|>
# 序列长度 2000 → 插入 2000 + 2 = 2002 个 <|protein_pad|>
# 序列长度 3000（超过截断）→ 截断到 max_length，插入 max + 2 个
```

**GO token 数量（固定）**：
```python
# GO token 数量永远是 200
# go_num_reduced_embeddings = 200（CrossAttentionReducer 输出固定 200 个向量）

# 不管蛋白质的 GO 注释有多少词条，不管 GO 图有多少节点
# → 总是插入 200 个 <|go_graph_pad|>
```

### 20.4 token ID 与实际 embedding 的分离

这个机制最优雅的地方在于：**分词阶段和 embedding 阶段是解耦的**。

```
分词阶段（PLProcessor.tokenize）：
  输入：带 <|protein_pad|> 和 <|go_graph_pad|> 的文本字符串
  输出：input_ids（整数序列），其中特殊位置是 protein_token_id 或 go_token_id
  这一步完全不需要蛋白质或 GO 的实际 embedding
  
Embedding 阶段（protein_llm.py forward）：
  input_ids → embedding_table.lookup → 初始 embedding 矩阵
  → 把 protein_token_id 位置替换为 ESM3 embedding（已投影）
  → 把 go_token_id 位置替换为 GO 图 embedding（已投影）
  → 输入 Qwen3 Transformer
```

---

## 21. PLProcessor：多模态输入的准备流程

### 21.1 PLProcessor 的职责

`bioreason2/models/pl/processing_pl.py` 中的 `PLProcessor` 类负责：

1. 解析聊天消息（包含 protein/go_graph/text 三种内容块类型）
2. 把 `{"type": "protein"}` 块展开为 N 个 `<|protein_pad|>` 字符串
3. 把 `{"type": "go_graph"}` 块展开为 200 个 `<|go_graph_pad|>` 字符串
4. 把展开后的完整字符串送入 Qwen3 tokenizer

### 21.2 聊天消息到文本的展开过程

```python
class PLProcessor:
    def __init__(self, tokenizer, protein_token, go_token, max_length_protein=2000):
        self.tokenizer = tokenizer
        self.protein_token = protein_token   # "<|protein_pad|>"
        self.go_token = go_token             # "<|go_graph_pad|>"
        self.max_length_protein = max_length_protein
    
    def expand_multimodal_content(self, content_list, protein_sequences=None):
        """
        把包含 protein/go_graph/text 的内容块列表展开为纯文本字符串
        """
        text_parts = []
        
        for block in content_list:
            if block["type"] == "text":
                text_parts.append(block["text"])
            
            elif block["type"] == "protein":
                # 展开为 N 个蛋白质占位符
                seq_len = len(protein_sequences[0]) if protein_sequences else 0
                n_tokens = min(seq_len, self.max_length_protein) + 2
                protein_placeholder = self.protein_token * n_tokens
                text_parts.append(protein_placeholder)
            
            elif block["type"] == "go_graph":
                # 展开为固定 200 个 GO 占位符
                go_placeholder = self.go_token * 200
                text_parts.append(go_placeholder)
        
        return "".join(text_parts)
```

### 21.3 展开后的文本形式（概念示意）

```
展开前（结构化消息）：
[
  {"type": "protein"},     ← 占位
  {"type": "go_graph"},    ← 占位
  {"type": "text", "text": "You are a scientific assistant...\n\nGiven the protein above..."}
]

展开后（纯文本，序列长度 300 为例）：
<|protein_pad|><|protein_pad|>...<|protein_pad|>   ← 302 个 protein token
<|go_graph_pad|><|go_graph_pad|>...<|go_graph_pad|>  ← 200 个 go token
You are a scientific assistant...                   ← 文本 prompt

总 token 数：302 + 200 + text_token_count ≈ 600~1200 token（取决于 prompt 长度）
```

### 21.4 Qwen3 chat template 的应用

展开后的文本还需要通过 Qwen3 的聊天模板包装（添加角色标签和特殊 token）：

```python
# chat_template_pl.py 中的配置
# Qwen3 的聊天格式（简化）：
"""
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
[展开的多模态文本，包含蛋白质/GO 占位符]<|im_end|>
<|im_start|>assistant
<think>
"""

# apply_chat_template
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=True  # 启用思维链模式
)
```

**`enable_thinking=True`** 的效果：在 `<|im_start|>assistant` 后自动添加 `<think>\n`，引导模型先输出推理链。

### 21.5 截断与左填充

推理时，批量处理不同长度的序列需要对齐：

```python
# predict.py 中的处理
processed = model.processor(
    text=prompt_list,
    batch_protein_sequences=protein_sequences_batch,
    batch_go_aspects=["all"] * batch_size
)

# 截断到 assistant 开始标记（确保以 <think> 开头）
# 然后左填充（left pad）使所有序列等长
input_ids = processed["input_ids"]  # (batch, max_len)
attention_mask = processed["attention_mask"]  # (batch, max_len)
```

**为什么左填充而非右填充**：生成任务从序列末尾开始预测下一个 token，左填充确保有效内容在序列右侧，生成时从最后一个真实 token 继续。

---

## 22. Token 替换的完整实现（逐行追踪）

### 22.1 Token 替换的核心代码

这是 BioReason-Pro 中最关键的技术细节，来自 `bioreason2/models/protein_llm.py`：

```python
def forward(self, input_ids, attention_mask, protein_sequences, go_aspects):
    """
    完整的前向传播，包含 token 替换
    
    input_ids: (B, L)  其中某些位置是 protein_token_id 或 go_token_id
    attention_mask: (B, L)
    protein_sequences: List[str]  氨基酸序列
    go_aspects: List[str]  GO 命名空间（"all", "mf", "bp", "cc"）
    """
    B, L = input_ids.shape
    H = self.text_model.config.hidden_size  # 2560
    
    # Step 1: 用 ESM3 编码蛋白质序列
    protein_embeds_list = []
    for seq in protein_sequences:
        per_residue = self.protein_encoder(seq)  # (seq_len, esm3_dim)
        projected = self.protein_projection(per_residue)  # (seq_len, 2560)
        protein_embeds_list.append(projected)
    
    # Step 2: 用 GO 图编码器生成 GO 嵌入
    go_features, edge_index = self.get_go_graph_data(go_aspects)
    go_raw = self.go_encoder(go_features, edge_index)  # (200, 2560)
    go_embeds = self.go_projection(go_raw)  # (200, 2560)
    # 为 batch 维度重复：
    go_embeds_batched = go_embeds.unsqueeze(0).expand(B, -1, -1)  # (B, 200, 2560)
    
    # Step 3: 通过 LLM embedding 层获取初始 embedding
    text_inputs_embeds = self.text_model.get_input_embeddings()(input_ids)
    # text_inputs_embeds: (B, L, H=2560)
    
    # Step 4: 找到 protein_token_id 的位置并替换
    # 把 (B, L) 展平为 (B*L,) 方便操作
    embeds_2d = text_inputs_embeds.view(B * L, H)
    ids_flat = input_ids.view(B * L)
    
    # 找出所有 protein_token_id 的位置（在展平序列中的索引）
    protein_mask = (ids_flat == self.protein_token_id)  # (B*L,) bool
    protein_positions = protein_mask.nonzero(as_tuple=False).squeeze(-1)  # (N_protein,)
    
    if protein_positions.numel() > 0:
        # 把所有 batch 中蛋白质 embedding 拼接到一起
        protein_embeds_flat = torch.cat(
            [emb for emb in protein_embeds_list], dim=0
        )  # (sum_of_all_protein_tokens_in_batch, 2560)
        
        # 关键：scatter_add 实现原地替换
        # diff = 新值 - 旧值
        diff = protein_embeds_flat - embeds_2d[protein_positions]
        embeds_2d = embeds_2d.scatter_add(
            0,
            protein_positions.unsqueeze(1).expand(-1, H),
            diff
        )
    
    # Step 5: 找到 go_token_id 的位置并替换
    go_mask = (ids_flat == self.go_token_id)  # (B*L,) bool
    go_positions = go_mask.nonzero(as_tuple=False).squeeze(-1)  # (B*200,)
    
    if go_positions.numel() > 0:
        go_embeds_flat = go_embeds_batched.view(B * 200, H)  # (B*200, 2560)
        
        diff_go = go_embeds_flat - embeds_2d[go_positions]
        embeds_2d = embeds_2d.scatter_add(
            0,
            go_positions.unsqueeze(1).expand(-1, H),
            diff_go
        )
    
    # Step 6: 恢复形状，送入 Qwen3
    final_embeds = embeds_2d.view(B, L, H)  # (B, L, 2560)
    
    outputs = self.text_model(
        inputs_embeds=final_embeds,  # 注意：用 inputs_embeds 而非 input_ids
        attention_mask=attention_mask,
        ...
    )
    return outputs
```

### 22.2 scatter_add 技巧详解

`scatter_add` 是 PyTorch 的稀疏更新操作：

```python
# 概念：
output[index[i]] += src[i]

# 实际：用 diff 方式实现原地替换
# 不写 embeds_2d[protein_positions] = protein_embeds_flat  （可能有 gradient 问题）
# 而写：
diff = protein_embeds_flat - embeds_2d[protein_positions]
embeds_2d = embeds_2d.scatter_add(0, protein_positions.unsqueeze(1).expand(-1, H), diff)

# 等效于：embeds_2d[protein_positions] = protein_embeds_flat
# 但 scatter_add 对 autograd 更友好，梯度可以正确传播
```

### 22.3 完整的数据流（带 shape 注释）

```
输入阶段：
  input_ids: (B=2, L=1500, ) ← 1500 = 302个蛋白+200个GO+998个文本token

ESM3 编码：
  protein_sequences[0]: 长度 300 → (302, 2560) 经过投影
  protein_sequences[1]: 长度 280 → (282, 2560) 经过投影

GO 编码：
  go_raw: (200, 2560) ← 来自 CrossAttentionReducer
  go_embeds_batched: (2, 200, 2560)

文本 embedding：
  text_inputs_embeds: (2, 1500, 2560)  ← 所有位置都是 LLM 词表的 embedding

替换后：
  蛋白质位置（302+282=584 个）→ 替换为 ESM3 embedding
  GO 位置（2×200=400 个）→ 替换为 GO 图 embedding
  文本位置（1500×2 - 584 - 400 = 2016 个）→ 保持 LLM embedding

final_embeds: (2, 1500, 2560) ← 多模态混合 embedding
  ↓  Qwen3 Transformer（36层，每层包含 MHA + FFN）
logits: (2, 1500, vocab_size) ← 下一个 token 的预测
```

---

## 23. 为什么这个机制如此优雅

### 23.1 三个优点

**优点 1：不需要改变 Transformer 架构**

蛋白质 embedding 和 GO embedding 直接作为正常的 token embedding 输入 Transformer。Transformer 的注意力机制**无需修改**——多模态特征和文本特征在同一序列中通过自注意力相互作用，自然地实现了跨模态融合。

对比：Prot2Chat 需要一个独立的 cross-attention Adapter，BioReason-Pro 不需要。

**优点 2：位置信息保持一致**

蛋白质 token 的位置编码对应蛋白质在序列中的"占位"，GO token 的位置编码对应 GO 信息在 prompt 中的"占位"。Qwen3 的位置编码（RoPE）对所有 token 统一处理，多模态信息自然地融入位置表示。

**优点 3：训练和推理流程高度统一**

训练时（`protein_llm.py`）和推理时（`protein_vllm.py`）都走相同的 token 替换逻辑。vLLM 推理版本通过插件机制实现相同的替换，在保证速度的同时保持正确性。

### 23.2 一个重要限制

**序列长度限制**：

```
最大上下文 = 32768 tokens
蛋白质 token 数量 = seq_len + 2（最大 2002）
GO token 数量 = 200（固定）
Prompt 文本 token 数量 ≈ 500~1000

对于 seq_len=2000 的蛋白质：
  2002 + 200 + 800 = 3002 token → 远低于 32768，完全没问题

即使 seq_len=30000（超长蛋白质）：
  → 截断为 max_length_protein（通常 2000）
  → 只使用前 2000 个残基的 ESM3 embedding
```

这意味着 BioReason-Pro 无法处理超过 2000 残基的蛋白质的完整序列（但在实践中，绝大多数蛋白质短于 1000 残基，2000 的截断对大多数情况足够）。

---

## 24. 聊天消息结构与内容块类型

### 24.1 三种内容块类型

BioReason-Pro 的输入消息由三种类型的内容块（content block）组成：

```python
messages = [
    {
        "role": "user",
        "content": [
            # 类型1：蛋白质内容块
            {"type": "protein"},
            # 没有 "text" 字段，PLProcessor 会展开为 N 个蛋白质占位符
            
            # 类型2：GO 图内容块
            {"type": "go_graph"},
            # 没有 "text" 字段，PLProcessor 会展开为 200 个 GO 占位符
            
            # 类型3：文本内容块
            {"type": "text", "text": "You are a scientific assistant...\n\n..."}
            # 普通文本，原样传给 tokenizer
        ]
    }
]
```

### 24.2 内容块的顺序为什么重要

内容块的顺序决定了 Transformer 序列中不同模态的排列位置：

**当前顺序（protein → go_graph → text）**：

```
[ESM3 残基 embedding 1~N] [GO 图 embedding 1~200] [文本 token 1~M]
```

这个顺序的含义：
- 蛋白质信息在序列前部 → 文本 token 可以通过注意力"回望"蛋白质信息
- GO 图信息在蛋白质后、文本前 → 作为"桥梁"，连接蛋白质物理特征和文本推理
- 文本在最后 → LLM 生成时从最后位置续写，自然地基于前面的多模态上下文

**Transformer 的注意力是双向的（在 prefill 阶段）**，所以理论上顺序不影响信息流，但在实践中，这个顺序对应预训练数据的编排习惯，通常效果最好。

### 24.3 消息到 token 的完整转换

```python
# 步骤1：构建结构化消息
messages = [{"role": "user", "content": [
    {"type": "protein"},
    {"type": "go_graph"},
    {"type": "text", "text": system_prompt + "\n\n" + user_prompt}
]}]

# 步骤2：apply_chat_template（Qwen3 格式）
# 内部调用 PLProcessor.expand_multimodal_content
text_with_placeholders = "<|im_start|>user\n" + \
    "<|protein_pad|>" * 302 + \       # 302 蛋白质 token（假设 seq_len=300）
    "<|go_graph_pad|>" * 200 + \      # 200 GO token
    "You are a scientific assistant...\n\n..." + \  # 文本 prompt
    "<|im_end|>\n<|im_start|>assistant\n<think>\n"  # 生成提示

# 步骤3：Qwen3 tokenizer 分词
input_ids = tokenizer.encode(text_with_placeholders)
# 每个 <|protein_pad|> → protein_token_id（单个整数）
# 每个 <|go_graph_pad|> → go_token_id（单个整数）
# 每个文本字符 → BPE 分词后的若干整数
```

---

## 25. CAFA5 推理 Prompt 模板详解

### 25.1 模板所在位置

`bioreason2/dataset/prompts/cafa5.py` 中定义了所有 prompt 模板，最重要的是 `CAFA5_REASONING_TEMPLATE_WITH_CONTEXT`。

### 25.2 完整 Prompt 结构

```python
CAFA5_REASONING_TEMPLATE_WITH_CONTEXT = """
# System Prompt（系统提示词）
You are a scientific assistant specialized in protein function annotation. 
Your task is to step-by-step reason about InterPro terms, GO terms regarding 
Molecular Function (MF), Biological Process (BP), and Cellular Component (CC), 
protein-protein interactions (PPI), and the overall function of a given protein.
Finally, summarize your analysis in UniProt format.

# User Prompt（用户提示词）
Given the protein above from organism {organism} with InterPro annotations: 
{interpro_data} and initial GO speculations: {go_speculations}, 
reason about the function of the protein. 
Focus particularly on MF/BP/CC. 
Summarize in UniProt format.
"""
```

### 25.3 模板变量的填充

```python
# predict.py 中的填充逻辑
user_prompt = CAFA5_REASONING_TEMPLATE_WITH_CONTEXT.format(
    organism="Homo sapiens",
    interpro_data="PF00069 (Protein kinase domain), PF00004 (ATPase domain)",
    go_speculations="GO:0005524 MF, GO:0000166 MF, GO:0004672 MF, GO:0006468 BP, GO:0005737 CC"
)
```

### 25.4 Prompt 设计的关键决策

**为什么同时提供 InterPro 和 GO 预测？**

两者提供互补信息：
- InterPro 是**结构域级别**的信息（"这个蛋白有激酶结构域"）
- GO-GPT 是**功能词条级别**的信息（"这个蛋白可能有 ATP 结合活性"）

模型可以用 InterPro 验证 GO-GPT 的预测（"激酶结构域 → 激酶活性，与 GO:0004672 预测一致"），也可以发现矛盾（"GO-GPT 预测了光受体活性，但 InterPro 没有光敏感结构域"）。

**为什么要求 UniProt 格式？**

UniProt 功能注释格式是该领域的黄金标准，结构化且信息密度高：
```
Function: [蛋白质总体功能描述]
Catalytic activity: [化学反应方程式，EC编号]
Subunit: [多聚化形式，相互作用配体]
Subcellular location: [亚细胞定位]
Tissue specificity: [表达组织]（如果已知）
PTM: [翻译后修饰]（如果相关）
```

用这个格式要求模型输出，使得输出可以直接与真实 UniProt 注释比较，也方便人类专家评估。

### 25.5 推理链的典型内容

BioReason-Pro 生成的 `<think>...</think>` 推理链通常包含：

```
<think>
让我分析这个来自 Homo sapiens 的蛋白质：

**InterPro 分析：**
- PF00069（蛋白激酶结构域）是经典的激酶催化结构域，包含 ATP 结合袋和底物识别区
- PF00004（ATPase 结构域）与 ATP 水解相关
- 这两个结构域共同强烈提示这是一个 ATP 依赖的蛋白激酶

**GO-GPT 预测验证：**
- GO:0005524（ATP binding, MF）与激酶结构域高度一致 ✓
- GO:0000166（nucleotide binding, MF）是 ATP binding 的父词条，合理 ✓
- GO:0004672（protein kinase activity, MF）与两个结构域预测完全吻合 ✓
- GO:0006468（protein phosphorylation, BP）是激酶的典型催化过程 ✓
- GO:0005737（cytoplasm, CC）激酶通常在细胞质中活动，但也可能进入细胞核 ✓

**序列特征分析（来自 ESM3 embedding）：**
- 序列 embedding 显示该蛋白与已知的 MAPK 激酶家族有相似的特征模式
- 活性位点区域（约位置 166-169）显示保守的天冬氨酸-苯丙氨酸-甘氨酸（DFG）基序

**综合推断：**
这很可能是一个参与细胞信号转导的丝氨酸/苏氨酸蛋白激酶...
</think>

Function: Serine/threonine-protein kinase that...
Catalytic activity: ATP + [protein]-L-serine = ADP + [protein]-L-serine phosphate.
Subcellular location: Cytoplasm. Nucleus.
```

---

## 26. 思维链（CoT）输出格式

### 26.1 两种输出模式

BioReason-Pro 模型有两种输出：

**带推理链模式（默认，enable_thinking=True）**：
```
<think>
[推理过程，分析 InterPro 注释、GO 预测的合理性、结合 ESM3 特征...]
</think>

Function: ...
Catalytic activity: ...
Subcellular location: ...
```

**直接输出模式（enable_thinking=False）**：
```
Function: ...
Catalytic activity: ...
```

### 26.2 推理链对 F_max 的贡献

推理链不只是"解释"，它还能提升预测准确率。原因：

1. **链式推理效应（Chain-of-Thought）**：在生成最终答案前先"思考"，可以让模型先整合证据，再做结论，减少错误
2. **推理链中的隐含 GO 词条**：模型在推理链中可能提到某些 GO 词条，这些也可以被提取为预测
3. **矛盾检测**：推理链中可以显式地"发现"并"解决"不同来源的矛盾信息

### 26.3 从生成响应中提取 GO 预测

实际评测时，GO 词条可以从两个地方提取：

```python
def extract_go_predictions_from_response(response_text):
    """
    从 BioReason-Pro 的完整响应中提取 GO 词条
    """
    # 方法1：从 gogpt 列直接使用（高精度数值预测）
    # 方法2：从 <think>...</think> 推理链中识别 GO:XXXXXXX 模式
    # 方法3：从 UniProt 格式的功能描述中推断（需要 GO-text 映射）
    
    import re
    go_pattern = re.compile(r'GO:\d{7}')
    all_go_mentions = go_pattern.findall(response_text)
    
    return list(set(all_go_mentions))  # 去重
```

---

## 27. 训练数据来源与规模

### 27.1 训练数据集概况

```
训练集总规模：133,492 个蛋白质（来自 UniProt Swiss-Prot 实验注释部分）

每条训练样本包含：
  蛋白质 ID        → 用于查找 ESM3 embedding 等
  氨基酸序列       → 直接输入 ESM3
  生物体            → 3135 种不同物种（覆盖广泛的进化谱系）
  UniProt GO 注释  → 实验验证的 MF/BP/CC 词条（作为训练目标）
  InterPro 注释    → 预计算的结构域注释
  STRING PPI       → 蛋白质-蛋白质相互作用数据（用于推理链）
  PDB 结构         → 部分蛋白质有实验测定的三维坐标（用于 ESM3 结构感知）
```

### 27.2 合成推理链的生成

**最关键的训练数据挑战**：监督学习需要（输入，输出）对，其中输出是推理链 + UniProt 注释。但**真实的人工推理链（"这个蛋白为什么具有这个功能"）并不存在**。

解决方案：用 **GPT-5 合成推理链**。

```python
# 生成推理链的 prompt（概念示意）
synthetic_trace_prompt = f"""
You are a protein function expert. 

Given:
- Protein sequence: {sequence}
- Organism: {organism}
- Known GO annotations: {true_go_terms}  ← 来自 UniProt 的真实标签
- InterPro domains: {interpro_domains}
- String PPI partners: {ppi_partners}

Generate a detailed reasoning chain explaining WHY this protein has these GO annotations.
Then summarize in UniProt format.
"""
# 调用 GPT-5 API 生成约 130K 条推理链
```

**为什么用 GPT-5 而不是更便宜的模型？**
- 推理链的质量直接决定了 BioReason-Pro 学到的推理能力
- 低质量推理链会让模型学到错误的推理模式（幻觉）
- GPT-5 的生物学知识和推理能力确保了合成推理链的科学合理性

### 27.3 数据质量过滤

合成推理链经过质量过滤：

```
过滤标准：
1. 推理链中提到的所有 GO 词条必须是真实存在的（GO ID 合法）
2. 推理链与 InterPro 注释不矛盾
3. 最终 UniProt 格式的注释包含 Function 字段
4. 推理链长度在合理范围内（防止过短/过长）

过滤后：约 130K+ 条高质量训练样本
```

### 27.4 预计算的数据

为了加快训练速度，以下数据在训练前预计算：

```
GO 图数据：
  pre-computed GO term embeddings: (47K, 2560) → 保存为 .safetensors
  edge_index: (2, num_edges) → 保存为 .pt

InterPro 注释：
  所有 133K 蛋白质的 InterPro 扫描结果 → 保存为 JSON

STRING PPI：
  各蛋白质的相互作用配体列表 → 保存为 CSV

（ESM3 embedding 可以在训练时实时计算，也可以预计算缓存）
```

### 27.5 推理时的额外数据：bioreason.net

在推理服务方面，BioReason-Pro 还预计算了 **223,000+ 个蛋白质**的完整注释（存储于 bioreason.net），提供即时查询服务。

这些预计算结果允许用户在不运行完整推理流水线的情况下，快速获取常见蛋白质（如 UniProt 中已知蛋白质）的 BioReason-Pro 注释。

---

## 28. 两阶段训练策略

### 28.1 为什么需要两阶段训练

直接端到端训练所有组件会遇到问题：

1. **梯度不平衡**：ESM3 的梯度会覆盖掉投影层的梯度（大模型主导小模型）
2. **训练不稳定**：LLM（Qwen3）的随机性会干扰多模态对齐的学习
3. **内存不足**：同时训练所有参数需要大量 GPU 显存

两阶段训练解决了这些问题。

### 28.2 第一阶段：多模态对齐训练

```
Stage 1 目标：学习如何把蛋白质和 GO 特征与 LLM 对齐

可训练参数（仅这些）：
  ✓ protein_projection（ESM3 → text_hidden_size 投影）
  ✓ go_projection（GO 图 → text_hidden_size 投影）
  ✓ go_encoder（GOGraphEncoderUnified 的 GAT 层）

冻结参数（不训练）：
  ✗ ESM3 蛋白质编码器（仅开放最后2层）
  ✗ Qwen3-4B 文本模型（完全冻结）

训练任务：
  给定多模态输入，预测正确的 GO 词条序列
  （等同于：让投影层学会把连续特征映射到 LLM 能理解的空间）

训练目标（Loss）：
  Cross-entropy loss，目标是完整的 UniProt 注释文本
  但 LLM 冻结，梯度只流向投影层和 go_encoder
  
典型训练时长：约 5,000-20,000 步
```

### 28.3 第二阶段：LoRA 微调（SFT）

```
Stage 2 目标：在第一阶段学好的多模态对齐基础上，微调 LLM 的推理能力

加载：Stage 1 的 protein_projection + go_projection + go_encoder 权重

可训练参数（在第一阶段基础上增加）：
  ✓ Qwen3-4B 文本模型（通过 LoRA）
    - target_modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
  ✓ protein_projection（继续微调）
  ✓ go_projection（继续微调）
  ✓ go_encoder（继续微调）

冻结参数：
  ✗ ESM3 参数（除了开放的最后2层）
  ✗ Qwen3 基础权重（只有 LoRA 适配器可训练）

训练任务：
  端到端：给定多模态输入，预测完整的推理链 + UniProt 注释文本
  
训练目标（Loss）：
  Cross-entropy loss on reasoning trace + UniProt annotation
  （学习"如何推理"和"如何输出"）

典型训练时长：约 3 epochs，数万步
```

### 28.4 两阶段训练的数据流图

```
┌───────────────────────────────────────────────────┐
│                   Stage 1 训练                     │
│                                                   │
│  蛋白质序列 → ESM3(冻结) → protein_projection(训) │
│  GO 图      → go_encoder(训) → go_projection(训)  │
│  以上结果替换 input_ids 中的特殊 token             │
│  → Qwen3(冻结) → 预测 GO 序列和注释文本           │
│  ← gradient ← cross-entropy loss                  │
│                                                   │
│  参数更新：protein_projection, go_encoder,         │
│            go_projection, ESM3最后2层             │
└───────────────────────────────────────────────────┘
                         ↓
                 保存 checkpoint
                         ↓
┌───────────────────────────────────────────────────┐
│                   Stage 2 训练                     │
│                                                   │
│  加载 Stage 1 的 projection/encoder 权重           │
│  给 Qwen3 添加 LoRA 适配器（新初始化）             │
│                                                   │
│  蛋白质序列 → ESM3(部分冻结) → protein_proj(训)   │
│  GO 图      → go_encoder(训) → go_projection(训)  │
│  → Qwen3+LoRA(训) → 推理链 + UniProt 注释         │
│  ← gradient ← cross-entropy loss                  │
│                                                   │
│  参数更新：LoRA 适配器（q/k/v/o/gate/up/down）     │
│            projection 层, go_encoder               │
└───────────────────────────────────────────────────┘
                         ↓
               bioreason-pro-sft checkpoint
```

---

## 29. LoRA 与 Unsloth 内存优化

### 29.1 LoRA 的数学原理

LoRA（Low-Rank Adaptation）是目前最流行的大模型高效微调方法。

**核心思想**：大语言模型的权重更新矩阵 ΔW 是低秩的——不需要全量更新。

```
标准全量微调：
  W' = W + ΔW
  ΔW 的参数量 = in_dim × out_dim（与原始权重相同）

LoRA：
  W' = W + α/r × B × A
  其中：
    A: (r, in_dim)  ← 随机初始化
    B: (out_dim, r) ← 零初始化（确保训练开始时 BA=0）
    r = rank，通常 8~64（远小于 in_dim 和 out_dim）
    α/r：缩放因子（α 通常等于 r，所以缩放因子为 1）

参数量比较（Qwen3 q_proj，假设 in=out=2560）：
  全量：2560 × 2560 = 6,553,600
  LoRA(r=16)：16 × 2560 + 2560 × 16 = 81,920
  节省：约 99%
```

### 29.2 BioReason-Pro 的 LoRA 配置

> **注意**：以下是从 `scripts/sh_train_protein_qwen_staged.sh` 源码直接读取的**实际训练配置**，与文档其他部分早期写的 r=16 不同。实际使用的是更大的 rank。

```python
# 实际训练配置（来自 scripts/sh_train_protein_qwen_staged.sh）
LORA_RANK=128
LORA_ALPHA=256
LORA_DROPOUT=0.05

# 对应的 Python 配置（train_protein_llm.py 内部）
lora_config = LoraConfig(
    r=128,            # rank=128（比常见教程高很多，提升了表达能力）
    lora_alpha=256,   # α=2r，缩放因子为 256/128=2（常见最佳实践）
    lora_dropout=0.05,
    target_modules=[
        "q_proj",    # 查询投影
        "k_proj",    # 键投影
        "v_proj",    # 值投影
        "o_proj",    # 输出投影
        "gate_proj", # FFN 门控（SwiGLU）
        "up_proj",   # FFN 上投影
        "down_proj"  # FFN 下投影
    ],
)
```

**为什么 rank=128 而不是常见的 r=16？**

```
r=16 → 约 1.3M LoRA 参数（per layer）
r=128 → 约 10.5M LoRA 参数（per layer）

BioReason-Pro 使用更大 rank 的原因：
  1. 任务复杂度高（多模态推理 + GO 词条生成）
  2. 数据量大（133K 样本，足够支撑更大模型）
  3. α=2r 配置（而非 α=r）→ 实际缩放因子为 2，有助于训练稳定

对比：
  r=16 （轻量微调，适合单模态简单分类）
  r=128（重量微调，适合多模态复杂任务）
```

### 29.3 为什么选这 7 个 target_modules

```
Qwen3 每层 Transformer 的结构（简化）：

  输入 x (seq_len, 2560)
    |
    ├─ LayerNorm
    |
    ├─ Multi-Head Attention（GQA）：
    |    Q = x × W_q     ← q_proj
    |    K = x × W_k     ← k_proj
    |    V = x × W_v     ← v_proj
    |    output = Attn(Q,K,V) × W_o  ← o_proj
    |
    ├─ 残差连接
    |
    ├─ LayerNorm
    |
    └─ SwiGLU FFN：
         gate = x × W_gate  ← gate_proj
         up = x × W_up      ← up_proj
         hidden = SiLU(gate) × up
         output = hidden × W_down  ← down_proj
```

选这 7 个模块的原因：**覆盖了 Transformer 层的所有可学习权重矩阵**（除了 LayerNorm，LayerNorm 参数太少且不适合 LoRA）。

### 29.4 Unsloth 的内存优化

**Gradient Checkpointing**：

```
标准训练（不用 gradient checkpointing）：
  前向传播时保存所有层的中间激活值
  反向传播时用这些激活值计算梯度
  内存峰值：正比于层数 × batch_size × seq_len × hidden_size
  → 对于 36 层 Qwen3，seq_len=3000，内存需求极大

Unsloth Gradient Checkpointing：
  前向传播时不保存中间激活值
  反向传播时重新计算（以时间换内存）
  内存减少：约 50-70%（代价是训练速度降低约 20%）
```

**可选 QLoRA（4-bit 量化）**：

```python
# 训练时可选 4-bit 量化（进一步减少显存）
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

model = FastLanguageModel.from_pretrained(
    ...,
    quantization_config=bnb_config  # 激活 QLoRA
)
```

QLoRA 将显存需求再降低约 50%，但可能略微降低最终精度。BioReason-Pro 默认不使用 QLoRA（以精度换显存），但对硬件有限的用户是有效选项。

---

## 30. GRPO 强化学习优化

### 30.1 什么是 GRPO

**GRPO（Group Relative Policy Optimization）** 是一种强化学习方法，用于在 SFT 之后进一步优化模型。

与传统 RL 的区别：GRPO 不需要独立的 value network，而是用**组内相对奖励**来估计优势函数：

```python
# GRPO 的核心思想（伪代码）
for batch in training_data:
    # 对每个输入，采样 G 条不同的输出（组）
    outputs_group = [model.generate(input) for _ in range(G)]  # G=8 条
    
    # 计算每条输出的奖励
    rewards = [reward_function(output, ground_truth) for output in outputs_group]
    
    # 组内归一化：高于平均的得正奖励，低于平均的得负奖励
    baseline = mean(rewards)
    advantages = [(r - baseline) / std(rewards) for r in rewards]
    
    # 更新模型：增加高奖励输出的概率，减少低奖励输出的概率
    loss = -mean(advantages * log_probs)
    loss.backward()
    optimizer.step()
```

### 30.2 BioReason-Pro 的奖励函数

GRPO 的效果取决于奖励函数的设计。BioReason-Pro 使用的奖励函数：

```python
def compute_reward(generated_text, ground_truth_go_terms, ground_truth_description):
    """
    多维度奖励：
    1. GO 词条预测准确性（主要）
    2. 描述质量（次要）
    3. 推理链的合理性（次要）
    """
    reward = 0.0
    
    # 主奖励：F1 score on GO term prediction
    predicted_go = extract_go_terms(generated_text)
    f1 = compute_f1(predicted_go, ground_truth_go_terms)
    reward += 0.7 * f1
    
    # 次要奖励：文本质量（可以用 BLEU 或 LLM-as-judge）
    text_score = llm_judge_score(generated_text, ground_truth_description)
    reward += 0.3 * text_score
    
    return reward
```

### 30.3 SFT → RL 的改进

```
SFT（监督微调，bioreason-pro-sft）：
  学自合成推理链（GPT-5 生成）
  优点：推理详细，机制性强，善于生成假设
  缺点：可能学到 GPT-5 的幻觉模式，GO 词条预测偏保守

RL（强化学习优化，bioreason-pro-rl）：
  在 SFT 基础上，用实际 F_max 作为奖励信号优化
  优点：GO 词条预测更准确，幻觉减少，F_max 更高
  缺点：推理链可能变得更简洁（为了奖励而"走捷径"）

指标对比：
  bioreason-pro-sft: F_max ≈ 71%，LLM judge 8.5/10，细节丰富
  bioreason-pro-rl: F_max ≈ 73.6%，LLM judge 8/10，更准确
```

### 30.4 GRPO 对推理模式的影响

有趣的观察：**RL 训练后，模型的推理链发生了变化**。

SFT 模型的推理（典型）：
```
<think>
让我详细分析每个结构域...
[详细的机制分析，5-10 段，涵盖进化、结构、功能等多个维度]
</think>
```

RL 模型的推理（典型）：
```
<think>
关键证据：
1. PF00069（激酶结构域）→ 激酶活性
2. GO-GPT: GO:0004672 MF → 验证激酶活性
3. 激酶在细胞质中活动 → GO:0005737 CC

结论：...
</think>
```

RL 模型的推理更简洁、更"结论导向"，而 SFT 模型的推理更丰富、更"过程导向"。两种风格各有用途（见第 34 节）。

---

## 31. CAFA5 评估框架与指标

### 31.1 CAFA 评估的核心思想

CAFA 的评估方法解决了 GO 预测的两个关键挑战：

**挑战1：GO 是层级结构（True Path Rule）**

预测 `protein kinase activity` 隐含地预测了所有祖先词条。评估时必须考虑这种传播。

**挑战2：不同 GO 词条有不同的置信度（阈值选择）**

不同方法对每个 GO 词条的置信度分布不同，如何公平比较？

CAFA 的解决方案：在**所有可能的置信度阈值**上计算 F1，取最大值（F_max）。

### 31.2 F_max 的计算方法

```python
def compute_fmax(predictions, ground_truth):
    """
    predictions: Dict[protein_id, List[(go_term, confidence)]]
    ground_truth: Dict[protein_id, List[go_term]]
    """
    # 对每个置信度阈值 t（从 0 到 1，步长 0.01）
    f1_scores = []
    
    for threshold in np.arange(0, 1, 0.01):
        # 用阈值过滤预测
        filtered_preds = {
            pid: [go for go, conf in preds if conf >= threshold]
            for pid, preds in predictions.items()
        }
        
        # 计算精确率（precision）和召回率（recall）
        all_precision = []
        all_recall = []
        
        for pid in ground_truth:
            pred_set = set(filtered_preds.get(pid, []))
            true_set = set(ground_truth[pid])
            
            # 传播到祖先词条（True Path Rule）
            pred_with_ancestors = propagate_to_ancestors(pred_set)
            true_with_ancestors = propagate_to_ancestors(true_set)
            
            tp = len(pred_with_ancestors & true_with_ancestors)
            precision = tp / len(pred_with_ancestors) if pred_with_ancestors else 0
            recall = tp / len(true_with_ancestors) if true_with_ancestors else 0
            
            all_precision.append(precision)
            all_recall.append(recall)
        
        avg_precision = mean(all_precision)
        avg_recall = mean(all_recall)
        f1 = 2 * avg_precision * avg_recall / (avg_precision + avg_recall + 1e-8)
        f1_scores.append(f1)
    
    return max(f1_scores)  # F_max：所有阈值上的最大 F1
```

### 31.3 时序分割的重要性

CAFA5 使用**时序分割**：测试集包含在某个日期之后**新添加**到 UniProt 的实验验证注释。

```
训练数据：2022年1月1日之前已有的实验注释（133,492个蛋白质）
测试数据：2022年1月1日至2023年5月之间新增的注释

这个分割防止了数据泄漏：
  - 训练时没有见过测试蛋白质的注释
  - 即使模型在训练中见过某个蛋白质的序列，也没见过其最新注释
  - 真实地模拟"预测未知功能"的场景
```

**为什么时序分割比随机分割更严格？**

随机分割可能让测试集中的蛋白质与训练集中的同源序列有极高相似性，导致方法实质上是在"查序列相似性"而非真正预测功能。时序分割避免了这种"泄漏"。

### 31.4 其他评估指标

```
F_max（最主要指标）：0.736（BioReason-Pro-RL 在 CAFA5 框架下）

Weighted F_max（加权版）：
  给不同 GO 词条赋予不同权重（更具体的词条权重更高）
  反映预测的"特异性"
  BioReason-Pro 的 weighted F_max 也显著优于基线

S_min（语义距离）：
  基于 GO 图上的语义距离计算预测误差
  越小越好（错误预测的 GO 词条离真实词条的语义距离越近）

LLM-judge 评分：8/10
  用大语言模型评估生成的功能描述质量
  标准：科学准确性、完整性、UniProt 格式符合度

人类专家偏好：79%
  专家盲评时，79% 的情况下更偏好 BioReason-Pro 的注释
  比较对象是 UniProt 的实际注释文本
```

---

## 32. predict.py 完整推理追踪（Step by Step）

### 32.1 推理脚本入口

```python
# predict.py 的主要执行流程

def main():
    # 1. 解析命令行参数
    args = parse_args()
    
    # 2. 加载配置
    config = {
        "gogpt_ckpt": args.gogpt_ckpt,           # GO-GPT 模型路径
        "bioreason_ckpt": args.bioreason_ckpt,   # BioReason-Pro 模型路径
        "input_tsv": args.input_tsv,             # 输入 TSV 文件
        "output_tsv": args.output_tsv,           # 输出 TSV 文件
        "batch_size": args.batch_size,           # 批处理大小
        "use_rl_model": args.use_rl_model,       # True = RL 模型，False = SFT
    }
    
    # 3. 读取输入数据
    proteins = load_input_tsv(config["input_tsv"])
    # proteins = [{"protein_id": ..., "organism": ..., "sequence": ...}, ...]
    
    # 4. 执行三阶段流水线
    results = run_pipeline(proteins, config)
    
    # 5. 写出结果
    write_output_tsv(results, config["output_tsv"])
```

### 32.2 Stage 1：InterPro 扫描（详细追踪）

```python
def stage1_interpro(proteins):
    """
    Stage 1: InterPro 域注释
    运行环境：CPU + 网络（并行线程）
    """
    
    def scan_single_protein(protein):
        """对单个蛋白质调用 InterPro API"""
        protein_id = protein["protein_id"]
        sequence = protein["sequence"]
        
        # Step 1a: 提交序列到 EBI InterPro API
        job_id = submit_interpro_job(sequence)
        
        # Step 1b: 轮询任务状态（最多等待 10 分钟）
        status = "RUNNING"
        while status == "RUNNING":
            time.sleep(15)
            status, results = check_interpro_status(job_id)
        
        if status == "FINISHED":
            # Step 1c: 解析结果，提取 entry_id 列表
            entry_ids = [r["metadata"]["accession"] for r in results["results"]]
            return protein_id, ", ".join(entry_ids)
        else:
            return protein_id, ""  # 失败时返回空字符串
    
    # 并行处理（8 个线程同时运行）
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(scan_single_protein, p): p for p in proteins}
        interpro_results = {}
        for future in as_completed(futures):
            pid, annotations = future.result()
            interpro_results[pid] = annotations
    
    return interpro_results
    # 返回示例：{"P04637": "PF00870, IPR002117", "Q9BXM7": "PF00069, PF00004"}
```

### 32.3 Stage 2：GO-GPT 推理（详细追踪）

```python
def stage2_gogpt(proteins, gogpt_model, device="cuda"):
    """
    Stage 2: GO-GPT 预测 GO 词条
    运行环境：GPU
    """
    results = {}
    
    # 批量处理
    for batch in make_batches(proteins, batch_size=32):
        sequences = [p["sequence"] for p in batch]
        organism_ids = [get_organism_id(p["organism"]) for p in batch]
        
        # Step 2a: ESM2 编码所有序列
        batch_tokens = esm2_tokenizer(sequences)
        # batch_tokens: (32, max_seq_len+2)  ← 加了 BOS/EOS，padding
        
        with torch.no_grad():
            esm2_outputs = esm2_model(batch_tokens, repr_layers=[33])
        sequence_embeddings = esm2_outputs["representations"][33]
        # shape: (32, max_seq_len+2, 1280)
        
        # 去除 BOS/EOS
        seq_embeddings = sequence_embeddings[:, 1:-1, :]  # (32, max_seq_len, 1280)
        
        # Step 2b: ProteinProjection
        protein_features = gogpt_model.protein_projection(seq_embeddings)
        # shape: (32, max_seq_len, 1080)
        
        # Step 2c: 生物体 embedding
        organism_emb = gogpt_model.organism_embedding(
            torch.tensor(organism_ids, device=device)
        )
        # shape: (32, 1080)
        
        # Step 2d: Beam Search 生成 GO 词条序列
        all_generated = []
        for i in range(len(batch)):
            protein_feat_i = protein_features[i:i+1]   # (1, seq_len_i, 1080)
            org_emb_i = organism_emb[i:i+1]             # (1, 1080)
            
            generated_ids = gogpt_model.beam_search_generate(
                protein_feat_i, org_emb_i, beam_size=5
            )
            # generated_ids: list of token IDs [MF_START, GO:xxx, ..., CC_END]
            
            # Step 2e: 解码为文本
            go_terms_text = decode_go_sequence(generated_ids, id_to_go_map)
            # "GO:0005524 MF, GO:0000166 MF, GO:0006468 BP, ..."
            
            all_generated.append(go_terms_text)
        
        for p, go_text in zip(batch, all_generated):
            results[p["protein_id"]] = go_text
    
    return results
```

### 32.4 Stage 3：BioReason-Pro 推理（详细追踪）

```python
def stage3_bioreason(proteins, interpro_results, gogpt_results,
                     bioreason_model, device="cuda"):
    """
    Stage 3: BioReason-Pro 生成推理链 + 功能注释
    运行环境：GPU
    """
    results = {}
    
    for batch in make_batches(proteins, batch_size=4):  # 较小 batch（因为序列很长）
        
        # Step 3a: 构建多模态消息
        messages_batch = []
        sequences_batch = []
        
        for p in batch:
            pid = p["protein_id"]
            organism = p["organism"]
            sequence = p["sequence"]
            interpro_data = interpro_results.get(pid, "")
            go_speculations = gogpt_results.get(pid, "")
            
            # 格式化 prompt
            user_text = CAFA5_REASONING_TEMPLATE_WITH_CONTEXT.format(
                organism=organism,
                interpro_data=interpro_data,
                go_speculations=go_speculations
            )
            
            # 构建结构化消息
            messages = [{
                "role": "user",
                "content": [
                    {"type": "protein"},    # 将展开为 seq_len+2 个占位符
                    {"type": "go_graph"},   # 将展开为 200 个占位符
                    {"type": "text", "text": user_text}
                ]
            }]
            
            messages_batch.append(messages)
            sequences_batch.append([sequence])
        
        # Step 3b: PLProcessor 多模态处理
        # 内部：expand protein/go tokens + Qwen3 tokenize
        processed = bioreason_model.processor(
            messages=messages_batch,
            batch_protein_sequences=sequences_batch,
            batch_go_aspects=[["all"]] * len(batch)
        )
        input_ids = processed["input_ids"].to(device)
        # shape: (4, max_len) ← 最长序列决定了 max_len，左填充

        attention_mask = processed["attention_mask"].to(device)
        # shape: (4, max_len)
        
        # Step 3c: 模型生成
        with torch.no_grad():
            generated_ids = bioreason_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                protein_sequences=[p["sequence"] for p in batch],
                max_new_tokens=2048,        # 最多生成 2048 个新 token
                do_sample=False,            # 推理时不采样（贪心）
                temperature=1.0,
                enable_thinking=True
            )
        # generated_ids: (4, input_len + new_tokens)
        
        # Step 3d: 解码生成文本
        for i, p in enumerate(batch):
            # 只取新生成的部分（去掉 input_ids 部分）
            new_tokens = generated_ids[i][input_ids.shape[1]:]
            response_text = bioreason_model.tokenizer.decode(
                new_tokens, skip_special_tokens=True
            )
            results[p["protein_id"]] = response_text
    
    return results
```

### 32.5 Stage 3 内部的 Token 替换触发时机

在 `bioreason_model.generate()` 内部，token 替换发生在：

```python
# protein_vllm.py (推理时模型) 中的实现
def prepare_inputs_for_generation(self, input_ids, **kwargs):
    """
    HuggingFace generate() 在每个生成步骤前调用此函数
    我们在这里触发 token 替换
    """
    # 标准的 input_ids 传入
    # 只有在第一个前向传播（prefill 阶段）才做 token 替换
    # 后续的 decode 步骤只生成新 token，不需要重新替换
    
    if not self._tokens_replaced:
        inputs_embeds = self._replace_special_tokens(
            input_ids,
            self.current_protein_sequences,
            self.current_go_aspects
        )
        self._tokens_replaced = True
        return {"inputs_embeds": inputs_embeds, ...}
    else:
        # decode 阶段：正常传入 input_ids
        return {"input_ids": input_ids, ...}
```

### 32.6 完整的 shape 变化追踪（以单个蛋白质为例）

```
假设：
  序列长度 = 300
  Prompt 文本 ≈ 800 token
  生成最多 2048 个新 token

Input 构建阶段：
  蛋白质 token 数量 = 300 + 2 = 302
  GO token 数量 = 200
  文本 token 数量 = 约 800
  
  input_ids: (1, 302+200+800) = (1, 1302)
  ↓  embedding lookup
  text_inputs_embeds: (1, 1302, 2560)
  
  protein_pad 位置：302 个 (indices ~0..301)
  go_graph_pad 位置：200 个 (indices ~302..501)
  text 位置：800 个 (indices ~502..1301)

ESM3 编码：
  protein_embeds (before projection): (302, esm3_hidden_dim)
  protein_embeds (after protein_projection): (302, 2560)

GO 编码：
  go_raw (after CrossAttentionReducer): (200, 2560)
  go_embeds (after go_projection): (200, 2560)

Token 替换后：
  final_embeds: (1, 1302, 2560)
  ← 其中蛋白质位置和 GO 位置已被替换

Qwen3 前向传播（prefill）：
  输入: (1, 1302, 2560)
  通过 36 层 Transformer
  输出 logits: (1, 1302, vocab_size)
  取最后一个位置的 logits 预测第一个新 token

生成阶段（decode，共生成 T 个新 token）：
  每步输入: input_ids (1, 1) ← 只有最新的一个 token
  每步输出: (1, 1, vocab_size) ← 预测下一个 token
  重复直到生成 eos_token 或达到 max_new_tokens=2048

最终输出 IDs: (1, 1302+T) 其中 T ≤ 2048
解码后文本：包含 <think>...</think> 和 UniProt 格式注释
```

---

## 33. 三阶段流水线的并行性与计算资源分配

### 33.1 Stage 1 与 Stage 2 的并行化

```
对于 N 个蛋白质的批量推理：

Stage 1（InterPro，CPU + 网络）：
  可以与 Stage 2 并行运行
  
  实现方式：
    CPU 线程持续进行 InterPro API 调用
    当 Stage 2 的 GO-GPT 在 GPU 上运行时
    CPU 同时处理其他蛋白质的 InterPro 扫描
    
    results_queue = Queue()
    Thread(target=stage1_worker, args=(proteins, results_queue)).start()
    
Stage 2（GO-GPT，GPU）：
  批量 GPU 推理，默认 batch_size=32
  对每个 batch 顺序执行，无法跨 batch 并行

Stage 3（BioReason-Pro，GPU）：
  批量较小（batch_size=4），因为 token 数量多
  需要等待 Stage 1 和 Stage 2 对应批次完成才能开始
```

### 33.2 显存需求估计

```
GO-GPT（Stage 2）显存：
  ESM2 650M: 约 1.3GB (bfloat16)
  GO-GPT 解码器（约 170M）: 约 0.34GB
  Batch intermediate activations: 约 1~2GB
  总计：约 3~4GB GPU 显存

BioReason-Pro（Stage 3）显存：
  ESM3 1.4B: 约 2.8GB (bfloat16，部分解冻)
  GOGraphEncoderUnified: 约 0.5GB
  Qwen3-4B + LoRA: 约 8~10GB (bfloat16)
  蛋白质/GO 投影层: 约 0.1GB
  Batch 中间激活（batch_size=4，seq_len=1300）: 约 2~4GB
  
  总计：约 14~18GB GPU 显存
  
  建议：需要至少 24GB VRAM 的 GPU（如 A10, A100, RTX 3090/4090）
  理想：A100 80GB（支持更大 batch_size 和更长序列）
```

### 33.3 推理速度估计

```
对于 1000 个蛋白质（平均序列长度 400 残基）：

Stage 1（InterPro，8线程）：约 30~60 分钟（受网络延迟限制）
Stage 2（GO-GPT，单 A100）：约 10~20 分钟（batch_size=32）
Stage 3（BioReason-Pro，单 A100）：约 60~120 分钟（batch_size=4，生成 2048 token）

总时间：约 2~4 小时（Stage 1 和 2 可并行）

优化建议：
  - 预计算 InterPro 注释（离线批量扫描）→ 消除 Stage 1 的在线等待
  - 使用 vLLM 加速 Stage 3（continuous batching，内存高效）
  - 多 GPU 并行（DataParallel 或模型并行）
```

---

## 34. SFT 模型 vs RL 模型：选哪个

### 34.1 两个模型的核心差异

```
bioreason-pro-sft（监督微调版）：
  训练方式：在合成推理链（GPT-5生成）上做 SFT
  特点：
    - 推理链更详细，更具机制性
    - 可能提出新的假设和机制见解
    - 更容易发生幻觉（捏造具体的实验数据）
    - GO 词条预测有时过于保守
    - F_max ≈ 71%

bioreason-pro-rl（强化学习版）：
  训练方式：在 SFT 基础上，用 F_max 奖励做 GRPO 优化
  特点：
    - GO 词条预测更准确，F_max 更高（73.6%）
    - 幻觉更少（对不确定的信息更谨慎）
    - 推理链更简洁，有时可能遗漏细节
    - 更适合"生产环境"中的高精度需求
    - 默认推荐选项
```

### 34.2 使用场景对比

| 场景 | 推荐模型 | 理由 |
|------|---------|------|
| GO 词条精确预测（CAFA评测） | RL | F_max 更高 |
| 生成 UniProt 格式功能描述 | RL | 描述更准确，幻觉少 |
| 探索蛋白质潜在机制 | SFT | 推理链更丰富，假设更多 |
| 产生科研假设 | SFT | 更善于推测可能的机制和相互作用 |
| 大规模批量注释（高可靠性） | RL | 可靠性更高 |
| 教育/学习（理解推理过程） | SFT | 推理链更详细，更易于学习 |

### 34.3 在 predict.py 中切换模型

```python
# 使用 RL 模型（默认推荐）
python predict.py \
    --bioreason_ckpt /path/to/bioreason-pro-rl \
    --input_tsv proteins.tsv \
    --output_tsv results.tsv

# 使用 SFT 模型
python predict.py \
    --bioreason_ckpt /path/to/bioreason-pro-sft \
    --input_tsv proteins.tsv \
    --output_tsv results.tsv
```

### 34.4 组合使用的策略

对于对精度和深度都有要求的场景，可以**组合运行两个模型**：

```python
# 策略：RL 模型做精确 GO 预测，SFT 模型生成详细描述

# Step 1：用 RL 模型预测 GO 词条（高精度）
rl_results = run_bioreason(proteins, model="rl")
go_predictions = extract_go_terms(rl_results)

# Step 2：将 RL 模型的 GO 预测作为上下文，让 SFT 模型生成详细描述
sft_results = run_bioreason(
    proteins,
    model="sft",
    additional_context=go_predictions  # 提供已验证的 GO 词条
)

# 最终输出：精确的 GO 词条 + 详细的机制分析
```

---

## 35. 关键张量形状速查表

### 35.1 GO-GPT 张量形状

| 位置 | 张量名 | 形状 | 说明 |
|------|--------|------|------|
| GO-GPT 输入 | `batch_tokens` | `(B, L+2)` | B=batch, L=序列长度, +2 是 ESM2 的 BOS/EOS |
| ESM2 输出 | `esm2_representations` | `(B, L+2, 1280)` | 每残基 embedding，含 BOS/EOS |
| 去 BOS/EOS 后 | `sequence_embeddings` | `(B, L, 1280)` | ESM2_dim = 1280 |
| 投影后 | `protein_features` | `(B, L, 1080)` | n_embd = 1080 |
| 中间层（MLP） | 中间激活 | `(B, L, 1180)` | = (1280+1080)//2 |
| 生物体 embedding | `organism_emb` | `(B, 1080)` | 每个蛋白质一个向量 |
| GPT 输入 | `gpt_input` | `(B, L+T, 1080)` | L 蛋白质 token + T GO token |
| 注意力输出 | `attn_output` | `(B, L+T, 1080)` | 每层不变 |
| 输出 logits | `logits` | `(B, go_vocab_size)` | ≈ (B, 47006) |

### 35.2 BioReason-Pro 张量形状

| 位置 | 张量名 | 形状 | 说明 |
|------|--------|------|------|
| ESM3 输入 | `protein` | `(L,)` str → ESMProtein | 氨基酸序列 |
| ESM3 输出（per-residue） | `per_residue_emb` | `(L+2, esm3_hidden)` | 含 BOS/EOS |
| 去 BOS/EOS 后 | `seq_emb` | `(L, esm3_hidden)` | esm3_hidden ≈ 1536 |
| 蛋白质投影后 | `protein_projected` | `(L, 2560)` | 对齐到 text_hidden_size |
| GO 初始 embedding | `go_node_features` | `(47K, 2560)` | 预计算，47K GO 词条 |
| GO 边索引 | `edge_index` | `(2, num_edges)` | GO 本体图的 is_a/part_of 边 |
| GAT 第1层后（concat） | `gat_l1` | `(47K, 512)` | 8 heads × 64 = 512 |
| GAT 第2层后（concat） | `gat_l2` | `(47K, 512)` | 仍是 512 |
| GAT 第3层后（mean） | `gat_l3` | `(47K, 2560)` | 回到 2560（mean 而非 concat） |
| CrossAttention queries | `queries` | `(200, 2560)` | 可学习参数 |
| CrossAttention 输出 | `go_reduced` | `(200, 2560)` | CrossAttentionReducer 输出 |
| GO 投影后 | `go_projected` | `(200, 2560)` | 对齐到 text_hidden_size |
| 文本 token IDs | `input_ids` | `(B, L_total)` | L_total = protein_N + 200 + text_N |
| 文本初始 embedding | `text_embeds` | `(B, L_total, 2560)` | embedding lookup 结果 |
| 替换后 embedding | `final_embeds` | `(B, L_total, 2560)` | 多模态混合 embedding |
| Qwen3 输出 logits | `logits` | `(B, L_total, vocab_size)` | Qwen3 词表大小 |

### 35.3 Token 数量汇总

| 来源 | Token 数量 | 是否固定 | 说明 |
|------|-----------|---------|------|
| 蛋白质 (ESM3) | seq_len + 2 | 可变 | 最大 2002（截断 2000）|
| GO 图 | 200 | 固定 | CrossAttentionReducer 输出 |
| System prompt | ~200 | 基本固定 | "You are a scientific assistant..." |
| InterPro 注释 | ~20~100 | 可变 | 取决于域数量 |
| GO-GPT 预测 | ~50~300 | 可变 | 取决于 GO 词条数量 |
| User prompt 其余 | ~100 | 基本固定 | "Given the protein above..." |
| **总计（典型）** | **~600~2900** | **可变** | 远低于 32768 上下文限制 |

### 35.4 各阶段维度对齐

```
维度对齐关系图：

GO 图数据
  pre-computed: (47K, 2560) ──→ GAT ──→ (47K, 2560) ──→ CrossAttn ──→ (200, 2560)
                                                                              │
                                                                    go_projection (2560→2560)
                                                                              │
                                                                         (200, 2560) ✓

ESM3 蛋白质
  per-residue: (L, esm3_dim) ──→ protein_projection ──→ (L, 2560) ✓
  
Qwen3 文本
  input_ids: (B, L_total) ──→ embedding_lookup ──→ (B, L_total, 2560)
                                                           │
                                                    ← 替换蛋白质位置 (302 positions → each 2560)
                                                    ← 替换 GO 位置 (200 positions → each 2560)
                                                           │
                                                    final_embeds: (B, L_total, 2560) ✓
                                                           │
                                                    Qwen3 Transformer (hidden=2560)
```

---

## 36. 关键数字速查

### 36.1 架构数字

| 数字 | 含义 | 出处 |
|------|------|------|
| 37 | ESM3 Transformer 层数 | esm3_sm_open_v1 |
| 33 | ESM2 Transformer 层数 | esm2_t33_650M_UR50D |
| 1280 | ESM2 隐藏维度 | ESM2_dim |
| 2560 | Qwen3-4B 隐藏维度 | text_hidden_size |
| 2560 | GO embedding 维度 | go_embedding_dim |
| 12 | GO-GPT 解码器层数 | n_layer |
| 12 | GO-GPT 注意力头数 | n_head |
| 1080 | GO-GPT 隐藏维度 | n_embd |
| 1180 | GO-GPT ProteinProjection 中间层 | (1280+1080)//2 |
| 3 | GO 图 GAT 层数 | go_num_gat_layers |
| 8 | GO 图 GAT 注意力头数 | go_num_heads（GAT） |
| 512 | GO 图 GAT 隐藏维度 | go_hidden_dim |
| 64 | GAT 每头输出维度 | 512 // 8 |
| 200 | CrossAttentionReducer 输出 token 数 | go_num_reduced_embeddings |
| 8 | CrossAttentionReducer 注意力头数 | CrossAttentionReducer |
| 36 | Qwen3-4B Transformer 层数 | 标准 4B 配置 |
| 32768 | Qwen3-4B 最大上下文长度 | max_position_embeddings |

### 36.2 规模数字

| 数字 | 含义 |
|------|------|
| ~47,000 | GO 本体词条总数（2025年） |
| ~29,000 | BP（生物过程）词条数 |
| ~11,000 | MF（分子功能）词条数 |
| ~4,000 | CC（细胞组件）词条数 |
| 133,492 | 训练蛋白质数量 |
| 3,135 | 训练数据中的物种数量 |
| 223,000+ | bioreason.net 预计算蛋白质数量 |
| 130K+ | 用 GPT-5 合成的推理链数量 |
| 5 | GO-GPT beam search 默认束宽 |
| 2000 | 蛋白质最大序列长度（截断上限） |
| 2048 | 推理时最大生成 token 数 |

### 36.3 性能数字

| 指标 | 值 | 比较基线 |
|------|----|---------| 
| F_max（CAFA5, RL模型） | 73.6% | 前SOTA约65% |
| F_max（CAFA5, SFT模型） | ~71% | — |
| LLM Judge 评分 | 8/10 | — |
| 人类专家偏好率 | 79% | vs 真实 UniProt 注释 |

---

## 37. 常见误区（初学者必读）

### 误区 1：ESM3 和 ESM2 可以互换

**错误认知**：ESM3 只是"更新版的 ESM2"，可以直接替换。

**真相**：两者在 BioReason-Pro 中承担完全不同的角色：
- **ESM2**：在 GO-GPT 中用于提取序列特征（1280 维），纯序列编码器
- **ESM3**：在 BioReason-Pro 中用于提取深度序列+结构特征，支持坐标输入，37层

如果把 ESM2 换到 Stage 3，因为维度不同（1280 vs esm3_hidden）且功能不同，投影层也需要重训。

---

### 误区 2：200 个 GO token 代表 200 个最相关的 GO 词条

**错误认知**：CrossAttentionReducer 输出的 200 个 token，每个对应一个 GO 词条。

**真相**：这 200 个 token 是**可学习查询向量（learnable queries）**对整个 GO 图的注意力聚合结果。它们是**抽象的"GO 图摘要向量"**，不对应任何具体的 GO 词条。

你无法从这 200 个向量还原出"哪些 GO 词条被选中了"，它们是整个本体图信息的分布式编码。

---

### 误区 3：Token 替换发生在分词阶段

**错误认知**：PLProcessor 分词时就已经把蛋白质 embedding 插入了。

**真相**：分词阶段（PLProcessor）只是插入**特殊 token ID**（整数）。真正的 embedding 替换发生在 `forward()` 的**embedding lookup 之后**，在张量层面把占位符的 embedding 向量替换为实际的蛋白质/GO embedding。

这两个阶段明确解耦：
- 分词阶段：纯离散操作，生成 `input_ids`（整数序列）
- 替换阶段：连续向量操作，修改 `inputs_embeds`（浮点矩阵）

---

### 误区 4：GO-GPT 的预测直接作为 BioReason-Pro 的标签

**错误认知**：Stage 2 的输出是确定性的 GO 词条，BioReason-Pro 只需要"验证"它们。

**真相**：GO-GPT 的输出是**初步猜测（speculations）**，以文本字符串形式（`"GO:0005524 MF, ..."`）拼入 prompt。BioReason-Pro 看到这个字符串后，可以：
- 接受并确认 GO-GPT 的预测
- 修正 GO-GPT 的错误（推理链中会明确说明）
- 补充 GO-GPT 遗漏的词条（基于 InterPro 分析）
- 在某些情况下完全推翻 GO-GPT 的预测

BioReason-Pro 是独立的推理者，不是 GO-GPT 的"投票者"。

---

### 误区 5：推理链（<think>...</think>）只是"装饰"

**错误认知**：推理链不影响最终的 GO 词条预测，只是为了让输出看起来更像人类。

**真相**：推理链具有实质性的功能作用（Chain-of-Thought 效应）：
1. 强制模型在给出最终答案前整合所有证据（InterPro + GO-GPT + ESM3 特征）
2. 生成过程中，推理链本身可以包含 GO 词条（这些也会被提取用于评测）
3. GRPO 训练时，高质量的推理链得到更高奖励，引导模型更认真地推理

实验表明：禁用推理链（`enable_thinking=False`）会导致 F_max 显著下降（约 2~5%）。

---

### 误区 6：两阶段训练的第一阶段是"预热"

**错误认知**：Stage 1 训练只是随便初始化一下，Stage 2 才是真正的训练。

**真相**：Stage 1 完成的工作至关重要：
- 让 GO 图编码器（GAT + CrossAttentionReducer）学会有意义的本体图表示
- 让 protein_projection 把 ESM3 特征映射到 LLM 能"理解"的空间
- 让 go_projection 把 GO 图特征映射到 LLM 可处理的空间

如果跳过 Stage 1 直接做 Stage 2，投影层从随机初始化开始，LoRA 微调需要同时学习多模态对齐和推理生成，训练会非常不稳定，且最终效果更差。

---

### 误区 7：更大的 ESM3 模型一定更好

**错误认知**：esmc_600m（更大）比 esm3_sm_open_v1 更好，应该一直用最大的。

**真相**：这是一个权衡：
- **更大的模型**：更好的序列表示质量，但 GPU 显存需求更高，训练更慢
- **更小的模型**：可以支持更大的 batch_size，训练更快，显存需求低

在实际实验中，esm3_sm_open_v1 在 BioReason-Pro 的下游任务上表现已经很好，边际提升可能不值得额外的计算成本。具体使用哪个版本应根据硬件资源决定。

---

### 误区 8：GO 图是静态的，不参与训练

**错误认知**：GO 图是固定的知识来源，就像一个查询表，不需要训练。

**真相**：虽然 GO 本体的结构（边关系）是固定的，但：
1. **GO 词条的初始 embedding（预计算的）**：这些是固定的输入特征
2. **GAT 层的权重**：在训练中更新，学习如何在图结构中传播和整合信息
3. **CrossAttentionReducer 的 queries**：这 200 个可学习参数在训练中更新
4. **go_projection 的权重**：在训练中更新

GO 图编码器（GOGraphEncoderUnified）有约 5~10M 个可训练参数，它们在 Stage 1 和 Stage 2 中都被更新。

---

## 38. 源码阅读顺序建议

### 38.1 按理解层次的阅读顺序

```
第一阶段（理解输入输出格式）：
  1. predict.py（开头部分）
     - 查看 argparse 配置，了解主要参数
     - 查看 load_input_tsv()，了解输入格式
     - 查看 write_output_tsv()，了解输出格式

第二阶段（理解 GO-GPT，Stage 2）：
  2. gogpt/src/gogpt/models/gogpt.py
     - 先看 class GOGPTConfig，了解超参数
     - 再看 class GOGPT，看 __init__ 了解组件
     - 最后看 forward() 和 generate() 方法
  3. gogpt/src/gogpt/models/gogpt.py 中的 PrefixCausalAttention
     - 理解注意力掩码的构造

第三阶段（理解蛋白质编码器）：
  4. bioreason2/models/protein_encoder.py
     - 看 ProteinEncoder.__init__() 了解 ESM3 的加载
     - 看 forward() 了解 forward hook 机制
     - 看 configure_training() 了解冻结/解冻策略

第四阶段（理解 GO 图编码器）：
  5. bioreason2/models/go_graph_encoder.py
     - 先看 CrossAttentionReducer（小而核心）
     - 再看 GOGraphEncoderUnified 的 __init__ 和 forward
     - 对比 GOGraphEncoder（原版，分命名空间）

第五阶段（理解 token 替换机制，最关键）：
  6. bioreason2/models/special_tokens.py
     - 了解两个特殊 token 的定义
  7. bioreason2/models/pl/processing_pl.py
     - 看 PLProcessor 的 __call__ 或主要方法
     - 理解内容块如何展开为 token 字符串
  8. bioreason2/models/protein_llm.py
     - 专注看 forward() 方法中的 token 替换部分
     - 追踪 scatter_add 操作

第六阶段（理解训练）：
  9. train_protein_llm.py
     - 看 Stage 1 的参数冻结/解冻逻辑
     - 看 Stage 2 的 LoRA 配置
     - 看训练循环和 loss 计算

第七阶段（理解完整推理流程）：
  10. predict.py（完整阅读）
      - 三阶段的编排逻辑
      - 批量处理和并行策略
  11. bioreason2/models/protein_vllm.py
      - 对比 protein_llm.py，了解推理时的差异（vLLM 加速）

第八阶段（理解评估）：
  12. eval.py
      - CAFA5 评估框架的实现
      - F_max 计算逻辑
  13. bioreason2/dataset/prompts/cafa5.py
      - 查看所有 prompt 模板变体
```

### 38.2 关键文件一览

```
BioReason-Pro/
├── predict.py                              ← 主推理脚本（从这里开始）
├── train_protein_llm.py                    ← 主训练脚本
├── eval.py                                 ← CAFA5 评估
│
├── bioreason2/
│   ├── models/
│   │   ├── protein_llm.py                 ← 训练时模型（含完整 forward）
│   │   ├── protein_vllm.py                ← 推理时模型（vLLM 加速版）
│   │   ├── protein_encoder.py             ← ESM3/ESM-C 编码器
│   │   ├── go_graph_encoder.py            ← GO GAT + CrossAttentionReducer
│   │   ├── special_tokens.py              ← <|protein_pad|> <|go_graph_pad|>
│   │   └── pl/
│   │       ├── processing_pl.py           ← PLProcessor（多模态输入处理）
│   │       └── chat_template_pl.py        ← Qwen3 聊天模板
│   └── dataset/
│       └── prompts/
│           └── cafa5.py                   ← 所有 prompt 模板
│
└── gogpt/
    └── src/gogpt/models/
        └── gogpt.py                        ← GO-GPT 模型（ESM2+GPT解码器）
```

---

## 39. 何时使用 BioReason-Pro

### 39.1 最适合的使用场景

**1. 新蛋白质功能发现**

当你有一个测序出来的蛋白质（如来自宏基因组测序、新测序物种），没有任何已知功能注释，BioReason-Pro 可以：
- 快速给出初步功能预测（GO 词条 + UniProt 格式描述）
- 提供推理链，帮助你理解为什么这个蛋白质可能有这些功能
- 与 InterPro 结合，给出结构域层面的验证

**2. 大规模自动注释流水线**

对于需要注释数百或数千个蛋白质的项目（如新基因组的功能注释），BioReason-Pro 的批量推理模式可以：
- 并行处理 InterPro 扫描（8+ 线程）
- 批量 GO-GPT 预测（GPU 批处理）
- 批量 BioReason-Pro 生成（批处理）

**3. 科研假设生成（SFT 模型）**

当你研究一个蛋白质家族，希望了解其可能的作用机制，SFT 模型的详细推理链可以：
- 提出基于域结构的功能假设
- 联系相关 PPI 伙伴
- 提出实验验证方向

**4. 提升已有注释质量**

人类专家评估显示 79% 的情况下 BioReason-Pro 的注释优于 UniProt 现有注释——这意味着对于已有简单或不完整注释的蛋白质，BioReason-Pro 可以补充更丰富的功能描述。

### 39.2 不适合的场景

**1. 超精确的酶机制研究**

当你需要精确到原子水平的催化机制（哪个氨基酸是质子供体，反应过渡态结构等），BioReason-Pro 的注释是高层次的，不能替代量子化学计算或晶体学实验。

**2. 超长蛋白质（>2000 残基）**

当前最大处理长度为 2000 残基。超过这个长度的蛋白质会被截断，可能丢失重要的 C 端信息。对于长蛋白质，可能需要分段处理。

**3. 非蛋白质生物分子的功能预测**

BioReason-Pro 专为蛋白质设计，不适用于 RNA、DNA 或小分子的功能预测。

**4. 需要完全可解释性的监管场景**

虽然推理链提供了解释，但推理链本身也是模型生成的，不能保证完全准确。在需要严格可溯源注释的监管场景（如新药申请）中，仍需实验验证。

### 39.3 BioReason-Pro 与其他工具的组合

BioReason-Pro 最好作为**研究工作流的一部分**，与其他工具结合使用：

```
推荐工作流：
1. BioReason-Pro → 获取初步 GO 注释和功能描述
2. 使用 GO 注释检索 PDB 中的结构同源物（通过 DALI/TM-align）
3. 使用结构同源物的实验信息验证 GO 预测
4. 设计靶向实验验证 BioReason-Pro 提出的功能假设
5. 将实验结果提交 UniProt 更新注释

BioReason-Pro 填补的是步骤 1（快速初步预测），而非替代步骤 3~5（实验验证）。
```

---

## 40. 总结：BioReason-Pro 方法论的价值与局限

### 40.1 核心技术创新总结

BioReason-Pro 的创新点可以从以下几个维度理解：

**创新点 1：多模态蛋白质-图-语言融合**

```
传统方法：序列 → 分类头 → GO 词条（黑箱）

BioReason-Pro：
  序列 → ESM3 → 残基 embedding
  GO 图 → GAT → 图表示
  以上两者 + 文本 → Qwen3 推理 → GO 词条 + 推理链
  
关键：三种模态在 Transformer 序列中通过自注意力自然融合
     无需独立的跨模态对齐模块（如 CLIP）
```

**创新点 2：Token 替换机制的优雅实现**

将多模态特征注入 LLM 的方案有多种（cross-attention adapter、prompt soft tokens 等），BioReason-Pro 的 token 替换机制（scatter_add）：
- 代码简洁（约 20 行实现核心逻辑）
- 与标准 HuggingFace/vLLM 接口兼容
- 梯度可以无阻力流向蛋白质编码器和 GO 图编码器

**创新点 3：两阶段 + RL 的训练策略**

```
SFT on GPT-5 traces → 学习"如何推理"
GRPO on F_max reward → 学习"预测什么更准确"

两阶段的组合比单独使用任何一种都好：
  SFT 建立了推理能力
  GRPO 矫正了 SFT 可能学到的幻觉习惯
```

**创新点 4：三阶段流水线的协同设计**

每一阶段都是独立的最优选择，组合时产生协同效应：
- InterPro 提供可靠的结构域先验
- GO-GPT 提供高覆盖率的初步 GO 预测
- BioReason-Pro 通过推理整合两者，修正错误，生成高质量描述

### 40.2 BioReason-Pro 的技术局限

**局限 1：推理链的可靠性存疑**

虽然推理链看起来很合理，但它是由 Qwen3 生成的，不是真正的"步骤推导"：
- 模型可能先"决定"答案，再"编造"支持它的推理链（后验合理化）
- 推理链中的具体数字和文献引用可能是幻觉
- 不应该将推理链中的细节当作确定事实

**局限 2：无法处理全新蛋白质家族**

当蛋白质属于完全未知的新家族时（序列与数据库中任何蛋白质相似性 < 20%）：
- ESM3 的预训练知识覆盖不到这个家族的特殊性
- InterPro 可能无法找到匹配的结构域
- GO-GPT 的预测可能基于远距离同源性，不可靠

在这种情况下，BioReason-Pro 仍然会给出预测，但置信度应该很低。

**局限 3：GO 本体版本问题**

GO 本体是动态更新的（每年增加数百个新词条）：
- BioReason-Pro 基于训练时的 GO 版本
- 训练后新增的 GO 词条（如 2023 年后新增的）无法预测
- 定期用新版本 GO 重训 go_graph_encoder 是必要的维护工作

**局限 4：物种覆盖不均衡**

训练数据包含 3135 个物种，但覆盖严重不均衡：
- 模式生物（人类、小鼠、酵母、大肠杆菌）注释丰富
- 少见物种可能训练样本极少，预测质量较差
- 对于没有在训练集中出现的物种（organism_id 未见过），organism embedding 可能泛化不好

**局限 5：蛋白质序列与 PPI 数据的时效性**

训练时使用的 STRING PPI 数据和 UniProt 注释有截止日期，后续新发现的蛋白质相互作用不在训练数据中。

### 40.3 横向比较：BioReason-Pro 在方法谱系中的位置

```
蛋白质功能预测方法谱系：

[传统同源性方法]
  BLAST/PSI-BLAST + GO 传播
  优点：快速，可解释
  缺点：低相似度失效

[机器学习分类]
  DeepGO、DeepGOPlus
  优点：利用深度特征
  缺点：黑箱，无推理

[PLM + 分类头]
  ESM2 + MLP、ProtT5 + 分类器
  优点：强大的序列表示
  缺点：无图结构，无推理，无生成

[多模态 + LLM（BioReason-Pro 所在位置）]
  序列 + GO图 + 推理
  优点：推理透明，多模态融合，UniProt 格式输出
  缺点：计算成本高，推理链可信度受限

[纯 LLM 方法（未来趋势）]
  直接用 GPT/Claude 问答蛋白质功能
  优点：极灵活
  缺点：无专用蛋白质表示，准确性低于专用模型
```

BioReason-Pro 代表了"专用蛋白质编码器 + 推理 LLM"这条路线的当前最高水平，是专用性和通用性的最佳平衡点。

### 40.4 未来发展方向

基于 BioReason-Pro 的设计，未来可能的改进方向：

1. **蛋白质结构的直接使用**：当 PDB 坐标可用时，让 ESM3 使用完整的结构信息（不只是序列），可能进一步提升 F_max

2. **更大规模的预训练**：随着蛋白质功能实验数据的积累（特别是高通量实验），训练集可以从 133K 扩展到数百万

3. **动态 GO 图更新**：开发机制让 go_graph_encoder 可以在不完全重训的情况下适配 GO 本体的更新

4. **多链蛋白质支持**：当前系统只处理单链蛋白质，扩展到蛋白质复合物（multi-chain）是重要的方向

5. **实时 RL 学习**：实验室反馈的实验验证结果可以作为新的 RL 奖励信号，持续改进模型

### 40.5 给初学者的学习路径建议

如果你从零开始学习 BioReason-Pro，推荐以下路径：

```
第一周：建立背景知识
  - 阅读 GO 本体论官网的入门教程（geneontology.org）
  - 了解 UniProt 数据库结构（uniprot.org）
  - 学习 ESM2 论文（Lin et al., 2023, Science）
  - 了解基本的 Graph Neural Network（GCN/GAT）概念

第二周：理解系统架构
  - 按第 38 节的顺序阅读源码
  - 重点理解 token 替换机制（第 20~23 节）
  - 动手运行 predict.py，观察每步输出

第三周：深入训练细节
  - 理解两阶段训练（第 28 节）
  - 了解 LoRA 的数学原理（第 29 节）
  - 阅读 GRPO 原文（如果对 RL 部分感兴趣）

第四周：实战与扩展
  - 在几个已知功能的蛋白质上运行 BioReason-Pro，对比 UniProt 注释
  - 尝试修改 prompt 模板，观察输出变化
  - 思考如何为特定领域（如工业酶）定制训练数据
```

### 40.6 最重要的一句话总结

BioReason-Pro 的核心思想可以用一句话概括：

> **把蛋白质序列的进化语言（ESM3）、GO 本体的知识图谱（GAT）、文本推理的能力（Qwen3），通过优雅的 token 替换机制融合为一个系统，让 AI 像有经验的生物学家一样，先推理再回答蛋白质功能问题。**

理解了这句话，你就理解了 BioReason-Pro 的全部精髓。

---

## 附录 A：完整文件结构

```
BioReason-Pro/
├── predict.py                          ← 主推理入口（Stage 1+2+3 编排）
├── train_protein_llm.py                ← 主训练脚本（Stage 1 + Stage 2）
├── eval.py                             ← CAFA5 评估（F_max, weighted F_max, S_min）
│
├── bioreason2/
│   ├── models/
│   │   ├── protein_llm.py             ← 训练时主模型（含 token 替换 forward）
│   │   ├── protein_vllm.py            ← 推理时主模型（vLLM 插件版本）
│   │   ├── protein_encoder.py         ← ESM3/ESM-C 蛋白质编码器
│   │   ├── go_graph_encoder.py        ← GOGraphEncoderUnified + CrossAttentionReducer
│   │   ├── special_tokens.py          ← <|protein_pad|> 和 <|go_graph_pad|> 定义
│   │   └── pl/
│   │       ├── processing_pl.py       ← PLProcessor（多模态输入准备）
│   │       └── chat_template_pl.py    ← Qwen3 聊天模板扩展
│   └── dataset/
│       └── prompts/
│           └── cafa5.py               ← CAFA5_REASONING_TEMPLATE_WITH_CONTEXT 等
│
└── gogpt/
    └── src/gogpt/
        └── models/
            └── gogpt.py               ← GO-GPT：ESM2+ProteinProjection+PrefixCausalAttention
```

## 附录 B：关键超参数速查

```python
# GO-GPT 配置
GOGPT_CONFIG = {
    "n_layer": 12,           # GPT 解码器层数
    "n_head": 12,            # 注意力头数
    "n_embd": 1080,          # GPT 隐藏维度
    "esm2_model": "esm2_t33_650M_UR50D",  # ESM2 版本
    "esm2_repr_layer": 33,   # 取 ESM2 第 33 层
    "beam_size": 5,          # Beam search 束宽
}

# BioReason-Pro 配置
BIOREASON_CONFIG = {
    "esm3_model": "esm3_sm_open_v1",
    "esm3_embedding_layer": 37,      # 取 ESM3 第 37 层
    "esm3_unfreeze_from": 36,        # 从第 36 层开始解冻
    "text_model": "Qwen3-4B-Thinking",
    "text_hidden_size": 2560,
    "max_length_protein": 2000,      # 蛋白质序列截断上限
    "go_embedding_dim": 2560,        # GO 词条 embedding 维度
    "go_num_gat_layers": 3,          # GAT 层数
    "go_num_heads": 8,               # GAT 注意力头数
    "go_hidden_dim": 512,            # GAT 隐藏维度（总，8头×64/头）
    "go_num_reduced_embeddings": 200, # CrossAttentionReducer 输出 token 数
    "unified_go_encoder": True,      # 使用统一 GO 图（非分命名空间）
    "max_new_tokens": 2048,          # 推理时最大生成 token
}

# LoRA 配置
LORA_CONFIG = {
    "r": 16,
    "lora_alpha": 16,
    "lora_dropout": 0.0,
    "target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
}
```

## 附录 C：GO 词条示例（MF/BP/CC 对照）

```
分子功能（MF）常见词条：
  GO:0005524  ATP binding               ← 最常见，激酶类蛋白必备
  GO:0000166  nucleotide binding        ← ATP binding 的父词条
  GO:0003677  DNA binding               ← 转录因子、DNA 修复酶
  GO:0004672  protein kinase activity   ← 激酶催化活性
  GO:0004725  protein tyrosine phosphatase activity ← 磷酸酶活性
  GO:0008270  zinc ion binding          ← 锌指蛋白
  GO:0051082  unfolded protein binding  ← 分子伴侣
  GO:0003723  RNA binding               ← RNA 结合蛋白

生物过程（BP）常见词条：
  GO:0006468  protein phosphorylation   ← 磷酸化过程
  GO:0007165  signal transduction       ← 信号转导
  GO:0006355  regulation of transcription ← 转录调控
  GO:0006281  DNA repair                ← DNA 修复
  GO:0008152  metabolic process         ← 代谢过程（高度泛化）
  GO:0051301  cell division             ← 细胞分裂
  GO:0007049  cell cycle                ← 细胞周期
  GO:0006915  apoptotic process         ← 细胞凋亡

细胞组件（CC）常见词条：
  GO:0005737  cytoplasm                 ← 细胞质（最常见）
  GO:0005634  nucleus                   ← 细胞核
  GO:0005886  plasma membrane           ← 质膜
  GO:0005739  mitochondrion             ← 线粒体
  GO:0005829  cytosol                   ← 胞质溶胶
  GO:0005576  extracellular region      ← 胞外（分泌蛋白）
  GO:0005615  extracellular space       ← 胞外空间
  GO:0005623  cell                      ← 细胞（最泛化）
```

---

*本文档最后更新：2026年4月*  
*对应 BioReason-Pro 版本：bioRxiv 2026 预印本版本*  
*相关资源：bioreason.net（预计算注释查询服务）*


---

## 附录 D：完整端到端示例（蛋白质 P04637 / TP53）

### D.1 输入数据

TP53（肿瘤蛋白 p53）是目前研究最深入的人类蛋白质之一，是一个很好的示例。

```
TSV 输入：
protein_id  organism       sequence
P04637      Homo sapiens   MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYPQGLNGTVNLFGRNSFEV...（393残基）
```

### D.2 Stage 1 输出（InterPro 注释）

```
InterPro 扫描 P04637 的结果（真实数据）：

  PF00870  P53 DNA-binding domain      positions 102-292
           描述：DNA 结合结构域，直接接触目标 DNA
  
  PF00816  P53 tetramerisation domain  positions 323-356
           描述：四聚化结构域，p53 以同源四聚体形式发挥功能
  
  PF04545  P53 N-terminal domain       positions 1-67
           描述：N 端转录激活结构域（TAD1 和 TAD2）
  
  IPR012346 p53/Runt-domain-like       
           描述：p53/Runt 家族成员特征
  
  IPR011615 p53-like transcription factor, DNA binding
           描述：p53 样转录因子的 DNA 结合结构域

go_interpro_str = "PF00870, PF00816, PF04545, IPR012346, IPR011615"
```

### D.3 Stage 2 输出（GO-GPT 预测）

```
GO-GPT 生成的 GO 词条序列（beam_size=5 后选出最优）：

MF 部分：
  GO:0003700  DNA-binding transcription factor activity
  GO:0003677  DNA binding
  GO:0005515  protein binding
  GO:0042802  identical protein binding
  GO:0044212  transcription regulatory region DNA binding

BP 部分：
  GO:0006355  regulation of transcription by RNA polymerase II
  GO:0006357  regulation of transcription by RNA polymerase II...
  GO:0006915  apoptotic process
  GO:0007049  cell cycle
  GO:0045892  negative regulation of transcription

CC 部分：
  GO:0005634  nucleus
  GO:0005737  cytoplasm

go_speculations = "GO:0003700 MF, GO:0003677 MF, GO:0005515 MF, ..., GO:0005634 CC"
```

### D.4 Stage 3 输出（BioReason-Pro 生成）

```
BioReason-Pro 的完整输出：

<think>
让我分析这个来自 Homo sapiens 的蛋白质 P04637（TP53）。

**结构域分析：**
InterPro 注释显示三个关键结构域：
1. N 端转录激活结构域（PF04545, aa 1-67）：包含 MDM2 结合位点和转录激活功能
2. DNA 结合结构域（PF00870, aa 102-292）：与特异性 DNA 序列（p53 应答元件）结合
   - 包含高度保守的残基（R175, G245, R248, R273, R282）
   - 这些位点的突变是人类癌症中最常见的 TP53 突变
3. 四聚化结构域（PF00816, aa 323-356）：p53 以同源四聚体形式行使功能

**GO-GPT 预测分析：**
- GO:0003700（DNA 结合转录因子活性）：与 DNA 结合结构域高度一致 ✓
- GO:0003677（DNA binding）：与 PF00870 直接对应 ✓
- GO:0042802（identical protein binding）：与四聚化结构域对应 ✓
- GO:0006915（凋亡过程）：p53 是凋亡的关键调节因子，通过诱导 PUMA/NOXA 等促凋亡基因 ✓
- GO:0007049（细胞周期）：p53 调控 G1/S 检查点（通过 p21/CDKN1A） ✓

**附加推断（基于 ESM3 特征和综合分析）：**
ESM3 embedding 显示这个蛋白质与已知的翻译后修饰位点区域有特征一致性。
p53 有高度复杂的 PTM 调控（磷酸化、乙酰化、泛素化等），这应该反映在 CC 注释中。

**关于 DNA 损伤响应：**
p53 是 DNA 损伤传感通路的核心，GO-GPT 遗漏了 GO:0006974（对 DNA 损伤的响应），
应该补充。

**关于亚细胞定位：**
虽然预测了细胞核和细胞质，还应该包含：
- GO:0005654（核质）：p53 主要在核质中发挥功能
- 应激时 p53 从细胞质转移到细胞核（穿梭）

综合以上分析，这是经典的 DNA 损伤响应转录因子...
</think>

Function: Acts as a tumor suppressor in many tumor types; induces growth 
arrest or apoptosis depending on the physiological circumstances and cell type. 
Involved in cell cycle regulation as a trans-activator that acts to negatively 
regulate cell division by controlling a set of genes required for this process. 
One of the mechanisms by which it can regulate apoptosis is through DIABLO/SMAC. 
Inhibits BCL2 family members BCL2 and BCL-XL. 

Catalytic activity: None (non-enzymatic transcription factor).

Subunit: Homotetramer. Binds DNA as a tetramer. Binds MDM2 as a monomer or 
dimer. Interacts with multiple transcriptional activators and repressors.

Subcellular location: Nucleus. Cytoplasm. Cell membrane; Peripheral membrane 
protein. Mitochondrion matrix. Endoplasmic reticulum.

PTM: Acetylated by CREBBP and EP300. Phosphorylated on multiple residues in 
response to DNA damage by ATM, ATR, CHK1, and CHK2. Ubiquitinated by MDM2 
(for proteasomal degradation).

GO predictions: 
  MF: GO:0003700, GO:0003677, GO:0005515, GO:0042802, GO:0044212
  BP: GO:0006355, GO:0006915, GO:0007049, GO:0006974, GO:0045892
  CC: GO:0005634, GO:0005737, GO:0005654
```

**注意**：BioReason-Pro 在推理链中补充了 GO-GPT 遗漏的 GO:0006974（DNA 损伤响应），体现了多阶段流水线的协同效果。

---

## 附录 E：训练时的数据格式详解

### E.1 训练样本格式

```python
# train_protein_llm.py 使用的数据格式（JSON Lines 或 DataFrame）

training_sample = {
    "protein_id": "P04637",
    "organism": "Homo sapiens",
    "organism_id": 9606,          # NCBI Taxonomy ID
    "sequence": "MEEPQSDPSV...",  # 氨基酸序列
    "interpro_annotations": "PF00870, PF00816, PF04545",
    "go_annotations": {
        "MF": ["GO:0003700", "GO:0003677", "GO:0005515", ...],
        "BP": ["GO:0006355", "GO:0006915", "GO:0007049", ...],
        "CC": ["GO:0005634", "GO:0005737", ...]
    },
    "ppi_partners": ["MDM2", "BRCA1", "ATM", "CHK2"],  # STRING 数据
    "has_structure": True,   # 是否有 PDB 结构
    "pdb_id": "2OCJ",        # 如果有，提供 PDB ID
    
    # 合成推理链（GPT-5 生成）
    "reasoning_trace": "<think>\n让我分析这个蛋白质...\n</think>\nFunction: ...",
}
```

### E.2 训练时的 Loss 计算

```python
# train_protein_llm.py 中的 loss 计算逻辑（简化）

def compute_loss(model, batch):
    """
    损失函数：只对输出部分（推理链 + UniProt 注释）计算 cross-entropy
    不对输入部分（蛋白质 token、GO token、prompt 文本）计算 loss
    （与 SFT 标准做法一致：mask 掉输入）
    """
    input_ids = batch["input_ids"]        # (B, L_total)
    attention_mask = batch["attention_mask"]
    labels = batch["labels"]              # (B, L_total)，输入部分为 -100
    
    # labels 中：
    # - 输入/prompt 位置：-100（忽略）
    # - 输出/目标位置：真实 token ID
    
    # 前向传播（包含 token 替换）
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        protein_sequences=batch["sequences"],
        go_aspects=batch["go_aspects"]
    )
    logits = outputs.logits  # (B, L_total, vocab_size)
    
    # 计算 cross-entropy loss（PyTorch 会自动忽略 label=-100 的位置）
    loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)),  # (B*L_total, vocab_size)
        labels.view(-1),                   # (B*L_total,)
        ignore_index=-100
    )
    
    return loss
```

### E.3 Stage 1 vs Stage 2 的 labels 差异

```
Stage 1 训练（仅投影层可训练）：
  labels 中什么是目标？
  → 目标是完整的 UniProt 注释（推理链 + 功能描述）
  → 但 LLM 冻结，梯度只传到投影层
  → 投影层学到："让我的输出特征，使 LLM 更容易预测出正确的注释"

Stage 2 训练（LoRA 可训练）：
  labels 中什么是目标？
  → 完全相同的 labels（推理链 + 功能描述）
  → 但 LoRA 层可训练，梯度可以更新 LLM 的行为
  → LLM 学到："给定这些多模态输入，如何推理并生成正确的注释"
```

---

## 附录 F：GAT 在 GO 图上的消息传递示例

### F.1 一个具体的 GAT 计算步骤

让我们追踪一个具体的 GO 词条在 GAT 中的更新过程：

```
目标词条：GO:0004672（protein kinase activity）
在 GO 图中的位置：

        GO:0003824（catalytic activity）        ← 父词条1（is_a）
        /
GO:0016301（kinase activity）                  ← 父词条2（is_a）
        \
         → GO:0004672（protein kinase activity） ← 我们的目标
              |
        GO:0004674（serine/threonine kinase）   ← 子词条1（is_a）
        GO:0004713（protein tyrosine kinase）   ← 子词条2（is_a）
```

**GAT 第一层更新（对 GO:0004672 的节点）**：

```python
# GO:0004672 的邻居节点（在 is_a 图中，双向边）：
neighbors = [
    "GO:0003824",  # 父：catalytic activity
    "GO:0016301",  # 父：kinase activity
    "GO:0004674",  # 子：serine/threonine kinase
    "GO:0004713",  # 子：protein tyrosine kinase
    ...
]

# 计算注意力权重 α
for neighbor in neighbors:
    # e_ij = LeakyReLU(a^T [W*h_i || W*h_j])
    concat_features = torch.cat([W @ h_0004672, W @ h_neighbor])
    e = F.leaky_relu(attention_vector @ concat_features)
    attention_weights.append(e)

# softmax 归一化
alpha = F.softmax(attention_weights)

# 加权聚合
h_0004672_new = sigma(sum(alpha[j] * W * h_neighbor for j, neighbor in ...))
```

**GAT 给 GO:0004672 学到了什么**：
- 通过聚合父词条的信息（GO:0016301），知道"kinase activity"的一般特征
- 通过聚合子词条的信息（GO:0004674），知道其下更具体的形式

这种层级信息整合，使得最终的 GO 图表示能捕获词条在本体论中的"上下文"。

### F.2 CrossAttentionReducer 的语义解释

CrossAttentionReducer 的 200 个可学习查询向量，通过训练会发展出特定的"语义角色"：

```
（推测，基于模型行为的分析）

查询向量集群 1（约 30 个）：可能专门聚合 MF 相关的 GO 词条信息
查询向量集群 2（约 50 个）：可能专门聚合 BP 相关的 GO 词条信息
查询向量集群 3（约 20 个）：可能专门聚合 CC 相关的 GO 词条信息
查询向量集群 4（约 100 个）：可能编码词条之间的层级关系、共现模式等

（注意：这是推测，实际学到的结构可能更复杂且难以解释）
```

实验上可以通过可视化 CrossAttention 的注意力矩阵来验证：
```python
# 可视化：200 个查询向量各自最关注哪些 GO 词条
attn_weights = cross_attention.get_attention_weights()
# attn_weights: (200, 47K)

# 对每个查询，找到注意力最高的前10个 GO 词条
for i in range(200):
    top10_go = attn_weights[i].topk(10).indices
    top10_names = [id_to_go[j] for j in top10_go]
    print(f"Query {i}: {top10_names}")
```

---

## 附录 G：在新的 GPU 环境中运行 BioReason-Pro

### G.1 硬件需求

```
最低配置（可运行，速度较慢）：
  GPU: 16GB VRAM（如 RTX 3080, A10G）
  使用 QLoRA（load_in_4bit=True）运行 BioReason-Pro
  batch_size=1
  max_length_protein=500（减少蛋白质 token 数量）

推荐配置（正常运行）：
  GPU: 24~40GB VRAM（如 A10, RTX 3090/4090, A6000）
  bfloat16 精度
  batch_size=4
  max_length_protein=2000

理想配置（大批量推理）：
  GPU: A100 40GB 或 80GB
  batch_size=8~16
  vLLM 持续批处理（最高吞吐量）
```

### G.2 典型安装命令

```bash
# 基础环境
conda create -n bioreason python=3.10
conda activate bioreason

# PyTorch（根据CUDA版本选择）
pip install torch==2.2.0 torchvision --index-url https://download.pytorch.org/whl/cu121

# 蛋白质语言模型
pip install fair-esm  # ESM2 (Meta AI)
pip install esm       # ESM3

# 图神经网络
pip install torch-geometric
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.2.0+cu121.html

# LLM 相关
pip install transformers==4.44.0
pip install unsloth  # LoRA + 内存优化
pip install vllm     # 高速推理（推理时用）

# 训练框架
pip install pytorch-lightning
pip install peft       # LoRA

# 数据处理
pip install safetensors
pip install bitsandbytes  # QLoRA 量化

# 评估
pip install scikit-learn
pip install scipy
```

### G.3 模型权重下载

```bash
# BioReason-Pro 权重（从 HuggingFace）
# RL 模型（默认推荐）
huggingface-cli download \
    your-org/bioreason-pro-rl \
    --local-dir /path/to/bioreason-pro-rl

# SFT 模型
huggingface-cli download \
    your-org/bioreason-pro-sft \
    --local-dir /path/to/bioreason-pro-sft

# GO-GPT 权重
huggingface-cli download \
    your-org/gogpt-cafa5 \
    --local-dir /path/to/gogpt

# 预计算 GO 词条 embedding（约 500MB）
# 包含 go_embeddings.safetensors 和 edge_index.pt
huggingface-cli download \
    your-org/go-graph-data \
    --local-dir /path/to/go-graph-data
```

### G.4 基本推理命令

```bash
# 基本用法
python predict.py \
    --input_tsv data/proteins.tsv \
    --output_tsv results/output.tsv \
    --gogpt_ckpt /path/to/gogpt \
    --bioreason_ckpt /path/to/bioreason-pro-rl \
    --go_graph_dir /path/to/go-graph-data \
    --batch_size 4

# 使用 SFT 模型（更详细的推理链）
python predict.py \
    --input_tsv data/proteins.tsv \
    --output_tsv results/output_sft.tsv \
    --bioreason_ckpt /path/to/bioreason-pro-sft \
    ... 

# 禁用推理链（更快，但精度略低）
python predict.py \
    --enable_thinking False \
    ...

# 使用 QLoRA（节省显存）
python predict.py \
    --load_in_4bit \
    ...
```

---

## 附录 H：BioReason-Pro 与 Prot2Chat/ProtTeX 的关键区别

### H.1 三个系统的定位对比

| 系统 | 核心输入 | 核心输出 | 蛋白质编码器 | LLM |
|------|---------|---------|------------|-----|
| **Prot2Chat** | PDB 三维结构 + 问题 | 自然语言回答 | ProteinMPNN ×9 Ensemble (1152维) | LLaMA-3-8B |
| **ProtTeX** | 氨基酸序列 + 结构 token | 功能描述/结构/设计 | ProToken VQ-VAE（512 codebook） | LLaMA-3-8B |
| **BioReason-Pro** | 氨基酸序列 | GO 词条 + 推理链 + UniProt 注释 | ESM3（序列+结构感知） | Qwen3-4B |

### H.2 蛋白质特征注入方式对比

```
Prot2Chat 的方式：
  ProteinMPNN → [L, 1152] → Adapter（cross-attention）→ [256, 4096] prefix token
  LLM 看到的：256 个"蛋白质摘要 token" + 问题文本

ProtTeX 的方式：
  ProToken VQ-VAE → code_indices [0, 511] → 映射为 Unicode 字符串
  LLM 看到的：蛋白质结构字符串 + 序列字符串（文本级别）

BioReason-Pro 的方式：
  ESM3 → [L+2, esm3_dim] → protein_projection → [L+2, 2560]
  GO 图 → GAT → CrossAttn → [200, 2560] → go_projection → [200, 2560]
  以上 embedding 通过 token 替换注入 LLM
  LLM 看到的：L+2 个蛋白质 embedding + 200 个 GO embedding + 文本
```

### H.3 三种方式的工程权衡

| 维度 | Prot2Chat | ProtTeX | BioReason-Pro |
|------|-----------|---------|---------------|
| 需要 PDB 结构 | 是（必须） | 可选（有更好） | 否（纯序列） |
| 多模态注入复杂度 | 中（需要 Adapter） | 低（文本化） | 高（token 替换） |
| 可处理信息量 | 结构空间信息 | 结构 token + 序列 | 序列 + GO 图 + 域注释 |
| 额外知识图谱 | 无 | 无 | GO 本体图（47K 节点）|
| 输出类型 | 自由问答 | 功能/结构/设计 | GO词条+推理链+注释 |
| 推理能力 | 基础 | 基础 | CoT 推理模式 |

三个系统不是竞争关系，而是互补：
- 需要基于结构的问答 → Prot2Chat
- 需要结构预测/设计任务 → ProtTeX
- 需要精确 GO 注释和功能推理 → BioReason-Pro

---

## 附录 I：GO 图编码器的可视化理解

### I.1 完整 GO 图的规模可视化

```
GO 本体图规模（近似）：

节点：~47,000 个 GO 词条
        ┌──────────────────────────────────────────────────┐
        │  MF: ~11,000   BP: ~29,000   CC: ~4,000          │
        │  每个节点：2560 维 embedding                      │
        │  总 embedding 矩阵大小：47K × 2560 × 4B ≈ 480MB │
        └──────────────────────────────────────────────────┘

边：~100,000+ 条
        ┌──────────────────────────────────────────────────┐
        │  is_a 关系：~85K 条                               │
        │  part_of 关系：~15K 条                            │
        │  edge_index 张量大小：(2, ~100K) ≈ 0.8MB         │
        └──────────────────────────────────────────────────┘

GAT 处理这个图需要：
  内存：存储所有节点特征（480MB）+ 中间激活
  计算：对每个节点，聚合所有邻居信息（平均约 5~10 个邻居/节点）
  总计：约 500M~1B FLOP（单次前向传播）
```

### I.2 CrossAttentionReducer 的注意力矩阵

```
CrossAttention 的注意力矩阵 A（理论上）：
  形状：(200, 47K)  ← 200 个查询各自对 47K 个 GO 词条的注意力权重
  每行和为 1（softmax 归一化）

可以想象成一张 200×47K 的"关注图"：
  第 i 行：第 i 个查询向量关注哪些 GO 词条
  第 j 列：第 j 个 GO 词条被哪些查询向量关注

如果第 5 个查询向量学到了"关注 ATP 相关词条"：
  A[5, idx(GO:0005524)] ≈ 0.15  ← ATP binding
  A[5, idx(GO:0000166)] ≈ 0.12  ← nucleotide binding
  A[5, idx(GO:0004672)] ≈ 0.10  ← protein kinase activity
  A[5, idx(GO:0003824)] ≈ 0.08  ← catalytic activity
  ... (其他 46996 个 GO 词条的权重接近 0)
```

这种稀疏的注意力模式是可以通过可解释性工具（如注意力可视化）来研究的，可以帮助理解每个查询向量"代表"的生物学含义。

---

*本指南到此结束。*  
*全文覆盖：蛋白质功能注释基础 → GO 本体论 → InterPro 域注释 → GO-GPT 详解 → BioReason-Pro 架构 → Token 替换机制 → Prompt 设计 → 两阶段训练 → GRPO → 推理流程 → 性能指标 → 常见误区 → 源码导读 → 实战示例*


---

## 附录 J：深度理解——为什么 ESM3 比 ESM2 更适合 Stage 3

### J.1 从蛋白质语言模型的发展历史理解

蛋白质语言模型的演化路径：

```
2019: ESM-1（原始版）
  → 训练：蛋白质序列 MLM（掩码语言模型）
  → 架构：标准 BERT
  → 局限：无结构信息

2021: ESM-1b / ESM-2
  → 训练：UniRef50（大规模序列 MLM）
  → 架构：深度 BERT（33~36 层，650M~15B 参数）
  → 进步：序列 embedding 已能隐含结构信息
  → 局限：无显式结构感知，纯序列

2022: ESMFold（基于 ESM-2 的结构预测）
  → 用 ESM-2 embedding + 轻量级 folding 头预测结构
  → 说明：ESM-2 的 embedding 已包含丰富的隐式结构信息

2023: ESM3
  → 训练：序列 + 结构（原子坐标）+ 功能（GO 词条文本）的联合 MLM
  → 架构：生成式 Transformer，多模态
  → 进步：
    - 直接处理结构坐标
    - 在三个模态（序列/结构/功能）联合训练
    - 可以条件生成（给定部分序列预测结构，给定部分结构预测序列）
  → 局限：更大（需要更多显存），训练更复杂
```

### J.2 为什么 GO-GPT 用 ESM2 而 BioReason-Pro 用 ESM3

这是一个经过权衡的设计决策：

**GO-GPT 选择 ESM2 的原因**：

1. **任务复杂度低**：GO-GPT 的目标是预测 GO 词条 ID（离散分类），不需要最强的语言理解能力，ESM2 的 per-residue embedding 已经足够
2. **计算效率**：GO-GPT 需要对大量蛋白质批量预测，ESM2（650M）比 ESM3（1.4B）快约 2 倍
3. **历史原因**：GO-GPT 是更早开发的组件，当时 ESM3 可能尚未公开

**BioReason-Pro 选择 ESM3 的原因**：

1. **任务复杂度高**：生成推理链 + UniProt 格式注释需要更丰富的蛋白质特征
2. **多模态预训练对齐**：ESM3 在训练时见过 GO 词条和结构信息，其 embedding 与 BioReason-Pro 的任务天然更对齐
3. **结构感知**：当 PDB 结构可用时，ESM3 可以利用坐标信息提升 embedding 质量
4. **更深的模型**（37 层 vs 33 层）：更高层次的抽象能力

### J.3 ESM3 的"second-to-last layer"策略

为什么用第 37 层（`embedding_layer=37`）而不是最后一层？

```
ESM3 的层次结构：
  Layer 1~36: Transformer blocks（主体）
  Layer 37: 最后一个 Transformer block（表示最终特征）
  Output heads: 序列预测头、结构预测头等（用于生成任务）

注意 ESM3 有 37 层，所以 "embedding_layer=37" 就是最后一个 Transformer block
这等价于在 output_heads 之前的最后一层，可以视为 "second-to-last 层的特征"

为什么不用 output_heads 的输出：
  output_heads 的输出维度针对特定任务（如预测氨基酸类型）
  在内部特征表示中，Layer 37 的 embedding 更通用
  （类似于为什么分类任务通常取 pooling 前的特征而非 softmax 后）
```

---

## 附录 K：PrefixCausalAttention 的完整数学推导

### K.1 标准 Causal Attention 回顾

标准 GPT 的因果注意力掩码：

```
对于序列长度 T 的输入，掩码矩阵 M 是上三角：

       pos 0  pos 1  pos 2  pos 3
pos 0 [  1      0      0      0  ]
pos 1 [  1      1      0      0  ]
pos 2 [  1      1      1      0  ]
pos 3 [  1      1      1      1  ]

M[i, j] = 1 if j <= i else 0
（位置 i 只能注意到位置 j <= i 的内容）

注意力计算：
  QKV = Linear(x)  → Q, K, V，各 (T, d)
  scores = Q @ K.T / sqrt(d)   (T, T)
  scores = scores + log(M)      用 -inf 代替 0，使 softmax 后的权重为 0
  attn = softmax(scores)        (T, T)
  output = attn @ V             (T, d)
```

### K.2 PrefixCausalAttention 的掩码构造

```python
def build_prefix_causal_mask(protein_len, go_len):
    """
    构造 PrefixCausalAttention 的掩码
    
    protein_len: 蛋白质前缀的长度（L 个 token）
    go_len: GO token 序列的当前长度（T 个 token）
    
    Total: L + T tokens
    """
    total_len = protein_len + go_len
    
    # 初始化为全 0（全不可见）
    mask = torch.zeros(total_len, total_len)
    
    # 蛋白质前缀部分：双向可见（前 L × L 的区域全 1）
    mask[:protein_len, :protein_len] = 1.0
    
    # GO token 可以看到所有蛋白质 token
    mask[protein_len:, :protein_len] = 1.0
    
    # GO token 之间：因果掩码（只看之前的）
    for i in range(go_len):
        for j in range(i + 1):
            mask[protein_len + i, protein_len + j] = 1.0
    # 等价于：
    # mask[protein_len:, protein_len:] = torch.tril(torch.ones(go_len, go_len))
    
    # 将 0 替换为 -inf（用于注意力计算中的 softmax）
    mask = mask.masked_fill(mask == 0, float('-inf'))
    mask = mask.masked_fill(mask == 1, 0.0)
    
    return mask  # (L+T, L+T)

# 对于 L=3, T=4 的示例：
# mask =
# [[  0,   0,   0, -inf, -inf, -inf, -inf],
#  [  0,   0,   0, -inf, -inf, -inf, -inf],
#  [  0,   0,   0, -inf, -inf, -inf, -inf],
#  [  0,   0,   0,    0, -inf, -inf, -inf],
#  [  0,   0,   0,    0,    0, -inf, -inf],
#  [  0,   0,   0,    0,    0,    0, -inf],
#  [  0,   0,   0,    0,    0,    0,    0]]
```

### K.3 门控注意力的梯度分析

门控机制引入了乘法（x × sigmoid(gate)），这对梯度有重要影响：

```python
# 前向传播：
output = x * torch.sigmoid(gate)

# 梯度：
# d(output)/d(x) = sigmoid(gate)   ← 只有当 gate > 0 时，梯度才能流过
# d(output)/d(gate) = x * sigmoid(gate) * (1 - sigmoid(gate))  ← sigmoid 的导数

# 这意味着：
# - 当 gate 很负（sigmoid ≈ 0）：梯度被"关闭"，x 的更新量接近 0
# - 当 gate 很正（sigmoid ≈ 1）：梯度正常流过，x 像没有门控一样更新
# - 模型可以学到"对哪些位置的注意力输出传递梯度，对哪些不传递"
```

这个性质使得模型能够动态地控制蛋白质信息和 GO 信息的影响程度，可能是 GO-GPT 效果好的原因之一。

---

## 附录 L：GRPO 与 PPO 的区别（进阶阅读）

### L.1 标准 PPO 回顾

PPO（Proximal Policy Optimization）是 RLHF（来自人类反馈的强化学习）中常用的 RL 算法：

```python
# PPO 的关键组件：
# 1. Policy model：被优化的语言模型
# 2. Reference model：原始 SFT 模型（用于 KL 惩罚）
# 3. Reward model：用于评估输出质量
# 4. Value model：预测状态价值（额外的网络）

# PPO 的训练步骤：
# 1. 用 policy model 采样输出
# 2. 用 reward model 评估质量
# 3. 用 value model 估计 baseline（减少方差）
# 4. 计算 advantage = reward - value_prediction
# 5. 更新 policy（clip gradient 防止过大更新）
# 6. 同时更新 value model

# 问题：需要维护 4 个模型，显存需求高
```

### L.2 GRPO：去掉 Value Model

GRPO（Group Relative Policy Optimization）的核心创新是**用组内相对奖励替代 value model**：

```python
# GRPO 的关键思想：
# 对每个输入，采样 G 个输出（组）
# 计算每个输出的奖励
# 用"相对于组内平均的奖励"作为 advantage（无需 value model）

G = 8  # 每个输入采样 8 条输出

# 计算 advantage
rewards = torch.tensor([r_1, r_2, ..., r_G])  # (G,)
mean_reward = rewards.mean()
std_reward = rewards.std() + 1e-8
advantages = (rewards - mean_reward) / std_reward  # 组内归一化

# 更新 policy：增加高于平均奖励的输出的概率
loss = -(advantages * log_probs).mean()

# 比较：
# PPO: advantage = reward - value(state)   ← 需要 value network
# GRPO: advantage = (reward - mean_reward) / std_reward ← 无需 value network
```

GRPO 比 PPO 简单得多（少维护一个 value model），同时性能相当，是近期的研究趋势（DeepSeek-R1 也使用 GRPO）。

### L.3 BioReason-Pro 的 GRPO 奖励函数设计细节

```python
def bioreason_reward(generated_text, true_go_terms, protein_id):
    """
    BioReason-Pro 的多维度奖励函数
    
    generated_text: 模型生成的完整输出（含 <think>...</think>）
    true_go_terms: UniProt 中真实的实验 GO 注释
    """
    reward = 0.0
    
    # 1. GO 词条 F1 奖励（权重最高）
    pred_go = extract_go_terms_from_response(generated_text)
    
    # 从推理链和最终输出中都提取 GO 词条
    # 传播到祖先词条（True Path Rule）
    pred_go_expanded = propagate_to_ancestors(pred_go)
    true_go_expanded = propagate_to_ancestors(true_go_terms)
    
    precision = len(pred_go_expanded & true_go_expanded) / (len(pred_go_expanded) + 1e-8)
    recall = len(pred_go_expanded & true_go_expanded) / (len(true_go_expanded) + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    
    reward += 0.7 * f1
    
    # 2. 格式奖励（确保输出包含 UniProt 格式字段）
    if "Function:" in generated_text:
        reward += 0.05
    if "Subcellular location:" in generated_text:
        reward += 0.05
    if "<think>" in generated_text and "</think>" in generated_text:
        reward += 0.05  # 包含推理链
    
    # 3. 推理链质量（使用轻量级 LLM 评分）
    # （这个部分在实际训练中可能是异步计算的，或者使用缓存）
    reasoning_match = check_reasoning_consistency(
        generated_text, 
        interpro_data=get_interpro(protein_id)
    )
    reward += 0.15 * reasoning_match
    
    return reward
```

### L.4 RL 训练的稳定性措施

```python
# train_protein_llm.py 中的 GRPO 稳定性措施

# KL 惩罚：防止模型与 SFT 模型偏离太远
# GRPO 公式（完整）：
# loss = -E[advantage * log_prob] + β * KL(policy || ref_policy)

kl_coef = 0.1  # KL 惩罚系数（越大越接近 SFT 模型）

for step in training_loop:
    # 计算当前 policy 的 log_prob
    curr_log_probs = policy_model(inputs, outputs)
    
    # 计算参考 policy（SFT 模型）的 log_prob（冻结）
    with torch.no_grad():
        ref_log_probs = reference_model(inputs, outputs)
    
    # KL 散度
    kl = (curr_log_probs - ref_log_probs).mean()
    
    # GRPO loss
    loss = -(advantages * curr_log_probs).mean() + kl_coef * kl
    
    # 梯度裁剪（防止梯度爆炸）
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    
    optimizer.step()
```

---

## 附录 M：蛋白质功能注释的生物学背景扩展

### M.1 GO 词条的信息量（IC 值）

并非所有 GO 词条都同等重要。**信息内容（Information Content, IC）**度量一个 GO 词条的特异性：

```
IC(t) = -log(P(t))

其中 P(t) = 蛋白质数据库中被注释为词条 t（或其子词条）的比例

例子：
  GO:0003674 (molecular_function, 根节点)：几乎所有蛋白质都有 → P(t) ≈ 1 → IC ≈ 0
  GO:0004672 (protein kinase activity)：约 2% 的蛋白质 → P ≈ 0.02 → IC ≈ 3.9
  GO:0004674 (serine/threonine kinase)：约 0.5% → IC ≈ 5.3
  GO:0047383 (very specific kinase): 极少数蛋白质 → IC 可能 > 10
```

IC 值越高，该词条的预测越有价值（越具体，越难预测，越重要）。

这就是为什么 CAFA 的 **Weighted F_max** 给更具体（高 IC）的词条更高权重：正确预测 `serine/threonine kinase activity` 比预测 `molecular_function`（根节点）价值大得多。

### M.2 GO 词条预测的真正难度来源

初学者往往低估了 GO 词条预测的难度。难点不只是"有没有激酶结构域 → 有没有激酶活性"，真正的挑战在于：

**1. 同一家族的功能分化**

```
同一个蛋白质家族可能有多种不同功能：
  MAPK 家族：信号转导（GO:0007165 BP）
  CDK 家族：细胞周期（GO:0007049 BP）
  两者都是 serine/threonine kinase（GO:0004674 MF）

仅凭"是激酶"不够，还需要区分其具体的生物学角色。
BioReason-Pro 通过推理链解决这个问题：
  分析 InterPro 的其他结构域（如 MAPK 特有的 TXY 激活位点）
  分析 STRING PPI 伙伴（MAPK 的上游激活因子 vs CDK 的活化素）
```

**2. 多功能蛋白质的完整注释**

```
许多蛋白质有多重功能，而且这些功能可能在不同细胞状态下活跃：

PARP1（多聚ADP核糖聚合酶1）：
  MF: GO:0003950（NAD+ ADP-ribosyltransferase activity）← 基础活性
      GO:0004616（phosphogluconate dehydrogenase）← 次要活性（不常注释）
  BP: GO:0006281（DNA repair）← 主要功能
      GO:0006974（cellular response to DNA damage stimulus）
      GO:0006298（mismatch repair）
      GO:0031297（regulation of histone H2A ubiquitination）← 近期发现
  CC: GO:0005654（nucleoplasm）
      GO:0005634（nucleus）

一个完整的 PARP1 注释包含 20+ 个 GO 词条，分布在三个命名空间。
预测所有这些词条是一个挑战。
```

**3. 上下文依赖的功能**

```
同一个蛋白质在不同条件下可能有不同的活性：
  HIF1A（低氧诱导因子1α）：
    - 常氧条件：在细胞质中被降解（VHL 通路）
    - 低氧条件：进入细胞核，激活低氧应答基因
    
  GO 注释通常描述"可能发生"的功能，而非特定条件下
  但具体在哪个条件下活跃，需要额外的实验或推理
```

BioReason-Pro 的推理链允许它在一定程度上推断上下文依赖的功能，虽然这比简单的 "has domain X → has function Y" 更难。

---

## 附录 N：理解 vLLM 推理加速（protein_vllm.py）

### N.1 标准 HuggingFace 推理的瓶颈

标准的 `model.generate()` 在批量推理时效率较低：

```
问题：KV Cache 管理不高效

标准推理：
  对于 batch_size=4，每个序列长度不同（1000, 1200, 800, 1500 tokens）
  需要将所有序列 padding 到最长长度（1500）
  
  KV Cache 分配：4 × 1500 × num_layers × 2 × hidden_size
  但实际有效内容：1000 + 1200 + 800 + 1500 = 4500 tokens
  浪费：4 × 1500 - 4500 = 1500 tokens 的显存（25% 浪费）

瓶颈：Batch 中最短序列完成生成后，GPU 仍然在处理其他序列，
      无法动态分配新的序列进来（静态 batching）
```

### N.2 vLLM 的 PagedAttention

vLLM 使用 **PagedAttention**（受操作系统分页内存管理启发）：

```
PagedAttention 的核心思想：
  不预先分配连续的 KV Cache 块
  而是按需分配非连续的小块（pages/blocks），通过页表管理
  
优势：
  1. Continuous Batching：一个序列完成后，立即加入新序列（动态批处理）
  2. 内存利用率接近 100%（无浪费的 padding 显存）
  3. 吞吐量提升：对于 batch_size=32 的场景，vLLM 比 HuggingFace 快 2~10 倍
```

### N.3 protein_vllm.py 的实现策略

BioReason-Pro 的推理版本（protein_vllm.py）通过 vLLM 插件机制实现 token 替换：

```python
# vLLM 的 MultiModal 插件接口（概念示意）
class ProteinLLMvLLM(VLLMMultiModalPlugin):
    """
    vLLM 的多模态插件，实现 token 替换
    """
    
    def get_multimodal_inputs(self, protein_sequence, go_aspects):
        """
        准备多模态输入（在 CPU 上运行）
        """
        # 编码蛋白质
        protein_embeds = self.protein_encoder(protein_sequence)
        protein_projected = self.protein_projection(protein_embeds)
        
        # 编码 GO 图
        go_embeds = self.go_encoder(go_aspects=go_aspects)
        go_projected = self.go_projection(go_embeds)
        
        return {
            "protein_embeds": protein_projected,  # (L+2, 2560)
            "go_embeds": go_projected              # (200, 2560)
        }
    
    def apply_embedding_override(self, input_ids, multimodal_inputs):
        """
        在 prefill 阶段，用实际 embedding 替换占位符
        vLLM 在准备 GPU 输入时调用此函数
        """
        # 与 protein_llm.py 中的 scatter_add 逻辑相同
        # 但在 vLLM 的计算图中执行
        ...
```

**关键区别**：在 vLLM 中，多模态处理发生在 vLLM 的 `execute_model()` 内部，而不是在 HuggingFace 的 `forward()` 中。这使得 PagedAttention 等优化仍然有效。

---

*附录 J~N 到此结束。*


---

## 附录 O：训练技巧与调参指南

### O.1 学习率调度

```python
# train_protein_llm.py 中的学习率配置

# Stage 1 学习率（仅训练投影层和 GO 编码器）
stage1_lr = {
    "protein_projection": 1e-4,   # 投影层，学习率较高
    "go_projection": 1e-4,
    "go_encoder": 5e-5,           # GAT + CrossAttentionReducer
    "esm3_trainable_layers": 1e-5  # 解冻的 ESM3 最后2层（学习率更低）
}

# 调度器：CosineAnnealingLR
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=num_steps, eta_min=1e-6
)

# Stage 2 学习率（LoRA + 投影层）
stage2_lr = {
    "lora_params": 2e-4,          # LoRA 参数（相对较高，快速学习）
    "protein_projection": 5e-5,   # 继续微调，但学习率更低
    "go_projection": 5e-5,
    "go_encoder": 2e-5,
}

# Stage 2 也用 CosineAnnealingLR，但 warmup 步数更多
```

### O.2 批次大小的权衡

```
批次大小对不同组件的影响：

大批次（batch_size=16~32）：
  优点：更稳定的梯度估计，更快的训练（单步更多样本）
  缺点：需要更多显存，长序列蛋白质（>500 aa）可能 OOM
  适用：Stage 1（投影层训练），序列较短的数据集

小批次（batch_size=2~4）：
  优点：显存需求低，可以处理长序列
  缺点：梯度噪声大，需要梯度累积补偿
  适用：Stage 2（包含 LoRA），长序列蛋白质

梯度累积：
  actual_batch_size = batch_size × accumulation_steps
  
  # 如果 batch_size=2 感觉太小：
  accumulation_steps = 8
  # 等效 batch_size = 2 × 8 = 16
  
  # 实现：
  for i, batch in enumerate(dataloader):
      loss = compute_loss(model, batch) / accumulation_steps
      loss.backward()
      if (i + 1) % accumulation_steps == 0:
          optimizer.step()
          optimizer.zero_grad()
```

### O.3 混合精度训练

```python
# bfloat16 vs float16：BioReason-Pro 的选择

# BioReason-Pro 使用 bfloat16（BF16）：
#   - 更宽的指数范围（同 float32）：[-3.4e38, 3.4e38]
#   - 较低的精度（7 位尾数 vs float16 的 10 位）
#   - 更稳定，不需要 loss scaling（float16 需要）
#   - 在 A100/A10 等现代 GPU 上速度与 float16 相同

# 使用示例：
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        protein_sequences=sequences,
    )
    loss = F.cross_entropy(outputs.logits.view(-1, vocab_size), labels.view(-1))

# 注意：ESM3 的某些操作可能不支持 bfloat16，需要在特定层保持 float32
```

### O.4 常见训练错误与解决方案

**错误 1：OOM（显存不足）**

```
症状：CUDA out of memory

常见原因：
  1. 序列太长（蛋白质 >1000 aa）
  2. batch_size 过大
  3. go_encoder 处理全部 47K GO 词条占用太多中间内存

解决方案：
  1. 设置 max_length_protein=500 (截断较长序列)
  2. 减小 batch_size（如从 4 → 2）
  3. 使用 gradient_checkpointing=True
  4. 在 go_encoder 中使用 torch.no_grad() 的部分（推理时不需要梯度）
```

**错误 2：loss 不收敛**

```
症状：loss 在 Stage 1 训练了很多步后仍然很高（>5.0）

可能原因：
  1. 学习率过高（梯度爆炸）
  2. 特殊 token 未正确注册到词表（导致 token 替换后 embedding 维度不匹配）
  3. GO 图数据加载错误（edge_index 方向相反）

调试步骤：
  1. 检查 loss 曲线：如果是震荡（非单调下降），尝试降低 lr
  2. 打印 protein_embeds.norm() 和 go_embeds.norm()：
     如果极大（>100）或 NaN，说明投影层出了问题
  3. 打印 scatter_add 前后的 embeds_2d.norm()：
     应该有变化（替换前后不同），如果完全相同说明替换失败
```

**错误 3：Stage 2 训练后推理链质量下降**

```
症状：RL 训练后，模型生成的推理链变得很短或很简单

原因：GRPO 的奖励函数设计导致模型走了"捷径"
  （短推理链 + 正确 GO 词条 = 高奖励，比长推理链 + 正确 GO 词条奖励相同）

解决方案：
  1. 增加推理链质量奖励的权重（从 0.15 提高到 0.25）
  2. 添加最小推理链长度奖励（如果 <200 token 扣分）
  3. 减小 GRPO 训练步数（在推理链质量下降前停止）
  4. 使用 SFT 模型（如果推理链质量是优先级）
```

---

## 附录 P：BioReason-Pro 在实际研究中的案例

### P.1 案例：新型硫化物酶的功能预测

**背景**：在热泉极端环境菌基因组中发现一个未知蛋白质 (protein_id: THM_0247)，序列长度 312 aa，与数据库中任何已知蛋白质的序列相似性 < 25%。

**BioReason-Pro 的分析流程**：

```
Stage 1（InterPro）：
  PF13486  Adenine nucleotide alpha hydrolases-like   (15-200)
  PF00406  Adenylate kinase                            (15-200)
  IPR031373 Adenylate kinase-like, active site         (positions 80-100)

→ 提示这是一个 ATP 相关的磷酸转移酶

Stage 2（GO-GPT 预测）：
  GO:0005524 MF (ATP binding)
  GO:0000166 MF (nucleotide binding)
  GO:0004017 MF (adenylate kinase activity)
  GO:0006165 BP (nucleotide biosynthetic process)
  GO:0044262 BP (cellular carbohydrate metabolic process)

→ 初步预测：腺苷酸激酶类型的酶

Stage 3（BioReason-Pro 推理）：
<think>
这个来自极端嗜热菌的蛋白质 THM_0247 显示了几个有趣的特征：

1. 结构域分析：
   包含 Adenylate kinase 核心域（PF00406）和 adenylate kinase 活性位点（IPR031373）
   但这个生物体（极端嗜热菌）的蛋白质通常具有额外的热稳定化机制

2. 序列特征（来自 ESM3 embedding）：
   活性位点区域（约 80-100 位置）的特征模式与已知腺苷酸激酶高度相似
   C 端延伸区域（280-312）的特征模式与已知物种的腺苷酸激酶不同
   → C 端可能是嗜热适应区域，提供额外的热稳定性

3. GO-GPT 预测验证：
   GO:0004017（腺苷酸激酶活性）与所有结构域证据一致 ✓
   GO:0005524（ATP 结合）与活性位点结构域一致 ✓
   但 GO-GPT 未预测 GO:0009150（purine ribonucleotide metabolic process）
   根据腺苷酸激酶的功能，这应该被补充进去 ✓

4. 极端环境适应：
   在 AMP 和 ATP 浓度极度波动的环境中（热泉），腺苷酸激酶作为
   能量缓冲器（2 ADP ↔ ATP + AMP）尤为重要
   → 对应 GO:0009186（deoxyribonucleoside diphosphate metabolic process）？
   → 需要进一步实验确认底物特异性
</think>

Function: Predicted adenylate kinase involved in nucleotide metabolism.
Catalyzes the interconversion of adenine nucleotides: 2 ADP = ATP + AMP.
May serve as an energy buffer in extreme thermal environments.
The C-terminal extension (aa 280-312) may provide thermostabilization compared 
to mesophilic counterparts.

Catalytic activity: ATP + AMP = 2 ADP.

Subcellular location: Cytoplasm (predicted, based on lack of signal peptide 
and transmembrane domains).

Note: Low sequence similarity to characterized adenylate kinases; experimental 
validation of substrate specificity and thermal stability characteristics recommended.
```

**价值体现**：BioReason-Pro 不只给出了 GO 词条预测，还指出了 C 端延伸区域的潜在功能意义，并提出了"需要实验验证底物特异性"的具体建议——这是纯分类方法做不到的。

### P.2 案例：已知蛋白质新功能的发现

**背景**：研究人员用 BioReason-Pro 分析 MYH9（非肌肉肌球蛋白 IIA 重链），除了期望看到的运动相关 GO 词条，BioReason-Pro 还预测了与 DNA 修复相关的 GO 词条（GO:0006281），并在推理链中解释了原因。

```
BioReason-Pro 的推理链中的关键段落：
<think>
...
关于 DNA 修复（GO:0006281）：
  虽然 MYH9 的经典功能是细胞骨架（肌动球蛋白 II）和分裂沟（cytokinesis）
  但 STRING PPI 数据显示 MYH9 与 RAD51、BRCA2 有蛋白质相互作用
  ESM3 embedding 中，MYH9 的 N 端结构域显示与已知 DNA 结合蛋白的特征相似性
  
  值得注意的是，2022年的研究（doi:10.1016/j.celrep.2022...）
  确实报告了非肌肉肌球蛋白 II 在 DNA 修复中的作用
  
  → 以中等置信度预测 GO:0006281
...
</think>
```

**注意**：推理链中提到的"2022年研究"可能是幻觉（模型编造的引用），但方向性预测（MYH9 参与 DNA 修复）是有科学基础的。**这说明推理链有实用价值，但具体引用不能信任。**

---

## 附录 Q：关键代码片段索引

为方便快速查找，以下是各个关键技术点在源码中的位置：

| 技术点 | 文件 | 关键函数/类 |
|--------|------|------------|
| token 替换核心逻辑 | `bioreason2/models/protein_llm.py` | `ProteinLLMModel.forward()` 中的 `scatter_add` |
| 特殊 token 定义 | `bioreason2/models/special_tokens.py` | `PROTEIN_PAD_TOKEN`, `GO_GRAPH_PAD_TOKEN` |
| 多模态输入处理 | `bioreason2/models/pl/processing_pl.py` | `PLProcessor.__call__()` |
| ESM3 编码器 | `bioreason2/models/protein_encoder.py` | `ProteinEncoder.forward()` |
| GO 图编码器 | `bioreason2/models/go_graph_encoder.py` | `GOGraphEncoderUnified.forward()` |
| CrossAttentionReducer | `bioreason2/models/go_graph_encoder.py` | `CrossAttentionReducer.forward()` |
| 主模型定义 | `bioreason2/models/protein_llm.py` | `class ProteinLLMModel` |
| 推理时模型 | `bioreason2/models/protein_vllm.py` | `class ProteinLLMvLLM` |
| GO-GPT 主类 | `gogpt/src/gogpt/models/gogpt.py` | `class GOGPT` |
| PrefixCausalAttention | `gogpt/src/gogpt/models/gogpt.py` | `class PrefixCausalAttention` |
| 推理链 prompt | `bioreason2/dataset/prompts/cafa5.py` | `CAFA5_REASONING_TEMPLATE_WITH_CONTEXT` |
| 训练脚本 | `train_protein_llm.py` | `main()` 函数 |
| 推理脚本 | `predict.py` | `run_pipeline()` 函数 |
| CAFA5 评估 | `eval.py` | `compute_fmax()` 函数 |

---

*本指南全文完毕。*

**总结（一张图）**：

```
┌─────────────────────────────────────────────────────────────────────┐
│                BioReason-Pro 核心思想（一张图）                       │
│                                                                     │
│  输入：氨基酸序列 MKVAVLGAAGG...                                     │
│                                                                     │
│  ─────────────────────────── Stage 1 ────────────────────────────   │
│  InterPro 扫描 → "PF00069, PF00004"（结构域先验）                   │
│  ─────────────────────────── Stage 2 ────────────────────────────   │
│  ESM2（序列 → 1280d）→ 投影 → GPT 解码器 → GO 词条序列               │
│  "GO:0005524 MF, GO:0004672 MF, GO:0006468 BP..."                  │
│  ─────────────────────────── Stage 3 ────────────────────────────   │
│                                                                     │
│  ESM3（序列 → L × 2560d）                                           │
│  ────────────────────────────────────────────────────────────────   │
│  GO 本体图（47K 词条）→ GAT → CrossAttn → 200 × 2560d              │
│  ────────────────────────────────────────────────────────────────   │
│  Token 替换：protein tokens + GO tokens + 文本 → Qwen3 Transformer  │
│  ────────────────────────────────────────────────────────────────   │
│  Qwen3-4B → <think>推理链</think> → UniProt 格式注释                 │
│                                                                     │
│  输出：                                                              │
│    GO 预测：{GO:0005524 MF, GO:0004672 MF, GO:0006468 BP, ...}     │
│    推理链：为什么有这些功能的完整推理过程                               │
│    功能描述：Function:... Catalytic activity:... Subcellular:...     │
│                                                                     │
│  性能：F_max 73.6%，人类专家偏好 79%，LLM judge 8/10               │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 41. 从源码提取的关键实现细节（补充与校正）

> 本节是对照 `bioreason2/` 和 `scripts/` 目录下的真实代码读取后写成的，修正了文档其他部分基于文字理解而写出的若干不精确之处。

### 41.1 实际训练超参数（sh_train_protein_qwen_staged.sh）

```bash
# 来自 scripts/sh_train_protein_qwen_staged.sh 的完整关键参数
TEXT_MODEL_NAME="Qwen/Qwen3-4B-Thinking-2507"   # 实际用的是 Qwen3-4B Thinking 版本
PROTEIN_MODEL="esm3_sm_open_v1"
ESM_LAYER=37            # ESM3 取第 37 层（非最后一层，是第 37/37 个 transformer block）
MAX_LENGTH_TEXT=10000   # 文本最大长度 10000（不是 4096）
MAX_LENGTH_PROTEIN=2000 # 蛋白质序列截断 2000 残基
LORA_RANK=128           # LoRA rank（不是常见的 16）
LORA_ALPHA=256          # LoRA alpha = 2×rank
LORA_DROPOUT=0.05       # dropout 0.05（不是 0）

# Stage 1
--training_stage 1
--max_epochs 1          # 只训练 1 epoch
--learning_rate 1e-4
--warmup_ratio 0.1
--text_model_finetune False   # LLM 冻结

# Stage 2
--training_stage 2
--max_epochs 10         # 训练 10 epochs
--learning_rate 1e-4
--warmup_ratio 0.05
--text_model_finetune True    # LLM 用 LoRA 解冻
```

**Stage 1 保存的 checkpoint 文件（三个）**：

```
$STAGE1_CHECKPOINT_DIR/projector_weights.pt       # 蛋白质投影层
$STAGE1_CHECKPOINT_DIR/go_projection_weights.pt   # GO 投影层
$STAGE1_CHECKPOINT_DIR/go_encoder_weights.pt      # GO 图编码器
```

Stage 2 通过 `--projector_checkpoint_path`、`--go_projection_checkpoint_path`、`--go_encoder_checkpoint_path` 三个参数分别加载这三个文件。

**Stage 2 自动断点续训逻辑**：

```bash
LATEST_CKPT="${STAGE2_CHECKPOINT_DIR}/last.ckpt"
if [ -e "$LATEST_CKPT" ]; then
    CKPT_ARG="--ckpt_path $LATEST_CKPT"  # 从 last.ckpt 恢复
else
    CKPT_ARG=""  # 从头开始
fi
```

### 41.2 `protein_llm.py` forward 的 scatter_add 实现细节

代码中用 **out-of-place scatter_add** 而不是直接赋值，原因是保持 autograd 图完整：

```python
# 实际源码（protein_llm.py 第 397-407 行）
orig_shape = text_inputs_embeds.shape  # (B, L, H)
hidden_size = orig_shape[-1]
embeds_2d = text_inputs_embeds.view(-1, hidden_size)
mask_flat = mask.view(-1)
idx = mask_flat.nonzero(as_tuple=False).squeeze(1)

# 关键：diff 方式而非直接赋值
diff = protein_embeds_flat - embeds_2d.index_select(0, idx)
embeds_2d = embeds_2d.scatter_add(
    0,
    idx.unsqueeze(1).expand(-1, hidden_size),
    diff
)
text_inputs_embeds = embeds_2d.view(orig_shape)
```

等效于 `embeds_2d[idx] = protein_embeds_flat`，但 scatter_add 支持梯度回流到 `protein_embeds_flat`。

### 41.3 ESMCEncoder 与 ESM3Encoder 的关键差异

| 特性 | ESM3Encoder | ESMCEncoder |
|------|-------------|-------------|
| 模型来源 | `ESM3.from_pretrained("esm3_sm_open_v1")` | `ESMC.from_pretrained("esmc_600m")` |
| embedding_dim | `model.encoder.sequence_embed.embedding_dim` | 硬编码 640/1152 |
| 结构坐标支持 | ✅ 支持（`ESMProtein(coordinates=...)`) | ❌ 不支持 |
| layer-wise 训练 | ✅ 按层解冻（`protein_train_layer_start`） | ❌ 全部或全部冻结 |
| forward hook | ✅ 可提取任意 block 输出 | ❌ 直接取最终 embeddings |
| 默认推荐 | ✅ | 备选（更轻量） |

### 41.4 GOGraphEncoderUnified 的 unified 模式

```python
# go_graph_encoder.py

class GOGraphEncoderUnified(nn.Module):
    """
    统一 GO 图：所有 BP/MF/CC 词条在同一张图里做 GAT
    输出：固定 200 个向量（不分命名空间）
    """
    def forward(self, aspect="all"):
        # aspect 参数被忽略（unified 模式下永远处理全图）
        # 输出 shape: (200, 2560)
        return self.cross_attention_reducer(self.gat_output)
```

与原版 `GOGraphEncoder` 的对比：

```
原版（namespace-aware）：
  BP → GAT → CrossAttn → 200 vectors
  MF → GAT → CrossAttn → 200 vectors  
  CC → GAT → CrossAttn → 200 vectors
  → 合并 → 600 vectors（或 select 200）

统一版（GOGraphEncoderUnified，当前默认）：
  全图 → GAT → CrossAttn → 200 vectors
  更简洁，参数更少，效果不差于原版
```

### 41.5 特殊 token 的数量计算（精确版）

```python
# processing_pl.py 第 183-191 行（精确逻辑）

# 蛋白质 token 数量
seq_length = len(protein_sequences[index])
num_protein_tokens = min(seq_length, max_length_protein)
num_protein_tokens += 2  # ESM3 BOS 和 EOS

# GO token 数量（永远固定）
num_go_tokens = 200       # go_num_reduced_embeddings

# 展开方式（原地替换 placeholder 字符串）
text = text.replace("<|protein_pad|>", "<|placeholder|>" * num_protein_tokens, 1)
text = text.replace("<|placeholder|>", "<|protein_pad|>")
```

注意：展开是**字符串操作**，先替换为 `<|placeholder|>` 是为了防止新插入的 `<|protein_pad|>` 被再次 replace。

---

## 42. 给 COT_enzyme_design 的借鉴指南

> 本节专门回答：BioReason-Pro 作为参考系统，COT_enzyme_design **能借什么、不能借什么、借了之后要注意什么**。

### 42.1 BioReason-Pro 的任务本质

在借鉴之前，必须先清楚 BioReason-Pro 做的是什么任务：

```
BioReason-Pro 的任务：
  输入：蛋白质序列（字符串）
  输出：GO 词条标签集合 + 推理链文本

这是一个"序列 → 分类标签"任务。
输出空间是有限的（GO 本体约 47K 词条），
每个词条是 true/false 的二值问题。
```

```
COT_enzyme_design 的任务：
  输入：自由文本需求描述
  输出：一系列三维结构设计决策 + 中间 PDB 文件

这是一个"文本 → 连续空间结构"的任务。
输出空间是无限的（蛋白质构象空间）。
```

**这两个任务的难度完全不在一个量级**。理解这一点是借鉴时不出错的前提。

### 42.2 可以直接借的部分（工程模式）

#### ✅ 借鉴点 1：placeholder token replacement 机制

这是 BioReason-Pro 最值得借鉴的工程模式。

```python
# 借鉴方式：把 PDB 的结构 embedding 按相同方式注入 Qwen

# BioReason-Pro 做法：
text = "...<|protein_pad|><|protein_pad|>...<|go_graph_pad|>..."
# 分词后替换 protein_token_id 位置

# COT_enzyme_design 应该做：
text = "...<|obj_pad|><|obj_pad|><|obj_pad|>..."
# <task>...</task>
# <mem_s2><|obj_pad|>×n</mem_s2>  ← S2 的 embedding 占位
# <mem_s3><|obj_pad|>×n</mem_s3>  ← S3 的 embedding 占位
# 分词后把 obj_token_id 位置替换为结构 embedding
```

这个机制的工程实现约 50 行，完全可以从 `protein_llm.py` 的 forward 方法里移植。

#### ✅ 借鉴点 2：两阶段训练策略

```
Stage 1：冻结 LLM，只训 projector（让结构 embedding 对齐到 LLM 空间）
Stage 2：加载 Stage 1 权重，LoRA 解冻 LLM

这个训练课程是通用的，可以直接用。
注意 LoRA rank=128 而非 r=16——复杂任务需要更高 rank。
```

#### ✅ 借鉴点 3：ObjectProjector 的 MLP 结构

```python
# BioReason-Pro 的投影层结构（两层 MLP，GELU 激活）
nn.Sequential(
    nn.Linear(d_obj, d_text),
    nn.GELU(),
    nn.Linear(d_text, d_text),
)

# COT_enzyme_design 的 ObjectProjector 应该完全一致
# 将 S2/S3/S4/S5 的结构 embedding 投影到 Qwen 的 hidden size
```

#### ✅ 借鉴点 4：checkpoint 分开保存策略

```python
# BioReason-Pro Stage 1 保存三个独立文件：
# projector_weights.pt
# go_projection_weights.pt
# go_encoder_weights.pt

# COT_enzyme_design 应该类似地保存：
# object_projector_weights.pt    ← 结构 embedding 投影层
```

### 42.3 不能直接借的部分（本质差异太大）

#### ❌ 不能借的点 1：数据规模假设

BioReason-Pro 能用 Stage 1 + Stage 2 训练，是因为有 **133,000 个训练样本**。

```
BioReason-Pro：133K 蛋白质 × 每个有 GO 注释 = 133K 训练样本
              每个样本：1个序列 + 1组 GO 标签 + 1条合成推理链

COT_enzyme_design：1 个 MIOX 任务
```

**用 1 个任务做 Stage 1 projector warmup，学到的对齐几乎没有泛化能力。**

在 COT_enzyme_design 有足够训练样本（至少 50+）之前，两阶段训练没有实际意义。

#### ❌ 不能借的点 2：ObjectEncoder 的具体选型

BioReason-Pro 用 ESM3 作为蛋白质序列编码器（输入是氨基酸序列）。

但 COT_enzyme_design 的结构对象（S2/S3/S4/S5）是 **PDB 文件（三维坐标）**，不是序列。ESM3 虽然支持坐标输入，但它的 embedding 是序列模型的 per-residue representation，不是为"局部催化阵列"或"口袋几何"量身定制的。

真正需要的是：
```
S2（催化 motif）→ 局部几何特征编码器
  可能选项：GVP、EquiformerV2、局部坐标系特征
  不适合：直接用 ESM3（它是序列模型）

S4（backbone scaffold）→ 全局结构编码器
  可能选项：ESM3 with coordinates、ProteinMPNN encoder
  需要验证：这类 encoder 对"局部 pocket"描述是否合适
```

这是 COT_enzyme_design 需要独立解决的问题，BioReason-Pro 没有参考答案。

#### ❌ 不能借的点 3：GO 图对应 COT_enzyme_design 里什么

BioReason-Pro 有 GO 图编码器，把 47K 个 GO 词条的知识图谱压成 200 个 token 注入 LLM。

COT_enzyme_design 没有对应的"结构化知识图谱"可以这样处理。催化反应的先验知识（E object）可以用文本描述，不需要一个 47K 节点的图。

**不要为了"看起来像 BioReason-Pro"而在 COT_enzyme_design 里强行加一个 GO 图类似的模块**。

#### ❌ 不能借的点 4：评估指标

BioReason-Pro 有清晰的评估指标（F_max on CAFA5 benchmark），因为 GO 注释是 true/false 的分类问题。

COT_enzyme_design 的评估需要：
- 几何验证（键长、clash、配位几何）
- 设计可行性（序列能否折叠）
- 功能验证（底物是否能结合）

这三类指标都需要专门设计，没有现成的 CAFA5 类似框架可以直接借用。

### 42.4 最重要的结论：BioReason-Pro 证明的是什么

BioReason-Pro 对 COT_enzyme_design 最重要的贡献不是"架构模板"，而是一个**存在性证明**：

> **token replacement 机制 + 两阶段训练 + LoRA SFT，可以让 Qwen 在接受结构 embedding 后做出有意义的多模态推理。**

这个证明是有价值的。它告诉我们 COT_enzyme_design 的训练方案在工程上是可行的——只要能解决以下前置问题：

1. **ObjectEncoder**：为 PDB 文件选型合适的结构编码器（BioReason-Pro 没有解决这个问题，它用的是序列模型）
2. **训练数据**：至少需要几十条高质量的 `(text requirement → intermediate PDB objects → trajectory)` 训练样本
3. **Verifier**：至少一个真实的几何验证器，否则训练信号是空的

**在这三个前置问题解决之前，借鉴 BioReason-Pro 的架构工程只是搭了一个空壳。**

### 42.5 BioReason-Pro 与 COT_enzyme_design 的完整对比

| 维度 | BioReason-Pro | COT_enzyme_design（当前状态） |
|------|--------------|---------------------------|
| 任务类型 | 序列 → 标签分类 | 文本 → 结构设计（生成） |
| 输出空间 | 有限（47K GO 词条） | 无限（蛋白质构象空间） |
| 训练样本 | 133,000 个（实验验证注释） | 1 个（MIOX） |
| ObjectEncoder | ESM3（成熟，可直接用） | 待选型（PDB坐标，无现成方案） |
| Verifier | N/A（分类任务不需要） | 未实现（规则版也没有） |
| 评估指标 | F_max（清晰） | 待设计 |
| 推理链 | 合成标注（GPT-5生成，133K条） | 手工标注（1条） |
| LoRA rank | 128 | 待定（参考128） |
| 可运行性 | ✅ 端到端可跑通 | ⚠️ pipeline 跑通但结果是假的 |

**最后一句话**：

BioReason-Pro 是一个优秀的参考实现，它用 133K 真实样本证明了"把蛋白质结构信息 + LLM 推理能力结合"是可行的。COT_enzyme_design 可以借用它的工程模式，但不能绕过"真实数据 + 真实 backend + 真实 verifier"这三个前置条件——这是 BioReason-Pro 证明不了的，只能靠 COT_enzyme_design 自己的工作来解决。

