# 基于真正Agentic推理的酶设计系统

**设计提案 v1.0**
**日期：2026-04-06**
**定位：研究级技术提案，面向已了解现有COT_enzyme_design局限性的研究者**

---

## 目录

- [0. 核心批判：为什么"拼模型"不等于"推理"](#0)
- [1. 设计哲学：什么是真正的Agentic Reasoning](#1)
- [2. 系统架构](#2)
- [3. Theozyme提取：从反应到几何约束](#3)
- [4. Phase 1: 目标分析](#4)
- [5. Phase 2: 骨架搜索与生成](#5)
- [6. Phase 3: 序列优化](#6)
- [7. Phase 4: 催化验证](#7)
- [8. The Reasoning Loop: Agent行动-观察-推理循环](#8)
- [9. 失败分析的类型学](#9)
- [10. 现有工具的真实定位](#10)
- [11. 记忆与状态管理](#11)
- [12. 评估指标体系](#12)
- [13. 与当前方案的对比表](#13)
- [14. 实现路线图](#14)
- [15. 具体例子：设计Kemp eliminase](#15)

---

## <a id="0"></a>0. 核心批判：为什么"拼模型"不等于"推理"

### 0.1 COT的本质要求：中间步骤可验证

Chain-of-Thought（COT）这个名称具有误导性。真正的推理链要求：

1. **每个中间步骤必须产生可程序化验证的产物**。如果步骤k的输出无法被独立的验证器检查，那么步骤k+1建立在不可靠的基础上，这条"链"根本不是链，而是一段无法审计的文字流。

2. **每个步骤的失败必须能传递诊断信息**。推理不是单向的文字生成。真正的推理能在步骤k失败时，将失败原因反馈给搜索策略，修改后续步骤的方向。

3. **中间状态必须有明确的语义**。"分析底物结构后，选择合适的催化残基"这类描述不是推理——它是对推理的文字模拟。真正的推理步骤应对应可计算的对象：底物的SMILES/坐标、残基的三维位置、键长键角的数值。

当前COT_enzyme_design方案在这三个标准上全部不满足。

### 0.2 当前方案的三个断口

**断口一：接口断（Interface Gap）**

三个模型（Prot2Chat + ProtTeX + RFdiffusion3）之间没有语义一致的数据格式：

```
Prot2Chat输出：自然语言文本（"该酶活性位点包含Ser195、His57、Asp102..."）
        ↓
    [没有解析器]
        ↓
ProtTeX输入：结构token序列（512码VQ离散化坐标）
        ↓
    [没有几何验证]
        ↓
RFdiffusion3输入：conditioned noising process参数
```

这条链中，文字到结构token的转换没有任何程序化保证。Prot2Chat生成的催化残基描述是否与ProtTeX生成的token位置一致？无从验证。

**断口二：目标断（Objective Gap）**

整个pipeline没有统一的目标函数。三个模型分别优化不同的代理目标：

- Prot2Chat：最大化问答自然语言的似然
- ProtTeX：最大化结构token序列的自洽性
- RFdiffusion3：最大化生成backbone的成核概率

没有任何一个环节明确优化"这个酶能催化目标反应吗？"。

**断口三：反馈断（Feedback Gap）**

整个pipeline是**开环**的：

```
输入 → Prot2Chat → ProtTeX → RFdiffusion3 → 输出
                                              ↑
                                    没有任何反馈回路
```

如果最终生成的结构在计算验证中失败（活性位点几何错误、底物无法结合），这个失败信息无法被任何模型利用来改进下一次生成。每次运行都是从零开始的独立尝试。

### 0.3 LLM做结构推理的根本局限

这是最需要正视的一点。大型语言模型的结构推理能力存在以下根本性局限，这些不是工程问题，而是架构问题：

**局限一：LLM不能做空间关系计算**

"His57与Ser195之间的距离应该是3.1Å"——LLM可以从训练数据中模式匹配出这个数字，但无法验算。真实计算需要两点间的欧氏距离公式，这是解析几何，不是语言模式匹配。

当LLM说"活性位点几何合理"时，它的依据是训练集中相似描述的统计频率，而不是实际计算的键长键角。

**局限二：LLM不能做量子化学**

酶催化的关键——过渡态稳定性——需要QM/MM计算或至少半经验量子化学。LLM无法计算电子密度分布、无法估计活化能。它能说出"氢键稳定过渡态"，但无法计算这个氢键贡献多少kcal/mol的稳定化能。

**局限三：LLM的"推理"是分布外外推**

训练数据集中的天然酶已经经过亿年进化优化。当设计一个全新的人工酶时，我们面对的结构空间在训练分布之外。LLM在分布内可以模式匹配，在分布外只能外推——而外推的可靠性无法评估。

**正确定位**：LLM的价值在于**策略**（知道什么方向可能有效），而不在于**计算**（计算必须由计算工具完成）。

---

## <a id="1"></a>1. 设计哲学：什么是真正的Agentic Reasoning

### 1.1 ReAct框架：Reason → Act → Observe → Reason...

Yao et al. (2022) 提出的ReAct框架是agentic reasoning的基础范式。其核心不在于循环本身，而在于**每一步的输出类型**：

```
REASON  → 产生：结构化决策（不是自由文字）
   ↓
 ACT    → 调用：计算工具（不是语言模型推理）
   ↓
OBSERVE → 读取：工具的结构化输出（不是文字描述）
   ↓
REASON  → 基于观察更新：搜索状态 + 假设 + 下一步计划
```

关键的区别在于：**LLM只做Reason步骤，计算工具做Act步骤，Observe步骤读取的是工具的数值输出，而非另一个LLM的文字描述**。

当前方案中，"LLM读取LLM的输出"这条链完全破坏了ReAct的可验证性。Prot2Chat生成文字，ProtTeX读取文字（或把文字转换成token时丢失了精确性）——这里没有任何可计算的中间状态。

### 1.2 每步产生可程序化消费的结构化产物

在正确的agentic酶设计中，每一个推理步骤必须产生一个可被下一步程序直接读取的结构化产物：

| 步骤 | 产物格式 | 下一步如何消费 |
|------|---------|--------------|
| Theozyme提取 | `catalytic_constraint.json` | RFdiffusion3直接读取约束参数 |
| Scaffold生成 | PDB文件 + `scaffold_metrics.json` | ESMFold/AF2进行自洽性检查 |
| 序列设计 | FASTA + `sequence_scores.json` | AF2预测结构，计算TM-score |
| 催化验证 | `docking_result.json` + `rosetta_scores.json` | 计算复合评分，更新Pareto前沿 |
| 失败分析 | `failure_diagnosis.json` | 直接更新`catalytic_constraint.json`中的参数 |

没有任何一步的输出是自由文字。LLM的Reason步骤读取JSON，产生JSON；计算工具读取JSON/PDB，产生JSON/PDB。这个管道是完全可程序化审计的。

### 1.3 计算工具做计算，LLM做策略

这条分工原则必须严格执行：

**计算工具的职责（不可替代）：**
- 空间几何：键长、键角、二面角、RMSD（NumPy就可以做，或者OpenBabel/MDAnalysis）
- 能量计算：Rosetta ddG、AutoDock评分函数、OpenMM力场能量
- 结构预测：ESMFold的pLDDT、AF2的predicted aligned error
- 序列分析：BLAST E值、Foldseek TM-score、HMMER bit score

**LLM的职责（其真正优势所在）：**
- 从失败模式的集合中识别主导原因：`failure_mode_distribution`中哪个类型占多数？
- 建议下一步应该尝试的约束修改策略：基于diagnosi的`constraint_update`
- 从文献/数据库检索中提取theozyme的先验知识
- 在多个候选策略中选择最值得尝试的一个（基于设计历史）

**严格禁止的行为：**
- LLM"计算"活性位点残基之间的距离
- LLM"评估"结构的合理性（应由Rosetta/AF2做）
- LLM直接输出坐标（应由扩散模型/physics-based方法做）

### 1.4 显式搜索状态管理

Agentic方法与Pipeline方法最本质的区别：**有状态（stateful）vs 无状态（stateless）**。

Pipeline每次运行是独立的：输入 → 处理 → 输出。两次运行之间没有任何信息共享。

Agent维护一个持续更新的搜索状态：

```python
SearchState = {
    "iteration": int,                    # 当前迭代轮次
    "design_history": List[DesignRecord],# 所有尝试过的设计及其评分
    "constraint_history": List[ConstraintVersion],  # 约束的演化历史
    "hypothesis_log": List[Hypothesis],  # Agent在每轮做出的推断
    "pareto_front": List[DesignRecord],  # 当前Pareto最优候选集
    "failure_distribution": Dict[str, float],  # 失败模式的频率分布
    "compute_budget": ComputeBudget,     # 剩余计算预算
    "accepted_hypotheses": List[str],    # 被验证的设计假设
}
```

这个状态对象在整个设计过程中持续存在，每一轮迭代都会更新它。Agent在做决策时读取这个状态，不是从零开始，而是基于所有已有信息进行推断。

---

## <a id="2"></a>2. 系统架构

### 2.1 总体架构图

```
┌─────────────────────────────────────────────────────────────────────┐
│                    AGENTIC ENZYME DESIGN SYSTEM                      │
│                                                                       │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │                      MEMORY LAYER                             │   │
│  │  design_history │ constraint_history │ pareto_front          │   │
│  │  hypothesis_log │ failure_distribution │ compute_budget      │   │
│  └──────────────────────────┬───────────────────────────────────┘   │
│                              │ read/write                             │
│  ┌───────────────────────────▼──────────────────────────────────┐   │
│  │                    REASONING CORE (LLM)                       │   │
│  │                                                               │   │
│  │  Input:  structured JSON from PERCEPTION layer               │   │
│  │  Output: structured JSON action decisions                     │   │
│  │                                                               │   │
│  │  Reads:  SearchState + ToolOutputs                           │   │
│  │  Writes: ConstraintUpdate + ToolCallSpec + Hypothesis        │   │
│  └──────┬───────────────────────────────────────────────────────┘   │
│         │ action specs (JSON)     ▲ structured observations (JSON)   │
│  ┌──────▼──────────────────────────┴─────────────────────────────┐  │
│  │                ACTION / PERCEPTION LAYER                      │  │
│  │                                                               │  │
│  │  GENERATION TOOLS:              EVALUATION TOOLS:            │  │
│  │  • RFdiffusion3                 • ESMFold (pLDDT)            │  │
│  │    - partial diffusion          • AF2 (self-consistency)     │  │
│  │    - motif scaffolding          • Rosetta (ddG, energy)      │  │
│  │  • LigandMPNN                   • AutoDock Vina / GNINA      │  │
│  │    - substrate-aware seqdes     • OpenMM (short MD, 50ns)    │  │
│  │                                 • geometry checker           │  │
│  │  DATABASE TOOLS:                  (MDAnalysis scripts)       │  │
│  │  • BLAST (sequence homology)                                 │  │
│  │  • Foldseek (structure homology) ANNOTATION TOOLS:          │  │
│  │  • UniProt API                  • HMMER (domain annotation)  │  │
│  │  • PDB search API               • EC number classifier       │  │
│  │  • QM/MM databases              • ConSurf (conservation)     │  │
│  └───────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

### 2.2 信息流的方向

```
[Phase 1: Target Analysis]
  输入: reaction_smarts.txt / substrate_smiles.txt
    │
    ├─→ BLAST + Foldseek → homolog_list.json
    │         │
    │         └─→ PDB fetch → homolog_structures/
    │
    ├─→ EC number classification → ec_number.json
    │
    ├─→ Theozyme extraction from homologs → theozyme_consensus.json
    │
    └─→ QM/MM database query → ts_geometry.json
              │
              ▼
         catalytic_constraint.json  ← Phase 1 终态输出

[Phase 2: Scaffold Generation]
  输入: catalytic_constraint.json
    │
    ├─→ Strategy decision (homolog exists? → partial diffusion / de novo → motif scaffolding)
    │
    ├─→ RFdiffusion3 (500-1000 candidates) → scaffold_pdbs/
    │
    └─→ ESMFold self-consistency check → scaffold_metrics.json
              │
              ▼
         top50_scaffolds/ + scaffold_scores.json  ← Phase 2 终态输出

[Phase 3: Sequence Design]
  输入: top50_scaffolds/ + catalytic_constraint.json
    │
    ├─→ LigandMPNN (substrate in pocket) → sequences_fasta/
    │
    └─→ AF2 self-consistency (design→sequence→AF2→TM-score) → sequence_scores.json
              │
              ▼
         top100_seq_struct_pairs.json  ← Phase 3 终态输出

[Phase 4: Catalysis Validation]
  输入: top100_seq_struct_pairs.json
    │
    ├─→ AutoDock Vina/GNINA docking → docking_poses/
    │
    ├─→ Rosetta ddG → binding_scores.json
    │
    ├─→ OpenMM MD 50ns → stability_scores.json
    │
    └─→ Composite scoring → composite_scores.json
              │
              ▼
         pareto_front.json + top10_candidates.json  ← Phase 4 终态输出

[Iteration Loop]
  If composite_score < threshold OR iteration < max_iter:
    → failure_diagnosis.json
    → constraint_update.json
    → Return to Phase 2 with updated constraints
```

### 2.3 数据格式规范

所有模块间通信必须遵循统一的JSON schema。这是整个系统的工程基础，任何"先做起来再规范"的思路都会导致系统无法扩展。

**核心数据类型：**

```json
// AtomicConstraint: 单个原子或残基的几何约束
{
  "constraint_id": "ser195_oh_nucleophile",
  "residue_type": "SER",
  "residue_number": 195,
  "atom": "OG",
  "role": "nucleophile",
  "distance_constraints": [
    {"to": "substrate_carbon", "target_angstrom": 3.2, "tolerance": 0.3}
  ],
  "angle_constraints": [
    {"atom1": "substrate_carbon", "vertex": "OG", "atom2": "HG",
     "target_degrees": 108, "tolerance": 10}
  ],
  "electrostatic_requirement": "partial_negative"
}

// TheozymeCatalyticConstraint: 完整催化几何约束集
{
  "reaction_smarts": "[C:1](=O)[O:2].[N:3]>>[C:1](=O)[N:3].[O:2]",
  "ec_number": "3.4.21.1",
  "theozyme_version": "v1.2",
  "source": "homolog_consensus",
  "residues": [/* List[AtomicConstraint] */],
  "collective_constraints": [
    {"type": "oxyanion_hole", "donors": ["gly193_n", "ser195_n"], 
     "acceptor": "substrate_carbonyl_oxygen",
     "target_distance": 2.9, "tolerance": 0.3}
  ],
  "loop_geometry": {
    "catalytic_loop_residues": [55, 56, 57, 58],
    "max_loop_length": 5,
    "secondary_structure_requirement": "none"
  }
}
```

---

## <a id="3"></a>3. Theozyme提取：从反应到几何约束

### 3.1 什么是Theozyme

Theozyme（theoretical enzyme，理论酶模型）的概念由Houk等人在1990年代引入，指**催化特定反应所需的最小官能团集合及其精确的空间排布**。

一个theozyme包含：
1. **功能残基**：参与反应的氨基酸侧链（亲核体、碱、酸、静电稳定剂）
2. **距离约束**：每对关键原子在过渡态中的目标距离（单位：Å）
3. **角度约束**：关键的键角和二面角（涉及轨道导向和立体化学）
4. **静电要求**：活性位点的电荷分布（稳定过渡态电荷分离）

**为什么theozyme是酶设计的关键先验？**

RFdiffusion3在没有约束的情况下可以生成结构上合理的蛋白质，但无法知道这些蛋白质是否催化目标反应。Theozyme将"催化这个反应"这个化学要求转化为几何约束，而几何约束是扩散模型唯一能直接消费的信息。

**跳过theozyme提取的后果**：生成1000个结构上合理但催化上无效的scaffold，然后在过滤步骤中全部淘汰，浪费所有计算资源。

### 3.2 经典案例：丝氨酸蛋白酶Theozyme

丝氨酸蛋白酶（如胰蛋白酶）的催化三联体是理解theozyme最清晰的案例：

```
催化三联体：Ser195 - His57 - Asp102

反应机制（酰化阶段）：
  1. His57-Nδ从Ser195-OG夺取质子（一般碱催化）
  2. Ser195-OG攻击底物酰基碳（亲核攻击）
  3. Asp102稳定His57正电荷（静电稳定）
  4. 氧阴离子穴（Gly193-NH + Ser195-NH）稳定四面体中间体

Theozyme几何规格：
  Ser195_OG  → substrate_C  : 1.8Å (共价键形成过渡态)
  His57_Nδ   → Ser195_OG    : 2.7Å (氢键)
  His57_Nε   → Asp102_Oδ1   : 2.8Å (氢键)
  Gly193_N   → substrate_O  : 2.9Å (oxyanion hole H-bond 1)
  Ser195_N   → substrate_O  : 2.9Å (oxyanion hole H-bond 2)
  His57_Nδ-Ser195_OG-substrate_C 角 : 108°（sp3攻击角）
```

这个theozyme可以精确编码为JSON：

```json
{
  "enzyme_class": "serine_protease",
  "ec_number": "3.4.21",
  "residues": [
    {
      "constraint_id": "nucleophile",
      "residue_type": "SER",
      "atom": "OG",
      "role": "nucleophile",
      "distance_constraints": [
        {"to": "substrate_acyl_carbon", "target": 1.8, "tolerance": 0.3,
         "stage": "transition_state"},
        {"to": "his_nd1", "target": 2.7, "tolerance": 0.2,
         "stage": "ground_state"}
      ]
    },
    {
      "constraint_id": "general_base",
      "residue_type": "HIS",
      "atom": "ND1",
      "role": "general_base",
      "distance_constraints": [
        {"to": "ser_og", "target": 2.7, "tolerance": 0.2},
        {"to": "asp_od1", "target": 2.8, "tolerance": 0.2}
      ]
    },
    {
      "constraint_id": "electrostatic_stabilizer",
      "residue_type": "ASP",
      "atom": "OD1",
      "role": "electrostatic_stabilizer",
      "electrostatic_requirement": "negative_charge",
      "distance_constraints": [
        {"to": "his_ne2", "target": 2.8, "tolerance": 0.2}
      ]
    }
  ],
  "collective_constraints": [
    {
      "type": "oxyanion_hole",
      "donors": [
        {"residue_type": "GLY", "relative_position": -2, "atom": "N"},
        {"residue_type": "SER", "relative_position": 0, "atom": "N"}
      ],
      "acceptor": "substrate_carbonyl_oxygen",
      "target_distance": 2.9,
      "tolerance": 0.3
    }
  ]
}
```

### 3.3 如何从同源物提取Theozyme（自动化流程）

**步骤1：同源物收集**

```python
# 输入：反应SMARTS或底物SMILES
# 输出：同源酶PDB列表

def collect_homologs(reaction_smarts: str, ec_number: str) -> List[str]:
    # BLAST搜索UniProt数据库，获取序列同源物
    blast_hits = run_blast(query_sequence, database="uniprot_sprot", 
                           evalue=1e-10, max_hits=100)
    
    # Foldseek搜索PDB，获取结构同源物
    foldseek_hits = run_foldseek(query_pdb, database="pdb100",
                                  tm_threshold=0.5, max_hits=50)
    
    # 筛选：只保留有活性位点注释的条目
    annotated = filter_by_annotation(blast_hits + foldseek_hits, 
                                      has_active_site=True)
    return annotated
```

**步骤2：活性位点残基识别**

```python
# 从PDB中提取活性位点残基（基于UniProt活性位点注释 + 距离阈值）
def extract_active_site(pdb_file: str, substrate_pdb: str, 
                         distance_threshold: float = 5.0) -> List[Residue]:
    # 方法1：UniProt注释（最可靠）
    active_site_residues = query_uniprot_active_site(pdb_file)
    
    # 方法2：底物周围距离筛选（当注释不完整时）
    if len(active_site_residues) < 3:
        active_site_residues = find_residues_near_substrate(
            pdb_file, substrate_pdb, cutoff=distance_threshold
        )
    
    return active_site_residues
```

**步骤3：几何统计与共识提取**

```python
# 在所有同源物中统计关键原子对的距离分布
def extract_consensus_geometry(
    homolog_pdbs: List[str], 
    active_site_labels: Dict  # residue role → residue type/number
) -> TheozymeCatalyticConstraint:
    
    distances = defaultdict(list)
    angles = defaultdict(list)
    
    for pdb in homolog_pdbs:
        geom = compute_active_site_geometry(pdb, active_site_labels)
        for pair, dist in geom.distances.items():
            distances[pair].append(dist)
        for triplet, angle in geom.angles.items():
            angles[triplet].append(angle)
    
    # 共识 = 中位数，公差 = 1.5 × IQR（稳健统计）
    consensus = {}
    for pair, dists in distances.items():
        median = np.median(dists)
        iqr = np.percentile(dists, 75) - np.percentile(dists, 25)
        consensus[pair] = {"target": median, "tolerance": max(0.3, 1.5 * iqr)}
    
    return TheozymeCatalyticConstraint(geometry=consensus)
```

### 3.4 当同源物不存在时：QM/MM数据库查询

对于催化全新反应类别的从头设计，可以查询以下数据库：

- **KEGG REACTION**：反应方程式和EC编号
- **RetroRules**：逆合成分析的反应模板
- **QMSym**（如果可访问）：过渡态几何的量子化学计算结果
- **文献**：Rothlisberger 2008 (Kemp eliminase)、Siegel 2010 (retro-aldolase) 等landmark论文中的theozyme几何

注意：从QM/MM数据库获取的过渡态几何通常是气相或隐式溶剂中的结果，需要在蛋白质环境中做适度调整（通常±0.2-0.3Å的宽容度）。

---

## <a id="4"></a>4. Phase 1: 目标分析（Target Analysis）

### 4.1 输入规格

```
必需输入：
  reaction_smarts.txt  或  substrate_product_smiles.json
    示例（reaction SMARTS）：
      "[C:1](=O)[OH:2].[NH2:3]>>[C:1](=O)[NH:3].[OH2:2]"
    示例（substrate/product SMILES）：
      {"substrate": "O=C(O)c1ccc(N)cc1", "product": "Nc1ccc(C(=O)O)cc1",
       "reaction_type": "peptide_bond_formation"}

可选输入：
  template_pdb: str   # 已知相似功能蛋白的PDB文件路径
  ec_number: str      # 如果已知，跳过EC分类步骤
  known_theozyme: TheozymeCatalyticConstraint  # 如果有文献先验
```

### 4.2 执行步骤

**Step 1a：BLAST同源物搜索**

```bash
# 如果有模板PDB，从模板PDB提取序列
pdb_to_fasta template.pdb > query.fasta

# 如果没有模板，使用底物SMILES生成initial query
# 或直接跳到EC分类

blastp -query query.fasta \
       -db uniprot_sprot \
       -evalue 1e-10 \
       -num_alignments 100 \
       -outfmt "6 qseqid sseqid pident evalue bitscore stitle" \
       -out blast_hits.tsv
```

**Step 1b：Foldseek结构同源物搜索**

```bash
foldseek easy-search template.pdb \
          /data/pdb100 \
          foldseek_hits.tsv \
          /tmp/foldseek_tmp \
          --format-output "query,target,prob,lddt,rmsd,alntmscore" \
          --min-seq-id 0.0 \
          --alignment-type 1  # TM-align模式
```

**Step 2：EC编号分类**

如果BLAST结果中多数hits指向同一EC家族，直接采用。如果不确定，使用DeepEC或ECPred工具从序列预测EC编号。

**Step 3：Theozyme提取（核心步骤）**

见第3节完整描述。

**Step 4：过渡态几何查询**

```python
# 查询当前theozyme的过渡态精确几何
# 优先级：1)实验晶体结构中的TS类似物 2)文献QM/MM 3)半经验估算

def query_ts_geometry(ec_number: str, reaction_smarts: str) -> TSGeometry:
    # 搜索PDB中的过渡态类似物（phosphonate inhibitors等）
    ts_analogs = search_pdb_for_ts_analogs(ec_number)
    if ts_analogs:
        return extract_geometry_from_ts_analog(ts_analogs[0])
    
    # 查询curated数据库
    ts_geom = query_ts_database(reaction_smarts)
    if ts_geom:
        return ts_geom
    
    # 回退：使用理想化学键长（粗糙先验）
    return estimate_ts_geometry_from_reaction_smarts(reaction_smarts)
```

### 4.3 输出格式

```json
// catalytic_constraint.json
{
  "version": "1.0",
  "created_at": "2026-04-06T10:00:00Z",
  "reaction_smarts": "[C:1](=O)[OH:2]...",
  "ec_number": "3.4.21.1",
  "homologs_used": ["1PPH", "2PTC", "1EAK"],
  "theozyme": {
    "residues": [ /* List[AtomicConstraint] */ ],
    "collective_constraints": [ /* oxyanion holes, metal coordination, etc. */ ]
  },
  "scaffold_requirements": {
    "min_length": 150,
    "max_length": 400,
    "required_secondary_structure": {
      "near_nucleophile": "helix_n_terminal"
    }
  },
  "confidence_metrics": {
    "homolog_count": 47,
    "geometry_consensus_rmsd": 0.18,
    "data_quality": "high"
  }
}
```

### 4.4 质量门控（Quality Gate 1）

在进入Phase 2之前，必须满足以下条件，否则中止并要求更多输入：

```python
def quality_gate_1(constraint: TheozymeCatalyticConstraint) -> bool:
    checks = {
        "has_nucleophile": any(r["role"] == "nucleophile" for r in constraint.residues),
        "has_enough_constraints": len(constraint.residues) >= 2,
        "geometry_reasonable": constraint.confidence_metrics.geometry_consensus_rmsd < 0.5,
        "homologs_found": constraint.confidence_metrics.homolog_count > 0,
    }
    return all(checks.values())
```

---

## <a id="5"></a>5. Phase 2: 骨架搜索与生成（Scaffold Generation）

### 5.1 策略选择逻辑

```python
def select_scaffold_strategy(
    constraint: TheozymeCatalyticConstraint,
    homologs: List[PDBEntry]
) -> ScaffoldStrategy:
    
    # 策略A：有天然同源物 → 围绕天然骨架做partial diffusion
    if homologs and max(h.tm_score for h in homologs) > 0.6:
        return ScaffoldStrategy(
            method="partial_diffusion",
            template=max(homologs, key=lambda h: h.tm_score),
            noise_level=0.3,    # 部分加噪，保留整体fold
            fixed_residues=constraint.theozyme.residue_indices,
            n_candidates=200    # 有模板时不需要太多
        )
    
    # 策略B：无同源物 → de novo motif scaffolding
    else:
        return ScaffoldStrategy(
            method="motif_scaffolding",
            motif_pdb=constraint.theozyme.to_pdb(),  # theozyme作为固定motif
            motif_residues=constraint.theozyme.residue_indices,
            scaffold_length_range=(150, 400),
            n_candidates=1000   # 无模板时需要更大搜索空间
        )
```

### 5.2 RFdiffusion3调用规格

**策略A（Partial Diffusion）的调用：**

```bash
python run_inference.py \
  inference.output_prefix=output/scaffold_gen/design \
  inference.input_pdb=template_homolog.pdb \
  diffuser.partial_T=20 \                        # 部分加噪步数（0-200）
  contigmap.contigs=["A1-258"] \                 # 保留整个链
  ppi.hotspot_res=["A57","A102","A195"] \        # 催化残基为hotspot
  inference.num_designs=200 \
  denoiser.noise_scale_ca=0.5 \
  denoiser.noise_scale_frame=0.5
```

**策略B（Motif Scaffolding）的调用：**

```bash
python run_inference.py \
  inference.output_prefix=output/scaffold_gen/design \
  'contigmap.contigs=["10-40/A57-58/5-15/A102-102/20-50/A195-195/10-40"]' \
  # 含义：[N端loop].[His57-58固定].[loop].[Asp102固定].[loop].[Ser195固定].[C端loop]
  contigmap.provide_seq=[] \
  inference.num_designs=1000 \
  potentials.guiding_potentials=["type:substrate_contact,..."] \  # 底物接触势能
  diffuser.T=200
```

注意：`contigmap.contigs`中的格式是RFdiffusion3的特定语法，数字表示可变长度loop，字母+数字表示固定的PDB残基。催化残基索引必须预先从`catalytic_constraint.json`中提取并转换为该格式。

### 5.3 ESMFold自洽性评估

对每个生成的scaffold，用ESMFold进行自洽性检查：

```python
def evaluate_scaffold_self_consistency(
    scaffold_pdb: str,
    constraint: TheozymeCatalyticConstraint
) -> ScaffoldMetrics:
    
    # 1. 从scaffold提取序列（使用设计序列或poly-Ala序列）
    sequence = extract_sequence(scaffold_pdb)
    
    # 2. ESMFold重新折叠
    esm_structure = run_esm_fold(sequence)
    
    # 3. 计算整体结构相似性
    tm_score = compute_tm_score(scaffold_pdb, esm_structure)
    
    # 4. 计算活性位点几何偏差
    theozyme_rmsd = compute_theozyme_rmsd(
        scaffold_pdb, 
        esm_structure,
        constraint.theozyme.residue_indices
    )
    
    # 5. 检查clash
    clash_score = compute_clash_score(scaffold_pdb)  # Rosetta分数
    
    # 6. 活性位点pLDDT（ESMFold置信度）
    active_site_pldt = np.mean([
        esm_structure.plddt[i] 
        for i in constraint.theozyme.residue_indices
    ])
    
    return ScaffoldMetrics(
        tm_score=tm_score,
        theozyme_rmsd=theozyme_rmsd,
        clash_score=clash_score,
        active_site_plddt=active_site_pldt,
        passed=all([
            tm_score > 0.6,
            theozyme_rmsd < 0.5,
            clash_score < 10,
            active_site_pldt > 70
        ])
    )
```

### 5.4 Phase 2过滤阈值

| 指标 | 通过阈值 | 说明 |
|------|---------|------|
| Theozyme几何RMSD | < 0.5 Å | 活性位点残基叠合精度 |
| ESMFold pLDDT（活性位点） | > 70 | 局部结构置信度 |
| TM-score（设计vs重折叠） | > 0.6 | 整体fold自洽性 |
| Rosetta clash score | < 10 | 无严重空间碰撞 |

从1000个候选中，预计通过率15-30%，产出150-300个结构，再取top 50进入Phase 3。

---

## <a id="6"></a>6. Phase 3: 序列优化（Sequence Design）

### 6.1 为什么必须用LigandMPNN而非ProteinMPNN

ProteinMPNN设计序列时只考虑蛋白质骨架的几何——它不知道活性位点里有底物。这在酶设计中是一个根本性缺陷：

- 活性位点本质上是一个**被底物占据的空腔**，序列设计时必须为底物留出空间
- 接触底物的残基需要满足特定的化学兼容性（电荷互补、疏水匹配）
- 催化残基（Ser/His/Asp/Cys等）必须被保留为特定类型，不能被设计成其他氨基酸

LigandMPNN（Dauparas et al., 2023）专门解决这个问题：它在序列设计时将配体（底物）的原子坐标作为额外的上下文输入，从而：

1. 不会把催化残基设计成空间冲突的氨基酸
2. 活性位点残基的选择考虑到与底物的化学互补性
3. 可以通过`fixed_residues`参数强制保留catalytic triad

### 6.2 LigandMPNN调用规格

```bash
python protein_mpnn_run.py \
  --model_type ligand_mpnn \
  --checkpoint_ligand_mpnn /models/ligandmpnn_v32_010_25.pt \
  --pdb_path scaffold.pdb \
  --ligand_pdb substrate_docked.pdb \       # 底物坐标（来自初步对接或参考结构）
  --fixed_residues "A57 A102 A195" \        # 强制保留催化三联体类型
  --bias_AA_per_res "A57:HIS,A102:ASP,A195:SER" \  # 软约束（允许相似残基）
  --num_seq_per_target 50 \                 # 每个scaffold生成50条序列
  --sampling_temp "0.1" \                   # 低温 = 更确定性的设计
  --out_folder ./sequence_designs/
```

**重要参数说明：**
- `--fixed_residues`：强制指定位置不被重新设计（催化残基必须固定）
- `--ligand_pdb`：底物坐标的来源是Phase 2中的RFdiffusion3生成时使用的坐标，或来自参考结构的对接结果
- `--sampling_temp`：对于活性位点区域建议0.1（保守设计），对于暴露的loop区域可以使用0.3（更多多样性）

### 6.3 AF2自洽性检查

序列设计完成后，使用AF2进行自洽性检查，验证设计的序列是否折叠到目标结构：

```python
def af2_self_consistency_check(
    design_pdb: str,
    designed_sequence: str,
    constraint: TheozymeCatalyticConstraint
) -> SelfConsistencyScore:
    
    # 运行AF2预测（使用no MSA模式加速，正式筛选时用full MSA）
    af2_prediction = run_alphafold2(
        sequence=designed_sequence,
        use_msa=False,           # 快速模式（正式评估用True）
        num_recycles=3,
        model_preset="monomer"
    )
    
    # TM-score：设计结构 vs AF2预测结构
    tm_score = compute_tm_score(design_pdb, af2_prediction.pdb)
    
    # 活性位点pLDDT
    active_site_plddt = np.mean([
        af2_prediction.plddt[i]
        for i in constraint.theozyme.residue_indices
    ])
    
    # 活性位点PAE（Predicted Aligned Error）
    active_site_pae = np.mean([
        af2_prediction.pae[i, j]
        for i in constraint.theozyme.residue_indices
        for j in constraint.theozyme.residue_indices
    ])
    
    # Theozyme几何保留度
    theozyme_rmsd = compute_theozyme_rmsd(
        design_pdb,
        af2_prediction.pdb,
        constraint.theozyme.residue_indices
    )
    
    return SelfConsistencyScore(
        tm_score=tm_score,
        active_site_plddt=active_site_plddt,
        active_site_pae=active_site_pae,
        theozyme_rmsd=theozyme_rmsd,
        passed=all([
            tm_score > 0.8,
            active_site_plddt > 80,
            theozyme_rmsd < 0.5
        ])
    )
```

### 6.4 Phase 3过滤阈值

| 指标 | 通过阈值 | 说明 |
|------|---------|------|
| AF2 TM-score | > 0.8 | 序列→结构预测与设计结构高度一致 |
| AF2 pLDDT（活性位点） | > 80 | 活性位点区域置信度高 |
| AF2 PAE（活性位点内） | < 5 Å | 活性位点内相对位置预测精确 |
| Theozyme RMSD | < 0.5 Å | 活性位点几何保留 |
| 序列复杂度 | LIPS score < -2 | 排除低复杂度区域 |

50个scaffold × 50条序列 = 2500个候选，预计通过率3-5%，产出75-125个进入Phase 4，取top 100。

---

## <a id="7"></a>7. Phase 4: 催化验证（Catalysis Validation）

### 7.1 底物对接：AutoDock Vina / GNINA

Phase 4的第一步是验证底物能否正确结合到活性位点。"正确"有双重含义：（1）结合亲和力足够强（低于阈值的ΔG值），（2）结合姿态使底物处于催化几何中（亲核体-底物原子距离、攻击角等满足theozyme约束）。

```python
def dock_substrate(
    receptor_pdb: str,
    substrate_pdb: str,
    constraint: TheozymeCatalyticConstraint
) -> DockingResult:
    
    # 定义搜索空间（以催化位点为中心）
    active_site_center = compute_centroid(
        receptor_pdb, 
        constraint.theozyme.residue_indices
    )
    
    # 方法1：AutoDock Vina（快速，基于经验力场）
    vina_result = run_vina(
        receptor=receptor_pdb,
        ligand=substrate_pdb,
        center_x=active_site_center[0],
        center_y=active_site_center[1],
        center_z=active_site_center[2],
        size_x=20, size_y=20, size_z=20,  # 搜索盒子：20Å边长
        num_modes=20,
        exhaustiveness=32
    )
    
    # 方法2：GNINA（支持深度学习评分，对metalloenzymes更好）
    gnina_result = run_gnina(
        receptor=receptor_pdb,
        ligand=substrate_pdb,
        center=active_site_center,
        autobox_add=4.0,
        num_modes=20,
        cnn_scoring="rescore"
    )
    
    # 取最佳模式：GNINA CNNaffinity更可靠
    best_pose = select_best_catalytic_pose(
        gnina_result.poses,
        constraint,
        scoring="catalytic_geometry"  # 优先几何正确性，而非纯亲和力
    )
    
    return DockingResult(
        best_pose=best_pose,
        vina_score=vina_result.best_score,
        gnina_cnn_affinity=gnina_result.best_cnn_affinity,
        pose_catalytic_rmsd=compute_pose_geometry_deviation(best_pose, constraint)
    )
```

**关键细节：评分标准应是"催化姿态"而非"最低能量姿态"**

最低能量的对接姿态不一定是催化活性的姿态。必须额外计算：底物在最佳催化姿态中的评分，而不是盲目取能量最低者。

### 7.2 Rosetta ddG计算

```python
def compute_binding_ddg(
    complex_pdb: str,     # 受体-底物复合物（使用最佳对接姿态）
    receptor_pdb: str,
    substrate_pdb: str
) -> RosettaBindingScore:
    
    # 必须先relax结构（Rosetta全原子力场下）
    relaxed_complex = run_rosetta_relax(complex_pdb, 
                                         scorefxn="ref2015",
                                         nstruct=5)  # 5个relax构象取均值
    
    # 计算ddG
    # ddG = E(complex) - E(receptor_alone) - E(ligand_alone)
    ddg_result = run_rosetta_ddg(
        complex_pdb=relaxed_complex,
        chain_ids_interface=["A", "L"],  # A=蛋白，L=配体链
        nstruct=10,
        cart_ddg=True  # 笛卡尔坐标ddG更精确
    )
    
    return RosettaBindingScore(
        ddg_kcal_mol=ddg_result.mean_ddg,
        ddg_std=ddg_result.std_ddg,
        fa_rep=ddg_result.fa_rep,       # 空间排斥分
        hbond_score=ddg_result.hbond,   # 氢键分
        fa_elec=ddg_result.fa_elec      # 静电分
    )
```

**阈值设置：**
- ddG < -5 kcal/mol：显著结合
- ddG < -3 kcal/mol：弱结合（可接受，需MD验证）
- ddG > 0 kcal/mol：不结合，直接淘汰

### 7.3 短MD验证（OpenMM，50ns）

对通过对接和Rosetta筛选的top 20候选（节约计算资源），进行50ns的分子动力学模拟：

```python
def run_short_md(
    complex_pdb: str,
    substrate_pdb: str,
    simulation_ns: float = 50.0
) -> MDResult:
    
    import openmm as mm
    from openmm import app, unit
    
    # 系统准备
    forcefield = app.ForceField('amber14-all.xml', 'amber14/tip3pfb.xml')
    modeller = app.Modeller(complex.topology, complex.positions)
    modeller.addSolvent(forcefield, model='tip3p', 
                        padding=10*unit.angstrom)
    
    system = forcefield.createSystem(
        modeller.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=1.0*unit.nanometer,
        constraints=app.HBonds
    )
    
    # 小分子参数化（使用GAFF2）
    # 需要先用antechamber处理substrate
    
    integrator = mm.LangevinMiddleIntegrator(
        300*unit.kelvin,
        1.0/unit.picosecond,
        2.0*unit.femtosecond
    )
    
    # NPT系综
    system.addForce(mm.MonteCarloBarostat(1*unit.bar, 300*unit.kelvin))
    
    # 运行
    simulation = app.Simulation(modeller.topology, system, integrator)
    simulation.context.setPositions(modeller.positions)
    simulation.minimizeEnergy()
    simulation.step(int(simulation_ns * 1e6 / 2))  # 50ns, 2fs步长
    
    # 分析
    trajectory = load_trajectory(simulation)
    
    backbone_rmsd = compute_backbone_rmsd(trajectory)  # 主链稳定性
    substrate_rmsd = compute_substrate_rmsd(trajectory)  # 底物稳定性
    active_site_distances = track_active_site_distances(
        trajectory, constraint
    )  # 催化距离的时间演化
    
    return MDResult(
        backbone_rmsd_mean=np.mean(backbone_rmsd[len(backbone_rmsd)//2:]),  # 后半段均值
        backbone_rmsd_max=np.max(backbone_rmsd[len(backbone_rmsd)//2:]),
        substrate_rmsd_mean=np.mean(substrate_rmsd[len(substrate_rmsd)//2:]),
        catalytic_distance_persistence=compute_distance_persistence(
            active_site_distances, constraint
        ),  # 催化距离满足阈值的时间比例
        binding_mode_stability=compute_binding_mode_stability(trajectory)
    )
```

**MD评估标准：**
- 主链RMSD（后25ns均值）< 2.0 Å：结构稳定
- 底物RMSD < 1.5 Å：结合模式稳定
- 催化距离持续满足阈值的时间比例 > 40%：活性位点预组织良好

### 7.4 复合评分函数

```python
def compute_composite_score(
    geom_score: float,       # theozyme几何RMSD → 转为[0,1]分数
    binding_affinity: float, # Rosetta ddG → 转为[0,1]分数
    stability_score: float,  # MD主链RMSD → 转为[0,1]分数
    self_consistency: float  # AF2 TM-score
) -> CompositeScore:
    
    # 归一化（每个指标转为0-1分数）
    geom_norm = max(0, 1 - geom_rmsd / 1.0)        # RMSD=0→1.0，RMSD=1→0.0
    affinity_norm = min(1, max(0, -ddg / 10.0))     # ddG=-10→1.0，ddG=0→0.0
    stability_norm = max(0, 1 - backbone_rmsd / 3.0) # RMSD=0→1.0，RMSD=3→0.0
    sc_norm = self_consistency                        # TM-score已是[0,1]
    
    # 加权复合评分
    composite = (
        0.30 * geom_norm +
        0.30 * affinity_norm +
        0.20 * stability_norm +
        0.20 * sc_norm
    )
    
    return CompositeScore(
        value=composite,
        geometry_component=geom_norm,
        affinity_component=affinity_norm,
        stability_component=stability_norm,
        self_consistency_component=sc_norm,
        passed=composite > 0.6  # 通过阈值
    )
```

**权重分配的理由：**
- 几何（0.30）和结合亲和力（0.30）最重要：它们直接反映催化能力
- 稳定性（0.20）：在MD中不稳定的设计基本不可能有活性
- 自洽性（0.20）：AF2自洽性是序列设计质量的代理指标

---

## <a id="8"></a>8. The Reasoning Loop: Agent行动-观察-推理循环

这是整个系统与Pipeline方法的核心区别所在。

### 8.1 完整迭代循环

```
┌────────────────────────────────────────────────────────────────┐
│                    迭代 k (k = 1, 2, 3, ...)                   │
│                                                                  │
│  ┌────────────────────────────────────────────────────────┐   │
│  │ OBSERVE: 读取Phase 2-4的结构化评估结果                   │   │
│  │                                                          │   │
│  │ evaluation_results_k.json = {                           │   │
│  │   "iteration": k,                                        │   │
│  │   "n_scaffolds_generated": 500,                         │   │
│  │   "n_scaffolds_passed_phase2": 43,                      │   │
│  │   "n_sequences_designed": 2150,                         │   │
│  │   "n_sequences_passed_phase3": 67,                      │   │
│  │   "n_fully_evaluated": 20,                              │   │
│  │   "best_composite_score": 0.67,                         │   │
│  │   "failed_candidates": [                                │   │
│  │     {"id": "design_042",                                │   │
│  │      "failure_mode": "active_site_too_open",            │   │
│  │      "his_ser_distance": 4.2,                           │   │
│  │      "target_his_ser": 2.7,                             │   │
│  │      "delta": 1.5,                                      │   │
│  │      "failed_at": "phase4_geometry_check"},             │   │
│  │     {"id": "design_067",                                │   │
│  │      "failure_mode": "substrate_wrong_orientation",     │   │
│  │      "nucleophile_attack_angle": 142,                   │   │
│  │      "target_angle": 108,                               │   │
│  │      "delta": 34,                                       │   │
│  │      "failed_at": "phase4_docking"},                    │   │
│  │     {"id": "design_019",                                │   │
│  │      "composite_score": 0.67,                           │   │
│  │      "geometry_score": 0.85,                            │   │
│  │      "affinity_score": 0.55,                            │   │
│  │      "stability_score": 0.61,                           │   │
│  │      "self_consistency": 0.72,                          │   │
│  │      "status": "best_candidate"}                        │   │
│  │   ],                                                     │   │
│  │   "failure_distribution": {                             │   │
│  │     "active_site_too_open": 0.45,                       │   │
│  │     "substrate_wrong_orientation": 0.28,                │   │
│  │     "loop_flexibility": 0.15,                           │   │
│  │     "buried_charged_residue": 0.08,                     │   │
│  │     "other": 0.04                                       │   │
│  │   }                                                     │   │
│  │ }                                                        │   │
│  └────────────────────────┬───────────────────────────────┘   │
│                            │                                     │
│                            ▼                                     │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ REASON: LLM分析失败模式，产生结构化诊断                    │   │
│  │                                                          │   │
│  │ LLM输入（全部为JSON，不是文字描述）：                      │   │
│  │   - evaluation_results_k.json                           │   │
│  │   - constraint_history.json（约束的历史版本）             │   │
│  │   - design_history.json（所有设计及评分）                 │   │
│  │                                                          │   │
│  │ LLM输出（必须是结构化JSON，不是自由文字）：                │   │
│  │ diagnosis_k.json = {                                     │   │
│  │   "primary_failure_mode": "active_site_too_open",       │   │
│  │   "evidence": {                                          │   │
│  │     "frequency": 0.45,                                  │   │
│  │     "mean_delta": 1.3,                                  │   │
│  │     "affected_designs": ["design_042", ...]             │   │
│  │   },                                                     │   │
│  │   "root_cause_hypothesis":                              │   │
│  │     "catalytic_loop_too_flexible",                      │   │
│  │   "hypothesis_basis": [                                  │   │
│  │     "his_ser_distance_variance": 0.8,                   │   │
│  │     "loop_length_correlation": 0.73                     │   │
│  │   ],                                                     │   │
│  │   "proposed_fix": "constrain_loop_length",              │   │
│  │   "constraint_update": {                                 │   │
│  │     "catalytic_loop": {                                  │   │
│  │       "current_max_length": 8,                          │   │
│  │       "new_max_length": 5,                              │   │
│  │       "rationale": "shorter loop reduces flexibility"   │   │
│  │     }                                                    │   │
│  │   },                                                     │   │
│  │   "secondary_action": {                                  │   │
│  │     "type": "increase_candidates",                      │   │
│  │     "phase2_n_candidates": 800,                         │   │
│  │     "rationale": "tighter constraint reduces diversity"  │   │
│  │   },                                                     │   │
│  │   "confidence": 0.72,                                   │   │
│  │   "alternative_hypotheses": [                           │   │
│  │     {"hypothesis": "scaffold_fold_wrong",               │   │
│  │      "probability": 0.28}                               │   │
│  │   ]                                                     │   │
│  │ }                                                        │   │
│  └────────────────────────┬───────────────────────────────┘   │
│                            │                                     │
│                            ▼                                     │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ ACT: 执行约束更新并启动新一轮生成                          │   │
│  │                                                          │   │
│  │ 1. 更新 catalytic_constraint.json：                      │   │
│  │    constraint.loop_geometry.max_loop_length = 5         │   │
│  │    constraint.version = "v1.3"                          │   │
│  │                                                          │   │
│  │ 2. 记录到 constraint_history.json：                      │   │
│  │    {"version": "v1.3", "changed_by": diagnosis_k,       │   │
│  │     "iteration": k, "timestamp": "..."}                 │   │
│  │                                                          │   │
│  │ 3. 调用 RFdiffusion3：                                   │   │
│  │    run_rfdiffusion3(constraint_v13, n=800)               │   │
│  │                                                          │   │
│  │ 4. 更新 SearchState：                                    │   │
│  │    state.iteration = k+1                                 │   │
│  │    state.hypothesis_log.append(diagnosis_k)             │   │
│  │    state.constraint_history.append(constraint_v13)      │   │
│  │                                                          │   │
│  │ → 进入迭代 k+1                                           │   │
│  └─────────────────────────────────────────────────────────┘   │
└────────────────────────────────────────────────────────────────┘
```

### 8.2 为什么"结构化思考"比自由文字推理更好

当LLM的输出是自由文字时（"活性位点太松散，应该让loop更短一些"），这个输出：
1. 无法被程序自动解析成约束更新
2. 无法被验证——"太松散"到底意味着什么具体阈值？
3. 无法被对比——下一轮的判断与这轮是否一致？
4. 无法被审计——为什么做出这个决定？

当LLM的输出是结构化JSON时：
1. 可以直接解析：`constraint_update.catalytic_loop.new_max_length = 5`
2. 可以被验证：下一轮评估检查loop长度是否确实减少了，以及it_sir_distance是否改善
3. 可以被对比：constraint_history记录了每次变化及其rationale
4. 完全可审计：任何时候可以重放推断链

**这就是"可验证的推理链"与"文字流"的本质区别。**

### 8.3 终止条件

```python
def should_terminate(state: SearchState) -> TerminationDecision:
    # 条件1：找到足够好的候选
    if state.pareto_front[0].composite_score > 0.85:
        return TerminationDecision(
            terminate=True,
            reason="sufficient_quality",
            candidates_for_wetlab=state.pareto_front[:3]
        )
    
    # 条件2：计算预算耗尽
    if state.compute_budget.remaining_gpu_hours < 10:
        return TerminationDecision(
            terminate=True,
            reason="budget_exhausted",
            candidates_for_wetlab=state.pareto_front[:5],
            warning="best_score_only_{:.2f}".format(
                state.pareto_front[0].composite_score
            )
        )
    
    # 条件3：连续3轮无改善
    recent_bests = [
        iter_record.best_score 
        for iter_record in state.iteration_history[-3:]
    ]
    if len(recent_bests) >= 3 and max(recent_bests) - min(recent_bests) < 0.02:
        return TerminationDecision(
            terminate=True,
            reason="convergence",
            recommendation="try_different_scaffold_topology"
        )
    
    # 继续迭代
    return TerminationDecision(terminate=False)
```

---

## <a id="9"></a>9. 失败分析的类型学（Failure Taxonomy）

### 9.1 失败模式定义

Agent必须能够识别并分类失败模式，然后为每种失败模式执行对应的修复策略。以下是完整的失败类型学：

#### 类型I：几何失败（GEOMETRIC failures）

**子类I-A：活性位点太开（active_site_too_open）**
- 诊断条件：关键催化原子对距离 > target + 1.0Å 的候选占比 > 40%
- 常见原因：支撑催化残基的loop太长太灵活
- 修复策略：
  ```json
  {
    "action": "constrain_loop",
    "parameter_update": {
      "catalytic_loop.max_length": "current - 2",
      "catalytic_loop.secondary_structure": "helix_cap_preferred"
    },
    "phase_to_rerun": "phase2"
  }
  ```

**子类I-B：活性位点太闭（active_site_too_closed）**
- 诊断条件：关键催化原子对距离 < target - 0.8Å 的候选占比 > 40%
- 常见原因：scaffold体积太小，空间压缩催化残基
- 修复策略：增加scaffold最小长度约束，或放宽theozyme周围loop长度下限

**子类I-C：攻击角错误（wrong_attack_angle）**
- 诊断条件：亲核攻击角与目标偏差 > 20°
- 常见原因：亲核残基方向错误，或底物对接到了错误方向
- 修复策略：
  ```json
  {
    "action": "add_angle_constraint",
    "parameter_update": {
      "nucleophile_angle_constraint": {
        "triplet": ["base_atom", "nucleophile", "substrate_electrophile"],
        "target_degrees": 108,
        "tolerance": 10,
        "enforcement": "hard"
      }
    }
  }
  ```

#### 类型II：静电失败（ELECTROSTATIC failures）

**子类II-A：电荷分布错误（wrong_charge_distribution）**
- 诊断条件：Rosetta fa_elec分量高（> +5）
- 常见原因：设计序列中活性位点附近出现了电荷不兼容的残基
- 修复策略：
  ```json
  {
    "action": "add_sequence_bias",
    "parameter_update": {
      "active_site_vicinity_radius": 8.0,
      "exclude_residue_types": ["ARG", "LYS"],
      "preferred_residue_types": ["GLU", "ASP"],
      "region": "near_oxyanion_hole"
    }
  }
  ```

**子类II-B：金属配位环境不对（wrong_metal_coordination）**
- 仅适用于金属酶
- 诊断条件：金属-配位原子距离偏差 > 0.3Å，或配位数不对
- 修复策略：强制固定金属配位残基类型，添加金属配位几何约束

#### 类型III：稳定性失败（STABILITY failures）

**子类III-A：整体Rosetta能量高（high_rosetta_energy）**
- 诊断条件：Rosetta total_score > 参考同源物均值 + 2σ
- 常见原因：序列设计引入了疏水核心暴露或空腔
- 修复策略：重跑LigandMPNN时增加`--pack_side_chains`并使用Rosetta relax

**子类III-B：低pLDDT区域（low_plddt_region）**
- 诊断条件：活性位点附近连续5个以上残基的pLDDT < 50
- 常见原因：该区域在序列上不支持确定的二级结构
- 修复策略：在低pLDDT区域添加二级结构约束到RFdiffusion3

**子类III-C：MD中结构不稳（md_instability）**
- 诊断条件：后25ns主链RMSD > 3.0Å
- 常见原因：溶剂暴露的疏水patch，或缺少二硫键（对较长loop尤其重要）
- 修复策略：重新设计loop区域序列，加入稳定性偏好（Pro在loop末端，Gly避免等）

#### 类型IV：结合失败（BINDING failures）

**子类IV-A：底物进入错误方向（wrong_substrate_orientation）**
- 诊断条件：最优对接姿态中亲核体与底物亲电中心的距离 > 5Å
- 常见原因：活性位点入口方向不对，底物无法以正确方向进入
- 修复策略：分析活性位点"入口方向"，在Phase 2增加方向性约束

**子类IV-B：多结合模式（multiple_binding_modes）**
- 诊断条件：top3对接姿态的聚类中心相距 > 3Å
- 常见原因：活性位点太大/太对称，底物无确定结合方向
- 修复策略：缩小活性位点空腔，或在关键位置增加定向约束

**子类IV-C：弱结合（weak_binding）**
- 诊断条件：Rosetta ddG > -3 kcal/mol
- 常见原因：疏水口袋不够深，或关键氢键缺失
- 修复策略：增加疏水包埋约束，或在theozyme中添加已知的"anchor"相互作用

#### 类型V：序列失败（SEQUENCE failures）

**子类V-A：低复杂度区域（low_complexity_region）**
- 诊断条件：LIPS score检测到重复序列，或SEG软件标注低复杂度
- 常见原因：LigandMPNN在无约束的loop区域生成了重复序列
- 修复策略：增加loop区域的序列多样性约束，或添加二级结构预测后验证

**子类V-B：埋藏带电残基（buried_charged_residue）**
- 诊断条件：Rosetta fa_elec分量 > +3，且带电残基SASA < 10Å²
- 修复策略：将低SASA的带电残基列入LigandMPNN的`--bias_AA_per_res`中，偏向对应的不带电同系物

### 9.2 失败分析决策树

```
观察到 composite_score < threshold
          │
          ▼
   哪类失败最主要（frequency > 35%）？
          │
    ┌─────┴──────────────────────────────────┐
    │                                        │
GEOMETRIC                             STABILITY/BINDING
    │                                        │
active_site_too_open?               高Rosetta能量?
    │                                        │
    ├─Yes→ 检查loop长度分布                    ├─Yes→ 重跑序列设计
    │       │                                │       增加稳定性约束
    │       ├─loop太长→                       │
    │       │   缩短约束→重跑Phase2             ├─MD不稳→
    │       │                                │   检查疏水露出→
    │       └─loop合理→                       │   二级结构约束
    │           可能是scaffold fold错误→       │
    │           增大搜索空间                   └─弱结合→
    │                                            检查活性位点
    └─No→ 检查攻击角                               形状是否合适
           │
     偏差>20°→ 添加角度约束→重跑Phase2
```

---

## <a id="10"></a>10. 现有工具的真实定位

### 10.1 工具定位总表

| 工具 | 在新系统中的位置 | 真实价值 | 局限 |
|------|---------------|---------|------|
| **RFdiffusion3** | Phase 2核心：scaffold生成 | 全球最优的backbone生成工具，支持motif scaffolding和partial diffusion | 不知道序列，生成的backbone需要sequence design才能完整 |
| **LigandMPNN** | Phase 3核心：底物感知序列设计 | 唯一内置底物感知能力的sequence design模型 | 需要精确的底物坐标；对完全de novo催化位点稳健性有限 |
| **ESMFold** | Phase 2/3：快速自洽性检查 | 速度快（比AF2快100x），足以筛选大批量候选 | 精度不如AF2；对未见过的蛋白fold表现差 |
| **AlphaFold2** | Phase 3：高置信度结构预测（top候选） | 精度最高；PAE矩阵提供活性位点相对位置不确定性 | 慢（有MSA时更慢）；不适合早期大批量筛选 |
| **Rosetta** | Phase 4：ddG计算和能量评估 | 物理力场，可靠的结合能估算；几十年验证积累 | 慢；需要relax步骤；对小分子力场支持有限（需配合GAFF） |
| **AutoDock Vina/GNINA** | Phase 4：底物对接 | Vina速度快；GNINA有深度学习评分，对diverse配体更好 | 经验力场，精度有限；大量柔性残基时失效 |
| **OpenMM MD** | Phase 4：短期动力学验证 | 直接观测结合模式稳定性；揭示Rosetta/对接遗漏的柔性问题 | 慢（50ns需数小时GPU时间）；力场参数化小分子需额外步骤 |
| **BLAST** | Phase 1：序列同源物搜索 | 快速；成熟；覆盖UniProt全库 | 只看序列相似性；结构相似但序列不相似的同源物会漏掉 |
| **Foldseek** | Phase 1：结构同源物搜索 | 补充BLAST的结构空间搜索；可发现遥远同源物 | 需要有初始结构（从头设计时没有模板结构） |
| **ConSurf/HMMER** | Phase 1/4：保守性分析 | 验证催化残基是否在同源家族中高度保守 | 需要足够多的同源序列 |

### 10.2 Prot2Chat的真实定位

Prot2Chat（Prot2Chat, Ma et al.）在新系统中**不处于关键路径上**。它的适当用途是：

1. **文献背景检索**（Phase 1辅助）：让研究者快速了解目标反应类的催化机制文献背景。例如："查询丝氨酸蛋白酶催化机制的文献摘要"。这是一个信息检索任务，Prot2Chat是合适的工具。

2. **非关键的注释补充**：对数据库中缺少注释的蛋白质提供粗糙的功能描述。

**Prot2Chat不适合的用途：**
- 生成catalytic_constraint.json（它没有几何计算能力）
- 验证结构设计的合理性（它无法读取PDB坐标并做几何计算）
- 替代BLAST/Foldseek做同源物搜索（它的覆盖率和精确性都不如专用工具）

### 10.3 ProtTeX的真实定位

ProtTeX（基于512码VQ离散化的蛋白质结构语言模型）在新系统中的定位是：

**可用于Phase 4的多构象采样**：生成给定backbone的多个侧链构象，辅助评估活性位点的柔性。但这个任务也可以用Rosetta的backrub或OpenMM MD完成。

**根本局限**：512码VQ的离散化引入约1-2Å的量化误差。对于酶活性位点来说，1Å的误差可能意味着氢键的形成或断裂，这在催化验证中是不可接受的。

具体数据：丝氨酸蛋白酶的His-Ser氢键距离是2.7Å，公差±0.2Å。ProtTeX的量化误差（1-2Å）已经与整个公差范围在同一量级，这使得ProtTeX的输出无法用于精确的活性位点几何验证。

**结论**：ProtTeX在概念级别的探索（生成多样的fold拓扑）上有价值，但不适合用于需要亚埃精度的催化验证步骤。

### 10.4 什么工具仍然缺失

现有工具集中，以下功能仍然需要额外开发或整合：

1. **自动Theozyme提取器**：从PDB同源物中自动提取共识活性位点几何的工具。现有的CSA（Catalytic Site Atlas）数据库提供手工注释，但不提供自动化的统计共识计算。

2. **底物GAFF参数化自动化**：从SMILES自动生成小分子力场参数（需要antechamber + GAFF2），这个流程有很多边缘情况需要处理。

3. **催化几何评分器**：专门评估对接姿态是否满足theozyme几何约束的评分器。现有对接工具的评分函数不知道theozyme约束，需要额外的后处理脚本。

---

## <a id="11"></a>11. 记忆与状态管理

### 11.1 记忆的五个组成部分

这是agentic系统与pipeline最深刻的区别：**系统有历史，有状态，并基于历史做决策**。

```python
@dataclass
class AgentMemory:
    
    # 1. 设计历史：所有尝试过的设计
    design_history: List[DesignRecord]
    # DesignRecord = {
    #   id: str,
    #   iteration: int,
    #   scaffold_pdb: str,      # 文件路径
    #   sequence: str,
    #   af2_tm_score: float,
    #   rosetta_ddg: float,
    #   md_backbone_rmsd: float,
    #   composite_score: float,
    #   failure_mode: str | None,
    #   failure_details: Dict,
    #   constraint_version: str  # 使用的约束版本
    # }
    
    # 2. 约束历史：约束的演化轨迹
    constraint_history: List[ConstraintVersion]
    # ConstraintVersion = {
    #   version: str,         # "v1.0", "v1.1", ...
    #   iteration: int,
    #   changed_by: str,      # diagnosis_k.json的ID
    #   diff: Dict,           # 与上一版本的差异
    #   rationale: str        # 为什么做出这个改变（JSON格式的诊断引用）
    # }
    
    # 3. 假设日志：Agent在每轮做出的推断
    hypothesis_log: List[Hypothesis]
    # Hypothesis = {
    #   iteration: int,
    #   hypothesis: str,         # 假设的简短描述
    #   evidence: Dict,          # 支持证据（数值）
    #   confidence: float,       # 置信度 [0,1]
    #   outcome: str | None,     # "confirmed" / "rejected" / "pending"
    #   outcome_evidence: Dict   # 下一轮的验证结果
    # }
    
    # 4. Pareto前沿：跨迭代的最优候选集
    pareto_front: List[DesignRecord]
    # 按照多目标Pareto优化维护
    # 目标维度：geometry_score, affinity_score, stability_score, self_consistency
    
    # 5. 计算预算
    compute_budget: ComputeBudget
    # ComputeBudget = {
    #   total_gpu_hours: float,
    #   used_gpu_hours: float,
    #   remaining_gpu_hours: float,
    #   per_phase_usage: Dict[str, float]
    # }
```

### 11.2 记忆如何影响Agent决策

**场景A：Agent发现同一失败在多次迭代中反复出现**

```python
def detect_recurring_failure(memory: AgentMemory) -> RecurringFailureAlert | None:
    # 统计最近3次迭代的主导失败模式
    recent_failures = [
        iter_record.primary_failure_mode
        for iter_record in memory.hypothesis_log[-3:]
    ]
    
    # 如果同一失败模式在3次迭代中都是主导
    from collections import Counter
    mode_counts = Counter(recent_failures)
    most_common_mode, count = mode_counts.most_common(1)[0]
    
    if count >= 3:
        return RecurringFailureAlert(
            failure_mode=most_common_mode,
            occurrences=count,
            recommendation="escalate_strategy",
            # 当前约束修改无效，需要更根本的策略改变
            suggested_escalation="change_scaffold_topology"
        )
    
    return None
```

**场景B：基于假设历史判断哪些策略被证伪**

```python
def get_rejected_hypotheses(memory: AgentMemory) -> List[str]:
    """返回已被验证为错误的假设列表，用于避免重复无效策略"""
    return [
        hyp.hypothesis
        for hyp in memory.hypothesis_log
        if hyp.outcome == "rejected"
    ]
```

**场景C：计算预算驱动的策略调整**

```python
def adapt_strategy_to_budget(
    memory: AgentMemory,
    current_plan: IterationPlan
) -> IterationPlan:
    
    remaining_hours = memory.compute_budget.remaining_gpu_hours
    
    if remaining_hours < 20:
        # 预算告急：只跑最少量的候选，跳过MD
        current_plan.phase2_n_candidates = 200
        current_plan.phase3_n_sequences_per_scaffold = 20
        current_plan.phase4_skip_md = True
        current_plan.phase4_n_for_md = 0
    
    elif remaining_hours < 50:
        # 预算紧张：减少candidates但保留MD
        current_plan.phase2_n_candidates = 300
        current_plan.phase4_n_for_md = 5
    
    return current_plan
```

### 11.3 状态持久化

所有记忆组件必须持久化到磁盘，以支持：
- 系统崩溃后恢复
- 人工审查中间状态
- 跨任务的知识迁移（未来功能）

```
runs/
  enzyme_design_kemp_20260406/
    memory/
      design_history.jsonl       # 每个设计一行（追加写入，不覆盖）
      constraint_history.jsonl   # 每次约束更新一行
      hypothesis_log.jsonl       # 每轮迭代的推断
      pareto_front.json          # 当前Pareto前沿（可覆盖更新）
      compute_budget.json        # 预算跟踪
    phases/
      phase1/
        catalytic_constraint.json
        blast_hits.tsv
        ...
      phase2_iter1/
        scaffold_pdbs/
        scaffold_metrics.json
      phase3_iter1/
        sequences_fasta/
        sequence_scores.json
      phase4_iter1/
        docking_results.json
        rosetta_scores.json
        md_results.json
      diagnosis_iter1.json
      constraint_v1.1.json
    final/
      top10_candidates.json
      pareto_front.json
      design_report.json
```

---

## <a id="12"></a>12. 评估指标体系

### 12.1 计算代理指标（Computational Proxies）

以下指标是催化效率的**计算代理**，不是真实测量值。需要牢记：这些指标都不能直接预测kcat/Km。

| 指标 | 计算方法 | 与活性的关系 | 可靠性 |
|------|---------|------------|--------|
| Theozyme几何RMSD | 催化残基位置与theozyme模板的RMSD | 高相关：几何错误一定没活性 | 高（过滤无效设计的最强指标） |
| Rosetta ddG（底物结合） | full-atom Rosetta能量 | 中相关：ddG好不一定有活性，但ddG差一定没活性 | 中（力场近似，误差约1-3 kcal/mol） |
| 过渡态类似物结合能 | 对TS类似物（而非底物）的ddG | 高于纯底物结合能：更直接反映催化能力 | 中-高（取决于TS类似物质量） |
| 活性位点预组织分数 | MD中催化距离满足阈值的时间比例 | 中相关：预组织好是必要不充分条件 | 中（取决于MD的长度和力场） |
| AF2 pLDDT（活性位点） | AF2对活性位点区域的置信度 | 低-中相关：高pLDDT是局部结构稳定的代理 | 低-中（pLDDT是序列兼容性的代理，不是活性的代理） |
| 催化残基进化保守性 | ConSurf分数（基于同源序列alignment） | 低-中相关：高保守性说明这个位置在自然界中被选择 | 低（只能用于有同源物的情况） |

### 12.2 指标之间的优先级

在所有指标中，**Theozyme几何RMSD是最重要的早期过滤指标**：

- RMSD < 0.3Å：几何优秀，有希望
- RMSD 0.3-0.5Å：几何尚可，需要进一步评估
- RMSD > 0.5Å：几何失败，直接淘汰（不值得做ddG计算）

**Rosetta ddG是第二过滤层**：

几何好但结合弱（ddG > -3）的设计，通常是因为口袋形状虽然正确但缺乏关键的非共价相互作用。

### 12.3 什么指标不要引入

以下"指标"看似合理，实际上没有意义或有误导性：

- **"活性"预测分数（来自LLM）**：LLM无法预测kcat，任何此类分数都是幻觉
- **Rosetta REU总能量（不归一化）**：不同长度的蛋白质总REU不可比，必须用归一化能量或ddG
- **纯粹的序列perplexity**：高perplexity（序列不像训练集）不等于设计失败
- **BLAST E值**：E值反映的是序列相似性，不是功能相似性

### 12.4 湿实验验证的不可替代性

所有以上计算代理指标，目的都是**从大批量候选中筛选出最有希望进入实验验证的少数候选**。

它们不能替代：
- 表达和纯化实验：确认蛋白质可溶表达
- 酶活测定（kcat/Km）：唯一的活性真值
- 热稳定性测定（Tm）：确认蛋白质在实验条件下稳定
- 晶体结构（X-ray/cryo-EM）：确认设计的活性位点几何是否真的实现

**一个良好的计算设计流程的目标**：将湿实验验证的成功率从1/1000（随机设计）提升到1/10或更好，而不是完全替代湿实验。

Rothlisberger等人（2008年）的Kemp eliminase设计中，128个计算设计候选中有8个有实验活性（成功率~6%），这是计算酶设计领域的landmark结果。现代方法的目标应该是将这个成功率提升到15-30%。

---

## <a id="13"></a>13. 与当前方案的对比表

| 维度 | 当前COT_enzyme_design | 新Agentic方案 |
|------|----------------------|--------------|
| **推理验证** | 无法验证LLM的"推理"——LLM说"活性位点合理"，无法计算检验 | 每步产生可计算验证的结构化产物；几何RMSD、ddG、TM-score均有明确数值 |
| **反馈循环** | 开环pipeline：输入→Prot2Chat→ProtTeX→RFdiffusion3→输出，无回路 | 闭环：计算评估→失败诊断→约束更新→重新生成，每轮改进 |
| **失败利用** | 失败被丢弃，每次从零开始 | 失败分析更新搜索策略；失败模式频率分布直接驱动约束修改 |
| **目标函数** | 无统一目标；三个模型优化不同代理目标 | 复合评分 = 0.3×几何 + 0.3×结合 + 0.2×稳定性 + 0.2×自洽性 |
| **底物感知** | Prot2Chat无法处理底物坐标；序列设计阶段不知道底物 | LigandMPNN从序列设计阶段即感知底物；活性位点序列由底物存在约束 |
| **LLM角色** | 假装做结构推理（"分析催化机制后推断..."）；实际上是统计模式匹配 | 明确边界：LLM读结构化JSON，产出结构化JSON决策；计算由专用工具完成 |
| **几何精度** | ProtTeX 512码VQ：约1-2Å量化误差，对活性位点来说不可接受 | 直接操作原子坐标（RFdiffusion3/Rosetta/MDAnalysis）；亚埃精度 |
| **迭代能力** | 无；每次运行是独立实例 | 显式多轮迭代；每轮基于设计历史和约束历史做决策 |
| **状态管理** | 无状态；无历史记忆 | 显式SearchState；design_history/constraint_history/hypothesis_log持续更新 |
| **Theozyme先验** | 完全缺失；没有催化几何约束，依赖LLM"知道"催化机制 | Phase 1专门提取theozyme；catalytic_constraint.json是整个系统的核心先验 |
| **工具选择** | ProtTeX用于结构生成（不适合高精度局部几何）；无Rosetta/AutoDock | RFdiffusion3（骨架）+ LigandMPNN（序列）+ ESMFold（快筛）+ AF2（精验）+ Rosetta + AutoDock |
| **可审计性** | LLM的推断过程黑盒，无法重放或解释 | 所有决策记录在hypothesis_log.jsonl中，可完整重放和审计 |
| **计算成本** | 低（只调用三个模型，无昂贵的物理计算） | 高（Rosetta relax和MD是主要成本；但只对top候选运行） |
| **湿实验指导性** | 低（输出一个PDB文件，无评分依据） | 高（输出Pareto前沿 + 完整评分 + 失败分析报告，帮助研究者决定验证哪些候选） |

### 13.1 成本-收益分析

新方案的计算成本显著高于当前方案。以下是粗略估算：

**当前方案（每次运行）：**
- Prot2Chat：~1 GPU分钟
- ProtTeX：~5 GPU分钟
- RFdiffusion3：~30 GPU分钟（生成1000个候选）
- **总计：约40 GPU分钟**

**新方案（单轮迭代）：**
- Phase 1（BLAST/Foldseek/theozyme提取）：主要是CPU时间，约2小时
- Phase 2（RFdiffusion3，1000个候选）：约30 GPU分钟
- Phase 3（LigandMPNN + ESMFold，2500候选）：约2 GPU小时
- Phase 3（AF2精验，top100）：约5 GPU小时
- Phase 4（AutoDock + Rosetta，top100）：约10 CPU小时
- Phase 4（OpenMM MD，top20）：约20 GPU小时
- **单轮迭代总计：约30 GPU小时 + 12 CPU小时**
- **3轮迭代总计：约90 GPU小时 + 36 CPU小时**

成本增加约150倍，但这是**为了得到可信的计算评分**。当前方案的40分钟运行产出的是一个未经验证的PDB文件；新方案的90GPU小时产出的是一个经过多层独立计算验证的候选集，附带完整的评分分布和失败分析。

---

## <a id="14"></a>14. 实现路线图

### 14.1 Phase 1（MVP，第1个月）：可验证的单轮设计

**目标**：实现从theozyme约束到候选设计的单轮完整流程，每步输出可验证的结构化产物。

**任务列表：**

```
Week 1-2: 接口和数据结构
  □ 定义所有核心数据类型（AtomicConstraint, ScaffoldMetrics, etc.）的JSON schema
  □ 实现 catalytic_constraint.json 的读写库
  □ 实现 RFdiffusion3 的Python wrapper：接受constraint.json，返回PDB列表
  □ 实现 LigandMPNN 的Python wrapper：接受scaffold.pdb + constraint.json，返回FASTA

Week 3: 评估工具整合
  □ 实现 ESMFold 快速自洽检查脚本
  □ 实现 theozyme_geometry_checker.py：给定PDB和constraint.json，返回RMSD
  □ 实现 Rosetta relax + ddG 的Python wrapper
  □ 实现 AutoDock Vina wrapper

Week 4: MVP Agent
  □ 实现最简化的Agent循环（无状态管理，只单轮）：
    Phase2 → Phase3 → Phase4基础评分 → 输出JSON报告
  □ 手动测试：以丝氨酸蛋白酶theozyme为输入，验证流程可以跑通
  □ 实现基础composite scoring
```

**MVP验收标准：**
- 给定一个有效的`catalytic_constraint.json`，系统能在不人工干预的情况下完成Phase 2-4
- 输出至少包含：top10候选的PDB文件 + 完整的`composite_scores.json`
- Theozyme几何RMSD的计算结果可以被手工核验（用PyMOL测量）

### 14.2 Phase 2（第2-3个月）：真正的迭代Agent

**目标**：实现闭环迭代，包含失败分析和约束更新。

**任务列表：**

```
Month 2 Week 1-2: 状态管理
  □ 实现 AgentMemory 类（全部字段持久化到JSONL）
  □ 实现 design_history 的追加写入和查询接口
  □ 实现 constraint_history 的版本管理
  □ 实现 pareto_front 的多目标更新算法

Month 2 Week 3-4: 失败分析器
  □ 实现 FailureAnalyzer：
    输入：List[DesignRecord]（含failure_mode字段）
    输出：failure_distribution.json + primary_failure_mode
  □ 实现 ConstraintUpdater：
    输入：diagnosis.json + current_constraint.json
    输出：updated_constraint.json
  □ 测试：手工构造几种已知失败模式的数据，验证诊断器能正确分类

Month 3 Week 1-2: LLM集成
  □ 实现 LLMReasoner：
    - 将SearchState + evaluation_results格式化为结构化LLM prompt
    - 强制LLM输出JSON格式（使用JSON mode或few-shot prompting）
    - 验证LLM输出的JSON符合diagnosis schema
  □ 实现 constraint_update 的自动应用

Month 3 Week 3-4: 完整迭代测试
  □ 跑3轮完整迭代（人工监控）
  □ 记录constraint_history和hypothesis_log
  □ 验证：第2轮的评分是否比第1轮改善
```

**Phase 2验收标准：**
- 系统能自动跑3轮迭代而不需要人工干预
- hypothesis_log正确记录了每轮的推断和结果
- 至少在1/3的测试案例中，第3轮的composite_score高于第1轮

### 14.3 Phase 3（第4-5个月）：完整功能版本

**目标**：加入MD验证、完整Pareto优化、Phase 1自动化。

**任务列表：**

```
Month 4: 高级评估
  □ 集成 OpenMM MD 50ns管线（包括GAFF2小分子参数化）
  □ 实现 MD stability analyzer（backbone RMSD、substrate RMSD、催化距离时间序列）
  □ 实现 AF2 high-confidence validation（MSA模式，对top20候选）
  □ 实现完整 Pareto 前沿管理（基于PyGMO或自行实现）

Month 5: Phase 1自动化
  □ 实现 BLAST + Foldseek 自动化 wrapper
  □ 实现 TheozymExtractor：从同源物PDB集合自动提取共识几何
  □ 实现 QM/MM 数据库查询接口（或简化版：从文献表格hardcode常见催化类型）
  □ 端到端测试：从reaction SMARTS到最终候选报告

Month 5 最后两周：稳定性和文档
  □ 单元测试：覆盖所有关键计算函数
  □ 集成测试：使用Kemp eliminase案例（已知答案）
  □ 生成结构化设计报告（HTML/Markdown格式）
```

**Phase 3验收标准：**
- 以Kemp eliminase为测试案例，top10候选中至少有2个composite_score > 0.7
- 完整Phase 1-4的运行时间（3轮迭代）< 100 GPU小时
- 所有代码有单元测试覆盖

---

## <a id="15"></a>15. 一个具体的例子：设计Kemp eliminase

Kemp消除反应（5-硝基苯并异噁唑的碱催化开环）是计算酶设计的标准benchmark，由Rothlisberger等人（2008年，Nature）和Siegel等人（2010年，Science）系统研究。其优点是：

1. 反应机理简单（只需一个碱）
2. 反应速率可以准确测定（紫外吸收）
3. 有大量计算设计和directed evolution数据供比较

### 15.1 目标反应与Theozyme

**Kemp消除反应：**

```
底物：5-硝基苯并异噁唑
反应：碱从C3位夺取质子，诱导N-O键断裂，生成氰基苯酚

SMARTS: [c:1][H].[N:2]>>[c:1]=[N:2]  (简化表示)

关键中间体：
  过渡态：C-H键部分断裂，负电荷在C3累积
  产物：2-氰基-4-硝基苯酚（可被UV吸收检测）
```

**Rothlisberger 2008提出的Theozyme（作为先验参考）：**

```json
{
  "enzyme_class": "kemp_eliminase",
  "reaction": "kemp_elimination",
  "theozyme": {
    "residues": [
      {
        "constraint_id": "general_base",
        "residue_type": "ASP_or_GLU",  // 羧酸作为质子受体
        "atom": "OD1_or_OE1",
        "role": "general_base",
        "distance_constraints": [
          {
            "to": "substrate_C3_H",
            "target": 1.8,             // 质子转移距离（TS处）
            "tolerance": 0.3,
            "stage": "transition_state"
          }
        ],
        "angle_constraints": [
          {
            "atom1": "substrate_C3",
            "vertex": "substrate_H",
            "atom2": "base_oxygen",
            "target_degrees": 175,     // 接近线性的质子转移角
            "tolerance": 15
          }
        ]
      }
    ],
    "pocket_requirements": {
      "character": "hydrophobic",      // 疏水口袋稳定芳香底物
      "excluded_within_5A": ["LYS", "ARG", "HIS"],  // 不要正电荷残基
      "pocket_volume_min_A3": 200      // 足够容纳苯并异噁唑
    }
  }
}
```

### 15.2 Phase 1执行结果（模拟）

```
输入：
  substrate_smiles: "O=C1OC(=N)c2cc([N+](=O)[O-])ccc21"  (5-硝基苯并异噁唑)
  reaction_type: "kemp_elimination"

Step 1a - BLAST搜索：
  查询：使用Rothlisberger 2008设计的KE07序列作为初始查询
  结果：找到37个β/α桶（TIM barrel）结构的远同源物
  最佳模板：HG3（PDB: 5HQJ），tm_score=0.82

Step 1b - Theozyme提取：
  从37个同源物中，识别碱性残基（Asp/Glu）附近的底物结合口袋
  共识几何：
    base_oxygen_to_C3H：2.1 ± 0.4Å（中位数2.1，IQR=0.5，公差=max(0.3,0.75)=0.75）
    线性化质子转移角：172 ± 18°

输出：catalytic_constraint_v1.0.json（见15.1节结构）
```

### 15.3 Phase 2执行结果（模拟）

策略选择：找到高质量模板（HG3，TM-score=0.82）→ 策略A（partial diffusion）

```bash
# RFdiffusion3调用
python run_inference.py \
  inference.input_pdb=hg3_5hqj.pdb \
  inference.output_prefix=output/ke_scaffolds/design \
  diffuser.partial_T=50 \             # 中等噪声水平，保留整体TIM barrel fold
  ppi.hotspot_res=["A116"] \          # Asp116（对应KE07的D127）为hotspot
  inference.num_designs=500

# 结果：
  生成：500个backbone candidates
  ESMFold通过（RMSD<0.5, pLDDT>70, TM>0.6）：127个（25.4%）
  top 50 scaffolds：平均theozyme RMSD = 0.31 ± 0.09Å
```

**好的scaffold vs 坏的scaffold：**

```
好的scaffold（design_023）：
  theozyme_rmsd: 0.18Å
  pLDDT（活性位点）: 86.3
  TM-score: 0.79
  观察：Asp116的侧链方向与template一致，口袋形状疏水

坏的scaffold（design_156）：
  theozyme_rmsd: 0.73Å  ← 超过0.5Å阈值
  pLDDT（活性位点）: 62.1  ← 过低
  TM-score: 0.71  ← 整体fold可接受，但活性位点几何错误
  观察：Asp116周围loop比template长3个残基，导致侧链偏离目标位置
  诊断：active_site_too_open，delta=0.23Å（His-Asp距离，理想3.1Å实际3.33Å）
```

### 15.4 Phase 3序列设计示例

对design_023运行LigandMPNN：

```bash
python protein_mpnn_run.py \
  --model_type ligand_mpnn \
  --pdb_path design_023.pdb \
  --ligand_pdb 5nbi_substrate.pdb \    # 5-硝基苯并异噁唑坐标
  --fixed_residues "A116" \            # Asp116固定
  --bias_AA_per_res "A116:ASP,GLU" \   # 只允许酸性残基作碱
  --num_seq_per_target 50 \
  --sampling_temp "0.1"

# 输出50条序列，从中AF2自洽检查
# TM-score > 0.8 的序列：31条（62%）
# 其中 pLDDT(活性位点) > 80 的：22条
# 进入Phase 4的top 20条
```

### 15.5 迭代诊断示例：碱太远

假设第1轮迭代的评估结果显示主导失败模式是"碱太远"：

```json
// evaluation_results_iter1.json 片段
{
  "failure_distribution": {
    "base_too_far": 0.52,              // 52%的失败是Asp到底物C3H距离>3.5Å
    "substrate_wrong_face": 0.31,
    "other": 0.17
  },
  "mean_base_c3h_distance_failed": 4.1,
  "target_base_c3h_distance": 1.8,
  "mean_delta": 2.3
}

// LLM诊断输出
{
  "primary_failure_mode": "base_too_far",
  "root_cause_hypothesis": "pocket_too_open_for_substrate",
  "evidence": {
    "base_c3h_mean_delta": 2.3,
    "failure_frequency": 0.52
  },
  "proposed_fix": "add_substrate_contact_potential",
  "constraint_update": {
    "rfdiffusion_potentials": {
      "add": {
        "type": "substrate_contact",
        "target_residue": "A116",
        "target_atom": "OD1",
        "substrate_atom": "C3",
        "target_distance": 4.5,       // 结合态（非TS）约4-5Å
        "weight": 1.5
      }
    }
  },
  "confidence": 0.68
}
```

第2轮迭代加入substrate_contact势能后，base_too_far失败率从52%降至19%，最佳composite_score从0.54提升至0.71。这是真实的迭代改进，每步都有数值证据。

### 15.6 与Rothlisberger 2008的比较

Rothlisberger等人（2008）在没有闭环迭代的情况下，从128个计算候选中找到8个有活性（kcat/kuncat ~ 10^4-10^5）。他们随后通过directed evolution进一步提升了活性200倍。

新系统的预期改善：
- 通过闭环迭代，初始计算筛选的成功率预计从6%提升至15-25%
- 候选集的质量更高（有composite_score分布作为优先级依据），帮助研究者选择最优候选进行定向进化

**诚实的预期**：即使使用新系统，找到活性 > 10^4 倍天然背景的设计酶仍然是挑战性的。计算设计是起点，directed evolution是实现高活性的必要后续步骤。

---

## 附录A：关键工具安装和配置参考

```bash
# RFdiffusion3
git clone https://github.com/baker-laboratory/RFdiffusion
cd RFdiffusion && pip install -e .
# 下载模型权重到 models/ 目录

# LigandMPNN
git clone https://github.com/dauparas/LigandMPNN
pip install -r requirements.txt
# 下载模型权重

# ESMFold（via fair-esm）
pip install fair-esm
python -c "import esm; esm.pretrained.esmfold_v1()"  # 自动下载

# OpenMM
conda install -c conda-forge openmm
pip install openff-toolkit  # 用于小分子参数化

# AutoDock Vina
pip install vina  # Python wrapper

# GNINA
# 下载预编译binary: https://github.com/gnina/gnina
wget https://github.com/gnina/gnina/releases/download/v1.0.3/gnina -O /usr/local/bin/gnina
chmod +x /usr/local/bin/gnina

# Rosetta（需要学术license）
# https://www.rosettacommons.org/software/academic
# 编译PyRosetta用于Python集成

# MDAnalysis
pip install MDAnalysis

# Foldseek
wget https://mmseqs.com/foldseek/foldseek-linux-avx2.tar.gz
tar xvzf foldseek-linux-avx2.tar.gz
```

## 附录B：核心数据Schema（完整版）

```python
# schemas.py
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Literal
import json

@dataclass
class DistanceConstraint:
    to: str                    # 原子描述符或底物原子名
    target: float              # 目标距离（Å）
    tolerance: float           # 允许偏差（Å）
    stage: str = "ground_state"  # "ground_state" or "transition_state"

@dataclass
class AngleConstraint:
    atom1: str
    vertex: str
    atom2: str
    target_degrees: float
    tolerance: float

@dataclass
class AtomicConstraint:
    constraint_id: str
    residue_type: str          # 氨基酸三字母代码
    atom: str                  # 原子名（如"OG", "NE2"）
    role: str                  # "nucleophile", "general_base", "electrostatic_stabilizer", ...
    distance_constraints: List[DistanceConstraint] = field(default_factory=list)
    angle_constraints: List[AngleConstraint] = field(default_factory=list)
    electrostatic_requirement: Optional[str] = None

@dataclass
class CollectiveConstraint:
    type: str                  # "oxyanion_hole", "metal_coordination", ...
    donors: List[Dict]
    acceptor: str
    target_distance: float
    tolerance: float

@dataclass
class TheozymeCatalyticConstraint:
    version: str
    reaction_smarts: str
    ec_number: str
    residues: List[AtomicConstraint]
    collective_constraints: List[CollectiveConstraint] = field(default_factory=list)
    loop_geometry: Optional[Dict] = None
    pocket_requirements: Optional[Dict] = None
    
    def to_json(self, path: str):
        with open(path, 'w') as f:
            json.dump(self.__dict__, f, indent=2, default=str)
    
    @classmethod
    def from_json(cls, path: str) -> 'TheozymeCatalyticConstraint':
        with open(path) as f:
            data = json.load(f)
        # ... 反序列化逻辑
        return cls(**data)

@dataclass
class DesignRecord:
    id: str
    iteration: int
    scaffold_pdb: str
    sequence: str
    theozyme_rmsd: float
    af2_tm_score: float
    af2_active_site_plddt: float
    rosetta_ddg: Optional[float]
    md_backbone_rmsd: Optional[float]
    catalytic_distance_persistence: Optional[float]
    composite_score: float
    failure_mode: Optional[str]
    failure_details: Dict = field(default_factory=dict)
    constraint_version: str = "v1.0"

@dataclass
class Hypothesis:
    iteration: int
    primary_failure_mode: str
    root_cause_hypothesis: str
    evidence: Dict
    confidence: float
    constraint_update: Dict
    outcome: Optional[Literal["confirmed", "rejected", "pending"]] = "pending"
    outcome_evidence: Optional[Dict] = None
```

---

*文档版本：v1.0*
*创建日期：2026-04-06*
*状态：技术提案，待评审*

---
