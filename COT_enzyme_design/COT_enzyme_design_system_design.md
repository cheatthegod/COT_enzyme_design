# COT Enzyme Design Unified System Design

> 本文档是 `COT_enzyme_design` 当前唯一的总设计文档。
>
> 它整合并替代了此前分散的几份说明：
> - `COT_agent_code_architecture_plan.md`
> - `COT_agent_current_model_and_training_spec.md`
> - `COT_agent_data_and_trace_schema.md`
> - `COT_agent_from_zero_BEGINNER_COMPLETE_CN.md`
> - `COT_agent_model_training_plan.md`
>
> 当前采用的最新思路是：
>
> 1. **controller-first**
> - 长期学习核心是一个 `Qwen` controller，而不是很多互相独立的大训练器。
> - 但在正式训练前，应先用 API LLM 验证 controller 任务本身是否可行。
>
> 2. **object-first**
> - 中间状态不是隐变量，而是显式 object。
>
> 3. **artifact-first**
> - 中间 object 尽可能落盘为 `PDB / JSON / report / embedding cache`。
>
> 4. **BioReason-Pro style bridge**
> - `Qwen + object encoder + projector + placeholder token replacement`
> - 但这不是第一天就该启动的训练路线。
> - 更合理的顺序是：先做 feasibility MVP，再决定是否进入 `projector warmup -> LoRA controller SFT`。
>
> 5. **canonical object types, variable runtime path**
> - `E / S2 / S3 / S4 / Q_seq / S5` 是 canonical object types
> - 不是每个任务都必须严格走完的固定 6 步脚本

---

## 目录

1. [一句话总览](#1-一句话总览)
2. [这个项目到底在做什么](#2-这个项目到底在做什么)
3. [为什么不是黑盒 `text -> final pdb`](#3-为什么不是黑盒-text---final-pdb)
4. [`cot_example` 到底说明了什么](#4-cot_example-到底说明了什么)
5. [当前系统的核心立场](#5-当前系统的核心立场)
6. [统一对象模型：`T / Z / E / O_i`](#6-统一对象模型-t--z--e--o_i)
7. [canonical object types：`E / S2 / S3 / S4 / Q_seq / S5`](#7-canonical-object-types-e--s2--s3--s4--q_seq--s5)
8. [整体架构总图](#8-整体架构总图)
9. [`Qwen` 在系统里的确切角色](#9-qwen-在系统里的确切角色)
10. [`Qwen` 具体怎么接 object memory](#10-qwen-具体怎么接-object-memory)
11. [`DesignMemory` 是什么](#11-designmemory-是什么)
12. [backend 层到底负责什么](#12-backend-层到底负责什么)
13. [verifier 为什么是系统核心组成](#13-verifier-为什么是系统核心组成)
14. [完整 rollout 是怎么发生的](#14-完整-rollout-是怎么发生的)
15. [用 `cot_example` 走一遍完整推理](#15-用-cot_example-走一遍完整推理)
16. [数据组织与 schema](#16-数据组织与-schema)
17. [代码架构与目录设计](#17-代码架构与目录设计)
18. [当前推荐的三阶段路线](#18-当前推荐的三阶段路线)
19. [训练：完整研究路线](#19-训练完整研究路线)
20. [损失设计](#20-损失设计)
21. [当前代码已经实现到哪里](#21-当前代码已经实现到哪里)
22. [当前最合理的开发顺序](#22-当前最合理的开发顺序)
23. [最终结论](#23-最终结论)

---

## 1. 一句话总览

`COT_enzyme_design` 不是：

```text
task text -> 一个大模型 -> final pdb
```

它是：

```text
task text
  -> Qwen controller
  -> 读 memory
  -> 产生 thought / action / state
  -> 调 structure / sequence / verifier backends
  -> 生成中间 PDB / JSON object
  -> 把这些 object 再写回 memory
  -> 下一轮继续推理
  -> 最终得到 S5
```

也就是说：

> **系统级不是一个模型，但学习核心是一个 controller-centered agent。**

这里的 `controller` 是一个角色定义，不要求第一天就必须是训练后的 `Qwen`。
在早期可行性阶段，完全可以先由 API LLM 充当 controller；
等确认这类 grounded decision-making 任务本身可做，再进入 `Qwen` 的训练阶段。

---

## 2. 这个项目到底在做什么

目标任务不是普通的：

- `text -> sequence`
- `text -> structure`
- `protein -> function`

当前任务更接近：

```text
protein requirement text
  -> grounded CoT reasoning
  -> infer biological prior
  -> propose intermediate structural objects
  -> verify / select / revise / rollback
  -> final design result
```

这里有 4 个非常关键的要求：

1. **输入是自由文本 requirement**
- 不是只给一个模板结构
- 不是只给一个序列

2. **中间推理必须显式化**
- 不是黑盒 latent
- 要有 object、trace、report

3. **中间结构必须真实存在**
- 要能写成 `PDB`
- 不只是“解释时随口提一句”

4. **后一步必须真正参考前一步**
- 后一步不是只看文字总结
- 而是要看“上一轮的 object + verifier + memory”

所以这个项目的本质是：

> **text-guided, grounded, multi-step, agentic enzyme design**

---

## 3. 为什么不是黑盒 `text -> final pdb`

表面上看，最简单的目标似乎是：

```text
一句任务描述
-> 最终酶-底物复合物
```

但 enzyme design 的真正难点在于：

- 金属配位几何要对
- 底物姿态要对
- pocket 极性和埋藏度要对
- scaffold 要能支撑 pocket
- sequence 折回去不能崩
- final complex 不能 clash

如果用一个黑盒模型直接 `text -> final pdb`，会有两个严重问题。

### 3.1 中间错误不可诊断

最终失败时，你不知道问题出在：

- 文本理解
- biological prior
- local motif
- pocket
- scaffold
- sequence
- all-atom completion

### 3.2 中间结果无法回用

你真正想做的是：

```text
先提出局部 motif
-> 再看这个 motif
-> 决定 pocket 怎么扩
-> 再看 pocket
-> 决定 scaffold 怎么建
```

这要求中间对象真实存在，并能被重新读取。

所以当前系统的核心原则是：

> **中间 object 必须显式存在，而且必须能进入后续决策。**

---

## 4. `cot_example` 到底说明了什么

当前最重要的样例是：

- [cot_example/cot_example.md](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/cot_example/cot_example.md)
- [cot_example/step2.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/cot_example/step2.pdb)
- [cot_example/step3.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/cot_example/step3.pdb)
- [cot_example/step4.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/cot_example/step4.pdb)
- [cot_example/step5.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/cot_example/step5.pdb)

这条样本不是“写了 5 段文字的教学材料”，而是一条 **grounded design trace**：

1. `step1`
- 文本 requirement

2. `step2`
- 局部催化阵列
- 对应最小可工作的局部几何

3. `step3`
- pocket 环境
- 对应围绕 motif 的局部微环境

4. `step4`
- backbone scaffold
- 对应能承载前两者的整体几何骨架

5. `step5`
- final all-atom complex
- 对应完整的酶-底物原子级结构

它说明的不是“所有任务都必须五步”，而是：

> **中间 CoT 最好被绑定到一系列结构对象上。**

这就是 grounded CoT。

---

## 5. 当前系统的核心立场

### 5.1 controller-first

系统的学习核心应是一个统一的 `Qwen` controller，而不是多个互相独立的主模型。

### 5.2 object-first

中间状态不是隐变量，而是 object：

- 有 `id`
- 有 `type`
- 有 `parent`
- 有 `artifact`
- 有 `report`

### 5.3 artifact-first

尽可能每个关键中间对象都落盘：

- `PDB`
- `token cache`
- `embedding cache`
- `verifier report`

### 5.4 verifier-first

在 enzyme design 中，可靠 verifier 比 fancy RL 更优先。

### 5.5 canonical types, variable runtime path

`E / S2 / S3 / S4 / Q_seq / S5` 是 canonical object types。

但 runtime 不要求：

```text
所有任务都必须 E -> S2 -> S3 -> S4 -> Q_seq -> S5
```

真正应该允许的是：

- object type 缺失
- 多候选
- branch
- rollback
- 提前 finalize

### 5.6 BioReason-Pro style multimodal bridge

controller 侧最实用的接法，不是先做复杂 cross-attention，而是：

```text
object encoder
-> projector
-> placeholder token replacement
-> Qwen inputs_embeds
```

---

## 6. 统一对象模型：`T / Z / E / O_i`

为了避免把系统误解成固定脚本，先给出统一对象抽象。

### 6.1 `T`

用户的自由文本任务。

例如：

- 反应类型
- 底物
- 金属中心
- 口袋风格
- 长度 / fold 偏好

### 6.2 `Z`

从 `T` 解析出来的结构化约束对象。

它回答的是：

> **“用户真正要什么？”**

### 6.3 `E`

biological prior object。

它回答的是：

> **“生物学上更像哪类合理方案？”**

### 6.4 `O_i`

任意结构或序列相关中间对象。

例如：

- `S2`
- `S3`
- `S4`
- `Q_seq`
- `S5`

这样统一写的好处是：

- runtime 不会被写死成固定 5 步
- 但训练和 schema 里又能保留 canonical types

---

## 7. canonical object types：`E / S2 / S3 / S4 / Q_seq / S5`

虽然 runtime 是可变长的，但当前系统仍然保留一组 canonical object types 作为：

- 数据标注对象
- 默认 memory slots
- 默认训练目标
- 默认分析语言

### 7.1 `E`

biological prior object。

应至少包含：

- family / fold prior
- catalytic logic prior
- metal / cofactor prior
- ligand / substrate prior
- residue role prior
- uncertainty

### 7.2 `S2`

local catalytic motif。

代表最小可工作的局部催化几何。

### 7.3 `S3`

pocket environment。

代表围绕 `S2` 扩展出的局部口袋环境。

### 7.4 `S4`

backbone scaffold。

代表能承载 `S2/S3` 的 backbone 级结构。

### 7.5 `Q_seq`

sequence designability closure。

不是一个装饰步骤，而是必须存在的闭环：

```text
S4
 -> assign sequence
 -> refold
 -> check motif retention
```

### 7.6 `S5`

final all-atom complex。

代表最终可审查的原子级复合物状态。

### 7.7 重要说明

这些 slot types 是：

- **canonical**
- **可选出现**
- **可多候选**
- **可多分支**

它们不是“所有任务都必须走完的剧本”。

---

## 8. 整体架构总图

当前统一架构可以写成：

```text
Task Text T
  -> Parser
  -> Z
  -> Prior Head
  -> E
  -> Qwen Controller
  -> thought / action / state
  -> Proposal Router / Backends
  -> new Objects (S2/S3/S4/Q_seq/S5)
  -> Verifier Suite
  -> Memory Update
  -> next controller step
  -> Finalize
```

如果更细一点：

```text
task text
  + memory summary text
  + object memory tokens
  + last observation
  -> Qwen backbone
  -> ThoughtHead
  -> ActionHead
  -> StateHead
  -> PriorHead
  -> action execution
  -> backend
  -> object + report
  -> memory update
```

系统可以分成 7 个核心层：

1. `Parser`
2. `Prior`
3. `Qwen Controller`
4. `DesignMemory`
5. `Backends`
6. `Verifier`
7. `Inference Runner / Orchestrator`

---

## 9. `Qwen` 在系统里的确切角色

这里必须非常清楚。

`Qwen` 不是 geometry generator。

`Qwen` 的职责是：

1. 读任务文本
2. 读 memory 状态
3. 生成 thought
4. 生成 action
5. 生成 structured state update
6. 决定是否 continue / rollback / finalize

所以它更像：

- planner
- orchestrator
- reasoner
- controller

而不负责：

- 直接写原子坐标
- 严格几何求解
- refold 计算

### 9.1 `Qwen` 的输入

每一轮至少要读：

1. `task text`
2. `memory summary text`
3. `object memory tokens`
4. `last observation`

### 9.2 `Qwen` 的输出

当前推荐至少拆成 5 路：

1. `thought_text`
2. `action_name`
3. `action_args`
4. `structured_state`
5. `stop / branch / rollback decision`

### 9.3 为什么不是让 `Qwen` 直接生成 PDB

因为：

- PDB 坐标生成不是 LLM 最擅长的部分
- enzyme 任务需要更强几何约束
- controller 更适合做“决策”，不适合做“原子几何生成”

---

## 10. `Qwen` 具体怎么接 object memory

这是当前最新方案里最关键的一节。

### 10.1 错误做法

不要把整个 `.pdb` 文本直接塞给 `Qwen`。

这样的问题是：

- 太长
- 太噪
- 结构信息利用效率很低
- 不能稳定形成 object-level memory

### 10.2 正确做法

object 应该先经过：

```text
object artifact
 -> object encoder
 -> object embedding / memory tokens
 -> object projector
 -> Qwen hidden-size tokens
 -> placeholder token replacement
 -> Qwen inputs_embeds
```

### 10.3 `ObjectEncoder`

`ObjectEncoder` 负责把任意 object 压成统一可读表示。

推荐输出：

```python
{
  "summary_text": str,
  "global_embedding": Tensor[d_obj],
  "memory_tokens": Tensor[n_mem, d_obj],
  "token_cache_path": str | None,
}
```

对不同对象，encoder 来源可以不同：

- `Z/E`
  - 更偏结构化文本 / schema encoder

- `S2/S3/S4/S5`
  - 更偏 structure encoder

- `Q_seq`
  - 更偏 sequence + refold summary encoder

### 10.4 `ObjectProjector`

`ObjectProjector` 的职责是：

- 把 `ObjectEncoder` 的输出
- 投影到 `Qwen hidden size`

第一版最推荐就是两层 MLP：

```text
Linear -> GELU -> Linear
```

例子：

```text
object memory tokens: [n_mem, d_obj]
projected tokens:     [n_mem, d_model]
```

### 10.5 placeholder token replacement

这是从 `BioReason-Pro` 借来的最实用做法。

prompt 里先放对象占位 token，例如：

```text
<task>...</task>
<memory_summary>...</memory_summary>
<mem_z><|obj_pad|><|obj_pad|><|obj_pad|><|obj_pad|></mem_z>
<mem_e><|obj_pad|><|obj_pad|><|obj_pad|><|obj_pad|></mem_e>
<mem_s2><|obj_pad|><|obj_pad|><|obj_pad|><|obj_pad|></mem_s2>
```

然后 tokenizer 正常编码。

真正 forward 前：

- 找到 `<|obj_pad|>` 位置
- 用 projected object tokens 的 embedding 替换这些位置

所以 `Qwen` 最终看到的是：

- 文本 token embeddings
- object memory embeddings

### 10.6 为什么第一版优先这个方案

因为它：

- 工程上最稳
- 不需要大改 `Qwen`
- 直接兼容 HuggingFace `inputs_embeds`
- 非常适合小数据 LoRA SFT

所以当前 controller 融合优先级是：

1. placeholder token replacement
2. prefix / memory token injection
3. 之后需要时再升级到 cross-attention adapter

### 10.7 controller 头部拆分

在 `Qwen` backbone 之后，建议拆成：

1. `ThoughtHead`
- 输出 grounded CoT 文本

2. `ActionHead`
- 输出动作类别

3. `StateHead`
- 输出结构化 `cot_exec`

4. `PriorHead`
- 输出 `E` 候选和 uncertainty

5. `StopHead`
- 输出 continue / finalize / rollback / branch 倾向

---

## 11. `DesignMemory` 是什么

`DesignMemory` 不是聊天记录。

它是 controller 真正的工作记忆。

### 11.1 memory 必须保存什么

至少保存：

- `constraints`
- `objects_by_id`
- `objects_by_slot`
- `selected_by_slot_branch`
- `candidate_pool`
- `reports_by_object`
- `trace_steps`
- `terminated`

### 11.2 memory 为什么比 trace 更重要

trace 是历史。

memory 是当前状态。

区别是：

- trace 告诉你“发生过什么”
- memory 告诉你“现在选中了什么、哪些候选还活着、当前该怎么继续”

### 11.3 memory 最重要的能力

它至少要支持：

1. 查询某个 slot 的所有对象
2. 查询某个 branch 当前选中的对象
3. 查询某个对象的 verifier 报告
4. 支持 branch 和 rollback

### 11.4 为什么 current agent 设计必须是 memory-first

因为你真正要的是：

```text
读 task
-> 生成 S2
-> 看 S2 verifier
-> 决定是不是继续做 S3
```

如果没有显式 memory，这就根本不是 agent，而只是普通多轮聊天。

---

## 12. backend 层到底负责什么

backend 不是可选装饰，而是系统真正生成结构对象的地方。

### 12.1 backend 的职责

backend 负责：

- structure proposal
- sequence design
- refold
- all-atom completion

### 12.2 backend 不一定是一个统一模型

当前更现实的是按 object type 分工：

- `S2/S3`
  - 局部几何 / pocket proposal backend

- `S4`
  - scaffold / backbone backend

- `Q_seq`
  - sequence + refold backend

- `S5`
  - final completion backend

### 12.3 backend 输出必须统一

无论 backend 内部多不一样，输出必须统一成 `StructureObject` 或相近 object：

```json
{
  "object_id": "s3_b0_c0",
  "slot": "S3",
  "branch_id": "b0",
  "parent_ids": ["s2_b0_c0"],
  "pdb_path": "...",
  "scores": {},
  "failure_tags": [],
  "metadata": {},
  "slot_specific": {}
}
```

只有这样：

- memory 能统一管理
- verifier 能统一读
- controller 才能用统一语言决策

---

## 13. verifier 为什么是系统核心组成

很多系统把 verifier 看成最终 reranker。

在这里不够。

在 `COT_enzyme_design` 中，verifier 必须进入每一轮决策。

### 13.1 verifier 回答什么

例如：

- `V_prior`
  - 当前 `E` 合不合理

- `V_geo`
  - `S2` 金属和底物几何合不合理

- `V_pocket`
  - `S3` pocket 环境是否合理

- `V_scaffold`
  - `S4` 是否能支撑上游对象

- `V_seq`
  - `Q_seq` 设计出的序列是否可折叠

- `V_complex`
  - `S5` final complex 是否自洽

### 13.2 verifier 为什么要进 memory

因为 controller 下一轮必须基于 verifier 结果决定：

- 继续
- 回退
- 重采样
- 开分支
- 结束

所以 verifier 结果不是日志，而是 observation。

### 13.3 第一版 verifier 可以不先训练很复杂

第一版完全可以：

- 先规则版
- 先工具版
- 先轻量模型

只要先把：

```text
verify -> observation -> memory update -> next action
```

这条闭环跑顺，就已经是对的方向。

---

## 14. 完整 rollout 是怎么发生的

一条完整 rollout 的最小形态是：

```text
thought
 -> action
 -> backend execution
 -> observation
 -> memory update
 -> next thought
```

### 14.1 一轮 step 的结构

一个 step 至少应该保存：

```json
{
  "step_idx": 4,
  "thought_text": "...",
  "thought_exec": {...},
  "action": {...},
  "observation": {...},
  "memory_snapshot_ref": "...",
  "supervision": {...}
}
```

### 14.2 rollout 伪代码

```python
memory = DesignMemory()

while not memory.terminated:
    controller_input = build_controller_input(task, memory)
    step_output = controller(controller_input)
    result = action_registry.run(step_output.action, task, memory)
    memory.update(step_output, result)

final_object = memory.get_selected_object("S5") or fallback
```

### 14.3 `finalize` 的真正含义

不是“走完固定 5 步就停”。

更合理的 stop 条件是：

- 已得到高质量 final object
- verifier 足够通过
- 继续搜索收益低
- 或预算耗尽

---

## 15. 用 `cot_example` 走一遍完整推理

这部分非常关键，因为它能把抽象架构全部落地。

### 15.1 `step1` 对应 `T`

[cot_example/cot_example.md](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/cot_example/cot_example.md) 中的 `step1` 是任务文本。

它表达的核心 requirement 包括：

- diiron center
- bidentate substrate coordination
- buried / lid-controlled pocket
- polar donor near metal-bound hydroxyl
- rigid core + local loop flexibility

### 15.2 `T -> Z`

controller 先把 `step1` 解析为 `Z`，例如：

```json
{
  "reaction_type": "metal-centered oxidation",
  "substrate": "myo-inositol",
  "metal_type": ["Fe", "Fe"],
  "binding_mode": "bidentate",
  "pocket_style": "semi-buried polar pocket",
  "fold_bias": "compact helical"
}
```

### 15.3 `Z -> E`

然后从 `Z` 推出 `E`：

```json
{
  "family_prior": "diiron oxygenase-like",
  "fold_prior": "compact alpha-helical scaffold",
  "residue_role_prior": {
    "metal_ligands": ["Asp", "His"],
    "donors": ["Lys", "Arg", "Ser"]
  },
  "uncertainty": 0.18
}
```

### 15.4 controller 决定提 `S2`

此时输入给 controller 的内容是：

- `task text`
- `Z`
- `E`
- 空的结构 memory

它输出：

```json
{
  "thought": "The task should first establish a minimal local diiron motif.",
  "action": {
    "name": "propose_structure",
    "target_slot": "S2",
    "condition_on": ["z_main", "e_b0_c0"]
  }
}
```

### 15.5 backend 生成 `S2`

这一步最接近 [step2.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/cot_example/step2.pdb)。

也就是：

- 最小局部催化阵列
- 双铁中心
- 底物局部姿态

### 15.6 verifier 检查 `S2`

检查：

- diiron geometry
- bidentate anchoring
- donor positioning
- 是否可继续扩 pocket

然后 report 写回 memory。

### 15.7 controller 决定提 `S3`

现在 controller 下一轮会读到：

- `Z summary`
- `E summary`
- `S2 summary`
- `S2 object tokens`
- `S2 verifier observation`

然后输出：

```json
{
  "thought": "The verified local motif should now be expanded into a pocket.",
  "action": {
    "name": "propose_structure",
    "target_slot": "S3",
    "condition_on": ["z_main", "e_b0_c0", "s2_b0_c0"]
  }
}
```

### 15.8 生成 `S3`

这一步最接近 [step3.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/cot_example/step3.pdb)。

它表达的是：

- first shell
- second shell
- hydrophobic boundary
- entrance / gating candidates

### 15.9 生成 `S4`

这一步最接近 [step4.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/cot_example/step4.pdb)。

它表达的是：

- 一个 backbone scaffold
- 能承载前面的 pocket 和 motif

### 15.10 `Q_seq`

这一步虽然在 `cot_example` 里没有单独 PDB 文件，但在系统设计里是必选闭环：

```text
S4 -> assign sequence -> refold -> motif retention check
```

### 15.11 生成 `S5`

这一步最接近 [step5.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/cot_example/step5.pdb)。

它就是最终 all-atom complex。

### 15.12 这一条样本给系统设计的最重要启发

`cot_example` 实际上已经说明：

> **中间 CoT 最好不是纯文字，而是“文字 + object + verifier”的组合。**

### 15.13 如果把 `cot_example` 当成训练样本，应该怎么用

这一节非常重要。

如果 `cot_example` 被当成 **训练样本**，它不能只作为：

- 一篇说明文
- 一组静态 PDB

它应该被拆成一整套 **task + objects + trajectory + supervision**。

最推荐的训练视角是：

#### 15.13.1 训练时，`cot_example` 的输入和监督对象分别是什么

训练时，真正的输入不是把 `step1-step5` 全部一次性喂给 controller。

更合理的是拆成：

1. `task-level input`
- `step1` 文本 requirement

2. `object-level supervision`
- `E`
- `S2`
- `S3`
- `S4`
- `Q_seq`
- `S5`

3. `trajectory-level supervision`
- 每一步 thought
- 每一步 action
- 每一步 observation
- 每一步 memory update

也就是说：

- `step1` 主要作为输入
- `step2-5` 主要作为 gold grounded objects / gold reasoning steps

#### 15.13.2 最推荐的 task 目录长什么样

如果把 `cot_example` 真的整理成训练样本，建议至少变成：

```text
tasks/task_cot_example_0001/
  task.json
  text/
    requirement.md
    requirement.json
    cot_gold.md
    cot_exec_gold.json
  states/
    e/
      e_b0_c0.json
    s2/
      s2_b0_c0.pdb
      s2_b0_c0.json
    s3/
      s3_b0_c0.pdb
      s3_b0_c0.json
    s4/
      s4_b0_c0.pdb
      s4_b0_c0.json
    q_seq/
      q_seq_b0_c0.json
    s5/
      s5_b0_c0.pdb
      s5_b0_c0.json
  trajectories/
    traj_gold.json
  verifier/
    verifier_gold.json
    negatives.json
```

#### 15.13.3 `task.json` 在这个例子里该怎么写

可以写成：

```json
{
  "task_id": "task_cot_example_0001",
  "version": "v1",
  "split": "train",
  "goal_text": "Design a buried diiron enzyme pocket for myo-inositol oxidation.",
  "paths": {
    "requirement_md": "text/requirement.md",
    "requirement_json": "text/requirement.json",
    "cot_gold_md": "text/cot_gold.md",
    "cot_exec_gold_json": "text/cot_exec_gold.json"
  },
  "state_sets": {
    "e": ["states/e/e_b0_c0.json"],
    "s2": ["states/s2/s2_b0_c0.json"],
    "s3": ["states/s3/s3_b0_c0.json"],
    "s4": ["states/s4/s4_b0_c0.json"],
    "q_seq": ["states/q_seq/q_seq_b0_c0.json"],
    "s5": ["states/s5/s5_b0_c0.json"]
  },
  "preferred_state_ids": {
    "e": "e_b0_c0",
    "s2": "s2_b0_c0",
    "s3": "s3_b0_c0",
    "s4": "s4_b0_c0",
    "q_seq": "q_seq_b0_c0",
    "s5": "s5_b0_c0"
  },
  "trajectory_files": ["trajectories/traj_gold.json"],
  "verifier_files": ["verifier/verifier_gold.json"]
}
```

这里要注意：

- 训练样本里可以保留 `preferred_state_ids`
- 这是为了做 teacher-forced SFT
- 但 runtime 不应长期依赖这个字段做选择

#### 15.13.4 `requirement.json` 在这个例子里该怎么写

建议至少提炼出：

```json
{
  "goal_text": "Design a buried, lid-controlled, diiron-centered active-site module for myo-inositol oxidation.",
  "reaction_type": "oxidation",
  "substrate_or_ts": "myo-inositol",
  "metal_type": ["FE", "FE"],
  "binding_mode": "bidentate hydroxyl coordination",
  "required_roles": [
    "metal_ligand",
    "polar_donor",
    "pocket_gate"
  ],
  "pocket_constraints": {
    "burial": "semi_buried",
    "solvent_access": "restricted",
    "inner_core": "polar_negative",
    "outer_shell": "shape_complementary"
  },
  "fold_preferences": {
    "global_style": "compact alpha-helical",
    "core": "rigid",
    "pocket_border": "locally adaptable loops"
  },
  "uncertainty_slots": [
    "exact second-shell identities",
    "gate residue placement"
  ]
}
```

#### 15.13.5 `E` 在这个例子里如何标注

`E` 不是直接从 PDB 复制来的，而是从 `step1` 文本归纳出来的 prior object。

例如：

```json
{
  "object_id": "e_b0_c0",
  "slot": "E",
  "branch_id": "b0",
  "parent_ids": [],
  "metadata": {
    "family_prior": "diiron oxygenase-like",
    "fold_prior": "compact alpha-helical scaffold",
    "catalytic_logic_prior": "metal-centered oxidation with hydroxyl-rich substrate anchoring",
    "residue_role_prior": {
      "metal_ligands": ["Asp", "His"],
      "donors": ["Lys", "Arg", "Ser"],
      "second_shell_shaping": ["Tyr"]
    },
    "uncertainty": 0.18
  }
}
```

这一步很关键，因为它决定了训练时 controller 不是直接从文本跳 `S2`。

#### 15.13.6 `S2/S3/S4/S5` 在这个例子里如何标注

这个样本里：

- [step2.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/cot_example/step2.pdb) -> `S2`
- [step3.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/cot_example/step3.pdb) -> `S3`
- [step4.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/cot_example/step4.pdb) -> `S4`
- [step5.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/cot_example/step5.pdb) -> `S5`

每个 object 的 json 都应至少包含：

- `object_id`
- `slot`
- `branch_id`
- `parent_ids`
- `pdb_path`
- `scores`
- `metadata`
- `slot_specific`

例如 `S2`：

```json
{
  "object_id": "s2_b0_c0",
  "slot": "S2",
  "branch_id": "b0",
  "parent_ids": ["e_b0_c0"],
  "pdb_path": "states/s2/s2_b0_c0.pdb",
  "metadata": {
    "description": "local diiron catalytic motif with substrate anchoring"
  },
  "slot_specific": {
    "metal_count": 2,
    "substrate_name": "INS",
    "role_summary": {
      "metal_ligands": ["ASP", "ASP", "HIS"],
      "donors": ["LYS", "ARG", "SER"],
      "second_shell": ["TYR"]
    }
  }
}
```

#### 15.13.7 `Q_seq` 在这个例子里如何处理

这条样本没有提供单独的 `Q_seq` 文件，所以训练时有两种选择：

1. **最推荐**
- 明确补一个 `q_seq_b0_c0.json`
- 内容记录：
  - 由 `S4` 派生
  - 当前 sequence proposal
  - refold summary
  - motif retention 结果

2. **退而求其次**
- 先把 `Q_seq` 作为“隐式 gold step”
- 只在 trajectory 里保留一个占位 action

推荐的 `q_seq_b0_c0.json` 最少应包含：

```json
{
  "object_id": "q_seq_b0_c0",
  "slot": "Q_seq",
  "branch_id": "b0",
  "parent_ids": ["s4_b0_c0"],
  "sequence": "<designed_sequence_or_placeholder>",
  "slot_specific": {
    "refold_status": "pass_or_unknown",
    "motif_retention_score": null,
    "notes": "cot_example does not provide an explicit q_seq artifact"
  }
}
```

#### 15.13.8 `traj_gold.json` 在这个例子里怎么写

一条最简 gold trajectory 可以是：

```json
{
  "task_id": "task_cot_example_0001",
  "trajectory_id": "traj_gold",
  "steps": [
    {
      "step_idx": 0,
      "thought_text": "Parse the task into explicit mechanistic constraints.",
      "thought_exec": {"focus": "constraint_parsing"},
      "action": {"name": "plan_constraints"},
      "observation": {"created_object_ids": ["z_main"]},
      "supervision": {"target_stop": false}
    },
    {
      "step_idx": 1,
      "thought_text": "Infer a diiron oxygenase-like biological prior before proposing geometry.",
      "thought_exec": {"focus": "prior_inference"},
      "action": {"name": "infer_bio_prior", "target_slot": "E"},
      "observation": {"created_object_ids": ["e_b0_c0"]},
      "supervision": {"target_stop": false}
    },
    {
      "step_idx": 2,
      "thought_text": "Propose a local diiron-centered catalytic motif.",
      "thought_exec": {"focus": "local_site"},
      "action": {
        "name": "propose_structure",
        "target_slot": "S2",
        "condition_on": ["z_main", "e_b0_c0"]
      },
      "observation": {"created_object_ids": ["s2_b0_c0"]},
      "supervision": {"target_stop": false}
    },
    {
      "step_idx": 3,
      "thought_text": "Expand the verified motif into a pocket environment.",
      "thought_exec": {"focus": "pocket_expansion"},
      "action": {
        "name": "propose_structure",
        "target_slot": "S3",
        "condition_on": ["z_main", "e_b0_c0", "s2_b0_c0"]
      },
      "observation": {"created_object_ids": ["s3_b0_c0"]},
      "supervision": {"target_stop": false}
    },
    {
      "step_idx": 4,
      "thought_text": "Build a scaffold that supports the pocket geometry.",
      "thought_exec": {"focus": "scaffold"},
      "action": {
        "name": "propose_structure",
        "target_slot": "S4",
        "condition_on": ["z_main", "e_b0_c0", "s2_b0_c0", "s3_b0_c0"]
      },
      "observation": {"created_object_ids": ["s4_b0_c0"]},
      "supervision": {"target_stop": false}
    },
    {
      "step_idx": 5,
      "thought_text": "Assign sequence and validate designability.",
      "thought_exec": {"focus": "sequence_closure"},
      "action": {
        "name": "design_sequence",
        "target_slot": "Q_seq",
        "condition_on": ["s4_b0_c0"]
      },
      "observation": {"created_object_ids": ["q_seq_b0_c0"]},
      "supervision": {"target_stop": false}
    },
    {
      "step_idx": 6,
      "thought_text": "Complete the final all-atom complex.",
      "thought_exec": {"focus": "final_complex"},
      "action": {
        "name": "propose_structure",
        "target_slot": "S5",
        "condition_on": ["z_main", "e_b0_c0", "s4_b0_c0", "q_seq_b0_c0"]
      },
      "observation": {"created_object_ids": ["s5_b0_c0"]},
      "supervision": {"target_stop": false}
    },
    {
      "step_idx": 7,
      "thought_text": "The design is complete and should be finalized.",
      "thought_exec": {"focus": "terminate"},
      "action": {"name": "finalize"},
      "observation": {"selected_object_ids": ["s5_b0_c0"]},
      "supervision": {"target_stop": true}
    }
  ]
}
```

#### 15.13.9 这个样本如何变成 controller 的 step-level SFT 样本

这一步最接近 `BioReason-Pro` 式训练。

不是整条轨迹一次性全塞给模型，而是拆成多个 step-level 样本。

例如 `step_idx=3` 这一条训练样本：

输入：

```text
task text
+ memory summary
  - Z exists
  - selected E = e_b0_c0
  - selected S2 = s2_b0_c0
  - verifier says S2 is geometrically plausible
+ object tokens for Z/E/S2
+ last observation
```

输出：

```text
<thought>
Expand the verified local motif into a semi-buried pocket.
</thought>
<state>
{"focus":"pocket_expansion","active_parent":"s2_b0_c0"}
</state>
<action>
{"name":"propose_structure","target_slot":"S3","condition_on":["z_main","e_b0_c0","s2_b0_c0"]}
</action>
```

也就是说，**controller 训练单位是 step，不是整个 task 一锅炖。**

#### 15.13.10 这个样本在 Stage 1 和 Stage 2 各怎么用

如果采用当前推荐的两阶段训练：

##### Stage 1: projector warmup

输入：

- 文本
- memory summary
- object tokens

训练：

- `ObjectProjector`
- `ThoughtHead`
- `ActionHead`
- `StateHead`
- `PriorHead`

此时 `Qwen` 冻结。

##### Stage 2: controller LoRA SFT

输入和目标与 Stage 1 相同，但：

- 加载 Stage 1 projector
- 对 `Qwen` 做 LoRA

训练目标仍然是：

- `thought`
- `action`
- `action_args`
- `state`
- `E`

#### 15.13.11 这个样本训练时哪些信息可以看，哪些不能看

训练时可以看：

- `step1` 文本
- gold `E`
- gold `S2/S3/S4/S5`
- gold trajectory
- gold verifier labels

训练时不应该做的事：

- 让 controller 直接看“未来答案总结”
- 让 `step5` 的最终结构直接泄漏到 `step2` 的输入上下文
- 把整条 gold chain 作为一个不可分的目标序列

正确做法是：

- 每个 step 只看当前已知 memory
- 目标是下一步 `thought/action/state`

### 15.14 如果把 `cot_example` 当成验证样本或测试样本，应该怎么用

把它当成 **测试样本** 时，最重要的原则是：

> **测试时，controller 不能看到 gold `step2-5` 的对象内容。**

测试时只应给：

- `step1` 文本
- 可选外部工具与 backend
- 空或部分初始化的 memory

然后让系统自己 rollout。

#### 15.14.1 测试时可以有两种模式

##### 模式 A：hidden-gold evaluation

给模型的输入只有：

- `step1`

但评测脚本内部保留 gold：

- `step2.pdb`
- `step3.pdb`
- `step4.pdb`
- `step5.pdb`

用来做：

- object-level comparison
- trajectory-level comparison
- final score

这是最标准的验证方式。

##### 模式 B：demo / replay mode

给模型：

- `step1`
- gold backend candidates

这更像 integration test，用于检查：

- memory 流
- action loop
- artifact 落盘
- trace 写入

它不是严格泛化评测，但适合早期调系统。

#### 15.14.2 测试时一条 rollout 应该怎么开始

初始 memory 应该只有：

- `task text`
- `task metadata`
- 空的 object sets

随后：

1. controller 先做 `plan_constraints`
2. 然后 `infer_bio_prior`
3. 然后决定是否提 `S2`
4. 再逐轮推进

#### 15.14.3 测试时如何评测 controller 的正确性

不能只看最终 `S5`。

对这个样本，更合理的评测拆成：

1. `T -> Z`
- 是否抽到了 diiron / bidentate / buried pocket / helical bias

2. `Z -> E`
- biological prior 是否合理

3. `S2`
- 是否先提局部 motif，而不是直接跳 final complex
- motif 几何是否接近 gold `step2`

4. `S3`
- pocket 是否围绕 `S2` 扩展

5. `S4`
- scaffold 是否能承载 pocket

6. `Q_seq`
- 是否显式经过 sequence closure

7. `S5`
- 最终 all-atom complex 是否合理

#### 15.14.4 测试时如何判定“一步走偏了”

这个样本很适合做 trajectory-level debugging。

例如：

- 如果 controller 在 `Z` 后直接提 `S5`
  - 说明 action policy 过于短路

- 如果 controller 提了 `S2`，但 verifier 低分后仍继续提 `S3`
  - 说明 observation 没有正确进入 memory

- 如果 controller 永远不进入 `Q_seq`
  - 说明 designability closure 没被学进去

#### 15.14.5 测试时 `traj_pred.json` 应该记录什么

建议最少记录：

- 每步 thought
- 每步 action
- 每步 selected objects
- 每步 verifier reports
- 每步 memory summary
- terminate reason

这样你才能把预测轨迹和 `traj_gold.json` 对齐分析。

### 15.15 `cot_example` 最适合作为哪种早期样本

这条样本最适合做 3 种用途：

1. **schema prototype**
- 先把 `task.json / states / trajectories / verifier` 组织格式定下来

2. **controller SFT prototype**
- 用来生成 step-level SFT 样本

3. **integration test**
- 测试 rollout、artifact、memory、trace 是否跑通

它暂时**不适合**直接充当“大规模泛化训练集”的代表，因为：

- 样本数太少
- object 类型很完整但分布单一
- `Q_seq` 还没有显式 artifact

### 15.16 当前最推荐的具体使用方式

如果今天就要把 `cot_example` 用起来，最推荐这样做：

1. 先把它整理成标准 `task/` 目录
2. 先补一个最小 `q_seq_b0_c0.json`
3. 从 `traj_gold.json` 自动展开出 step-level 样本模板
4. 先用于：
   - schema prototype
   - rollout integration test
   - API LLM controller feasibility test
5. 不要把它当成已经足够支撑 projector / controller 正式训练的数据集
6. 之后再扩到更多真实 enzyme tasks，再决定是否启动训练

---

## 16. 数据组织与 schema

当前推荐的数据单位不是单个 PDB，而是单个 task。

### 16.1 数据集目录布局

```text
dataset_root/
  manifests/
    train.jsonl
    valid.jsonl
    test.jsonl
  tasks/
    task_000001/
      task.json
      text/
        requirement.md
        requirement.json
        cot_gold.md
        cot_exec_gold.json
      states/
        e/
        s2/
        s3/
        s4/
        q_seq/
        s5/
      trajectories/
        traj_gold.json
        traj_branch_01.json
        traj_fail_01.json
      verifier/
        verifier_gold.json
        negatives.json
      artifacts/
        tokens/
        embeddings/
        caches/
```

### 16.2 `task.json`

每个 task 至少应包含：

```json
{
  "task_id": "task_000001",
  "version": "v1",
  "split": "train",
  "goal_text": "...",
  "paths": {...},
  "state_sets": {...},
  "preferred_state_ids": {...},
  "trajectory_files": [...],
  "verifier_files": [...],
  "metadata": {...}
}
```

### 16.3 `requirement.json`

建议包含：

- `goal_text`
- `reaction_type`
- `substrate_or_ts`
- `required_roles`
- `pocket_constraints`
- `length_preferences`
- `forbidden_features`
- `uncertainty_slots`
- `provenance`

### 16.4 `cot_text` 与 `cot_exec`

必须分开存：

1. `cot_text`
- 人类可读 explanation

2. `cot_exec`
- 可执行状态更新

这是因为：

- `cot_text` 适合解释和 SFT
- `cot_exec` 适合动作学习和控制

### 16.5 `StructureObject`

统一 object schema 建议字段：

- `object_id`
- `slot`
- `branch_id`
- `candidate_id`
- `parent_ids`
- `pdb_path`
- `token_path`
- `embedding_path`
- `sequence`
- `scores`
- `failure_tags`
- `metadata`
- `slot_specific`

### 16.6 `TrajectoryStep`

建议字段：

- `step_idx`
- `thought_text`
- `thought_exec`
- `action`
- `observation`
- `memory_snapshot`
- `supervision`

### 16.7 `VerifierReport`

建议字段：

- `verifier_type`
- `target_object_id`
- `scores`
- `uncertainty`
- `failure_tags`
- `summary`
- `label`

### 16.8 最重要的数据原则

1. 样本单位是 task，不是 PDB
2. 中间 object 必须可落盘
3. 正确轨迹和失败轨迹都应保留
4. 同一 slot 允许多个 candidate

---

## 17. 代码架构与目录设计

当前统一建议目录如下：

```text
COT_enzyme_design/
  cot_agent/
    configs/
    schemas/
      task.py
      state.py
      trajectory.py
      verifier.py
    data/
      dataset.py
      collators.py
      loaders.py
      builders/
    memory/
      design_memory.py
      candidate_pool.py
      branch_manager.py
    models/
      policy/
        qwen_controller.py
        action_head.py
        thought_head.py
        state_head.py
        stop_head.py
        object_projector.py
      prior/
        prior_head.py
      structure/
        encoder.py
        proposal_router.py
      sequence/
        qseq_head.py
      verifier/
        verifier_heads.py
    backends/
      prot2chat_adapter.py
      prottex_tokenizer.py
      foundry_rfd3.py
      foundry_mpnn.py
      foundry_rf3.py
    actions/
      base.py
      registry.py
      plan_constraints.py
      infer_bio_prior.py
      propose_structure.py
      select_candidate.py
      verify_structure.py
      design_sequence.py
      refold_check.py
      branch_candidate.py
      rollback.py
      finalize.py
    training/
      losses.py
      sft.py
      verifier_train.py
      self_condition.py
      dpo.py
      rl.py
    inference/
      runner.py
      trace_writer.py
      artifact_store.py
```

### 17.1 各层职责一句话版

- `schemas`
  - 定义所有统一数据结构

- `memory`
  - 管理当前 working memory

- `models/policy`
  - `Qwen` controller 及其 heads

- `models/structure`
  - object encoder 与 proposal router

- `backends`
  - 对接外部结构/序列工具

- `actions`
  - 每个动作一个文件

- `training`
  - controller / verifier / self-conditioning / RL

- `inference`
  - rollout runner 和 artifact 管理

---

## 18. 当前推荐的三阶段路线

这是当前最重要的一节。

重新审视当前风险后，最推荐的落地路线不应该从训练开始。

当前更合理的是一个三阶段路线：

```text
Stage A: feasibility MVP
Stage B: bridge + controller training
Stage C: research extensions
```

其中真正的第一优先级是 Stage A，而不是一上来就做 `Qwen` 的训练。

### 18.1 Stage A：feasibility MVP

第一阶段的目标不是“把训练框架先搭起来”，而是先验证下面这个关键假设：

> **LLM 能否基于真实 object + verifier observation 做有用的下一步酶设计决策？**

Stage A 最少应该包含：

- 一个可直接调用的强 LLM controller
  - 可先用 `Claude / GPT-4.1 / GPT-4o` 这类 API 模型
- 一个真实 proposal backend
  - 第一优先级建议放在 `S2`
- 一个真实 verifier
  - 第一优先级建议是 `V_geo`
- 完整 trace 落盘
  - thought / action / object / verifier report / memory update

这一阶段的目标不是追求端到端最优结果，而是回答：

- controller 会不会利用 verifier observation 改变下一步动作
- grounded object memory 是否真的比纯文本 CoT 更有用
- `E -> S2 -> S3 -> S4 -> Q_seq -> S5` 这套对象分解是否能支撑真实任务

### 18.2 Stage A 的退出条件

只有当下面这些条件至少部分满足时，才应该进入训练阶段：

1. 至少一个真实 backend 能产出可验证的中间对象
2. 至少一个真实 verifier 能输出有区分度的 observation，而不是固定高分
3. API LLM controller 能根据 observation 调整下一步，而不只是固定脚本前进
4. 已经积累到一批真实 rollout
   - 不只包含成功轨迹
   - 也包含 verifier 失败、修正、甚至回退的轨迹

如果这些条件都不满足，那么直接训练 `Qwen` controller 大概率只是在放大伪信号。

### 18.3 Stage B：bridge + controller training

只有在 Stage A 证明任务可做之后，才进入训练。

此时推荐的训练顺序仍然是：

#### Stage B1: projector warmup

冻结 `Qwen`。

只训练：

- `ObjectProjector`
- `ThoughtHead`
- `ActionHead`
- `StateHead`
- `PriorHead`
- 可选轻量 `StopHead`

目标：

- 学会 `object embedding -> Qwen hidden space bridge`

#### Stage B2: controller LoRA SFT

加载 Stage B1 的 projector。

然后：

- 对 `Qwen` 开 LoRA
- 联合训练：
  - `thought`
  - `action`
  - `action args`
  - `structured state`
  - `E` 预测

但这里的训练数据应优先来自真实 rollout，而不是只来自单条手工 gold trace 的扩写。

### 18.4 为什么训练不应是第一步

当前把训练放在第一步，会同时撞上四个未解决的问题：

1. **数据量不足**
- 单个 `cot_example` 更适合做 schema prototype 和 integration test，不适合作为泛化训练数据

2. **`ObjectEncoder` 选型未定**
- `S2/S3/S4/S5` 到底用什么 structure encoder 还没有收敛

3. **failure signal 不足**
- 如果没有真实失败轨迹，controller 很难学会 rollback / branch

4. **verifier 还不是稳定监督源**
- verifier 不真实，训练出来的 policy 也不可信

因此，训练阶段应建立在“可行性已被验证”和“监督信号已真实存在”的前提之上。

### 18.5 Stage B 开始前必须明确的四个问题

在进入任何正式训练前，应先把下面四件事写清楚，而不是默认它们已经解决：

1. **`ObjectEncoder` 具体选型**
- 文本 schema encoder、sequence encoder、structure encoder 分别服务哪些 object

2. **最小可用 verifier 范围**
- 第一版至少做哪些几何/化学规则，哪些先不做

3. **训练数据来源**
- 哪些来自专家 gold trace
- 哪些来自 API LLM + backend + verifier 的真实 rollout

4. **训练目标的边界**
- MVP 要不要真学 rollback
- 还是先只学 `read memory -> choose next action`

### 18.6 verifier 在 MVP 中怎么处理

MVP 不要求一开始就训练很强的神经 verifier。

更建议：

- 先规则 verifier
- 先工具 verifier
- 先轻量 scorer

但这里的“先规则版”必须是**真实可计算**的规则，不应只是占位打分器。

第一优先级建议是：

- `V_geo`
  - 金属配位几何
  - 原子 clash
  - 基本距离/角度约束

### 18.7 Stage C：research extensions

只有在 Stage A 和 Stage B 都跑顺后，才考虑更研究化的增强项：

- learned verifier
- self-conditioning
- branch / rollback imitation
- preference learning
- RL / Pareto optimization

### 18.8 LoRA 建议

当且仅当 Stage B 已经开始时，第一版推荐：

- backbone: `Qwen2.5-7B-Instruct`
- LoRA target modules:
  - `q_proj`
  - `k_proj`
  - `v_proj`
  - `o_proj`
  - `gate_proj`
  - `up_proj`
  - `down_proj`

这是当前最贴近 `BioReason-Pro` 的可落地配置。

---

## 19. 训练：完整研究路线

Stage A 和 Stage B 跑通之后，如果以后往研究版扩展，可以继续加下面这些部分。

### 19.1 Alignment / parser

可做：

- `T -> Z`
- grounded CoT 解释

### 19.2 `PriorHead`

可单独增强：

- `Z -> E`
- uncertainty prediction

### 19.3 proposal 训练

可逐步补：

- `S2/S3` local proposal
- `S4` scaffold proposal
- `S5` all-atom completion

### 19.4 verifier 学习器

可逐步引入：

- `V_prior`
- `V_geo`
- `V_pocket`
- `V_scaffold`
- `V_seq`
- `V_complex`

### 19.5 self-conditioning

这是未来很重要的一步：

- 训练时不只看 gold intermediate states
- 也看 controller / backend 自己生成的中间对象

### 19.6 branch / rollback imitation

未来可以单独训练：

- 什么时候分支
- 什么时候回退
- 什么时候 terminate

### 19.7 preference / RL

最后才考虑：

- DPO
- outcome-based RL
- tool-use RL

这一部分绝不是 MVP 的起点。

---

## 20. 损失设计

### 20.1 当前 MVP 最核心的损失

第一版 controller 训练，最重要的是：

- `L_thought`
- `L_action`
- `L_args`
- `L_state`
- `L_prior`
- `L_stop`

### 20.2 建议形式

```text
L_total
= 1.0 * L_thought
+ 1.0 * L_action
+ 1.0 * L_args
+ 1.0 * L_state
+ 0.5 * L_prior
+ 0.3 * L_stop
```

### 20.3 后续再补的损失

完整研究版可以继续增加：

- `L_align`
- `L_struct`
- `L_verify`
- `L_cycle`
- `L_rank`

但当前不是第一优先级。

---

## 21. 当前代码已经实现到哪里

### 21.1 已经有的部分

当前 repo 里已经有：

- schema
- memory
- action loop
- inference runner
- dataset builder
- gold replay scaffold

### 21.2 还没真正完成的部分

当前还没有真正接好的核心是：

1. API LLM controller baseline 真正跑通
2. 真实 `V_geo` verifier 接入并产出可用 observation
3. 真实 proposal backend，至少先有 `S2`
4. `ObjectEncoder` 的具体选型与评测
5. `object memory tokens -> controller` 真闭环
6. controller SFT 的正式数据与训练脚本

### 21.3 当前系统的真实定位

目前它更准确地说是：

> **一个待验证的 agent scaffold + schema + rollout skeleton**

而不是：

> **已经训练完成的真实 enzyme design agent**

---

## 22. 当前最合理的开发顺序

如果按今天的最新思路排优先级，应该这样做。

### 22.1 第一步：真实 verifier + 真实 backend + API LLM controller baseline

先补最小可用闭环：

- API LLM controller
- 至少一个真实 `S2` backend
- 至少一个真实 `V_geo` verifier

这是因为：

> 当前最大的缺口不是训练脚本，而是还没有证明确实存在可学习的真实决策闭环。

### 22.2 第二步：积累真实 rollout 数据

做：

- 成功轨迹
- verifier 失败轨迹
- 修正轨迹
- 如果可能，再补 branch / rollback 轨迹

### 22.3 第三步：`ObjectEncoder` / bridge 原型

此时再做：

- `ObjectEncoder`
- `ObjectProjector`
- placeholder token replacement

目标是确认 object memory 能稳定接入 controller，而不是先追求 full training。

### 22.4 第四步：controller SFT

只有在前面三步成立后，才做：

- Stage B1 projector warmup
- Stage B2 Qwen LoRA SFT

### 22.5 第五步：`Q_seq`

让 scaffold 真进入 designability closure。

### 22.6 第六步：再考虑 self-conditioning 和 RL

这才是后续增强项。

---

## 23. 最终结论

当前 `COT_enzyme_design` 的最新统一结论可以压缩成下面 8 句话：

1. 这不是黑盒 `text -> pdb` 项目。
2. 这是一套 controller-centered agent system。
3. 长期学习核心可以是 `Qwen` controller，但第一阶段不应直接从训练开始。
4. 中间状态必须是显式 object，而不是隐变量。
5. `E / S2 / S3 / S4 / Q_seq / S5` 是 canonical object types，不是固定剧本步骤。
6. `cot_example` 证明了 grounded CoT 应该绑定结构对象，但它更适合做 schema / integration test，而不是泛化训练集。
7. controller 最实用的接法仍然是 `object encoder + projector + placeholder token replacement`，但前提是先确认 `ObjectEncoder` 和真实 rollout 数据。
8. 当前最合理的路线应该是：

```text
Stage A: API LLM controller + real backend + real verifier
Stage B: projector warmup -> Qwen LoRA controller SFT
Stage C: self-conditioning / branch-rollback imitation / RL
```

如果只记一句最核心的话，那就是：

> **先把蛋白设计问题拆成一组显式中间对象，并先证明强 LLM + 真实 backend + 真实 verifier 能围绕这些对象做有效决策；只有这一步成立后，才值得训练 `Qwen` controller。**
