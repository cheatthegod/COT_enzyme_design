# COT Enzyme Design - 最终设计方案

**版本**: v2.0  
**日期**: 2026-04-06  
**状态**: 可落地的实施方案

---

## 0. 核心理念

这是一个**Agentic酶设计系统**，不是简单的模型拼接：

```
文本任务 → Qwen决策 → 调用工具生成结构 → 验证 → 更新记忆 → Qwen再决策 → ...
```

**三个关键原则**：
1. **LLM做策略，工具做计算** - Qwen决定做什么，RFdiffusion/Rosetta执行计算
2. **显式中间状态** - S2/S3/S4/Q_seq/S5都是可验证的PDB+JSON
3. **闭环反馈** - 失败时诊断原因，更新约束，重新尝试

---

## 1. 系统架构

### 1.1 总体流程

```
┌─────────────────────────────────────────────────────────┐
│                    Task Specification                    │
│  "设计一个能催化myo-inositol氧化的双铁酶"                 │
└────────────────────┬────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────┐
│                  Qwen Policy Model                       │
│  输入: task + memory (历史状态、失败记录)                 │
│  输出: {action: "ProposeMotif", params: {...}}          │
└────────────────────┬────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────┐
│                 InferenceRunner                          │
│  1. 执行action (调用backend生成结构)                     │
│  2. 运行verifier (检查几何、能量)                        │
│  3. 更新memory (保存结果或失败诊断)                      │
│  4. 判断是否终止                                         │
└────────────────────┬────────────────────────────────────┘
                     ↓
                 重复直到成功或达到最大步数
```

### 1.2 核心组件

**DesignMemory** (已实现)
```python
{
    "task_id": "miox_design_001",
    "current_state": "S3",  # 当前在哪个阶段
    "objects": {
        "S2_v1": {
            "pdb_path": "...",
            "metrics": {"motif_rmsd": 0.8, "clash_score": 2},
            "status": "verified"
        },
        "S3_v1": {
            "pdb_path": "...",
            "metrics": {"pocket_volume": 450, "polar_ratio": 0.6},
            "status": "failed",
            "failure_reason": "pocket too hydrophobic"
        }
    },
    "constraint_history": [...],
    "trajectory": [...]
}
```

**ActionRegistry** (已实现)
- `PlanConstraints`: 从文本提取theozyme约束
- `ProposeMotif`: 生成S2催化motif
- `ProposePocket`: 扩展到S3 pocket
- `ProposeScaffold`: 生成S4 backbone
- `DesignSequence`: S4→序列→refold (Q_seq闭环)
- `RefineComplex`: 生成S5全原子复合物
- `VerifyStructure`: 运行验证器
- `Rollback`: 回退到上一个状态

**Backends** (已部分实现)
- `RFdiffusion3Backend`: 生成backbone/motif scaffolding
- `ProteinMPNNBackend`: 序列设计
- `ESMFoldBackend`: 结构预测（验证designability）
- `RosettaBackend`: 能量计算、clash检测
- `AutoDockBackend`: 底物对接

---

## 2. 中间状态定义

| 状态 | 语义 | 必须满足的约束 | 验证方法 |
|------|------|---------------|---------|
| **S2** | 催化motif (3-8个残基 + 金属 + 底物) | 配位几何正确、键长合理 | 键长检查、配位数检查 |
| **S3** | pocket环境 (15-25个残基) | 包含S2、极性分布合理、无严重clash | pocket体积、极性比例、clash score |
| **S4** | backbone scaffold (100-300残基) | 能支撑S2/S3、结构稳定 | motif RMSD、pLDDT、Rosetta能量 |
| **Q_seq** | 序列设计+refold验证 | 序列可折叠、motif保持 | TM-score、motif RMSD |
| **S5** | 全原子复合物 | 侧链无clash、底物结合合理 | 总能量、对接评分 |

**关键**：不是必须按S2→S3→S4→Q_seq→S5顺序执行，Qwen可以决定：
- 跳过某些步骤（如直接S2→S4）
- 回退重新生成（S3失败→回到S2修改约束）
- 并行生成多个候选

---

## 3. Qwen Policy Model

### 3.1 输入格式

```python
# 多模态输入
messages = [
    {
        "role": "system",
        "content": "你是一个酶设计agent。你的任务是通过调用工具逐步设计酶结构。"
    },
    {
        "role": "user",
        "content": [
            {"type": "text", "text": task_spec.description},
            {"type": "protein_structure", "pdb_path": "S2_v1.pdb"},  # 当前状态
            {"type": "design_memory", "data": memory.snapshot()}
        ]
    }
]
```

### 3.2 输出格式

```json
{
    "thought_text": "S2的配位几何已验证通过，现在需要扩展pocket环境。根据底物大小，pocket应该包含15-20个残基，极性比例约0.6。",
    "thought_exec": {
        "current_state": "S2",
        "next_action": "ProposePocket",
        "reasoning": "motif已稳定，需要构建识别环境"
    },
    "action": {
        "name": "ProposePocket",
        "params": {
            "motif_object_id": "S2_v1",
            "target_residue_count": 18,
            "polar_ratio_target": 0.6,
            "backend": "rfd3"
        }
    }
}
```

### 3.3 模型架构（借鉴BioReason-Pro）

```
Qwen3-4B (冻结)
    ↑
    ├─ Protein Projector (可训练)
    │   ← ESM3 encoder (冻结)
    │       ← PDB文件
    │
    └─ Memory Projector (可训练)
        ← 结构化JSON (design_memory)
```

**关键技术**：Token替换机制
- 在prompt中插入特殊token `<protein_structure>`
- 用ESM3编码的蛋白质embedding替换这个token
- Qwen可以"看到"结构信息

---

## 4. 训练策略

### 4.1 数据来源

**监督数据**：
- `cot_example` 这样的完整设计轨迹
- 每个step都有：文本描述 + 中间PDB + 下一步action
- 需要构造约100-500条这样的轨迹

**数据格式**：
```json
{
    "task_id": "miox_design",
    "trajectory": [
        {
            "step": 1,
            "state": "initial",
            "thought": "需要先提取催化约束...",
            "action": {"name": "PlanConstraints", "params": {...}},
            "observation": {"constraints": [...]}
        },
        {
            "step": 2,
            "state": "constraints_ready",
            "structures": ["S2_v1.pdb"],
            "thought": "基于双铁配位约束生成motif...",
            "action": {"name": "ProposeMotif", "params": {...}},
            "observation": {"object_id": "S2_v1", "metrics": {...}}
        },
        ...
    ]
}
```

### 4.2 两阶段训练

**Phase 1: 监督微调 (SFT)**
- 冻结Qwen主干
- 只训练 Protein Projector + Memory Projector + LoRA adapter
- 目标：学会根据当前状态选择正确的action
- 损失函数：action序列的交叉熵

**Phase 2: 强化学习 (可选)**
- 用GRPO优化action选择
- 奖励函数：最终S5的综合评分（能量 + 对接分数 + designability）
- 这一步可以先跳过，SFT模型已经够用

### 4.3 第一版MVP训练

**最小可行方案**：
1. 手工构造10-20条高质量轨迹（基于cot_example）
2. 只训练SFT模型
3. 验证器用简单规则（不需要Rosetta）
4. 先支持S2→S3→S4的固定流程

---

## 5. 验证器设计

### 5.1 分层验证

**Level 1: 几何验证**（快速、必须通过）
- 键长检查：金属配位键 2.0-2.5Å
- Clash检测：任意原子对距离 > 2.0Å
- 配位数检查：Fe应该是4-6配位

**Level 2: 能量验证**（中速、用于排序）
- Rosetta能量：total_score < 阈值
- pLDDT：平均 > 70
- pocket体积：合理范围

**Level 3: 功能验证**（慢速、最终筛选）
- AutoDock对接：binding affinity < -6 kcal/mol
- QM/MM计算：活化能（可选，太慢）

### 5.2 失败诊断

验证器不只返回pass/fail，还要返回**诊断信息**：

```json
{
    "status": "failed",
    "failure_type": "geometry_violation",
    "details": {
        "violated_constraints": [
            {"type": "bond_length", "atoms": ["Fe1", "O_substrate"], "value": 3.2, "expected": "2.0-2.5"}
        ],
        "suggestion": "Fe-O距离过大，需要调整motif约束中的配位几何"
    }
}
```

Qwen读取这个诊断，决定如何修改约束。

---

## 6. 与现有方案的对比

| 维度 | Pipeline拼接 | Staged Design | 本方案 (Agentic) |
|------|-------------|--------------|-----------------|
| 中间状态 | ❌ 隐式 | ✅ 显式 | ✅ 显式 |
| 验证机制 | ❌ 无 | ✅ 有 | ✅ 有+诊断 |
| 反馈闭环 | ❌ 开环 | ⚠️ 部分闭环 | ✅ 完全闭环 |
| 灵活性 | ❌ 固定流程 | ⚠️ 固定阶段 | ✅ 动态决策 |
| 可解释性 | ❌ 黑盒 | ⚠️ 部分可解释 | ✅ 完全可解释 |
| 实现难度 | 低 | 中 | 中高 |

---

## 7. 实施路线图

### Phase 1: MVP (2-4周)
- [ ] 完善InferenceRunner的验证逻辑
- [ ] 实现基础验证器（几何检查）
- [ ] 手工构造10条训练轨迹
- [ ] 训练第一版Qwen policy（SFT only）
- [ ] 在cot_example上测试端到端流程

### Phase 2: 扩展 (4-8周)
- [ ] 增加训练数据到50-100条
- [ ] 集成Rosetta能量验证
- [ ] 实现Rollback和多候选机制
- [ ] 支持动态流程（不固定S2→S3→S4）

### Phase 3: 优化 (8-12周)
- [ ] 实现GRPO强化学习
- [ ] 集成AutoDock对接验证
- [ ] 实现Pareto前沿优化
- [ ] 在真实酶设计任务上评估

---

## 8. 关键文件说明

**保留的核心文档**：
- `FINAL_DESIGN_PLAN.md` (本文档) - 总体设计
- `cot_example/cot_example.md` - 标准样例
- `COT_agent_data_and_trace_schema.md` - 数据格式定义

**代码实现**：
- `cot_agent/inference/runner.py` - 主推理循环 ✅
- `cot_agent/memory/design_memory.py` - 记忆管理 ✅
- `cot_agent/actions/` - 各种action实现 ⚠️ 需完善
- `cot_agent/models/policy/` - Qwen policy模型 ❌ 待实现
- `cot_agent/verifiers/` - 验证器 ❌ 待实现

**可以删除的文档**：
- `*_detailed_interpretation.md` - 只是工具解读
- 重复的 `*_BEGINNER_COMPLETE_CN.md` - 合并到一个学习文档

---

## 9. 常见问题

**Q: 为什么不直接用一个大模型端到端生成？**  
A: 酶设计需要满足多个物理约束（配位几何、能量、designability），单步生成无法保证这些约束同时满足。分步生成+验证更可靠。

**Q: 为什么需要LLM？直接用规则不行吗？**  
A: 规则系统无法处理失败情况。当S3生成失败时，需要LLM分析原因（是pocket太小？极性不对？）并决定如何修改S2的约束。

**Q: 训练数据从哪来？**  
A: 初期手工构造（基于文献中的酶设计案例），后期可以用现有工具（Rosetta enzyme design）生成伪标签。

**Q: 这个方案和AlphaFold有什么区别？**  
A: AlphaFold是结构预测（已知序列→预测结构），我们是逆向设计（已知功能→设计序列和结构）。我们会用AlphaFold作为验证工具。

---

## 10. 总结

这个方案的核心优势：

1. **可落地**：基于现有代码框架，不需要从零开始
2. **可验证**：每步都有明确的验证标准
3. **可解释**：完整的推理轨迹，知道每步为什么这么做
4. **可扩展**：从简单的SFT开始，逐步加入RL、多候选、Pareto优化

最重要的是：**不要试图一次做完所有功能**。先做MVP，验证核心思路可行，再逐步扩展。
