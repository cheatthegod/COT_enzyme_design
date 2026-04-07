# COT Enzyme Design - 文档整理说明

## 已完成的整理

### ✅ 新建核心文档
- **FINAL_DESIGN_PLAN.md** - 最终统一的设计方案，整合了所有合理思路

### 📁 保留的核心文档

**设计文档**：
- `FINAL_DESIGN_PLAN.md` - 总体设计方案（新建）
- `COT_enzyme_design_system_design.md` - 系统设计细节（参考）
- `COT_agent_data_and_trace_schema.md` - 数据格式定义

**样例数据**：
- `cot_example/cot_example.md` + PDB文件 - 标准设计轨迹样例

**架构文档**：
- `COT_agent_code_architecture_plan.md` - 代码架构
- `COT_agent_current_model_and_training_spec.md` - 模型训练规格
- `COT_agent_model_training_plan.md` - 训练计划

**学习参考**（可选保留）：
- `BioReason-Pro_BEGINNER_COMPLETE_CN.md` - 学习BioReason-Pro的token替换机制
- `Prot2Chat_BEGINNER_COMPLETE_CN.md` - 了解Prot2Chat工具
- `ProtTeX_BEGINNER_COMPLETE_CN.md` - 了解ProtTeX工具
- `COT_agent_from_zero_BEGINNER_COMPLETE_CN.md` - 系统入门指南

### 🗑️ 建议删除的文档

**原因：只是工具解读，不是设计方案**
- `Prot2Chat_detailed_interpretation.md` - 已被 *_BEGINNER_COMPLETE_CN.md 替代
- `ProtTeX_detailed_interpretation.md` - 已被 *_BEGINNER_COMPLETE_CN.md 替代

**原因：设计思路已整合到 FINAL_DESIGN_PLAN.md**
- `AGENTIC_ENZYME_DESIGN_PROPOSAL.md` - 思路很好但太复杂，核心内容已提取

---

## 文档层次结构

```
COT_enzyme_design/
│
├── FINAL_DESIGN_PLAN.md          ⭐ 从这里开始
│   └─ 最终统一方案，可落地的实施计划
│
├── 核心设计文档/
│   ├── COT_enzyme_design_system_design.md
│   ├── COT_agent_data_and_trace_schema.md
│   ├── COT_agent_code_architecture_plan.md
│   └── COT_agent_model_training_plan.md
│
├── 样例数据/
│   └── cot_example/
│       ├── cot_example.md
│       └── step*.pdb
│
├── 学习材料/（可选）
│   ├── BioReason-Pro_BEGINNER_COMPLETE_CN.md
│   ├── Prot2Chat_BEGINNER_COMPLETE_CN.md
│   ├── ProtTeX_BEGINNER_COMPLETE_CN.md
│   └── COT_agent_from_zero_BEGINNER_COMPLETE_CN.md
│
└── 代码实现/
    └── cot_agent/
        ├── inference/runner.py        ✅ 已实现
        ├── memory/design_memory.py    ✅ 已实现
        ├── actions/                   ⚠️ 需完善
        ├── models/policy/             ❌ 待实现
        └── verifiers/                 ❌ 待实现
```

---

## 下一步行动建议

### 立即执行
1. 阅读 `FINAL_DESIGN_PLAN.md` 了解统一方案
2. 删除冗余文档（见下方命令）
3. 开始实现 MVP（见 Phase 1 路线图）

### 删除命令（可选）
```bash
cd /home/ubuntu/cqr_files/protein_design/COT_enzyme_design
rm Prot2Chat_detailed_interpretation.md
rm ProtTeX_detailed_interpretation.md
# AGENTIC_ENZYME_DESIGN_PROPOSAL.md 可以移到 archive/ 文件夹保留
mkdir -p archive
mv AGENTIC_ENZYME_DESIGN_PROPOSAL.md archive/
```

---

## 关键决策总结

### ✅ 采用的设计方向
- **Agentic方案**：LLM做策略 + 工具做计算
- **显式中间状态**：S2/S3/S4/Q_seq/S5
- **闭环反馈**：验证 + 失败诊断 + 约束更新
- **渐进实施**：从MVP开始，逐步扩展

### ❌ 放弃的设计方向
- Pipeline拼接（Prot2Chat→ProtTeX→RFD3）：接口不一致，无法验证
- 纯黑盒text-to-pdb：无法保证物理约束
- 一次性实现完整Agentic系统：太复杂，先做MVP

### ⚠️ 暂缓的功能
- GRPO强化学习（Phase 2）
- Pareto前沿优化（Phase 3）
- QM/MM验证（Phase 3）
- 多候选并行搜索（Phase 2）

---

## 最重要的一句话

**从 FINAL_DESIGN_PLAN.md 的 Phase 1 MVP 开始，先验证核心思路可行，再逐步扩展功能。**
