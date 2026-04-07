# COT Enzyme Design - 项目概览

**最后更新**: 2026-04-06  
**状态**: 设计方案已确定，进入实施阶段

---

## 🎯 项目目标

设计一个**基于Agentic推理的酶设计系统**，能够：
- 从文本描述的催化需求出发
- 通过多步推理逐步生成酶结构
- 在每一步验证物理和化学约束
- 在失败时诊断原因并调整策略
- 最终输出可实验验证的酶设计

---

## 📖 快速开始

### 1. 阅读核心文档（按顺序）

```
1️⃣ FINAL_DESIGN_PLAN.md          ← 从这里开始！
   └─ 完整的设计方案、架构、实施路线图

2️⃣ cot_example/cot_example.md    ← 理解任务本质
   └─ 一个完整的酶设计样例（MIOX双铁酶）

3️⃣ COT_agent_from_zero_BEGINNER_COMPLETE_CN.md  ← 深入理解
   └─ 系统设计的完整解读
```

### 2. 理解核心概念

**什么是Agentic设计？**
```
传统方法：文本 → 黑盒模型 → 最终结构 ❌
Agentic方法：文本 → LLM决策 → 调用工具 → 验证 → LLM再决策 → ... ✅
```

**为什么需要中间状态？**
- S2 (催化motif) - 确保配位几何正确
- S3 (pocket) - 确保底物识别环境合理
- S4 (backbone) - 确保结构可折叠
- Q_seq (序列验证) - 确保设计可实现
- S5 (全原子复合物) - 最终验证

**LLM的角色是什么？**
- ✅ 决策：下一步做什么、如何调整参数
- ✅ 诊断：分析失败原因
- ❌ 不做计算：不计算键长、能量、坐标

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────┐
│         Qwen Policy Model                │  ← LLM大脑
│  (读取任务+记忆 → 输出action决策)         │
└──────────────┬──────────────────────────┘
               ↓
┌──────────────────────────────────────────┐
│       InferenceRunner                     │  ← 推理循环
│  - 执行action                             │
│  - 调用verifier                           │
│  - 更新memory                             │
└──────────────┬───────────────────────────┘
               ↓
┌──────────────────────────────────────────┐
│       Backends (计算工具)                 │  ← 实际计算
│  - RFdiffusion3: 生成结构                │
│  - ProteinMPNN: 序列设计                 │
│  - Rosetta: 能量验证                     │
│  - AutoDock: 底物对接                    │
└──────────────────────────────────────────┘
```

---

## 📂 目录结构

```
COT_enzyme_design/
│
├── 📄 FINAL_DESIGN_PLAN.md              ⭐ 核心设计文档
├── 📄 README_CLEANUP.md                 📋 文档整理说明
├── 📄 PROJECT_OVERVIEW.md               📖 本文档
│
├── 📁 cot_example/                      🧪 标准样例
│   ├── cot_example.md                   - 设计轨迹描述
│   ├── step2.pdb                        - S2 催化motif
│   ├── step3.pdb                        - S3 pocket
│   ├── step4.pdb                        - S4 backbone
│   └── step5.pdb                        - S5 全原子复合物
│
├── 📁 cot_agent/                        💻 代码实现
│   ├── inference/
│   │   ├── runner.py                    ✅ 推理循环（已实现）
│   │   ├── artifact_store.py            ✅ 结果存储
│   │   └── trace_writer.py              ✅ 轨迹记录
│   ├── memory/
│   │   └── design_memory.py             ✅ 记忆管理（已实现）
│   ├── actions/                         ⚠️ 需完善
│   │   ├── propose_structure.py
│   │   ├── verify_structure.py
│   │   └── ...
│   ├── models/
│   │   └── policy/                      ❌ 待实现（Qwen模型）
│   ├── backends/                        ⚠️ 部分实现
│   │   ├── foundry_rfd3.py
│   │   ├── foundry_mpnn.py
│   │   └── ...
│   └── verifiers/                       ❌ 待实现
│
├── 📁 archive/                          🗄️ 已归档文档
│   ├── AGENTIC_ENZYME_DESIGN_PROPOSAL.md
│   ├── Prot2Chat_detailed_interpretation.md
│   └── ProtTeX_detailed_interpretation.md
│
└── 📁 学习材料/
    ├── BioReason-Pro_BEGINNER_COMPLETE_CN.md
    ├── Prot2Chat_BEGINNER_COMPLETE_CN.md
    ├── ProtTeX_BEGINNER_COMPLETE_CN.md
    └── COT_agent_from_zero_BEGINNER_COMPLETE_CN.md
```

---

## 🚀 实施路线图

### Phase 1: MVP (2-4周) - 当前阶段

**目标**: 验证核心思路可行

- [ ] 完善 `InferenceRunner` 的验证逻辑
- [ ] 实现基础验证器（几何检查：键长、clash）
- [ ] 手工构造 10 条训练轨迹
- [ ] 训练第一版 Qwen policy（SFT only）
- [ ] 在 `cot_example` 上测试端到端流程

**成功标准**: 能够从文本生成S2→S3→S4→S5，通过基础验证

### Phase 2: 扩展 (4-8周)

- [ ] 增加训练数据到 50-100 条
- [ ] 集成 Rosetta 能量验证
- [ ] 实现 Rollback 和多候选机制
- [ ] 支持动态流程（LLM决定跳过/回退）

### Phase 3: 优化 (8-12周)

- [ ] 实现 GRPO 强化学习
- [ ] 集成 AutoDock 对接验证
- [ ] 实现 Pareto 前沿优化
- [ ] 在真实酶设计任务上评估

---

## 🔑 关键设计决策

### ✅ 采用的方案

| 决策 | 理由 |
|------|------|
| Agentic架构 | 需要闭环反馈和失败诊断 |
| 显式中间状态 | 每步可验证，便于调试 |
| LLM做策略 | 处理复杂决策和失败分析 |
| 工具做计算 | 保证物理约束的准确性 |
| 渐进实施 | 从MVP开始，降低风险 |

### ❌ 放弃的方案

| 方案 | 问题 |
|------|------|
| Pipeline拼接 | 接口不一致，无法验证 |
| 端到端黑盒 | 无法保证物理约束 |
| 纯规则系统 | 无法处理失败情况 |

---

## 📊 当前实现状态

| 组件 | 状态 | 说明 |
|------|------|------|
| InferenceRunner | ✅ 已实现 | 主推理循环 |
| DesignMemory | ✅ 已实现 | 状态管理 |
| ActionRegistry | ✅ 已实现 | 动作注册 |
| Backends | ⚠️ 部分实现 | RFD3/MPNN已接入 |
| Qwen Policy | ❌ 待实现 | 核心LLM模型 |
| Verifiers | ❌ 待实现 | 验证器系统 |
| Training Pipeline | ❌ 待实现 | 训练流程 |

---

## 🤔 常见问题

**Q: 这个项目和AlphaFold有什么区别？**  
A: AlphaFold是结构预测（序列→结构），我们是逆向设计（功能→序列+结构）。我们会用AlphaFold作为验证工具。

**Q: 为什么不直接用一个大模型端到端生成？**  
A: 酶设计需要满足严格的物理约束（配位几何、能量、可折叠性），单步生成无法保证。分步生成+验证更可靠。

**Q: 训练数据从哪来？**  
A: 初期手工构造（基于文献案例），后期可以用Rosetta等工具生成伪标签。

**Q: 需要多少计算资源？**  
A: MVP阶段：1张A100即可训练Qwen policy。推理需要调用RFdiffusion3（需GPU）。

**Q: 多久能看到结果？**  
A: MVP预计2-4周，能生成基本可用的酶设计。完整系统需要3-6个月。

---

## 📚 推荐阅读顺序

### 新手入门
1. 本文档 (PROJECT_OVERVIEW.md)
2. FINAL_DESIGN_PLAN.md 的第0-3节
3. cot_example/cot_example.md
4. COT_agent_from_zero_BEGINNER_COMPLETE_CN.md

### 深入理解
1. FINAL_DESIGN_PLAN.md 完整版
2. COT_agent_data_and_trace_schema.md
3. BioReason-Pro_BEGINNER_COMPLETE_CN.md（学习token替换机制）
4. 代码：cot_agent/inference/runner.py

### 实现开发
1. COT_agent_code_architecture_plan.md
2. COT_agent_model_training_plan.md
3. 代码：cot_agent/ 各模块

---

## 🎯 下一步行动

### 立即执行
1. ✅ 阅读 FINAL_DESIGN_PLAN.md
2. ⏭️ 开始实现 Phase 1 MVP
3. ⏭️ 构造第一条训练轨迹

### 本周目标
- 完善验证器基础框架
- 手工构造 3-5 条训练样例
- 搭建 Qwen policy 模型架构

---

## 📞 联系与反馈

如有问题或建议，请查看：
- 设计文档：FINAL_DESIGN_PLAN.md
- 代码实现：cot_agent/
- 样例数据：cot_example/

**记住最重要的一句话**：  
**从 MVP 开始，先验证核心思路，再逐步扩展功能。不要试图一次做完所有事情。**
