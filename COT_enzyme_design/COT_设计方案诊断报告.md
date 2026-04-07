# COT_enzyme_design 方案诊断报告

**分析日期**: 2026-04-06  
**分析对象**: `/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/`

---

## 总结（一句话）

> **设计文档极其精密，但实际代码几乎全部是 stub/占位符——系统能"运行"，但没有任何真实计算在发生。**

---

## 一、系统现状的真实图景

### 1.1 文档 vs 代码的反差

| 层面 | 文档声称 | 代码实际情况 |
|------|---------|-------------|
| Qwen controller | "学习核心是 Qwen controller" | `backbone.py` 是一个**硬编码的 if-else 状态机**，根本没有 LLM |
| 结构生成 backend | "RFD3/MPNN 已接入" | `foundry_rfd3.py` 直接 `raise NotImplementedError` |
| Verifier | "verifier 是系统核心" | `verify_structure.py` 返回**写死的假分数**（0.89, 0.92...） |
| SFT 训练 | 两阶段训练流水线 | `SFTTrainer.step()` 直接 `return {"loss": 0.0}` |
| Verifier 训练 | 神经 verifier | `VerifierTrainer.step()` 同样 `return {"loss": 0.0}` |
| ObjectEncoder | "object encoder + projector + placeholder token replacement" | `StructureEncoder.encode()` 返回**空 token 列表** |

### 1.2 已经运行的 `runs/` 是什么

```
run_20260402_095735/trace/cot.md
Step 1: plan_constraints
Step 2: propose_structure (S2)
Step 3: verify_structure (S2)
...
Step 10: verify_structure (S5)
```

这条 trace 看起来像真实运行，实际上：

- `propose_structure` → 调用 `GoldStateBackend` → 从 task.json 里读 gold PDB，原样返回
- `verify_structure` → 返回写死的 0.89/0.92 分数
- `DesignAgent.plan_next()` → 按 if-else 链一步步往下走

**整个"推理"过程是：读 gold 答案 → 假验证 → 写 trace。没有任何真实计算。**

---

## 二、逐层诊断

### 2.1 DesignAgent（最核心的问题）

```python
# cot_agent/models/policy/backbone.py
class DesignAgent:
    def plan_next(self, task_spec, memory):
        if not memory.z_constraints:
            return AgentStepOutput(action_spec={"name": "plan_constraints"})
        if not memory.has_slot("E"):
            return AgentStepOutput(action_spec={"name": "infer_bio_prior"})
        if not memory.has_selected_object("E"):
            return AgentStepOutput(action_spec={"name": "select_candidate", "target_slot": "E"})
        # ... 一路 if-else 到 S5
```

**问题**：这是一个确定性规则链，不是 LLM。它的决策能力是零——永远按同样的顺序做同样的事，不会根据 verifier 结果回退，不会在失败时调整策略。

这意味着整个系统设计的核心价值主张——"LLM做策略决策、根据失败诊断原因"——**当前完全不存在**。

### 2.2 VerifyStructureAction（假反馈）

```python
# 硬编码的假分数
_DEFAULT_SCORES = {"E": 0.89, "S2": 0.92, "S3": 0.88, "S4": 0.81, "Q_seq": 0.84, "S5": 0.9}

def run(self, ...):
    score = _DEFAULT_SCORES.get(slot, 0.75)
    report = VerifierReport(scores={"overall": score}, ...)
    memory.add_report(report)
```

**问题**：Verifier 永远不会失败，永远不会触发回退，永远不会给 controller 任何有意义的信号。这意味着整个闭环反馈机制是幻觉。

### 2.3 所有 Backend（全是 stub）

```python
# foundry_rfd3.py
class FoundryRFD3Backend:
    def propose(self, context):
        raise NotImplementedError("RFD3 integration is not wired into the scaffold yet.")
```

```python
# gold_state_backend.py（唯一"能用"的 backend）
class GoldStateBackend:
    def propose_states(self, task_spec, slot, memory=None):
        return task_spec.load_state_candidates(slot)  # 读 gold 文件，原样返回
```

**问题**：唯一能跑通 pipeline 的 backend 只是读取预先准备好的 gold 答案，完全没有生成能力。

### 2.4 训练模块（全部空洞）

| 文件 | 内容 |
|------|------|
| `training/sft.py` | `return {"loss": 0.0}` |
| `training/verifier_train.py` | `return {"loss": 0.0}` |
| `training/prior_train.py` | 基本是空的 |
| `training/self_condition.py` | 占位符 |
| `models/structure/encoder.py` | 返回空 token |
| `models/policy/backbone.py` | 没有 Qwen，只有 if-else |

**整个 `models/` 和 `training/` 目录下没有任何真实的 ML 代码。**

### 2.5 真正写实的部分

这些部分设计是合理且真实可用的：

| 模块 | 质量 | 说明 |
|------|------|------|
| `memory/design_memory.py` | ✅ 真实 | 状态管理、候选池、branch 管理，逻辑清晰 |
| `schemas/` 四个文件 | ✅ 真实 | task/state/trajectory/verifier 数据结构定义好 |
| `inference/runner.py` | ✅ 真实 | 推理循环骨架是对的 |
| `inference/artifact_store.py` | ✅ 真实 | 文件落盘逻辑合理 |
| `inference/trace_writer.py` | ✅ 真实 | trace 写入逻辑正常 |
| `actions/` 大部分 | ⚠️ 骨架可用 | action 接口正确，但内部计算都是假的 |
| `datasets/cot_example_v*` | ✅ 数据结构合理 | 至少有 schema 示范 |

---

## 三、设计方案本身的合理性评估

### 3.1 概念层面：方向是对的

下面这些核心思路是有充分根据的：

**✅ E→S2→S3→S4→Q_seq→S5 的分步设计流程**
- 符合酶设计的生物学逻辑：先催化中心→再口袋→再骨架→再序列闭环
- 每步可验证是正确策略，避免黑盒一步生成导致无法诊断的失败

**✅ LLM 作为 controller 而不是结构生成器**
- Qwen 不应该生成原子坐标，这是正确的角色划分
- LLM 适合做"下一步做什么、失败时调整什么"的决策

**✅ Grounded CoT——将推理步骤绑定到真实 PDB 对象**
- 纯文字 CoT 在结构任务里几乎没有意义
- 需要中间结构对象才能让后续步骤真正"看到"前步结果

**✅ BioReason-Pro 风格的 object token 接入方式**
- placeholder token replacement 是 multimodal LLM 接入的成熟工程路线
- 比把 PDB 文本直接塞给 LLM 合理得多

### 3.2 方案层面：存在几个合理性问题

**⚠️ 问题一：训练数据来源根本没有解决**

文档写着"手工构造 10-50 条轨迹"，但：
- 手工标注一条酶设计轨迹需要领域专家 + 大量实验数据
- 10 条根本训不出有泛化能力的 controller
- `cot_example` 只有 1 个任务（MIOX 双铁酶），无法代表分布

实际上，**训练数据的来源是整个方案里最薄弱的环节，但文档里几乎没有认真讨论这个问题**。

**⚠️ 问题二：Verifier 的实现难度被严重低估**

文档说"第一版用规则 verifier"，但真实的规则 verifier 需要：
- 金属配位几何的精确算法（不只是键长范围检查）
- 底物姿态的物理一致性检查
- pocket 极性分布的计算方法

这些每一个都是独立的工程任务，绝非"先规则版"三个字可以跳过的。

**⚠️ 问题三：ObjectProjector 的训练需要大量中间对象对**

BioReason-Pro 风格的 projector warmup 要求：
- 大量 `(text description, structure object)` 对
- 明确的对齐监督信号

当前系统只有 1 个 task，根本不够。而且即使有更多 task，gold intermediate objects 从哪来？这又回到了训练数据问题。

**⚠️ 问题四：Pipeline 和 Agent 的定位模糊**

文档强调"不是 pipeline 拼接"，但：
- 如果 controller 不会回退（当前实现就不会），它和 pipeline 有什么区别？
- 真正的 agentic 行为需要 controller 在失败时能够做不同决策，而这要求 verifier 真实有效

在 verifier 是假的情况下，这个"agent"只是一个结构更复杂的 pipeline。

### 3.3 实施顺序的问题

当前文档推荐的 Phase 1 MVP 是：

```
完善 InferenceRunner → 训练第一版 Qwen policy → 测试端到端
```

但实际上：
- InferenceRunner 骨架已经有了，问题不在这里
- 在没有真实 backend 和真实 verifier 的情况下，训练 Qwen policy 得到什么？
- 用 gold replay 跑通的 trace 去训练 controller，只会学到"按固定顺序执行动作"

**更合理的顺序应该是**：

```
1. 先实现至少一个真实 backend（哪怕是 S2 的局部几何生成）
2. 先实现至少一个真实 verifier（哪怕是键长/clash 的规则检查）
3. 先跑通一个真实的失败→诊断→调整循环
4. 然后才有意义去用 LLM 替代 if-else controller
5. 然后才有意义去做训练
```

---

## 四、文档堆积问题

目前 COT_enzyme_design 下有以下文档：

| 文件 | 行数 | 内容 |
|------|------|------|
| `COT_enzyme_design_system_design.md` | 2185 行 | 超详细系统设计 |
| `FINAL_DESIGN_PLAN.md` | 很长 | "最终"设计方案 |
| `PROJECT_OVERVIEW.md` | 260 行 | 概览 |
| `BioReason-Pro_BEGINNER_COMPLETE_CN.md` | 很长 | 外部论文解读 |
| `Prot2Chat_BEGINNER_COMPLETE_CN.md` | 很长 | 外部论文解读 |
| `ProtTeX_BEGINNER_COMPLETE_CN.md` | 很长 | 外部论文解读 |
| `SUMMARY.md` | 存在 | 另一个总结 |
| `README_CLEANUP.md` | 存在 | 文档整理说明 |

**问题**：几份文档描述的是同一个系统，内容大量重叠。文档数量远超代码量，而且文档里描述的系统和实际代码差距巨大。

**写文档的时间 >> 写代码的时间**，这是一个警示信号。

---

## 五、当前系统的准确定位

当前 COT_enzyme_design 是：

> **一个设计良好的 agent scaffold + schema + rollout skeleton，配合 gold state 回放和假 verifier，可以跑出形式上完整的 trace，但没有任何真实的酶设计计算在发生。**

它不是：
- ❌ 一个能设计酶的系统
- ❌ 一个有任何 ML 训练的系统  
- ❌ 一个有闭环反馈的 agent

它是：
- ✅ 一个合理的代码骨架
- ✅ 一个合理的数据 schema
- ✅ 一个合理的推理循环结构
- ✅ 一个可以在上面继续开发的起点

---

## 六、建议：什么是最合理的下一步

### 优先级 1（必须做，否则一切都是假的）

**实现一个真实的几何 verifier（V_geo）**

```python
# 目标：检查 S2 PDB 文件里的金属配位几何
# 输入：step2.pdb
# 检查：Fe-O 键长范围，配位数，clash score
# 输出：pass/fail + 具体失败原因
```

为什么这个最优先：只有有了真实 verifier，闭环才有意义，controller 才有学习信号。

**实现一个基于 RFdiffusion 或局部几何搜索的 S2 backend（哪怕很简单）**

不需要从头训练，可以用现有工具（RFdiffusion、ProteinMPNN）生成真实的局部催化阵列候选，即使成功率很低。

### 优先级 2（有了真实 backend+verifier 之后）

**用真实 LLM（Qwen 或 GPT-4o）替换 if-else DesignAgent**

先用 API 调用（不训练），看 LLM 是否真的能：
- 根据 verifier failure 决定回退
- 给出合理的失败诊断

如果 API 调用的 LLM 都不能做到，训练 LoRA 也不会有用。

### 优先级 3（验证 LLM controller 有效之后）

**收集真实轨迹数据**

不是手工标注，而是：
- 用 API LLM + 真实 backend + 真实 verifier 跑成功的轨迹
- 收集失败轨迹（verifier 失败时 LLM 的决策）
- 这些才是有价值的训练数据

### 优先级 4（有了足够数据之后）

**训练 ObjectProjector + LoRA controller**

这才是文档里描述的 Stage 1 + Stage 2 训练。

---

## 七、结论

| 维度 | 评估 |
|------|------|
| 概念方向 | ✅ 正确且有创新性 |
| 设计文档 | ✅ 详细，但存在重复和过度超前 |
| 代码实现 | ❌ 几乎全是占位符，核心组件未实现 |
| 当前可运行性 | ⚠️ 能跑，但只是在读 gold 答案 |
| 实施优先级 | ❌ 倒置——应先做 backend+verifier，而不是先写训练代码框架 |
| 训练数据 | ❌ 严重不足，来源问题未解决 |

**最核心的结论**：

这个方案的设计蓝图是合理的，不是无效的堆积。但当前实施进度和文档所描述的状态差距极大，存在"文档驱动的幻觉"——看上去系统很完整，实际上核心的 LLM controller、真实 verifier、真实 backend 全部缺失。

**解决办法不是重写设计，而是停止写文档，开始做最小可运行的真实组件**：一个能检查真实 PDB 的 verifier，一个能生成真实候选的 backend。有了这两个，整个系统才从"演示 scaffold"变成"真实 agent"。
