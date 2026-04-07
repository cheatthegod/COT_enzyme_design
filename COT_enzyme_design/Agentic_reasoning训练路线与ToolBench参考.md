# Agentic Reasoning 训练路线说明（结合 ToolBench 参考）

> 这份文档回答三个问题：
>
> 1. **agentic reasoning 具体是怎么训练的？**
> 2. **我搜索到的一条最相关外部数据/benchmark 是什么？**
> 3. **把这条思路映射到 `COT_enzyme_design`，应该怎么训练？**

---

## 1. 先给结论

如果只用一句话概括 agentic reasoning 的训练方式，那就是：

> **不是只训练“最后答案”，而是训练模型在一个多步环境里，基于当前 observation / memory / tool result，做出下一步正确决策。**

这个“下一步正确决策”通常包括：

- 当前该怎么想（reasoning / thought）
- 下一步该调用什么动作或工具（action / tool call）
- 动作参数是什么（args）
- 当前状态怎么写成结构化记录（state update）
- 什么时候停止、回退、分支（stop / rollback / branch）

所以，agentic reasoning 的核心训练单位通常不是“整题一个答案”，而是：

- **trajectory**（轨迹）
- 进一步拆成 **step-level samples**（逐步监督样本）

这和本项目里 `controller` 要做的事情非常接近。

---

## 2. 我搜索后选的一条最相关外部参考数据：ToolBench

如果要找一条和“agentic reasoning / tool-using agent training”最相关、并且足够具体的数据参考，我认为当前最适合拿来类比的是：

## ToolBench

它的价值不在于“蛋白设计内容相似”，而在于：

> **它提供了非常典型的 agent 训练范式：
> instruction -> reasoning -> tool call -> observation -> next reasoning -> final answer**

这和我们这里的：

```text
task
-> thought
-> action
-> backend execution
-> verifier observation
-> next thought/action
-> finalize
```

在训练组织方式上是高度相似的。

### 2.1 ToolBench 是什么

根据 ToolBench / ToolLLM 的公开资料，它是一个面向 **tool-use LLM** 的开放平台与数据集，用来训练和评测大模型使用真实 API 的能力。

公开资料中提到的关键点包括：

- 覆盖 **16,464** 个 REST API
- 约 **126,486** 条 instruction 实例
- 约 **469,585** 次真实 API 调用
- 每条 instruction 平均约 **4 条 reasoning traces**

这些数字重要的原因不是“规模大”，而是它说明：

> 训练样本不是单个问答，而是**包含工具调用过程的轨迹数据**。

### 2.2 ToolBench 的训练单位长什么样

它更像下面这种结构：

```text
用户任务 / instruction
-> 模型先做规划或 reasoning
-> 选择某个工具/API
-> 提交工具参数
-> 得到 API 返回结果
-> 根据返回结果继续 reasoning
-> 再选择下一工具
-> 最后给 final answer
```

所以它天然适合用于训练：

- tool selection
- argument generation
- observation-conditioned next-step policy
- long-horizon task completion

这正是 agentic reasoning 的典型训练对象。

### 2.3 为什么 ToolBench 对我们有参考价值

虽然 ToolBench 的“工具”是 API，不是酶设计 backend，但训练抽象层非常像：

| ToolBench | 我们的 enzyme controller |
|---|---|
| instruction | task text |
| reasoning trace | thought / cot |
| API call | action / backend call |
| API result | verifier report / observation |
| multi-step tool chain | S2 -> S3 -> S4 -> Q_seq -> S5 |
| final answer | finalize + final structure |

所以对我们来说，ToolBench 最值得借鉴的不是 API 内容，而是：

> **“把 agent 训练成逐步决策者，而不是一次性回答者”** 的数据组织方式。

---

## 3. agentic reasoning 在实践里通常怎么训练

下面我用最实用的方式概括，不讲太学院派。

---

### 3.1 第一步：先定义环境，不是先定义 loss

真正的 agent 训练，第一件事不是写 loss，而是把环境定义清楚：

- 有哪些动作 / 工具可调用？
- 每次调用后会返回什么 observation？
- memory 里保存什么？
- 什么叫任务成功？
- 什么叫失败？
- 什么时候允许 rollback / branch / terminate？

因为 agent 学的不是纯文本生成，而是：

> **在环境中做决策。**

如果环境接口不稳定，后面的训练都很容易变形。

对本项目来说，这一步对应：

- action registry
- design memory
- backend outputs
- verifier reports
- trajectory schema

也就是先把 `task -> memory -> action -> object -> verifier -> next step` 这条闭环跑通。

---

### 3.2 第二步：收集轨迹数据（trajectory data）

agent 训练最常见的数据来源有 4 类：

#### A. 人工专家轨迹

人类或领域专家写：

- step-by-step thought
- action
- action args
- intermediate states

优点：高质量。  
缺点：贵，而且数量少。

#### B. 强模型教师轨迹

用更强的模型（例如 API LLM）在环境里 rollout，记录：

- 它每一步怎么想
- 调了什么工具
- 工具返回什么
- 最后是否成功

优点：扩数据快。  
缺点：会带教师偏差。

#### C. 搜索 / tree search / DFS 生成轨迹

ToolBench/ToolLLM 就有这种味道：

- 不只保留一条路径
- 还会搜索多条可行路径
- 从中挑出更好的 reasoning + tool path

优点：能拿到更强监督。  
缺点：成本更高。

#### D. 自己 rollout 产生 on-policy 数据

先有一个初版 agent，然后让它自己跑，收集：

- 成功轨迹
- 失败轨迹
- rollback 轨迹
- verifier 报告

这个阶段特别关键，因为它能提供真实分布下的 observation。

---

### 3.3 第三步：先做 SFT，不要一上来就 RL

实际里最常见的第一阶段是：

## Step-level supervised fine-tuning (SFT)

也就是把 trajectory 拆成一步一步的样本。

例如某一步样本长这样：

#### 输入

```text
任务文本
+ 当前 memory summary
+ 已有 objects / tool history
+ 上一步 observation
```

#### 输出

```text
<thought>...</thought>
<action>{...}</action>
<state>{...}</state>
<stop>false</stop>
```

然后用 teacher forcing 做训练。

### 3.3.1 为什么要 step-level，而不是整条轨迹一锅炖

因为 agent 的本质是：

> **给定当前可见状态，选下一步。**

如果把整条未来轨迹都塞进输入，就会信息泄漏。

正确做法是：

- 第 3 步只看第 3 步前可见的 memory
- 第 3 步只监督第 4 步输出

这和本项目的 controller 设计完全一致。

### 3.3.2 SFT 的主要 loss 是什么

最常见的是：

- thought 文本的 next-token CE
- action 的分类 / 文本 CE
- action args 的文本或结构化 CE
- state 的结构化 CE
- stop 的分类 CE

如果写成抽象形式：

```text
L_total
= L_thought
+ L_action
+ L_args
+ L_state
+ L_stop
```

这其实就是 agentic reasoning 最常见的第一个训练阶段。

---

### 3.4 第四步：让模型真实 rollout，收集失败与偏差

只做 teacher-forced SFT 有一个问题：

> 训练时模型总看到 gold 前缀，测试时看到的是自己生成的前缀。

这就会带来 classic exposure bias。

所以很多 agent 系统在 SFT 之后，会进入第二层数据积累：

- 让当前模型自己在环境里 rollout
- 收集真实 observation
- 记录哪里选错动作
- 记录什么时候本该 rollback 却没有 rollback
- 记录 tool call 参数错误
- 记录过长轨迹/无效循环

这一层数据对 agent 尤其重要，因为 agent 的难点往往不是“写一段好看的 thought”，而是：

- observation 一变化，下一步能不能变
- 出错后能不能修正
- 会不会卡在死循环

---

### 3.5 第五步：再考虑 preference / RL / outcome optimization

等 SFT 和 rollout 都有了，才考虑更高级的训练：

- DPO / preference learning
- GRPO / PPO / outcome-based RL
- tool-use RL
- verifier-guided reward optimization

此时 reward 一般来自：

- 任务是否完成
- 工具使用是否正确
- 轨迹是否更短
- 是否少走弯路
- 是否满足 verifier

也就是说，RL 在 agentic reasoning 里通常不是起点，而是：

> **在已经有可用 SFT agent 后，用来优化策略质量。**

---

## 4. 把这套方法映射到 `COT_enzyme_design`

下面是最重要的部分。

---

## 4.1 我们这个项目，本质上在训练什么？

不是训练 controller 直接输出 PDB 坐标。

而是在训练：

> **一个 memory-conditioned、tool-using、multi-step controller policy**

也就是训练它学会：

- 先 `T -> Z`
- 再 `Z -> E`
- 再决定何时提 `S2`
- 何时扩成 `S3`
- 何时做 `S4`
- 何时进入 `Q_seq`
- 何时补全 `S5`
- 什么时候 finalize / rollback / branch

这正是标准 agent 训练问题。

---

## 4.2 训练单位应该是什么？

推荐：

## step-level controller samples

对每个 step，样本格式是：

### 输入

```text
task text
+ memory summary
+ object tokens (Z/E/S2/S3/...)
+ last observation (verifier report / backend result)
```

### 目标

```text
<thought>...</thought>
<action>{...}</action>
<state>{...}</state>
<stop>false/true</stop>
```

这和 ToolBench 式工具轨迹监督是同一范式，只不过这里的 observation 不再是 API 返回值，而是：

- verifier report
- created object ids
- scores
- failure tags
- selected candidate

---

## 4.3 最推荐的训练路线

我建议按下面这个顺序，而不是一上来就“正式训练大模型”。

### Stage A：environment / rollout feasibility

目标：先确认 agent scaffold 是真的能跑的。

要先打通：

- memory schema
- action loop
- backend execution
- verifier outputs
- trajectory logging

如果这一层没打通，后面的 agent 训练基本都会失真。

### Stage B1：bridge warmup / controller SFT 起步

目标：让模型先学会读 object memory，并做下一步决策。

训练内容：

- step-level SFT
- teacher forcing
- 以 gold trajectory 为监督

如果继续沿你当前设计文档：

- 冻结 Qwen 主体
- 先训 object projector / bridge
- 先训输出 heads 或统一文本输出

### Stage B2：LoRA controller SFT

目标：让 Qwen 真正学会策略。

训练内容：

- 加载 B1 的 bridge
- 对 Qwen 做 LoRA
- 继续用 step-level 样本做 SFT

监督对象：

- thought
- action
- action_args
- state
- prior(E)
- stop

### Stage C：真实 rollout + 自举数据

目标：从“只会 replay gold”走向“能自己跑”。

做法：

- 用当前 controller 自己 rollout
- 记录成功/失败轨迹
- 记录 verifier observation
- 收集 rollback / branch 例子
- 把这些数据再加入训练

这是 agent 学会真正闭环的关键。

### Stage D：preference / RL / verifier-guided optimization

等你已经积累了足够 rollout 数据，再做：

- DPO
- GRPO
- outcome reward optimization
- tool-use RL

reward 可来自：

- 是否通过 `V_geo`
- 是否通过 `V_pocket`
- 是否通过 `V_scaffold`
- 是否通过 `V_seq`
- 是否通过 `V_complex`
- 轨迹是否更短
- 是否更少无效调用

---

## 4.4 在本项目里，ToolBench 最值得借鉴的不是数据内容，而是数据组织方式

真正值得抄的是下面这几点：

### 借鉴点 1：把工具调用过程显式记录成轨迹

对我们来说，就是显式记录：

- thought
- action
- action args
- observation
- selected objects
- verifier reports
- terminate reason

### 借鉴点 2：训练目标是“下一步决策”

不是一次性生成整个设计链条，而是：

- 当前看见什么
- 下一步该做什么

### 借鉴点 3：允许多条可行路径

ToolBench 不只有单一路径思维。

对我们来说也一样：

- 一个 task 可能有多个 `E`
- 多个 `S2` 候选
- 多个 branch
- 多种 rollback 路径

所以不能把 agent 训练成“只会唯一脚本”。

### 借鉴点 4：后续要引入 rollout 数据，而不只靠人工 gold

agent 的能力很大一部分来自：

- 真实环境 interaction
- 真实失败 case
- 真实 observation shift

这对 enzyme design controller 也是成立的。

---

## 5. 一个适合本项目的最小训练配方

如果今天就要开始做，我建议最小版本如下。

---

### 5.1 数据

先准备：

- 10~50 条手工 gold trajectories
- 每条拆成 step-level 样本
- 每条保留：
  - task text
  - memory snapshot
  - selected objects
  - verifier observation
  - target thought/action/state/stop

第一条就可以从 `cot_example/MIOX_完整推理轨迹.md` 开始。

---

### 5.2 训练目标

第一版推荐：

```text
L_total
= 1.0 * L_thought
+ 1.0 * L_action
+ 1.0 * L_args
+ 1.0 * L_state
+ 0.5 * L_prior
+ 0.3 * L_stop
```

如果 MVP 还不想做太复杂，也可以先退化成：

```text
L_total = L_sft_text
```

也就是把：

```text
<thought>...</thought>
<state>{...}</state>
<action>{...}</action>
<stop>...</stop>
```

统一串成一个 target 文本，用 masked causal LM loss 训练。

---

### 5.3 训练顺序

推荐按这个顺序：

1. **先跑通 replay**
   - gold trajectory replay
2. **再做 step-level SFT**
   - 只学下一步决策
3. **再做 LoRA controller 微调**
4. **再做真实 rollout 数据积累**
5. **最后再考虑 RL / preference**

不要反过来。

---

### 5.4 评测方式

不要只看 final S5。

应该同时看：

- `T -> Z` 对不对
- `Z -> E` 对不对
- 是否先提 `S2` 而不是乱跳 `S5`
- verifier 低分后会不会改变后续动作
- 是否显式经过 `Q_seq`
- 最终是否能 finalize 正确对象

也就是：

> **既评 final outcome，也评 trajectory quality。**

---

## 6. 这个方向最容易踩的坑

### 坑 1：把 agent 训练成“会写漂亮 thought”，但不会真决策

如果只训练长 CoT 文本，而不监督 action/state/stop，最后很容易变成：

- 解释很像样
- 但不会真调用对的 backend

### 坑 2：只靠单条 gold 轨迹

单条 MIOX 样本非常适合做：

- schema prototype
- step-level 格式模板
- training sanity check

但不适合直接当成正式泛化训练集。

### 坑 3：训练时泄漏未来信息

例如：

- 用 `step5` 最终结构去帮助 `step2` 决策
- 把整条未来答案总结提前塞进 prompt

这会把 agent 训练变成作弊。

### 坑 4：没有真实 verifier，就急着做 RL

如果 reward 不可信，RL 学到的策略通常也不可信。

---

## 7. 最后的推荐判断

如果把当前项目和 agentic reasoning 文献/数据实践对齐，我认为最合理的路线是：

### 结论

1. **把本项目明确视为一个 agent policy learning 问题**，而不是普通问答 SFT。
2. **把 step-level trajectory SFT 作为第一训练重点**。
3. **把 ToolBench 视作“训练组织方式”的参考模板**，不是任务内容模板。
4. **先做 replay + SFT，再做 rollout data accumulation，再考虑 RL。**
5. **真正适合本项目的最终训练核心是：memory-conditioned next-step policy。**

换句话说：

> 本项目最像的不是“单轮 CoT 训练”，
> 而是“带工具、带 observation、带 memory 的 agent trajectory training”。

---

## 8. 对本项目的一句落地建议

如果你明天就要开始做，最值得先落地的不是 RL，而是这三件事：

1. 把 `MIOX` 样本展开成标准 **step-level controller SFT 样本**
2. 让 `controller` 在训练时只看当前 memory，不泄漏未来信息
3. 用统一格式记录：
   - thought
   - action
   - args
   - state
   - observation
   - stop

只要这三件事先做对，你的 agentic reasoning 训练就已经走在正确轨道上了。

---

## 参考来源

1. ReAct: Synergizing Reasoning and Acting in Language Models  
   https://arxiv.org/abs/2210.03629

2. ToolLLM / ToolBench paper  
   https://arxiv.org/abs/2307.16789

3. ToolBench GitHub repository  
   https://github.com/OpenBMB/ToolBench
