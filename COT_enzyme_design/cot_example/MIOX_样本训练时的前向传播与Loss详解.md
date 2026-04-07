# MIOX 样本训练时的前向传播与 Loss 计算详解

> 本文专门回答一个问题：
>
> **如果把 `cot_example/MIOX_完整推理轨迹.md` 里的这条 MIOX 轨迹当成训练样本，controller 到底是怎么做前向传播的？loss 又是怎么算出来的？**
>
> 下面我会用**最具体、最容易落地**的一种训练设定来解释，而不是只停留在抽象概念。

---

## 1. 先说最核心的结论

这条 MIOX 轨迹如果拿来训练，**最自然的做法不是把整条轨迹一次性塞进模型做一个超长序列 loss**，而是：

1. 先把整条轨迹拆成多个 **step-level 样本**；
2. 每个样本只训练模型学会：
   - 读当前 task text
   - 读当前 memory
   - 读已经生成过的 object memory tokens
   - 输出下一步的：
     - `thought`
     - `state`
     - `action`
     - `stop/finalize` 决策
3. **controller 本身不直接生成 PDB 坐标**；
4. 所以 controller 的主要 loss，通常是：
   - **next-token cross-entropy（SFT loss）**
   - 再加上可选的 **ActionHead / StopHead / PriorHead** 的监督 loss。

也就是说：

> **这个样本训练的核心，不是“让 Qwen 直接回归 step2.pdb/step3.pdb 的坐标”，而是“让 Qwen 学会在正确的时机做正确的下一步决策”。**

这点非常重要。

---

## 2. 这条 MIOX 轨迹，训练时到底会被拆成什么？

`MIOX_完整推理轨迹.md` 里本质上是一条 8 步轨迹：

| 训练 step | 当前已知 memory | 目标输出 |
|---|---|---|
| 0 | 只有 `step1` 文本任务 | `plan_constraints`，生成 `Z` |
| 1 | `T + Z` | `infer_bio_prior`，生成 `E` |
| 2 | `T + Z + E` | `propose_structure(S2)` |
| 3 | `T + Z + E + S2` | `propose_structure(S3)` |
| 4 | `T + Z + E + S2 + S3` | `propose_structure(S4)` |
| 5 | `T + Z + E + S2 + S3 + S4` | `design_sequence(Q_seq)` |
| 6 | `T + Z + E + S4 + Q_seq`（也可保留 S2/S3 摘要） | `propose_structure(S5)` |
| 7 | 设计完成 | `finalize` |

因此，**1 条轨迹 ≠ 1 个训练样本**。

更准确地说：

- 1 条 MIOX gold trajectory
- 会展开成 **8 个 step-level SFT 样本**

如果只拿这一条样本训练，那么一个 epoch 里，controller 反复看到的其实是这 8 条监督对。

---

## 3. 先固定一个“最具体”的训练设定

为了避免说得太飘，下面固定采用这一版：

### 3.1 模型组成

```text
object encoder
  -> object projector
  -> placeholder token replacement
  -> Qwen controller
  -> LM head / ActionHead / StopHead / PriorHead
```

其中：

- `Qwen`：负责读 task + memory，输出下一步 thought/action/state
- `ObjectEncoder`：把已有对象变成 embedding
  - `E`：可用 schema/text encoder
  - `S2/S3/S4/S5`：可用结构 encoder（如 ESM3 per-residue）
- `ObjectProjector`：把 object embedding 映射到 Qwen hidden size = 4096
- `placeholder token replacement`：把 `<|obj_pad|>` 的词向量替换成 object embedding

### 3.2 训练对象是谁

这里讲的是：

- **训练 controller**
- **不是训练 backend 结构生成器**

也就是说：

- `step2.pdb / step3.pdb / step4.pdb / step5.pdb`
- 在 controller 训练里，主要扮演的是：
  - gold object
  - memory 中的真实中间状态
  - 后续 step 的条件输入

而不是 controller 直接输出的坐标 label。

### 3.3 训练目标是谁

最小可跑版本里，target 可以序列化成统一文本：

```xml
<thought>...</thought>
<state>{...}</state>
<action>{...}</action>
<stop>false</stop>
```

这样就可以直接用 **causal LM 的 next-token loss** 来训。

---

## 4. 用一个最关键的例子来讲：训练 step_idx = 3

我建议把 **“从 `T + Z + E + S2` 预测下一步 `S3`”** 当成最典型例子，因为这个例子里已经有：

- 文本输入
- memory summary
- object token replacement
- 下一步 action 预测

也最能看清楚前向传播和 loss。

### 4.1 这个 step 的输入是什么

根据 `MIOX_完整推理轨迹.md`，这一步大致对应：

- `task text`：约 310 tokens
- `memory summary`：约 30~35 tokens
- `Z`：文本摘要，约 60 tokens
- `E`：4 个 object tokens
- `S2`：8 个 object tokens
- `last observation`：约 30 tokens

所以在这一步，controller 看到的 prompt 大致是：

```text
[task text]
[memory summary]
[mem_z] ...Z text summary... [/mem_z]
[mem_e] <|obj_pad|><|obj_pad|><|obj_pad|><|obj_pad|> [/mem_e]
[mem_s2] <|obj_pad|><|obj_pad|><|obj_pad|><|obj_pad|><|obj_pad|><|obj_pad|><|obj_pad|><|obj_pad|> [/mem_s2]
[last observation]
```

在已有文档里，这一步的输入长度约是：

```text
(1, 442, 4096)
```

即：

- batch size = 1
- sequence length ≈ 442
- hidden size = 4096

### 4.2 这个 step 的 gold target 是什么

可以把 gold 输出写成：

```xml
<thought>
Expand the verified local motif into a semi-buried pocket.
</thought>
<state>
{"focus":"pocket_expansion","active_parent":"s2_b0_c0"}
</state>
<action>
{"name":"propose_structure","target_slot":"S3","condition_on":["z_main","e_b0_c0","s2_b0_c0"]}
</action>
<stop>false</stop>
```

注意：

- **这里的监督目标是“下一步该怎么做”**
- 不是把 `step3.pdb` 原子坐标直接当成 controller 的输出序列

`step3.pdb` 只是在：

- 作为 gold observation
- 作为后续 step 的 memory object
- 或者作为 backend 独立训练时的结构监督

---

## 5. 这一步的前向传播到底怎么做？

下面按真正的计算顺序讲。

---

### 5.1 先编码已有 object

#### 5.1.1 编码 `E`

`E` 是 prior object，通常不是 PDB，而是结构化文本/JSON：

```json
{
  "family_prior": "diiron oxygenase-like",
  "fold_prior": "compact alpha-helical bundle",
  "metal_ligands": ["Asp", "Asp", "His"],
  "polar_donors": ["Lys", "Arg", "Ser"],
  "uncertainty": 0.18
}
```

把它送入 schema/text encoder，得到一个压缩后的对象表示，再投影成：

```text
E_embed: (4, 4096)
```

意思是：

- `E` 在 prompt 里占 4 个 `<|obj_pad|>` 位置
- 最终会对应 4 个 4096 维向量

#### 5.1.2 编码 `S2`

`S2 = step2.pdb`，有 8 个残基。

按文档里的设定：

```text
step2.pdb
 -> ESM3 per-residue embedding
 -> (8, 1536)
 -> ObjectProjector
 -> (8, 4096)
```

所以：

```text
S2_embed: (8, 4096)
```

意思是：

- `S2` 在 prompt 里占 8 个 `<|obj_pad|>` 位置
- 每个残基对应 1 个 projected token embedding

---

### 5.2 tokenizer 先把整段 prompt + target 变成 token id

训练时通常不是只喂 prompt。

而是把：

```text
[prompt] + [gold target]
```

拼成一条长序列。

记作：

- prompt 长度 = `P`
- target 长度 = `T`
- 总长度 = `L = P + T`

例如这一条样本可以抽象成：

```text
x = [x_1, x_2, ..., x_P, y_1, y_2, ..., y_T]
```

其中：

- `x_1 ... x_P`：输入 prompt token ids
- `y_1 ... y_T`：gold 输出 token ids

这就是标准 **teacher forcing** 训练格式。

---

### 5.3 先查词表 embedding，再做 object token replacement

Qwen 原本会把每个 token id 查表成 embedding：

```text
Embed(x_i) ∈ R^4096
```

但是这里有特殊位置：

- `<mem_e>` 里面的 4 个 `<|obj_pad|>`
- `<mem_s2>` 里面的 8 个 `<|obj_pad|>`

这些位置不能继续用普通词向量，而是要替换成 object encoder 的结果。

所以输入 embedding 变成：

```text
inputs_embeds[i] =
  token_embedding(x_i),                    普通 token 位置
  E_embed[k],                              E 的第 k 个 placeholder 位置
  S2_embed[j],                             S2 的第 j 个 placeholder 位置
```

写成公式更清楚：

设：

- `M_E = {p_1, p_2, p_3, p_4}` 是 `E` 的 4 个占位位置
- `M_S2 = {q_1, ..., q_8}` 是 `S2` 的 8 个占位位置

那么：

```text
h_i^(0) = W_embed[x_i]                if i 不在任何 object placeholder 位置
h_(p_k)^(0) = E_embed[k]              if i = p_k
h_(q_j)^(0) = S2_embed[j]             if i = q_j
```

最终得到：

```text
H^(0) ∈ R^(L × 4096)
```

这就是送进 Qwen 的 `inputs_embeds`。

---

### 5.4 Qwen 做 causal forward

Qwen 收到的是：

```text
inputs_embeds: (1, L, 4096)
attention_mask: (1, L)
causal_mask: 下三角
```

然后做标准 causal Transformer 前向传播：

```text
H^(0)
 -> Transformer block 1
 -> Transformer block 2
 -> ...
 -> Transformer block N
 -> H^(N)
```

输出：

```text
last_hidden_state: (1, L, 4096)
```

然后经过 LM head：

```text
logits = H^(N) @ W_vocab^T
```

得到：

```text
logits: (1, L, |V|)
```

其中 `|V|` 是词表大小。

这时候，序列中每个位置都有一个“预测下一个 token”的分布。

---

## 6. teacher forcing 到底是什么意思？

这是很多人最容易混淆的地方。

训练时，模型并不是这样工作：

```text
先自己生成一个 thought
再把自己生成的 thought 接着喂回去
再生成 action
```

那是**推理时**的自回归生成方式。

训练时是：

- gold target 已经拼在输入后面了
- 模型在第 `t` 个位置预测第 `t+1` 个 token
- 它看到的是 **gold 前文**，不是自己采样出来的错误前文

这就叫 **teacher forcing**。

举个最简化的例子。

假设 target 是：

```text
<thought> Expand the motif </thought>
```

训练时序列实际上像这样：

```text
[prompt tokens] [<thought>] [Expand] [the] [motif] [</thought>]
```

那么：

- 看到 `[prompt]` 后，预测 `<thought>`
- 看到 `[prompt + <thought>]` 后，预测 `Expand`
- 看到 `[prompt + <thought> + Expand]` 后，预测 `the`
- ...

所以训练时的 loss，来自“每一步预测下一个 gold token 是否正确”。

---

## 7. loss 到底怎么计算？

下面说最核心的公式。

---

### 7.1 先构造 label mask

我们并不希望模型对整个输入都算 loss。

通常只监督：

- `<thought>...</thought>`
- `<state>...</state>`
- `<action>...</action>`
- `<stop>...</stop>`

而不监督：

- task text
- memory summary
- Z 文本
- object placeholder 区域
- last observation

所以会构造：

```text
target_mask[i] = 1   如果第 i 个 token 属于 gold target
target_mask[i] = 0   如果第 i 个 token 属于 prompt
```

然后构造 labels：

```text
labels[i] = input_ids[i]   if target_mask[i] = 1
labels[i] = -100           if target_mask[i] = 0
```

在 PyTorch / HuggingFace 里，`-100` 的意思就是：

> 这个位置忽略，不计入 cross-entropy。

---

### 7.2 做 shift

因为 causal LM 的本质是：

> 用位置 `i` 的 hidden state 去预测位置 `i+1` 的 token

所以真正的 loss 计算一般是：

```text
shift_logits = logits[:, :-1, :]
shift_labels = labels[:, 1:]
```

然后：

```text
L_lm = CrossEntropy(shift_logits, shift_labels, ignore_index=-100)
```

更展开地写：

```text
L_lm = - (1 / N) * Σ_{i in supervised positions} log p_theta(x_{i+1} | x_{<=i}, objects, memory)
```

其中：

- `N` = 被监督的 token 个数
- 只统计 `shift_labels != -100` 的位置

---

### 7.3 用 step_idx = 3 这个样本来理解

假设：

- prompt 长度 `P = 442`
- target 长度 `T = 70`
- 总长度 `L = 512`

那么：

- 位置 `1..442`：都是 prompt，不算 loss
- 位置 `443..512`：属于 target，要算 loss

更准确地说：

- 用位置 `442` 的输出去预测 target 的第 1 个 token
- 用位置 `443` 的输出去预测 target 的第 2 个 token
- ...
- 用位置 `511` 的输出去预测位置 `512` 的 token

所以真正参与监督的是：

```text
T - 1 或接近 T 个 token
```

不是 512 个位置全部算。

---

## 8. 给一个非常小的数值例子

假设某个时刻要预测 token：

```text
"propose_structure"
```

模型在这个位置给出的 softmax 概率是：

```text
p("propose_structure") = 0.70
p("finalize") = 0.20
p("design_sequence") = 0.10
```

那么这个 token 的 loss 就是：

```text
-token_log_prob = -log(0.70) = 0.357
```

如果另一个 token 预测得很差，比如 gold token 概率只有 0.05：

```text
loss = -log(0.05) = 2.996
```

最后把所有 target token 的 loss 平均：

```text
L_lm = (loss_1 + loss_2 + ... + loss_N) / N
```

这就是这一步样本最核心的 SFT loss。

---

## 9. 那 `step3.pdb` 本身有没有 loss？

这里要分清 **controller** 和 **backend**。

### 9.1 如果你训练的是 controller

那么对这条样本来说：

- controller 的主要监督是：
  - 该不该做 `S3`
  - thought 怎么写
  - action 怎么写
  - state 怎么写
  - stop 应该是 `false`

**此时 controller 通常没有直接的 PDB 坐标回归 loss。**

也就是说，不是：

```text
Qwen 输出 step3.pdb 坐标
然后和 gold step3.pdb 做 MSE
```

这不是当前系统设计里 controller 的职责。

### 9.2 如果你还要训练 structure backend

那是另一套 loss。

例如对 `S3` backend，才可能有：

- motif retention loss
- coordinate RMSD loss
- distance/angle constraint loss
- clash penalty
- pocket property loss

但这已经不是 controller SFT 本身了。

所以一定要分开理解：

```text
controller loss != backend structure loss
```

---

## 10. 这条样本如果按“多头输出”训练，loss 还能怎么拆？

上面讲的是**最小可跑版本**：

- 全部串成文本
- 用一个 causal LM loss 解决

但结合 `COT_enzyme_design_system_design.md` 的思路，还可以加结构化 heads。

---

### 10.1 ActionHead

假设 action 空间是：

```text
[
  plan_constraints,
  infer_bio_prior,
  propose_structure,
  design_sequence,
  finalize,
  rollback
]
```

那么可以从一个 anchor hidden state（例如最后一个 prompt token 对应的 hidden state）接一个分类头：

```text
action_logits = ActionHead(h_anchor)
L_action = CE(action_logits, gold_action_id)
```

对于 `step_idx = 3`，gold action 就是：

```text
propose_structure
```

---

### 10.2 StopHead

```text
stop_logits = StopHead(h_anchor)
L_stop = CE(stop_logits, gold_stop)
```

对 `step_idx = 3` 来说：

```text
gold_stop = false
```

对最后一步 finalize 来说：

```text
gold_stop = true
```

---

### 10.3 PriorHead

对于 `step_idx = 1` 这种 `infer_bio_prior` 样本，可以加：

```text
L_prior
```

它可以监督：

- family prior
- fold prior
- residue role prior
- uncertainty

如果 prior 用文本生成，就还是 token CE；
如果拆成结构化字段，就可以是多个 field-level CE / regression loss。

---

### 10.4 StateHead

`state` 如果不想完全靠文本生成，也可以单独做：

```text
state_logits = StateHead(h_anchor)
L_state = structured_state_loss(state_logits, gold_state)
```

例如 gold state 是：

```json
{"focus":"pocket_expansion","active_parent":"s2_b0_c0"}
```

那么可以拆成：

- `focus` 分类 loss
- `active_parent` pointer / id classification loss

---

### 10.5 总 loss

如果走“文本 + 多头”混合监督，一般可以写成：

```text
L_total = λ_lm * L_lm
        + λ_action * L_action
        + λ_stop * L_stop
        + λ_state * L_state
        + λ_prior * L_prior
```

例如一个可落地的例子：

```text
L_total = 1.0 * L_lm
        + 0.3 * L_action
        + 0.1 * L_stop
        + 0.2 * L_state
        + 0.2 * L_prior
```

这里权重不是固定真理，只是一个合理起点。

---

## 11. 一整个 task 的 loss 怎么汇总？

因为这条 MIOX 样本会拆成 8 个 step-level 样本，所以一整个 task 的 loss 可以写成：

```text
L_task = (1 / 8) * Σ_{s=0..7} L_step_s
```

其中每个 `L_step_s` 又可能是：

```text
L_step = L_lm
```

或者：

```text
L_step = L_lm + L_action + L_stop + ...
```

再进一步，如果一个 batch 里装了多个 step-level 样本：

```text
L_batch = mean(L_step over samples in batch)
```

训练时优化器真正更新的，就是这个 batch loss。

---

## 12. 梯度到底会回传到哪里？

这个问题也很关键。

假设我们在训练 `step_idx = 3` 这条样本，loss 是 `L_total`。

那么梯度回传路径是：

```text
L_total
 -> LM head / ActionHead / StopHead
 -> Qwen hidden states
 -> Qwen layers
 -> inputs_embeds 中的 object replacement 位置
 -> ObjectProjector
 -> ObjectEncoder（如果没冻结）
```

### 12.1 Stage 1: projector warmup

如果按文档建议的第一阶段：

- 冻结 `Qwen`
- 训练 `ObjectProjector` + 各 heads

那么梯度虽然经过 Qwen 的前向图，但：

- `Qwen` 权重不更新
- `ObjectProjector` 更新
- heads 更新
- `ObjectEncoder` 是否更新，取决于你是否冻结它

所以这一阶段的本质是：

> **先学会把 object embedding 正确送进 Qwen 的 hidden space。**

### 12.2 Stage 2: controller LoRA SFT

第二阶段：

- 加载 Stage 1 学到的 projector
- 对 `Qwen` 打 LoRA
- 继续用同样的 `L_total` 训练

这时梯度会更新：

- projector
- LoRA adapter
- 头部模块
- 可选 object encoder

所以 Stage 2 才是在真正微调 controller 的决策能力。

---

## 13. 为什么不能把整条 gold trace 一次性当一个大答案？

因为那样会混淆两个东西：

1. **当前时刻模型该知道什么**
2. **未来时刻的 gold 结果是什么**

例如在训练 `step_idx = 3` 时：

- 输入里可以有 `Z/E/S2`
- 但**不能把 `S4/S5` 的未来信息泄漏到输入里**

否则模型不是在学“根据当前 memory 决策下一步”，而是在作弊读答案。

所以正确做法必须是：

```text
每个 step 只看当时可见的 memory
目标只监督下一步输出
```

这也是为什么要拆 step-level 样本，而不是一锅炖整条轨迹。

---

## 14. 这一条样本在训练时最容易误解的 5 个点

### 误解 1：模型在学直接输出 PDB

不是。

controller 在学的是：

- 什么时候提 `S2`
- 什么时候扩成 `S3`
- 什么时候做 `Q_seq`
- 什么时候 finalize

### 误解 2：已有 object 也算语言 loss

通常不是。

已有 object 在输入侧只是条件信息，属于 prompt，一般 label 会 mask 成 `-100`。

### 误解 3：训练时模型是“自己生成再自己接着读”

不是。

训练时是 **teacher forcing**，模型读的是 gold 前缀。

### 误解 4：`step3.pdb` 一定直接参与当前 step 的 loss

不一定。

如果训练的是 controller，`step3.pdb` 更多是：

- 这一步 action 执行后的 gold object
- 下一步 memory 的输入

不是当前 step 的 token-level label。

### 误解 5：1 条样本就等于正式可训练数据集

也不是。

这 1 条样本很适合：

- schema prototype
- loss/forward sanity check
- integration test
- debug object-token replacement

但不适合作为泛化训练集。

---

## 15. 一段最小伪代码：你可以把它想成真正训练时发生的事

```python
# 以 step_idx = 3 为例：从 T+Z+E+S2 预测 S3 这一步

prompt_text = build_prompt(
    task_text=task_text,
    memory_summary=memory_summary,
    z_text=z_summary,
    e_placeholders=4,
    s2_placeholders=8,
    last_observation=obs_text,
)

target_text = """
<thought>Expand the verified local motif into a semi-buried pocket.</thought>
<state>{"focus":"pocket_expansion","active_parent":"s2_b0_c0"}</state>
<action>{"name":"propose_structure","target_slot":"S3","condition_on":["z_main","e_b0_c0","s2_b0_c0"]}</action>
<stop>false</stop>
""".strip()

# 1) tokenizer
full_text = prompt_text + "\n" + target_text
input_ids = tokenizer(full_text)

# 2) 普通 token embedding
inputs_embeds = embed_tokens(input_ids)   # (L, 4096)

# 3) object encoding
E_embed = encode_E(e_object)              # (4, 4096)
S2_embed = encode_S2(step2_pdb)           # (8, 4096)

# 4) 替换 placeholder 位置
inputs_embeds[e_positions] = E_embed
inputs_embeds[s2_positions] = S2_embed

# 5) causal LM forward
outputs = qwen(inputs_embeds=inputs_embeds, attention_mask=attn_mask)
logits = lm_head(outputs.last_hidden_state)   # (L, vocab)

# 6) label mask：prompt 不算 loss，只监督 target
labels = input_ids.clone()
labels[:prompt_len] = -100

# 7) shift CE
shift_logits = logits[:-1]
shift_labels = labels[1:]
L_lm = cross_entropy(shift_logits, shift_labels, ignore_index=-100)

# 8) 可选多头损失
h_anchor = outputs.last_hidden_state[prompt_len - 1]
L_action = CE(ActionHead(h_anchor), gold_action_id)
L_stop = CE(StopHead(h_anchor), gold_stop_id)

# 9) 总损失
L_total = L_lm + 0.3 * L_action + 0.1 * L_stop
L_total.backward()
optimizer.step()
```

这段伪代码就是对上面整套解释的压缩版。

---

## 16. 如果只拿这 1 条 MIOX 样本训练，会发生什么？

如果真的只用它训练：

- batch 会反复看到这 8 个 step-level 样本
- loss 会很快下降
- 模型会迅速记住这条轨迹
- 但泛化能力会几乎没有

所以这 1 条样本最适合做的是：

1. 验证你的 dataset schema 对不对
2. 验证 object placeholder replacement 对不对
3. 验证 label mask 对不对
4. 验证 step-level SFT pipeline 能不能跑通
5. 验证 Qwen 能不能学会从 `S2 -> S3 -> S4 -> Q_seq -> S5` 的决策顺序

换句话说，它非常适合做：

> **training pipeline 的 sanity check**

但不是正式训练集。

---

## 17. 最后用一句最直白的话总结

如果把这条 MIOX 样本拿来训练 controller，那么：

- **前向传播**：
  - 先把当前可见对象编码成 embedding
  - 用这些 embedding 替换 `<|obj_pad|>`
  - 再把 `prompt + gold target` 一起送入 Qwen 做 teacher-forcing causal forward

- **loss**：
  - 主体是 **target 部分的 next-token cross-entropy**
  - 可选再加 `action / stop / prior / state` 的结构化监督 loss

- **关键边界**：
  - controller 学的是“下一步决策”
  - 不是直接学习“输出最终 PDB 坐标”

---

## 18. 一个推荐的最小实践版本

如果你现在就要落地，我建议先用下面这个最小版本，不要一开始做得太复杂：

### 版本 A：最小可跑版

- 1 条 MIOX 轨迹 -> 8 个 step-level 样本
- target 统一串成文本：`thought + state + action + stop`
- loss 只用：

```text
L_total = L_lm
```

也就是只做 masked next-token CE。

### 版本 B：更稳一点

- 仍然保留文本 target
- 但额外加：

```text
L_total = L_lm + 0.3 * L_action + 0.1 * L_stop
```

这样会比纯文本更稳，因为：

- action 分类更直接
- finalize / continue 更直接

### 版本 C：完整版

```text
L_total = L_lm + L_action + L_stop + L_state + L_prior
```

但这个版本需要你先把 heads 和标注 schema 定稳。

---

如果后面你愿意，我可以继续再写一个配套文件，专门把这篇内容进一步变成：

1. **训练数据 json/jsonl 应该长什么样**
2. **`labels` / `target_mask` / `input_ids` 的具体张量例子**
3. **一份 PyTorch 训练脚本骨架**

这样你就可以从“理解原理”直接走到“开始实现”。
