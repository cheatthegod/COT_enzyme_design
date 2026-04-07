# Prot2Chat 详细解读

## 1. 这份文档的目标

这份文档不是简单复述论文摘要，而是直接站在工程实现的角度，对本地仓库 [Prot2Chat](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat) 做一份尽可能细的解读。

重点回答 6 个问题：

1. 这个仓库到底解决什么问题
2. 它的真实架构是什么
3. 它的数据格式是什么
4. 它是怎么把蛋白结构接进语言模型的
5. 它当前训练和推理脚本的真实状态如何
6. 它对 `COT_enzyme_design` 有哪些可借鉴点，哪些不该照搬

如果只看一句话结论：

> Prot2Chat 不是蛋白生成模型，也不是结构生成模型；它本质上是一个 **protein-conditioned QA system**，核心技巧是把 ProteinMPNN 风格的蛋白结构表示，通过一个 cross-attention adapter 注入到 LLM 中，再让 LLM回答蛋白相关问题。

---

## A. 如果你是完全初学者，先这样理解 Prot2Chat

如果你第一次接触这个仓库，我建议先不要一上来读训练脚本。先把它想成一个三段式系统：

1. 先把 PDB 读成蛋白向量
2. 再把“问题”变成一个条件信号，告诉模型“该怎么看这个蛋白”
3. 最后让语言模型根据“蛋白 + 问题”生成答案

也就是说，Prot2Chat 不是：

- `问题 -> 蛋白`
- `文本 -> PDB`
- `蛋白 -> 蛋白`

它是：

- `PDB + 问题 -> 文本答案`

如果再极简一点，你可以把它理解成：

```text
PDB 是“参考书”
问题是“检索关键词”
adapter 是“翻译器”
LLM 是“回答的人”
```

其中最重要的不是 LLM 本身，而是：

- **adapter 让蛋白结构信息进入了语言模型**

这才是这个仓库真正值得你学的地方。

---

## B. 本地实际运行检查

我没有只停留在读代码，也实际检查了这个仓库在你当前机器上的可运行性。

### 3.1 最开始本地缺什么

我检查后，当前环境里缺少这些关键 Python 依赖：

- `torch`
- `transformers`
- `peft`
- `biotite`

这意味着：

- `demo.py` 当时不能直接 import
- `preprocess.py` 当时不能直接 import
- 更不用说完整训练

### 3.2 最开始权重目录也是占位的

我检查了这些目录：

- [base_model](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/base_model)
- [adapter_weight](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/adapter_weight)
- [lora_wight](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/lora_wight)
- [ProteinMPNN](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/ProteinMPNN)

当前里面都只是 0 字节占位文件，不是真实模型权重。

所以在最开始那个状态下，要非常诚实地说：

- **这个仓库当时在你本地不能完整跑通**

原因不是“代码我没看懂”，而是：

- 依赖没装
- 权重没在本地

### 3.3 我后来实际做了什么修复

为了让它在你这台机器上真正能跑，我做了这些事：

1. 创建了一个单独环境
- 环境名：`protein_models`
- Python：`3.10`

2. 安装了最关键依赖
- `torch`
- `transformers`
- `peft`
- `biotite`
- `modelscope`
- `langchain`
- 以及 Prot2Chat/ProtTeX 共享会用到的一些依赖

3. 下载了 Prot2Chat 的真实权重和依赖文件
- `base_model/*`
- `lora_weight/lora_weights_1_400000.pth/*`
- `adapter_model_and_optimizer_1_400000.pth`
- `ProteinMPNN/*.py`
- `ProteinMPNN/*_model_weights/*.pt`

4. 把下载结果同步到了本地仓库期望的目录
- [base_model](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/base_model)
- [lora_wight/lora_weights_1_400000.pth](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/lora_wight/lora_weights_1_400000.pth)
- [adapter_weight](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/adapter_weight)
- [ProteinMPNN](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/ProteinMPNN)

5. 我还修了一个会直接阻止本机运行的源码问题
- [preprocess.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/preprocess.py)
- 原始代码把 ProteinMPNN 权重路径写死成远端绝对路径 `/data/zcwang/...`
- 同时把设备写死成 `cuda`
- 我把它改成：
  - 自动使用当前仓库内的相对路径
  - `cuda` 不可用时自动退到 `cpu`

### 3.4 现在这台机器上，我真实跑通了什么

这次不是只做到 “import 成功”，而是已经跑通了 3 条真实链路。

1. `preprocess.py` 导入成功
- 结果：`preprocess_import_ok cpu`

2. `get_mpnn_emb()` 真正跑通
- 输入文件：[O58276.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/pdbs/O58276.pdb)
- 真实输出：
```text
shape (321, 1152) dtype torch.float32
mean -0.0012214124435558915 std 0.23887500166893005
```
- 这很重要，因为它直接告诉你：
  - 这份 PDB 被解析成了 `321` 个残基
  - 每个残基对应一个 `1152` 维向量
  - 这正是后面 adapter 的输入

3. `demo.initialize_models()` 真正跑通
- 在 CPU 上成功加载了：
  - 9 个 shard 的 base model
  - LoRA 权重
  - adapter checkpoint
- 真实日志最后到：
```text
All models loaded successfully
initialize_ok
```

4. `demo.generate_answer()` 真正跑通
- 我用 [QA_data/test.json](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/QA_data/test.json) 第一条问题和对应的 [O58276.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/pdbs/O58276.pdb) 做了完整问答
- 输入问题：
```text
Using the protein structure and the following protein sequence as input, assess its potential function by comparing it to known proteins with similar sequences or structures:
```
- 模型真实输出：
```text
The protein with the structure and amino acid sequence has been analyzed, and its structure suggests a potential involvement in ATP hydrolysis activity.
```
- 数据里的参考答案是：
```text
After analyzing the structure and amino acid sequence, the protein appears to be involved in ATP binding, ATP hydrolysis activity, based on its structure and sequence similarity.
```
- 这说明本地已经能把 “PDB -> ProteinMPNN embedding -> adapter -> LLM answer” 这整条推理链跑通

### 3.5 还没有跑什么

我这次没有真正跑完整训练。

原因不是环境没法跑，而是：

- [adapt_train_v.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/adapt_train_v.py) 仍然带有明显研究原型脚本特征
- 里面还有缺失 import、硬编码路径、训练循环耦合重等问题
- 真正全量训练在 CPU 上也不现实

所以对初学者最合理的理解顺序是：

1. 先理解并跑通 `preprocess.py`
2. 再理解并跑通 `demo.py`
3. 最后再去读 `adapt_train_v.py`

### 3.6 但在这些真实运行之外，我也额外做过哪些静态检查

1. 我读取了 [QA_data/test.json](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/QA_data/test.json)
- 共 `5383` 条样本
- 每条至少含 `pdb / primaryAccession / conversations`

2. 我抽取了第一条样本，确认了 prompt/answer 的原始形式
- `pdb = O58276.pdb`
- 第一条问题字符数约 `174`
- 第一条回答字符数约 `178`

3. 我检查了示例 PDB
- [O58276.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/pdbs/O58276.pdb)
- 含 `2658` 个 `ATOM/HETATM`
- 含 `321` 个 `CA`，也就是大约 `321` 个残基

4. 我还直接检查了训练脚本源码问题
- `adapt_train_v.py` 里缺少若干关键 import
- 例如 `os`、`nn`、`AutoModelForCausalLM/AutoTokenizer`、`PeftConfig`

这几点我后面会一一解释，因为对初学者来说，“为什么仓库最开始跑不起来，以及后来我是怎么把它跑起来的”本身就是理解这个项目的一部分。

---

## 2. 仓库概览

本地仓库入口：

- [README.md](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/README.md)
- [adapt_train_v.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/adapt_train_v.py)
- [demo.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/demo.py)
- [preprocess.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/preprocess.py)
- [QA_data/test.json](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/QA_data/test.json)

这个仓库的功能可以概括成三层：

1. **结构预处理层**
- 用 `preprocess.py` 读取 PDB
- 抽取 backbone / sequence
- 通过多个 ProteinMPNN 变体得到残基级 embedding

2. **蛋白到语言的适配层**
- 用一个单独的 adapter，把蛋白 embedding 压缩成一组可注入 LLM 的 query tokens
- query tokens 还会受到问题文本 hidden state 的调制

3. **语言回答层**
- 用 LLaMA/Qwen 类 causal LM
- 把 adapter 输出的蛋白 query tokens 拼到文字 token 前面
- 让模型在蛋白条件下做问答生成

所以它不是“文本到蛋白”。

它更像：

```text
protein structure + protein sequence + question
    -> protein embedding
    -> adapter
    -> causal LM
    -> answer text
```

---

## 3. README 真正告诉了什么

[README.md](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/README.md) 的信息量其实不大，但有几个关键点：

### 3.1 它的定位是 QA

README 的第一句话就很清楚：

- 这是一个 protein Q&A system
- 使用方式是上传 PDB，再输入问题，得到文本回答

这意味着：

- 仓库主目标不是 protein design
- 也不是 protein generation
- 更不是 structure editing

### 3.2 它依赖外部权重很多

README 里明确要求用户额外下载：

- base model weight
- adapter weight
- lora weight
- ProteinMPNN

所以本地源码本身并不自洽。

更准确地说：

- 代码仓库是方法壳
- 真正让它跑起来的关键部分是外部权重

### 3.3 它的推理界面是 Web demo

README 推荐直接跑 [demo.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/demo.py)。

这再次说明仓库作者的主要交付物是：

- 一个“给定蛋白，问问题”的界面

而不是：

- 一个规范化训练框架
- 一个清晰的 research SDK

---

## 4. 数据到底长什么样

`Prot2Chat` 最有价值的一个地方，是它把训练任务定义得很具体。

本地示例数据在：

- [QA_data/test.json](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/QA_data/test.json)

我抽样后，数据项结构是：

```json
{
  "pdb": "O58276.pdb",
  "primaryAccession": "...",
  "conversations": [
    [
      "Using the protein structure ... assess its potential function ...",
      "After analyzing the structure and amino acid sequence ..."
    ]
  ]
}
```

因此它的训练单位不是“一个蛋白”，而是：

**一个蛋白 + 一组 conversation pairs**

这和一般 instruction tuning 很像，只不过每条数据还带一个 protein condition。

### 4.1 输入格式

每个 conversation 被包装成：

```text
Human: {question}
Assistant: {answer}
```

而不是 chat template JSON。

这在 [adapt_train_v.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/adapt_train_v.py) 里非常明显：

- prompt 部分是 `Human: ... Assistant: `
- 监督目标只覆盖 answer 部分

### 4.2 它训练的不是“蛋白理解的一切”

从 `test.json` 里的问题分布可以看出，任务更偏：

- 功能推断
- 亚细胞定位
- 家族级解释
- 结构和序列联合总结

而不是：

- 原子级活性位点解释
- binding pose planning
- enzyme mechanism design
- structure editing trace

这意味着你如果要把它迁移到 `COT_enzyme_design`，不能直接拿原 QA 数据来用。

你真正要借的是：

- “把蛋白 condition 注入 LLM”的机制

而不是：

- 原始 QA 任务本身

### 4.3 用第一条真实样本，手把手看数据长什么样

为了让初学者不只看到抽象 JSON，我直接用第一条真实样本做说明。

我实际检查到：

- `pdb = O58276.pdb`
- question 长度约 `174` 个字符
- answer 长度约 `178` 个字符

它在进入 tokenizer 之前，会先被拼成下面两段字符串。

第一段，prompt：

```text
Human: Using the protein structure and the following protein sequence as input, assess its potential function by comparing it to known proteins with similar sequences or structures:
Assistant:
```

第二段，answer：

```text
After analyzing the structure and amino acid sequence, the protein appears to be involved in ATP binding, ATP hydrolysis activity, based on its structure and sequence similarity.<|end_of_text|>
```

这两段字符串再被 tokenizer 编成 token id。

所以对一个完全初学者来说，你可以先记住这个最简单的事实：

- `Prot2Chat` 的文本侧并不神秘
- 它本质上就是一条 instruction-tuning 样本
- 只是这条样本旁边还挂着一个 `pdb`

### 4.4 这条样本对应的 PDB 在结构上有多大

我还直接检查了 [O58276.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/pdbs/O58276.pdb)：

- 总 `ATOM/HETATM` 行数约 `2658`
- `CA` 原子数 `321`

如果你是初学者，可以把 `CA` 原子数近似看成：

- 这条蛋白大约有 `321` 个残基

这也能帮助你理解为什么后面 `preprocess.py` 会把蛋白表示成：

- 长度约等于残基数的序列表示

而不是：

- 一堆没有顺序关系的原子点云

---

## 5. preprocess.py 做了什么

[preprocess.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/preprocess.py) 是整个仓库里最关键的底层文件之一。

它承担了一个非常重要的角色：

> 把原始 PDB 变成供 adapter 使用的蛋白 embedding。

### 5.1 读取结构

它用 `biotite`：

- 读 PDB
- 只保留氨基酸 backbone 原子 `N/CA/C/O`
- 提取链、序列和逐残基坐标

所以这里进入 ProteinMPNN 的不是完整 all-atom 结构，而是 backbone-centric 输入。

### 5.2 它没有自己学结构 encoder

这一点很重要。

`Prot2Chat` 没有自己设计一套全新的结构 encoder，而是直接复用了多个 ProteinMPNN 变体：

- vanilla model weights
- soluble model weights
- CA-only model weights

代码里一次性加载了 9 个 MPNN 模型：

- 6 个 full-backbone 版本
- 3 个 CA-only 版本

然后把它们的输出拼接起来，得到一个 `1152` 维残基表示。

这意味着 `Prot2Chat` 的“蛋白理解能力”很大程度上来自：

- ProteinMPNN 预训练结构表示

而不是：

- LLM 自己从原始 PDB 端到端学出来

### 5.3 它的 embedding 其实是 ensemble 式的

这也是一个很有意思的点。

单从工程角度看，这个做法很重：

- 加载 9 个 ProteinMPNN
- 每次推理都做一次 embedding ensemble

优点：

- 蛋白结构表示更稳
- 覆盖 CA-only / full-backbone / soluble bias

缺点：

- 预处理非常慢
- 工程依赖很多
- 路径和权重强耦合

### 5.4 它的最大工程问题：硬编码严重

`preprocess.py` 里最大的问题不是方法，而是工程可移植性。

它把很多路径直接写死成：

- `/data/zcwang/...`

包括：

- ProteinMPNN 权重路径
- 项目路径
- checkpoint 位置

这意味着：

- 原脚本不是“任何人 clone 即可运行”
- 更像作者自己的实验机脚本

对你来说，这个文件最值得借鉴的是：

- 结构如何转成 ProteinMPNN embedding

最不值得直接照搬的是：

- 整个文件的工程组织方式

---

## 6. adapter 的核心思想

`Prot2Chat` 的真正方法核心不在 README，而在：

- [adapt_train_v.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/adapt_train_v.py)
- [demo.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/demo.py)

### 6.1 核心结构

adapter 由几个关键部件组成：

1. `linear_proj`
- 把 ProteinMPNN embedding 从 `1152` 投影到 LLM hidden size

2. `DynamicPositionalEncoding`
- 给蛋白序列位置加位置编码

3. `learnable_queries`
- 一组固定数目的可学习 query token

4. `question_proj`
- 把问题文本 hidden state 投影到同一空间

5. `cross_attention`
- 用 query 去 attend 蛋白序列表示

6. `output_proj`
- 输出最终要拼到语言模型前面的 protein-conditioned token

### 6.2 最关键的点：query 受问题控制

这里最值得注意的不是“有 cross-attention”，而是：

> query 不是静态的；它会加上问题文本 hidden state。

也就是：

```text
queries = learnable_queries + projected_question_state
```

然后这些 queries 再去读取蛋白 embedding。

这件事非常关键，因为它意味着：

- 同一个蛋白
- 面对不同问题
- adapter 读出的 protein summary 会不同

这比简单平均池化或者固定投影强很多。

你在自己的 `COT_enzyme_design` 里最应该借的就是这一点：

- **文本决定如何读结构**

而不是：

- 文本和结构只是简单拼接

### 6.3 query 数量的含义

当前实现里默认：

- `num_queries = 256`

这说明作者不是只想要一个“全局蛋白向量”，而是想产生一段长度固定的 protein token prefix。

这段 prefix 会被拼到文本 token 前面，进入 causal LM。

因此，从 LLM 角度看，它收到的是：

```text
[protein_query_tokens][text_prompt_tokens]
```

这也是 Prot2Chat 真正的 multimodal 接口。

---

## 7. 训练脚本 adapt_train_v.py 真实在做什么

[adapt_train_v.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/adapt_train_v.py) 是训练核心，但它有两个层面：

1. 方法上很清楚
2. 工程上很粗糙

### 7.1 方法上，它在训练什么

训练目标可以写成：

```text
protein structure embedding + question
    -> adapter outputs
    -> prefix into LLM
    -> generate answer
```

loss 是标准 causal LM 的 next-token loss，但只在 answer 部分监督。

所以它不是 contrastive learning，也不是 classifier。

它本质上是：

- **prefix-conditioned autoregressive generation**

### 7.2 它如何构造 loss

数据里每条 conversation 先被拆成：

- prompt: `Human: question\nAssistant: `
- target: `answer<eos>`

然后：

- prompt token 不计 loss
- answer token 计 loss

这相当于普通 instruction tuning，但多了一段蛋白 prefix。

### 7.3 它如何得到 question state

训练时先单独把 prompt 输入 LLM：

- 取最后一层 hidden state
- 再取最后一个 token 的 hidden state

这个向量作为 `question_hidden_state` 输入 adapter。

这意味着：

- adapter 的文本条件不是整个 prompt token 序列
- 而是 prompt 的一个压缩表示

这是一种很务实的做法，但也有局限：

- 信息压得比较狠
- 对长问题可能不稳定

### 7.4 它训练哪些参数

当前脚本实际上会训练：

- adapter 参数
- model 参数

同时还用了 LoRA。

但工程上这段写法有点混乱，因为：

- 脚本里同时加载 base model
- 再加载 PeftModel
- 再单独优化 adapter

所以严格说，它是：

- `LLM + LoRA + adapter` 联合微调

而不是：

- 只训 adapter

### 7.5 它的数据加载方式

它把一个条目里的多轮 `conversations` 全部串起来，最后 padding 到统一长度。

但本地示例大多数其实是一问一答。

因此更准确地说：

- 代码支持多对 conversation
- 实际任务仍然更接近单问单答

### 7.6 这个脚本的问题

工程上最明显的问题有：

1. 路径硬编码极多
2. 缺少关键 import，脚本本身并不干净
3. 没有配置系统
4. 没有通用 checkpoint 规范
5. 没有 dataset abstraction
6. 没有清晰的 eval script

所以它更像：

- 作者实验用单机训练脚本

而不是：

- 可复用 research framework

### 7.7 `MultiModalDataset` 的真实输入输出契约

如果严格按 [adapt_train_v.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/adapt_train_v.py) 第 `52-116` 行走，`MultiModalDataset` 不是“简单把问答 token 化”这么粗。

单条原始样本至少包含：

```json
{
  "pdb": "O58276.pdb",
  "primaryAccession": "...",
  "conversations": [
    ["question_1", "answer_1"],
    ["question_2", "answer_2"]
  ]
}
```

它对每个 `conversation` 都做两次 tokenizer 调用：

1. prompt:

```text
Human: {question}
Assistant:
```

2. answer:

```text
{answer}<|end_of_text|>
```

然后把这两段拼接起来，并构造三种监督相关张量：

- `input_ids`
- `attention_mask`
- `target_mask`

这里 `target_mask[x:-1] = 1`，其中 `x` 是 prompt 的 token 长度，所以它明确表示：

- prompt token 不参与 loss
- answer 正文 token 参与 loss
- 最后一个 token 位置不直接置 1

除此之外，它还保留一份只包含 prompt 的张量：

- `p_input_ids`
- `p_attention_mask`

这份 prompt-only 张量不是用来做主 loss 的，而是专门给 `question_hidden_state` 分支用的。

最终，`__getitem__()` 返回的真实结构是：

```python
{
    "pdb": str,
    "input_ids": LongTensor[max_length],
    "attention_mask": LongTensor[max_length],
    "target_mask": LongTensor[max_length],
    "p_input_ids": LongTensor[variable_len],
    "p_attention_mask": LongTensor[variable_len],
}
```

最关键的细节在于：

- `input_ids / attention_mask / target_mask` 会 pad/truncate 到固定 `max_length`
- `p_input_ids / p_attention_mask` 不会被 pad 成统一长度

这直接解释了脚本为什么把 `batch_size` 固定成 `1`。

只要 `p_input_ids` 还是变长一维张量：

- `batch_size > 1` 时默认 `DataLoader` collate 就很容易失败

所以这里不是“作者偏好小 batch”，而是实现本身就在依赖：

- `batch_size = 1`
- `accumulation_steps = 16`

来拼出更大的 effective batch。

### 7.8 `target_mask` 和 shift CE 的组合到底监督了什么

训练时后面又做了：

```python
labels = torch.where(target_mask == 1, input_ids, -100)
shift_logits = logits[..., :-1, :]
shift_labels = labels[..., 1:]
```

所以真实监督语义是：

- LM 的输入里包含 prompt 和已生成 answer 前缀
- loss 只对 answer token 的 next-token prediction 计算
- prompt 本身不计 loss
- protein prefix 也不直接对齐标签

因此 Prot2Chat 的训练目标可以更准确地写成：

```text
maximize log p(answer | prompt, protein_prefix(prompt, pdb))
```

而不是：

- 分类
- 对比学习
- 检索打分

它本质上是标准自回归语言建模，只是前面插了一个由蛋白和问题共同决定的软前缀。

### 7.9 训练 forward 的逐步张量流

如果把 [adapt_train_v.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/adapt_train_v.py) 的训练主循环改写成更容易理解的伪代码，它是：

```python
for batch in dataloader:
    h_state = LM(prompt_only_tokens).hidden_states[-1][:, -1, :]
    protein = preprocess.get_mpnn_emb(pdb)         # [L, 1152]
    protein = pad_or_crop(protein, 512)            # [512, 1152]
    prefix = adapter(protein, h_state)             # [256, 4096]
    text_emb = embed_tokens(input_ids)             # [T, 4096]
    full_emb = concat(prefix, text_emb)            # [256 + T, 4096]
    logits = LM(inputs_embeds=full_emb).logits     # [256 + T, V]
    logits = logits[:, 256:, :]                    # 去掉 prefix 位置
    loss = CE(shift(logits), shift(labels))
```

更细一点的真实张量形状是：

- `h_state`: `[B, 4096]`
- `batch_MPNN_outputs`: `[B, 512, 1152]`
- `adapter_outputs`: `[B, 256, 4096]`
- `inputs_embeds`: `[B, T, 4096]`
- 拼接后 `inputs_embeds`: `[B, 256 + T, 4096]`
- `outputs.logits`: `[B, 256 + T, vocab_size]`
- 切掉前缀后：`[B, T, vocab_size]`

这里最重要的架构事实是：

- adapter 输出不是单个 pooled vector
- 而是长度固定为 `256` 的 protein token prefix

从 LLM 视角看，它看到的是：

```text
[protein_prefix_1 ... protein_prefix_256][Human: ... Assistant: ...]
```

这也是 Prot2Chat 最核心的多模态接口。

### 7.10 梯度到底能流到哪里

这个问题如果不拆开，会很容易误判成“全链端到端”。

真实情况要分 4 条路径：

1. `preprocess.get_mpnn_emb(...)`
- 内部 9 个 ProteinMPNN 都被冻结
- 输出只是给 adapter 用的外部结构表示
- 没有梯度回传到 ProteinMPNN

2. `question_hidden_state` 分支
- 这一步被放在 `torch.no_grad()` 里
- 所以 prompt 编码路径本身不参与反向传播

3. adapter 分支
- 这部分有梯度
- loss 会从 `adapter_outputs` 回到 adapter 参数

4. answer-generation 分支
- 这部分有梯度
- 因为 `inputs_embeds -> LM -> logits -> CE` 是正常计算图

所以最准确的说法不是：

- “文本和蛋白全部端到端微调”

而是：

- **ProteinMPNN 冻结**
- **question state 作为无梯度侧条件**
- **adapter 和 LM 的回答路径参与训练**

这是一种半端到端注入结构，不是严格意义上的结构编码器到语言模型的全链可微训练。

### 7.11 它到底训练了哪些参数

表面上看，optimizer 写的是：

```python
optimizer = Adam([
    {"params": adapter.parameters(), "lr": 1e-4},
    {"params": model.parameters(), "lr": 1e-4},
])
```

所以至少可以确认：

- adapter 参数肯定被优化
- `PeftModel` 包装后的 `model.parameters()` 也进入了优化器

但这份脚本在 LoRA 配置上并不完全干净：

- 先手动新建了一个 `LoraConfig`
- 又从 checkpoint 路径读了 `PeftConfig`
- 还修改了 `peft_config.inference_mode`
- 但真正传给 `PeftModel.from_pretrained()` 的却是手动建的 `config`

因此严谨一点不能直接断言：

- “这里只训练 LoRA，不会动 base model”

作者的意图显然是：

- `LLM + LoRA + adapter` 联合微调

但本地这份脚本没有提供一套足够清楚的：

- `print_trainable_parameters()`
- 参数冻结检查
- optimizer param-group 可视化

所以工程上它是模糊的。

### 7.12 混合精度、batch 策略和保存策略

训练策略本身也值得拆开讲，因为这些细节会直接影响复现。

脚本当前是：

- `batch_size = 1`
- `accumulation_steps = 16`
- `num_epochs = 2`
- 蛋白 embedding 长度固定到 `512`
- 文本样本长度固定到 `1024`
- `autocast(..., dtype=torch.float16)`
- `GradScaler()`

保存和验证节奏是：

- 每 `10000` step 保存一次 adapter/optimizer 和 LoRA/LM
- 每 `20000` step 做一次验证
- 验证最多跑 `5000` 个 batch 就提前停

这说明它是很典型的：

- 单机长跑实验脚本
- 不是带完整 trainer 抽象的工程系统

还要特别指出一个性能问题：

- 每个训练 step 都在循环里调用 `preprocess.get_mpnn_emb()`
- 也就是每次都在线从 PDB 重新算 ProteinMPNN ensemble embedding

所以这个系统的训练瓶颈并不只是 LM forward，还包括：

- PDB 读取
- biotite 解析
- 9 个 ProteinMPNN 前向

从研究原型角度可以理解；从稳定训练框架角度，这非常重。

### 7.13 这份训练脚本最值得借的，不是工程，而是训练语义

如果把工程噪音全部剥掉，它最有价值的东西其实很简单：

```text
question -> question state
protein -> conditioned prefix
prefix + prompt -> answer
```

也就是：

- 先让问题决定“该如何读蛋白”
- 再把蛋白读成一段固定长度前缀
- 最后用标准语言建模 loss 学答案

这套训练语义非常清楚，也是 Prot2Chat 真正有迁移价值的部分。

---

## 8. demo.py 真实推理路径

[demo.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/demo.py) 是整个仓库最清楚的推理定义。

它的流程非常直接：

1. 读 PDB
2. 用 `preprocess.get_mpnn_emb()` 得到蛋白 embedding
3. 把问题 prompt 输入 LLM，取最后 token hidden state
4. 把蛋白 embedding 和 question hidden state 输入 adapter
5. 得到 protein prefix tokens
6. 把 protein prefix tokens 和文本 token embeddings 拼接
7. 调 `model.generate()`
8. 解码 answer

这个流程很适合你理解 Prot2Chat 的本体。

### 8.1 它本质上是 prefix injection

这里没有修改 LLM 主干结构。

adapter 的输出直接拼到词向量前面：

```text
combined_embeds = [protein_embedding_from_adapter ; text_embeddings]
```

也就是说：

- LLM 不知道自己在看“蛋白”还是“词”
- 它只知道输入前面多了一段 prefix embedding

这是一种典型的“软前缀条件化”思路。

### 8.2 它为什么能工作

因为 adapter 被训练成把蛋白信息编码成：

- LLM 可以消费的 hidden token 序列

这比直接喂数值特征要更自然。

### 8.3 它的限制

这个方法适合：

- 文本问答
- 文本描述
- function summarization
- question-conditioned protein interpretation

但不适合：

- 原子坐标生成
- 结构编辑轨迹生成
- 中间 PDB reasoning
- enzyme design search

因为它没有：

- 结构解码器
- 中间对象 memory
- verifier
- 结构 proposal 机制

### 8.4 `generate_answer()` 的真实输入输出定义

如果把 [demo.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Chat/prot2chat/demo.py) 第 `163-215` 行改写成接口文档，它的函数签名其实可以理解成：

```python
def generate_answer(pdb_file_path: str, question: str) -> str
```

其中：

- 输入 1：`pdb_file_path`
  - 必须是本地 `.pdb` 文件路径
  - 结构会被 `preprocess.get_mpnn_emb()` 读成 `[L, 1152]` 的残基 embedding

- 输入 2：`question`
  - 被包装为 `Human: {question}\nAssistant: `
  - 先送进 LLM 得到最后 token hidden state

- 中间隐变量：
  - `protein_vector`: `[1, 512, 1152]`
  - `question_hidden_state`: `[1, 4096]`
  - `protein_embedding`: `[1, 256, 4096]`
  - `inputs_embeds`: `[1, T, 4096]`
  - `combined_embeds`: `[1, 256 + T, 4096]`

- 输出：
  - 纯文本 answer
  - 不输出 logits
  - 不输出 attention map
  - 不输出 protein prefix

这说明 demo 层暴露给用户的实际上只是：

- `PDB + question -> answer text`

而不是：

- 任何可解释的中间状态

### 8.5 推理时的生成配置和它的含义

`demo.py` 里真正调用 `generate()` 的配置非常朴素：

```python
generated_ids = model.generate(
    inputs_embeds=combined_embeds,
    attention_mask=combined_attention_mask,
    pad_token_id=tokenizer.eos_token_id,
    max_new_tokens=128
)
```

注意这里**没有**显式设置：

- `temperature`
- `top_p`
- `do_sample`
- `num_beams`

所以这份 demo 本质上是在用模型默认解码策略，通常等价于偏保守的 greedy/近 greedy 生成。

这会带来两个现实后果：

1. 它更像问答系统，而不是探索式生成系统
2. 输出稳定性可能还可以，但多样性很低

另外，`response = tokenizer.decode(generated_ids[0], skip_special_tokens=True)` 之后，它再手工按 `"Assistant:"` 做切分。

这也说明：

- 输出后处理是字符串级的
- 不是 structured decoding
- 更不是 tool-calling 或 schema-constrained generation

### 8.6 demo 和训练脚本之间的一个重要不一致

`demo.py` 里 adapter 类直接内建了 `question_proj`，也就是它部署时默认使用的是“问题条件化 adapter”版本。

但训练脚本里是先定义：

- `ProteinStructureSequenceAdapter`

再包一层：

- `modifyProteinStructureSequenceAdapter`

然后从旧 checkpoint 迁移到新 adapter。

这说明作者的研发路径大致是：

1. 先做了不带 question-conditioning 的 adapter
2. 后来又加了 question-conditioned query
3. 最终 demo 部署的是后者

这点很重要，因为它说明 question-conditioning 不是装饰，而是他们自己也认为必要的架构升级。

### 8.7 如果你以后真要从零跑一次 Prot2Chat，顺序应该是什么

如果你是完全初学者，我建议你把“跑 Prot2Chat”拆成下面 5 步，而不是直接点开 `adapt_train_v.py`。

第 1 步：先准备依赖
- 你至少需要能 import：
  - `torch`
  - `transformers`
  - `peft`
  - `biotite`

第 2 步：先准备权重
- base causal LM
- LoRA 权重
- adapter 权重
- ProteinMPNN 及其 9 个 checkpoint

第 3 步：先只跑 `preprocess.py`
- 确认一个 PDB 能被成功读成 `[L, 1152]` 的 embedding
- 如果这一步不过，后面都不用看

第 4 步：再跑 `demo.py`
- 确认：
  - question hidden state 能取出来
  - adapter 能把蛋白变成 `[256, 4096]` 前缀
  - `generate()` 能返回字符串答案

第 5 步：最后才看 `adapt_train_v.py`
- 因为训练脚本最重、最脆弱、依赖最多

这也是我给初学者最现实的建议：

- **先证明推理链条能通，再碰训练**

不要一开始就被 `adapt_train_v.py` 的长脚本淹没。

---

## 9. Prot2Chat 真正的优点

如果把它放到你的项目背景里，Prot2Chat 的优点非常明确。

### 9.1 文本控制结构读取

它最强的地方不是“懂蛋白”，而是：

> 用问题来调节对蛋白结构的读取方式。

这正适合你的 agentic 体系中：

- `requirement text`
- `current reasoning state`
- `current object`

之间的条件交互。

### 9.2 它说明了一个重要事实

对于 protein-language 系统，不一定要：

- 让 LLM 直接看原始 PDB token

也可以：

- 先由专业蛋白编码器提结构 embedding
- 再用 adapter 注入到 LLM

这是一个非常值得继承的思路。

### 9.3 它的 adapter 非常容易迁移

你完全可以把这个 adapter 思路迁移到：

- `Z -> E`
- `E -> object proposal`
- `object verifier explanation`
- `grounded CoT generation`

这些任务上。

换句话说，它更像一个：

- **text-to-structure-conditioning bridge**

而不是问答专用技巧。

---

## 10. Prot2Chat 的硬伤

Prot2Chat 值得借鉴，但不能神化。

### 10.1 它不是生成模型

这是最大的边界。

它输出的是：

- 自然语言答案

不是：

- 新蛋白序列
- 新结构
- 新 PDB

所以你不能直接把 Prot2Chat 当成：

- text-to-protein model

### 10.2 它没有显式中间状态

Prot2Chat 的推理路径里没有：

- `E`
- `S2`
- `S3`
- `S4`
- `Q_seq`
- `S5`

它只有：

- 输入蛋白
- 输入问题
- 输出回答

所以它不具备 agentic design 所需的：

- memory
- branch
- rollback
- multi-object trace

### 10.3 它对外部结构 encoder 高度依赖

没有 ProteinMPNN embedding，它几乎就没有蛋白侧能力。

这意味着如果你未来的任务不是：

- “给定蛋白，做解释”

而是：

- “生成新的结构对象”

那 Prot2Chat 只能做前端条件层，不能做主干。

### 10.4 工程成熟度不高

如果从“可复用研究代码”标准看，这个仓库的问题比较明显：

- 硬编码路径
- 缺少统一 config
- 训练脚本风格不整洁
- 依赖外部环境很多

所以它更适合：

- 学方法

不太适合：

- 直接拿来当长期工程底座

---

## 11. 对你的项目到底有什么价值

这是最关键的一节。

如果你的目标是：

```text
输入文本需求
-> 产生 grounded CoT
-> 产生中间 PDB
-> 用中间 PDB 指导后续生成
-> 直到最终结构
```

那么 Prot2Chat 最有价值的是以下三点。

### 11.1 价值一：作为 text-conditioning adapter

这是最直接的用途。

你完全可以把 Prot2Chat 式 adapter 用在：

- `requirement text -> condition object proposer`
- `current thought -> read current structure object`
- `verifier question -> structure explanation`

本质就是：

- 文本不直接生成结构
- 文本先控制如何读取结构

### 11.2 价值二：作为 grounded CoT explanation layer

你未来系统里每一步都会有：

- 当前对象
- 当前文本理由

那 Prot2Chat 很适合用来做：

- “针对当前对象写 grounded explanation”

例如：

- 输入 `step3.pdb + question`
- 输出 pocket 分析文本

这和你 `cot_example` 的 step2/3/4/5 非常接近。

### 11.3 价值三：作为 policy 的观察编码器

在 agentic 框架里，policy 每一步都要观察当前对象。

Prot2Chat 的 adapter 思想可以被重写成：

- `text query`
- `structure observation`
- `query-conditioned structure tokens`

然后交给 policy backbone。

这对你的 `DesignAgent` 很有价值。

---

## 12. 不该怎么用 Prot2Chat

为了避免走偏，有几件事必须说清楚。

### 12.1 不要让它负责生成 PDB

Prot2Chat 没有这个能力边界。

### 12.2 不要把 ProteinMPNN embedding 当作最终结构 memory

ProteinMPNN embedding 适合：

- 做结构条件输入

但不适合替代：

- 显式中间 PDB 对象

你的体系里，PDB artifact 必须真的保存下来，不能只有一个 embedding。

### 12.3 不要把 QA 数据当成 design trace 数据

`Prot2Chat` 的 conversations 和你的 grounded CoT 轨迹不是一回事。

前者是：

- 问答

后者应当是：

- 有对象依赖的 execution trace

所以迁移时一定要重构数据格式。

---

## 13. 如果我要把 Prot2Chat 并进 COT_enzyme_design，我会怎么做

我会做非常有限、但非常明确的迁移。

### 13.1 保留的部分

保留：

- adapter 思想
- question-conditioned query
- protein embedding -> token prefix 的接口

### 13.2 重写的部分

重写：

- 数据 schema
- 训练脚本
- 结构输入接口
- evaluation
- checkpoint 管理

### 13.3 不使用的部分

不直接使用：

- 原始 QA 训练集
- 原始 demo web 逻辑
- 原始硬编码 preprocess 路径

---

## 14. 这次我补的脚本为什么这样写

为了让你真正能用这个 repo，而不是只会读作者脚本，我额外补了：

- [train_prot2chat_adapter.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/scripts/train_prot2chat_adapter.py)
- [infer_prot2chat.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/scripts/infer_prot2chat.py)

这两份脚本相对原仓库，主要做了 5 个修正：

1. 去掉硬编码绝对路径
2. 把 dataset、PDB 路径、base model、LoRA、保存目录都参数化
3. 支持 embedding cache
4. 保留 Prot2Chat adapter 结构，但工程组织更清晰
5. 推理入口直接支持命令行，而不是只能跑 Flask demo

这些脚本不是论文官方脚本，而是：

- **面向你当前工程的可复用包装层**

---

## 15. 对 Prot2Chat 的最终判断

我对这个仓库的最终评价是：

### 15.1 从论文方法角度

它有一个很值得借鉴的核心：

- **问题驱动的结构读取**

这点很强，也很适合迁移。

### 15.2 从工程实现角度

它的代码更像：

- 作者实验脚本集合

而不是：

- 可直接扩展的大型工程底座

### 15.3 从你当前课题角度

它不是主生成器。

最适合它的位置是：

- `text-conditioning adapter`
- `grounded explanation head`
- `policy observation encoder`

最不适合它的位置是：

- `PDB generator`
- `agentic design controller`
- `structure proposal backend`

---

## 16. 一句话总结

`Prot2Chat` 最重要的价值，不是它回答了多少蛋白问题，而是它证明了一件事：

> **蛋白结构可以先被专用结构模型编码，再通过 query-conditioned adapter 注入语言模型，从而实现“文本决定如何读结构”。**

这正是你后续 agentic enzyme design 体系里最值得继承的一层。
