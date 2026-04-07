# BioReason-Pro、Prot2Chat、ProtTeX 三仓库模型与训练对比解读

## 1. 结论先看

如果只看这 3 个仓库当前本地可见的实现与默认脚本，可以先下结论：

- **BioReason-Pro** 是三者里**模型设计最复杂、正式训练流程最完整、总体训练成本最高**的方案。
- **Prot2Chat** 的整体工程规模小于 BioReason-Pro，但它在训练时会**在线计算 ProteinMPNN 结构 embedding**，因此**单步训练开销很重**，训练效率明显受结构预处理拖累。
- **ProtTeX** 当前本地仓库里的训练是**最轻量**的：底座虽也是 8B 级 LLaMA，但训练方式是**纯文本侧 LoRA SFT**，而且默认只有 **8 条 train + 2 条 val smoke 数据**，所以它跑得非常快，成本也最低。

更精确一点地说：

- **按“方法设计本身”的复杂度**：`BioReason-Pro > Prot2Chat > ProtTeX`
- **按“当前仓库默认脚本实际跑起来的总成本”**：`BioReason-Pro >> Prot2Chat >>> ProtTeX(smoke)`
- **按“训练吞吐/效率”**：`ProtTeX` 最高，`Prot2Chat` 最低，`BioReason-Pro` 介于“工程化更强”与“模型更重”之间

需要特别说明：

- `ProtTeX` 仓库原始 README 主要给的是推理流程，不提供完整 LLM 训练脚本；当前本地可跑的 `scripts/train_prottex.py` 是后补的 LoRA 训练入口。
- `ProtTeX` 当前本地训练数据不是论文级正式训练集，而是 **smoke 数据**，所以如果把它和另外两者的“正式训练”直接按 wall-clock 横比，会明显低估 ProtTeX 真正论文训练所需的资源。
- 下文中的“成本差多少”主要基于仓库里的**模型结构、默认超参数、数据规模、是否在线做结构编码、是否多阶段训练**来估算，而不是统一 GPU-hour 实测值，因为仓库里没有三者可直接对齐的完整训练日志。

---

## 2. 三者的模型设计

### 2.1 BioReason-Pro

BioReason-Pro 是一个**真正的多模态蛋白推理 LLM**。它不是把蛋白结构简单转成一串离散 token 再喂给语言模型，而是同时引入：

- 文本主干 LLM：`Qwen/Qwen3-4B-Thinking-2507`
- 蛋白编码器：`ESM3` 或 `ESM-C`
- GO 图编码器：单独的 GO graph encoder
- 两个投影层：
  - `protein_projection`
  - `go_projection`

它的关键设计不是“把结构文本拼进 prompt”，而是：

- 先用 ESM3/ESM-C 得到蛋白 embedding
- 再把 embedding 投到文本模型 hidden space
- 最后在文本输入中找到特殊 token 位置，**用蛋白/GO embedding 替换这些 token 的 embedding**

这意味着 BioReason-Pro 的多模态融合是**连续表示级别**的，而不是纯文本模板级别的。它保留了更多结构与 GO 图信息，也让训练流程更复杂。

从本地模型配置看，BioReason-Pro 的文本主干是 4B 级 Qwen：

- `hidden_size = 2560`
- `num_hidden_layers = 36`
- `num_attention_heads = 32`
- `intermediate_size = 9728`
- `vocab_size = 151671`

从能力定位上看，它更像“蛋白功能推理系统”，而不是单纯的结构问答器。

### 2.2 Prot2Chat

Prot2Chat 的核心思想是：把蛋白结构先转成一串**连续的 residue-level 向量**，再压缩成一段可被 LLM 消化的“protein prefix”。

它的主体由三部分组成：

- 文本底座：LLaMA 架构 8B 级模型
- 结构表征：`ProteinMPNN` 产生的 embedding
- 中间桥接模块：`ProteinStructureSequenceAdapter`

`ProteinStructureSequenceAdapter` 的关键超参数是：

- `input_dim = 1152`
- `output_dim = 4096`
- `num_heads = 16`
- `num_queries = 256`
- `max_len = 512`

这意味着 Prot2Chat 的典型流程是：

1. 对 PDB 结构在线提取最多 512 个 residue embedding。
2. 通过 adapter 映射到 LLaMA 的 hidden size。
3. 用 256 个 learnable queries 通过 cross-attention 从结构向量中提炼出 256 个 prefix embedding。
4. 再把这 256 个蛋白 prefix 与文本问句一起送入 LLM。

和 BioReason-Pro 相比，Prot2Chat 也是“连续表示注入”，但它没有 GO 图分支，也没有 BioReason-Pro 那样完整的多模态控制器；它本质上是一个**ProteinMPNN + Adapter + LoRA-LLaMA 的结构问答系统**。

从本地配置看，Prot2Chat 的文本底座是 LLaMA 8B 级：

- `hidden_size = 4096`
- `num_hidden_layers = 32`
- `num_attention_heads = 32`
- `intermediate_size = 14336`
- `vocab_size = 128256`

### 2.3 ProtTeX

ProtTeX 的设计和前两者很不一样。它不在训练时实时跑大型结构编码器，也不把连续 embedding 直接插入 LLM hidden states。它采用的是：

- 底座：LLaMA 架构 8B 级模型
- 结构离散化：`ProToken`
- 输入方式：把蛋白序列 token 和结构 token 直接写进 prompt 文本

在 `function_inference.py` 里，prompt 模板是：

- `< protein sequence>...</ protein sequence>`
- `< protein structure>...</ protein structure>`

也就是说，ProtTeX 把结构信息先离线离散化成“结构词表 token”，再把它们和序列一起作为上下文交给 LLM。这种设计的好处是：

- 训练和推理都更像标准文本 SFT / generation
- 不需要在训练 loop 里实时跑大结构编码器
- 更容易复用 HuggingFace/PEFT 标准训练栈

从本地配置看，ProtTeX 的主干也是 LLaMA 8B 级：

- `hidden_size = 4096`
- `num_hidden_layers = 32`
- `num_attention_heads = 32`
- `intermediate_size = 14336`
- `vocab_size = 128832`

所以三者里，**ProtTeX 是“结构先 token 化，再做文本建模”**；而 BioReason-Pro 和 Prot2Chat 更偏向“结构先编码成连续向量，再桥接到 LLM”。

---

## 3. 三者的训练方式

### 3.1 BioReason-Pro：两阶段、多模块、正式工程化训练

BioReason-Pro 的训练是三者里最完整、最工程化的：

- 使用 `train_protein_llm.py` 作为正式训练入口
- 使用 PyTorch Lightning
- 支持 DDP / 多 GPU / 多节点
- 支持 LoRA、QLoRA、Unsloth、bf16、Flash Attention
- 使用 **Stage 1 + Stage 2** 两阶段训练

它的两阶段含义很明确：

- **Stage 1**
  - 冻结文本模型
  - 训练 `protein_projection`
  - 训练 `go_projection`
  - 训练 `go_encoder`
  - 结束后保存 `projector_weights.pt`、`go_projection_weights.pt`、`go_encoder_weights.pt`
- **Stage 2**
  - 载入 Stage 1 的投影层和 GO 编码器权重
  - 对文本模型做 LoRA 微调
  - 与 projector / GO 分支联合训练

默认训练脚本还能看出它的资源预期明显高于另外两者：

- staged 脚本示例是 `2 nodes × 8 GPUs`
- local 脚本默认也是 `NUM_GPUS=4`
- `MAX_LENGTH_TEXT = 10000`
- `MAX_LENGTH_PROTEIN = 2000`
- LoRA 默认是 `rank=128, alpha=256`

这说明它不是“小样本轻量微调脚本”，而是面向正式大规模训练的。

### 3.2 Prot2Chat：Adapter + LoRA 联合训练，但在线结构预处理很重

Prot2Chat 当前本地训练入口是 `prot2chat/adapt_train_v.py`，它已经被整理成可直接运行的 CLI 版本。训练对象包括：

- `adapter` 全量训练
- LLaMA 上的 `LoRA`

LoRA 配置相对标准：

- `r = 8`
- `alpha = 16`
- `target_modules = ["q_proj", "v_proj"]`
- `dropout = 0.1`

默认 shell 脚本超参数大致是：

- `BATCH_SIZE = 1`
- `NUM_EPOCHS = 2`
- `GRAD_ACCUMULATION = 16`
- `MAX_TEXT_LENGTH = 1024`
- `MAX_PROMPT_LENGTH = 512`
- `MAX_PROTEIN_LENGTH = 512`

它最大的效率问题在于：**训练 loop 内会对每个样本实时调用 `preprocess.get_mpnn_emb(...)`**。也就是说，结构 embedding 不是预先离线缓存成训练特征，而是训练时现算。这会带来几个直接后果：

- GPU/CPU 都要为结构预处理买单
- I/O 压力大
- step time 被 PDB 解析和 ProteinMPNN 前向拖慢
- 小 batch 下吞吐更差

所以 Prot2Chat 虽然在整体设计上没有 BioReason-Pro 那么复杂，但它的**训练效率并不高**，尤其是在没有缓存 embedding 的前提下。

### 3.3 ProtTeX：标准 HuggingFace LoRA SFT，当前本地数据极小

ProtTeX 当前本地可用训练入口是 `scripts/train_prottex.py`，这是一条很标准的 HuggingFace `Trainer` + PEFT LoRA 微调流程：

- 底座模型加载
- 可选 gradient checkpointing
- LoRA 挂接到 `q_proj,v_proj`
- 读 `jsonl` prompt/response 数据
- 用 `Trainer` 做 SFT

默认设置大致是：

- `num_train_epochs = 3`
- `per_device_train_batch_size = 1`
- `gradient_accumulation_steps = 16`
- `learning_rate = 2e-4`
- `max_length = 1024`
- 默认开启 `gradient_checkpointing`

本地训练日志已经给出实际可训练参数量：

- `trainable params = 3,407,872`
- `all params = 8,038,387,712`
- `trainable% = 0.0424`

但当前真正决定它“为什么训练几秒就结束”的，不是脚本太激进，而是数据太少：

- `train_data/prottex_smoke_train.jsonl` 只有 **8 条**
- `train_data/prottex_smoke_val.jsonl` 只有 **2 条**

所以 ProtTeX 当前本地训练，本质上只是一个**验证训练链路通不通的 smoke run**。

---

## 4. 相同点

三者虽然差异很大，但也有几个明显共同点。

### 4.1 都是“蛋白信息 + 生成式 LLM”的路线

三者都不是传统分类器，而是把蛋白任务转成“给上下文，然后让模型生成回答/推理/描述/设计结果”的范式。它们的输出都更接近：

- function reasoning
- QA / instruction following
- 可解释文本生成

### 4.2 都把结构信息引入了语言模型

区别只在于引入方式不同，但三者都不是只看氨基酸序列：

- BioReason-Pro：ESM3/ESM-C 连续 embedding + GO 图 embedding
- Prot2Chat：ProteinMPNN 连续 embedding
- ProtTeX：ProToken 离散结构 token

### 4.3 都采用参数高效微调思路，而不是全量重训底座

- BioReason-Pro Stage 2 使用 LoRA
- Prot2Chat 使用 LoRA
- ProtTeX 当前本地训练也使用 LoRA

这说明三者都默认接受一个现实：底座 LLM 很大，全量微调太贵，因此需要 PEFT。

---

## 5. 关键不同点

### 5.1 结构表示层次不同

这是三者最本质的差别：

- **BioReason-Pro**：结构和 GO 都以**连续 embedding**进入模型，融合最深。
- **Prot2Chat**：结构也是连续 embedding，但只通过一个 adapter 压缩成 protein prefix，没有 GO 图或更复杂的多分支推理模块。
- **ProtTeX**：结构先被离散 token 化，再像普通文本一样进入 LLM，融合最浅，但训练最简单。

### 5.2 训练复杂度不同

- **BioReason-Pro**：两阶段训练，多模块协同，训练逻辑最复杂。
- **Prot2Chat**：单阶段，但联合训练 adapter 和 LoRA，且在线结构编码拖慢训练。
- **ProtTeX**：最像标准文本 SFT，训练逻辑最简单。

### 5.3 数据规模与监督形态不同

- **BioReason-Pro**
  - README 明确给出 **133,492 proteins / 3,135 organisms**
  - 监督是 reasoning traces、GO 相关信息、多种生物学上下文
- **Prot2Chat**
  - 本地 `train.json` 为 **4,845** 条
  - `val.json` 为 **538** 条
  - 样本主要是 `pdb + conversations`
- **ProtTeX**
  - 当前本地默认训练集只有 **8 train + 2 val**
  - 且样本是非常简化的 prompt/response

### 5.4 工程成熟度不同

- **BioReason-Pro** 更像完整研究训练系统，支持多节点、多阶段、缓存、Lightning。
- **Prot2Chat** 更像“研究型原型 + 可运行训练脚本”，但很多效率问题需要用户自己继续工程化。
- **ProtTeX** 原仓库主要聚焦推理与任务脚本；当前本地训练链路已经能跑，但从公开仓库看，并没有像 BioReason-Pro 那样完整公开正式训练体系。

---

## 6. 训练效率与成本比较

这一部分分两层看：**方法设计层面** 和 **当前本地仓库实际层面**。

### 6.1 从方法设计看，谁更贵

如果只看“方法本身”：

- **BioReason-Pro 最贵**
- **Prot2Chat 次之**
- **ProtTeX 最省**

原因如下。

#### BioReason-Pro 为什么最贵

BioReason-Pro 的成本高，不是因为它的文本主干最大。事实上它的 Qwen 主干是 4B，比 Prot2Chat/ProtTeX 的 8B LLaMA 底座还小。但它总体最贵，原因在于：

- 有 **ESM3/ESM-C** 蛋白编码器
- 有 **GO graph encoder**
- 有 protein / GO 两路 projection
- 有 **两阶段训练**
- 训练数据量远大于另外两者
- 默认上下文长度很大：`MAX_LENGTH_TEXT=10000`
- staged 训练脚本直接按多节点多 GPU 规模设计

另外，BioReason-Pro 的 Stage 2 LoRA 本身也不轻。按仓库里的默认设置：

- Qwen3-4B
- 36 层
- LoRA `rank=128`
- target modules 为 `q/k/v/o/gate/up/down`

粗略估算仅文本侧 LoRA 的可训练参数就约为：

- **264,241,152**

而且这还**没有把** `protein_projection`、`go_projection`、`go_encoder` 算进去。

所以，BioReason-Pro 虽然不是最大底座，但它是**端到端训练预算最高**的方案。

#### Prot2Chat 为什么是中高成本

Prot2Chat 的文本底座是 8B LLaMA，底座比 BioReason-Pro 更大；但它没有 GO 图编码器，也没有两阶段训练，因此总体系复杂度低于 BioReason-Pro。

不过 Prot2Chat 有两个很贵的点：

- 结构 embedding 训练时在线计算
- adapter 本身参数不小

按 `ProteinStructureSequenceAdapter` 的结构估算：

- adapter 参数约 **106,483,712**

再加上它的 LoRA：

- LLaMA-8B、32 层、`q_proj/v_proj`、`r=8`
- 可训练参数约 **3,407,872**

合起来 Prot2Chat 当前训练时真正会更新的参数量大约是：

- **109,891,584**

这比 ProtTeX 当前 LoRA 训练的 **3,407,872** 高了约 **32 倍**。

所以 Prot2Chat 的典型成本特征是：

- **总体系没有 BioReason-Pro 那么重**
- 但**单步训练不便宜**
- 且由于在线结构编码，**吞吐效率偏差**

#### ProtTeX 为什么最省

ProtTeX 的结构信息在进入 LLM 之前就已经被 `ProToken` 离散化了，因此训练环节只需要做标准的 token 序列建模，不必在训练 loop 内额外跑大型结构编码器。

当前本地训练脚本的可训练参数量只有：

- **3,407,872**

这和一个标准的 `q_proj,v_proj` 小 rank LoRA 基本一致。

从方法论上讲，ProtTeX 最大的省钱点就是：

- 把结构建模负担尽可能前移到**离线 token 化**
- 把主训练过程退化为**普通文本 SFT**

因此它天然更适合低成本实验、快速迭代和小资源环境。

### 6.2 从当前本地仓库默认脚本看，谁跑起来更快

如果直接按当前仓库默认数据和脚本来跑，差距会更夸张。

#### ProtTeX 当前本地是最低成本

当前本地默认训练集只有：

- train: **8**
- val: **2**

所以它几秒钟就能跑完 3 个 epoch 是正常现象，不代表它“学完了正式任务”，只代表：

- 训练链路通了
- 数据极少
- LoRA 参数量小

#### Prot2Chat 当前本地通常会比 ProtTeX 高出数百倍到上千倍量级

只按本地默认样本数比较：

- Prot2Chat train: **4,845**
- ProtTeX smoke train: **8**

样本数就已经差了约：

- **606 倍**

再叠加：

- Prot2Chat 每步在线跑 `get_mpnn_emb(...)`
- Prot2Chat 还要训练 1 亿级 adapter 参数

因此如果按“当前默认脚本直接开跑”的真实成本看，Prot2Chat 相对当前 smoke 版 ProtTeX，通常不是 2 倍 3 倍的差别，而是**数百倍到上千倍级别**更合理。

#### BioReason-Pro 相对当前 smoke ProtTeX 是至少数量级碾压

如果拿 BioReason-Pro 的正式训练规模去和当前本地 smoke ProtTeX 比：

- 数据量：`133,492 / 8 ≈ 16,687`
- 再考虑多模态模块、Stage 1 + Stage 2、多 GPU、多节点、长上下文

那么两者不是一个量级的训练预算。只看数据规模就已经是 **10^4 级差距**，真实总算力开销只会更大。

### 6.3 训练效率谁更高

如果“效率”指的是**单位资源能跑多少样本/多少 token**，则大致是：

- **ProtTeX 最高**
- **BioReason-Pro 居中**
- **Prot2Chat 最低**

原因是：

- `ProtTeX`：离线结构 token 化后，训练阶段几乎就是普通文本 LoRA SFT。
- `BioReason-Pro`：模型重，但训练工程做得最好，支持 Lightning、DDP、Unsloth、Flash Attention、分阶段训练，所以在大规模集群上是“重但正规”的高成本训练。
- `Prot2Chat`：工程上最容易被在线结构预处理拖慢，导致 step throughput 最差。

换句话说：

- **BioReason-Pro** 是“高成本但工程化较完善”
- **Prot2Chat** 是“中高成本但吞吐不理想”
- **ProtTeX** 是“低成本且高吞吐”

---

## 7. 一个更直观的对比表

| 维度 | BioReason-Pro | Prot2Chat | ProtTeX |
|---|---|---|---|
| 文本底座 | Qwen3-4B | LLaMA 8B | LLaMA 8B |
| 结构输入方式 | ESM3/ESM-C 连续 embedding | ProteinMPNN 连续 embedding | ProToken 离散 structure tokens |
| 额外模态 | GO graph encoder | 无 GO 图分支 | 无 GO 图分支 |
| 融合方式 | 特殊 token 位置 embedding replacement | adapter 压缩成 protein prefix | 直接写入 prompt 文本 |
| 训练阶段 | 两阶段 | 单阶段 | 单阶段 |
| 主要训练对象 | projector + GO encoder/projection + 文本 LoRA | adapter + 文本 LoRA | 文本 LoRA |
| 默认文本长度 | 10000 | 1024 | 1024 |
| 默认训练数据规模 | 133,492 proteins | 4,845 train / 538 val | 8 train / 2 val |
| 本地可见 trainable params | Stage 2 LoRA 估算约 264.2M，另有 projector/GO 模块 | 约 109.9M | 3.41M |
| 本地主要资源体积 | `.dataset_cache_fast` 18G + `go_embeddings` 340M，文本模型快照另计 | `base_model` 15G + `adapter_weight` 1.3G + `pdbs` 693M | `model` 15G + `ProToken/ckpts` 129M |
| 工程复杂度 | 最高 | 中等 | 最低 |
| 单步预处理负担 | 高 | 很高 | 低 |
| 总体训练成本 | 最高 | 中高 | 最低 |
| 训练吞吐效率 | 中 | 最低 | 最高 |

---

## 8. 适用场景建议

如果你的目标不同，这三者适合的方向也不同。

- 如果你要做**最强的蛋白功能推理、多模态生物知识融合**，优先看 **BioReason-Pro**。
- 如果你要做**结构问答 / PDB 驱动的交互式蛋白聊天**，而且可以接受训练较慢，**Prot2Chat** 更贴切。
- 如果你要做**低成本快速实验**，或者希望把结构信息先离散化、再按标准 LLM 训练范式走，**ProtTeX** 最省心。

如果从“我现在就要在本地继续训练和改造”的角度出发：

- **最容易继续扩数据、最快验证想法的是 ProtTeX**
- **最值得做工程优化的是 Prot2Chat**，尤其是先离线缓存 `ProteinMPNN` embedding
- **最适合做正式大规模项目的是 BioReason-Pro**

---

## 9. 这份比较所依据的关键文件

### BioReason-Pro

- `BioReason-Pro/README.md`
- `BioReason-Pro/train_protein_llm.py`
- `BioReason-Pro/bioreason2/models/protein_llm.py`
- `BioReason-Pro/bioreason2/models/protein_encoder.py`
- `BioReason-Pro/scripts/sh_train_protein_qwen_staged.sh`
- `BioReason-Pro/scripts/sh_train_protein_qwen_local.sh`
- `BioReason-Pro/.hf_snapshots/bioreason-pro-sft/config.json`

### Prot2Chat

- `Prot2Chat/README.md`
- `Prot2Chat/prot2chat/adapt_train_v.py`
- `Prot2Chat/prot2chat/demo.py`
- `Prot2Chat/prot2chat/preprocess.py`
- `Prot2Chat/prot2chat/base_model/config.json`
- `Prot2Chat/prot2chat/QA_data/splits_seed42_val10/train.json`
- `Prot2Chat/prot2chat/QA_data/splits_seed42_val10/val.json`

### ProtTeX

- `ProtTeX/README.md`
- `ProtTeX/scripts/function_inference.py`
- `ProtTeX/scripts/COT_inference.py`
- `ProtTeX/scripts/train_prottex.py`
- `ProtTeX/train.sh`
- `ProtTeX/model/ProtTeX/config.json`
- `ProtTeX/train_data/prottex_smoke_train.jsonl`
- `ProtTeX/train_data/prottex_smoke_val.jsonl`

---

## 10. 一句话总结

这三个仓库可以理解成三种不同路线：

- **BioReason-Pro**：多模态生物推理系统，最强也最贵
- **Prot2Chat**：结构问答系统，想法直接，但在线结构编码拖慢训练
- **ProtTeX**：结构 token 化后的 LLM，训练最轻、最容易快速迭代
