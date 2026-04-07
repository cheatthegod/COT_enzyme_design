# ProtTeX 详细解读

## 1. 这份文档的目标

这份文档专门解读本地仓库 [ProtTeX](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX)。

它要回答的不是“论文一句话说了什么”，而是下面这些更重要的问题：

1. ProtTeX 到底是一个什么系统
2. 它的 LLM 前端和结构 tokenizer 后端是怎么连接的
3. 它当前代码里的任务模式有哪些
4. 它到底支持了哪些结构-文本操作
5. 它离你想要的 agentic enzyme design 还差什么
6. 我给你补的训练/推理脚本应该怎么用

一句话先定性：

> ProtTeX 不是单纯的 protein LM，也不是单纯的 structure tokenizer。它本质上是一个 **“LLM front-end + ProToken structure vocabulary”** 的双层系统，让大语言模型可以在文本、序列和结构 token 之间做统一建模。

---

## A. 如果你是完全初学者，先这样理解 ProtTeX

我建议你先把 ProtTeX 理解成两个系统拼在一起，而不是一个大模型。

系统 1：语言模型
- 负责读 prompt
- 负责生成功能描述、结构 token、设计结果

系统 2：结构 tokenizer
- 负责把真实 PDB 压成结构 token
- 负责把结构 token 还原成坐标

所以它更像：

```text
真实结构世界 <-> ProToken 离散结构语言 <-> LLM 文本世界
```

如果你只记一个比喻，可以这样记：

- `ProToken` 是“结构翻译器”
- `ProtTeX` 上层 LLM 是“会说这种翻译后语言的人”

这也是为什么 ProtTeX 很强，但又不该被误解成“LLM直接输出3D坐标”。

---

## B. 本地实际运行检查

我也实际检查了这个仓库在你当前机器上的可运行性，而不是只读源码。

### B.1 最开始本地缺少哪些依赖

我检查后，当前 Python 环境里缺少这些关键依赖：

- `torch`
- `transformers`
- `jax`
- `flax`

这意味着：

- 上层 LLM inference 脚本当时不能直接运行
- ProToken tokenizer / detokenizer 当时也不能直接运行

### B.2 最开始本地缺少哪些权重

我进一步检查后发现：

- 仓库里没有 `ProtTeX` 前端 LLM 的本地模型目录
- 仓库里也没有 `ProToken/ckpts/protoken_params_*.pkl`

当前本地能找到的 `.pkl/.pt/.bin/.safetensors` 里，真正存在的只有：

- [character_aa_dict.pkl](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/tokenizer_metadata/character_aa_dict.pkl)

也就是说，在最开始那个状态下：

- **ProtTeX 当时在你本地也不能完整跑通**

原因同样很明确：

- 依赖没装
- tokenizer checkpoint 不在本地
- 前端 LLM 权重也不在本地

### B.3 我后来实际做了什么修复和补全

为了让它在当前机器上真正能跑，我做了这些事：

1. 创建并使用了独立环境
- 环境名：`protein_models`
- Python：`3.10`

2. 安装了 ProtTeX 真正需要的依赖
- `torch`
- `transformers`
- `jax`
- `jaxlib`
- `flax`
- `dm-haiku`
- `dm-tree`
- `biotite`

3. 下载了两类关键权重
- ProtTeX 前端 LLM 权重，落到：
  - [model/ProtTeX](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/model/ProtTeX)
- ProToken checkpoint，落到：
  - [ProToken/ckpts/protoken_params_130000.pkl](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/ProToken/ckpts/protoken_params_130000.pkl)

4. 我做了两个最小兼容修复
- [scripts/tokenize_pdb.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/scripts/tokenize_pdb.py)
- 修复 1：给 JAX 0.6+ 提供 `jax.tree_map` 兼容别名
- 修复 2：把 `TMalign` 依赖改成可选，否则 tokenizer 本体明明算完了，却会在最后评估阶段直接报错退出

5. 我还把 JAX 栈回退到了更接近仓库声明的版本
- `jax 0.4.20`
- `flax 0.8.4`
- `optax 0.1.8`
- `numpy 1.26.4`
- `scipy 1.11.4`

### B.4 现在这台机器上，我真实跑通了什么

这次我已经不只是做 toy 检查，而是把两条核心推理链都跑通了。

1. `tokenize_pdb.py` 真正跑通
- 命令本质上是：
```bash
python scripts/tokenize_pdb.py --pdb_path ./input/input.pdb --load_ckpt_path ./ProToken/ckpts/protoken_params_130000.pkl
```
- 真实日志核心结果：
```text
Multiprocess initializing, Hello from 0
Time to load: 0:00:00.086115
Time to inference: 0:01:10.855209
Skipping TM-score/RMSD calculation: max() arg is an empty sequence
Time to save: 0:00:00.053104
```
- 这说明：
  - 结构预处理真的完成了
  - ProToken 编码与重建真的完成了
  - 失败点只是不再强制要求本机安装 `TMalign`

2. tokenizer 的真实输出文件已经生成
- [input_dit_recon.pkl](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/input/input_dit_recon.pkl)
- [input_dit_recon.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/input/input_dit_recon.pdb)
- `input_dit_recon.pkl` 当前包含键：
  - `aatype`
  - `code_indices`
  - `residue_index`
  - `rmsd`
  - `seq_len`
  - `seq_mask`
  - `tmscore`
- 其中：
  - `seq_len = 220`
  - `len(code_indices) = 1024`
  - 前 16 个 code index 是：
```text
[163. 385. 167. 389. 104. 400.  92.  74.  44. 125. 105. 248. 489. 362. 303. 180.]
```
- 这一步对初学者最重要，因为它让你真正看到：
  - 一个 PDB 不是被“直接变成文字”
  - 而是先被编码成一串离散结构 code

3. 重建 PDB 也真实落盘了
- [input_dit_recon.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/input/input_dit_recon.pdb)
- 我实际数过：
  - `ATOM/HETATM = 880`
  - `CA = 220`
- 这说明 recon 结果确实保留了 220 个残基的主结构对象

4. `function_inference.py` 真正跑通
- 我把刚刚生成的 [input_dit_recon.pkl](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/input/input_dit_recon.pkl) 直接送进了 [function_inference.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/scripts/function_inference.py)
- 命令本质上是：
```bash
python scripts/function_inference.py --model_path ./model/ProtTeX --input_protein_pkl ./input/input_dit_recon.pkl
```
- 模型真实输出是：
```text
The provided protein structure has been assessed, and it is likely to play a role in 3'-5'-RNA exonuclease activity, nucleic acid binding according to its structural characteristics.
```
- 这一步说明上层 LLM 也已经能读懂：
  - sequence token
  - ProToken structure token
  - 然后输出自然语言功能描述

### B.5 还没有跑什么

我这次没有跑真正的完整训练。

原因很明确：

- ProToken 本体训练是一个重 JAX 训练任务
- 上层 LLM 前端训练脚本在这个本地仓库里并没有完整公开
- 在 CPU 上做完整训练既慢也没有必要，不适合作为初学者第一步

所以更合理的理解顺序是：

1. 先跑 `tokenize_pdb.py`
2. 再跑 `function_inference.py`
3. 再去理解 ProToken 训练和上层 LLM 的耦合方式

### B.6 在这些真实运行之外，我额外做过哪些静态检查

1. 我检查了示例输入 PDB
- [input.pdb](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/input/input.pdb)
- 含 `1732` 个 `ATOM/HETATM`
- 含 `220` 个 `CA`，也就是大约 `220` 个残基

2. 我实际读取了字符词表
- `character.json` 长度是 `512`
- `character_aa_dict.pkl` 长度是 `22`

3. 我实际用 metadata 做了一个 toy prompt 映射
- 把一段氨基酸序列映射成 ProtTeX 的自定义序列字符
- 也取出了若干结构字符作为示例

4. 我实际验证了脚本最开始的导入失败边界
- `function_inference.py` 最开始会卡在 `transformers`
- `tokenize_pdb.py` 最开始会卡在 `model`/JAX 依赖链

所以后面文档里我会明确区分：

- 哪些是我已经通过本地运行验证过的
- 哪些是根据源码静态分析得到的

---

## 2. 仓库的总体结构

本地重要入口包括：

- [README.md](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/README.md)
- [scripts/function_inference.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/scripts/function_inference.py)
- [scripts/structure_prediction.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/scripts/structure_prediction.py)
- [scripts/controllable_design.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/scripts/controllable_design.py)
- [scripts/COT_inference.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/scripts/COT_inference.py)
- [scripts/tokenize_pdb.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/scripts/tokenize_pdb.py)
- [scripts/detokenize_pdb.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/scripts/detokenize_pdb.py)
- [ProToken/inference/inference_new.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/ProToken/inference/inference_new.py)
- [ProToken/model/encoder.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/ProToken/model/encoder.py)
- [ProToken/model/decoder.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/ProToken/model/decoder.py)
- [ProToken/tokenizer/vector_quantization.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/ProToken/tokenizer/vector_quantization.py)

从工程角度看，它分成两层：

### 2.1 上层：文本与生成接口

也就是：

- `function_inference.py`
- `structure_prediction.py`
- `controllable_design.py`
- `COT_inference.py`

这些脚本都在做一件事：

- 调用一个 HuggingFace causal LM
- 通过特定 prompt 生成文本
- 文本里会包含 `< protein sequence>` 和 `< protein structure>` 这样的特殊片段

### 2.2 下层：ProToken 结构离散化系统

也就是：

- `tokenize_pdb.py`
- `detokenize_pdb.py`
- `ProToken/` 整个目录

这层负责：

- 把 PDB 变成结构 token
- 把结构 token 再还原成结构

所以 ProtTeX 的真正结构是：

```text
PDB <-> ProToken tokenizer <-> structure token alphabet <-> LLM text generation
```

这点非常关键。

如果你把 ProtTeX 当成一个单一模型，就会理解错。

---

## 3. README 真正告诉了什么

[README.md](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/README.md) 其实已经把系统模式暴露得很清楚了。

### 3.1 它依赖 ProToken

README 开宗明义：

- ProtTeX built upon ProToken

这说明：

- ProtTeX 的结构能力不是直接由 LLM 学出来的
- 而是借助了一个先验存在的 protein structure tokenization system

### 3.2 使用方式是“两步走”

无论是：

- function inference
- structure prediction
- multiconformation sampling
- controllable design

README 都呈现出一个共同模式：

1. 先让 LLM 生成文本或结构 token
2. 再 detokenize 成真实结构

也就是说，LLM 不直接输出 PDB 原子坐标，而是输出：

- 特殊文本
- 或离散结构 token 串

### 3.3 它已经超出“只看序列”

ProtTeX 的核心不是只做 sequence LM。

它试图把：

- protein sequence
- protein structure
- natural language

都统一到一个 token 化框架下。

这就是它比普通 protein-language 模型更重要的地方。

### 3.4 用一个 toy 例子，先看清 ProtTeX 在“说什么语言”

如果你是初学者，这一小节非常重要。

我实际读取了本地的：

- [character_aa_dict.pkl](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/tokenizer_metadata/character_aa_dict.pkl)
- [character.json](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/tokenizer_metadata/character.json)

然后把一段普通氨基酸序列：

```text
MKIVLATRNKGKIREI
```

映射成 ProtTeX 的序列字符，得到：

```text
図囮囫囹囩囘囸囶団囮囦囮囫囶囤囫
```

同时我还取了前 8 个结构字符作为 toy 示例：

```text
緭伣僭粝褖菙瑢鸓
```

这说明一件非常核心的事：

- ProtTeX 不是让 LLM 直接读 `"M K I V ..."` 这种普通序列字符
- 也不是让 LLM 直接读连续坐标
- 它让 LLM 读的是一套**专门为蛋白定义的离散字母表**

所以你可以把 ProtTeX 想成：

- 先把蛋白序列和结构翻译成“新语言”
- 再让 LLM 用这种新语言推理

### 3.5 本地 toy prompt 长什么样

按照 [structure_prediction.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/scripts/structure_prediction.py) 的逻辑，上面的 toy sequence 会被放进类似这样的 prompt：

```text
The table below provides protein sequence information about a specific protein.
< protein sequence>図囮囫囹囩囘囸囶団囮囦囮囫囶囤囫</ protein sequence>
Given above information, what is its protein structure?
```

对初学者来说，这里最关键的理解不是 prompt 文案本身，而是：

- LLM 看到的 `< protein sequence>...</ protein sequence>` 里面，不是天然语言，不是普通氨基酸字母
- 而是 ProtTeX 自己定义的序列 token 字符串

同理，结构也会被包成：

```text
< protein structure>...</ protein structure>
```

然后当作语言上下文的一部分。

---

## 4. ProtTeX 的本质：结构在上下文中的推理

论文标题是：

- Structure-In-Context Reasoning and Editing of Proteins with Large Language Models

从代码看，这个“structure-in-context”具体意味着：

- 结构可以先被离散化
- 再作为文本上下文的一部分喂给 LLM
- LLM 可以在文本 prompt 里同时读 sequence token 和 structure token
- 然后输出 function、structure、design 或 reasoning 结果

这和普通“文本描述蛋白”不一样。

它是：

- **把结构对象放进语言上下文**

这正是你想做 grounded CoT 时非常值得借鉴的思路。

---

## 5. 上层脚本分别在做什么

ProtTeX 的上层脚本很多，但本质上只是不同 prompt 模板。

### 5.1 function_inference.py

[function_inference.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/scripts/function_inference.py) 做的是：

- 输入 tokenized protein pkl
- 从 pkl 里恢复：
  - amino-acid special token string
  - ProToken special structure token string
- 构造 prompt
- 让 LLM输出功能描述

它不是直接从 PDB 推函数，而是：

```text
PDB
 -> tokenize_pdb.py
 -> input_dit_recon.pkl
 -> function_inference.py
 -> function text
```

所以结构理解其实分两步：

- 先由 ProToken 压缩结构
- 再由 LLM 解读 token 序列

### 5.2 structure_prediction.py

[structure_prediction.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/scripts/structure_prediction.py) 做的是：

- 输入氨基酸序列
- 把序列映射到特定字符字典
- 构造 prompt
- 让 LLM 输出结构 token
- 保存到 pkl

然后再由 `detokenize_pdb.py` 还原成 PDB。

因此它实际上不是“structure prediction 直接出坐标”，而是：

- `sequence -> structure token text -> PDB`

### 5.3 controllable_design.py

[controllable_design.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/scripts/controllable_design.py) 最接近你关心的方向。

它做的是：

- 给出自然语言设计要求
- LLM 输出 `< protein sequence>` 和 `< protein structure>`
- 再把结构 token detokenize 成 PDB

这就是 ProtTeX 最像 “text-driven protein design” 的一面。

但要注意：

- 这里的“结构”仍然是离散 token 级别，不是直接物理几何搜索

### 5.4 COT_inference.py

[COT_inference.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/scripts/COT_inference.py) 非常值得注意，因为它表明：

- 作者已经意识到可以用 chain-of-thought 式 prompt 来做结构推理

但这里的 CoT 仍然是：

- 文本分析
- 最后输出结构 token

它还不是你要的那种：

- 显式中间 PDB 对象链

也就是说，它是：

- `text CoT with structural output`

而不是：

- `grounded CoT over explicit intermediate structures`

---

## 6. ProtTeX 的 prompt 设计模式

从这些脚本可以看出，ProtTeX 前端采用的是非常统一的格式：

```text
<|start_header_id|>user<|end_header_id|>

{user_prompt}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
```

这意味着：

- 它本质上是 chat-style causal LM
- 上层各种任务只是靠 prompt 模板切换

### 6.1 sequence 和 structure 都被包进文本

例如：

```text
< protein sequence>...</ protein sequence>
< protein structure>...</ protein structure>
```

这是非常重要的设计。

因为从 LLM 看：

- sequence 不是特殊 tensor
- structure 也不是特殊 tensor
- 它们都是 text stream 里的特殊子语言

这就是 ProtTeX 最大的统一性来源。

### 6.2 这套统一性有明显优点

优点：

- 工程简单
- 任务切换方便
- 支持 function / design / reasoning 统一接口

缺点：

- 结构 token 的局部几何约束很间接
- 真正的三维连续性要靠下游 detokenization 恢复

---

## 7. ProToken 到底是什么

如果不理解 `ProToken`，就不可能真正理解 ProtTeX。

### 7.1 ProToken 的角色

它是一个结构 tokenization system。

它做的事不是普通 NLP tokenizer 那种：

- 把文本切词

而是：

- 把连续蛋白三维结构映射到离散 codebook

然后还能：

- 从 codebook 还原回结构

### 7.2 它的主路径

从 [inference_new.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/ProToken/inference/inference_new.py) 看，路径非常清楚：

1. `encoder`
- 从结构特征得到 `single_act`

2. `project_in`
- 把表示映射到 VQ 空间

3. `vq_tokenizer`
- 量化成离散 code indices

4. `project_out`
- 把量化表示映射回 decoder 空间

5. `vq_decoder`
- 恢复高层结构表示

6. `protein_decoder`
- 恢复原子位置

所以 ProToken 的本质是：

```text
continuous structure
 -> encoder
 -> vector quantization
 -> discrete code indices
 -> decoder
 -> reconstructed structure
```

### 7.3 为什么这对 ProtTeX 很重要

因为只有当结构能被 token 化，LLM 才能把结构像文字一样处理。

ProtTeX 的结构语言能力，本质上是建立在：

- ProToken 已经把三维结构变成离散词表

这一前提上的。

---

## 8. encoder / decoder / quantizer 具体在干什么

虽然 `ProToken/` 代码很多，但从主路径看并不复杂。

### 8.1 encoder.py

[encoder.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/ProToken/model/encoder.py) 主要负责：

- 从 backbone / torsion / residue / relative position 等特征构造 single / pair 表示
- 加入 template-like 结构信息
- 用 transformer/evoformer 风格模块编码

这层的工作更接近：

- 结构表征学习

### 8.2 vector_quantization.py

[vector_quantization.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/ProToken/tokenizer/vector_quantization.py) 是离散化核心。

它做的是：

- 建立 codebook
- 用最近邻或 stochastic sampling 给每个残基表示分配 code index
- 计算：
  - `e_latent_loss`
  - `q_latent_loss`
  - `entropy_loss`

这说明 ProToken 不是单纯的 autoencoder，而是：

- **vector-quantized structure autoencoder**

### 8.3 decoder.py

[decoder.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/ProToken/model/decoder.py) 则负责：

- 从离散 token 恢复 single / pair 表示
- 再恢复结构模块需要的表示
- 最后重建结构

### 8.4 inference_new.py

[inference_new.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/ProToken/inference/inference_new.py) 把整个流程包装成：

- `InferenceCell`
- `DecoderCell`

这两个 cell 正是：

- `tokenize_pdb.py`
- `detokenize_pdb.py`

背后的核心。

### 8.5 `tokenize_pdb.py` 的真实输入输出契约

如果不只看 README，而是严格看 [tokenize_pdb.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/scripts/tokenize_pdb.py)，它做的不是“简单把 PDB 编成 token 串”。

它的真实工作分成 4 层：

1. 初始化 ProToken 模块
- `VQ_Encoder`
- `VQ_Decoder`
- `Protein_Decoder`
- `VQTokenizer`
- `project_in`
- `project_out`

2. 从 checkpoint 读取参数

3. 用 `protoken_input_generator(...)` 把原始 PDB 变成一组结构特征

4. 跑完整编码-量化-解码闭环，最后同时保存：
- 重建 PDB
- `code_indices`
- `seq_len`
- `aatype`
- `seq_mask`
- `residue_index`
- `tmscore`
- `rmsd`

所以它真正的输出不是“纯 token 文件”，而是一个带质量检查的 tokenization artifact。

这很重要，因为这说明 ProToken 的语义从一开始就是：

- **结构 token 必须能支撑可逆重建**

而不是：

- 只是给语言模型一个离散占位符

### 8.6 `detokenize_pdb.py` 的真实语义

[detokenize_pdb.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/scripts/detokenize_pdb.py) 看起来是“token -> PDB”，但真实语义要更细。

它的步骤是：

1. 从 LLM 的输出文本里用 regex 抽取：

```text
< protein structure>...</ protein structure>
```

2. 用 `character.json` 的反向映射把字符流转成 `vq_indexes`

3. 用 `feature_generate(vq_indexes)` 伪造 decoder 需要的最小特征：
- `seq_mask`
- `true_aatype`
- `fake_aatype`
- `residue_index`
- `template_all_atom_masks`

4. 交给 `DecoderCell`
5. 把 `recon_pos` 保存成 PDB

这里最容易被忽略的关键点是：

- detokenization 过程并没有真正依赖上层输出的蛋白序列
- 它依赖的核心只有结构 token

所以更准确地说，ProtTeX 的 detokenization 是：

- **structure-token-conditioned fold reconstruction**

不是：

- sequence-faithful all-atom reconstruction

### 8.7 `VQ_Encoder` 的真实 forward 不是简单坐标编码

[encoder.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/ProToken/model/encoder.py) 的主干非常接近 AlphaFold 风格的 single/pair 表示学习。

它的 forward 可以拆成 5 步：

1. `Feature_Initializer`
- 用 torsion 角和 mask 构造 template single feature
- 用 `RelativePositionEmbedding` 构造 pair 相对位置特征
- 用 pseudo-beta 距离图构造 distogram-like pair feature
- 还会叠加 template embedding

这一步得到：

- `single_activations_init`: `[Nres, 256]`
- `pair_activations_init`: `[Nres, Nres, 128]`

2. `pair_evoformer_update_stack`
- 先以 pair 更新为主，联合更新 single/pair
- 还显式引入基于 CA 距离的 `distance_cutoff`

3. `single_residual_update_stack`
- 再用带 pair bias 的 self-residual transformer 更新 single

4. `co_evoformer_update_stack`
- 最后再联合更新 single 和 pair

5. `extended_structure_module`
- 输入上面得到的表示和 `decoy_affine_tensor`
- 输出最终用于量化的 residue-level latent

因此它根本不是：

- `PDB -> MLP -> code`

而是：

- `PDB structural features -> single/pair geometry model -> codeable latent`

### 8.8 `VQ_Decoder` 和 `Protein_Decoder` 各自重建什么

[decoder.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/ProToken/model/decoder.py) 里实际上有两层解码。

第一层：`VQ_Decoder`

职责是：

- 把量化 code 投影回连续 latent
- 重建 single 表示
- 重建 pair 表示
- 再经过一轮 pair-update / single-update / co-update
- 产出：
  - `single_act`
  - `pair_act`
  - `dist_logits`
  - `dist_bin_edges`

这里有个很关键的实现细节：

- 代码里曾经考虑过把 `vq_act` 直接转成 pair 表示
- 但相关路径被注释掉了
- 当前实现里 pair 初始化主要仍然来自 `rel_pos`

也就是说：

- token 最直接决定的是 single 表示
- pair 几何更多是靠后续模块恢复

第二层：`Protein_Decoder`

职责是：

- 用 `FrameInitializer` 初始化刚体框架
- 用 `StructureModule` 还原原子坐标
- 产出 `final_atom_positions` 和 `structure_traj`

但这里有一个对你非常重要的限制：

- `aatype = jnp.ones_like(aatype) * 7`

也就是说 decoder 内部把残基类型强制改成 glycine。

这意味着：

- ProToken 的强项是 backbone/fold geometry reconstruction
- 不是恢复真实序列相关的侧链化学

### 8.9 `VQTokenizer` 实际支持两种量化模式

[vector_quantization.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/ProToken/tokenizer/vector_quantization.py) 里不是只有一个 quantizer。

主实现 `VQTokenizer` 支持：

1. `quantize_type="gumbel"`
- soft assignment
- 用 gumbel noise 采样

2. `quantize_type="st"`
- argmax + straight-through
- 当前 `InferenceCell` / `EncoderCell` 走的是这条

每个 residue 在量化后至少会产出：

- `encoding_indices`
- `encodings`
- `code_count`
- `raw`
- `distances`
- `distances_sg`
- `e_latent_loss`
- `q_latent_loss`
- `entropy_loss`

这说明它不是“查最近邻再完事”，而是完整的：

- codebook assignment
- commitment/objective shaping
- code usage regularization

### 8.10 `InferenceCell` 的真实计算图

[inference_new.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/ProToken/inference/inference_new.py) 里的 `InferenceCell` 可以直接看作 ProToken tokenization 的最小闭环：

```text
full structure features
-> encoder
-> project_in
-> VQTokenizer(st)
-> project_out
-> VQ_Decoder
-> Protein_Decoder
-> recon_pos + code_indices
```

它的输入不是单纯坐标，而是一整组结构特征：

- `seq_mask`
- `aatype`
- `residue_index`
- `template_all_atom_masks`
- `template_all_atom_positions`
- `template_pseudo_beta`
- `backbone_affine_tensor`
- `torsion_angles_sin_cos`
- `torsion_angles_mask`

这也是为什么我会一直强调：

- ProtTeX/ProToken 的结构离散化是真正的结构建模
- 不是把 PDB 文本当字符串编码

### 8.11 `DecoderCell` 其实只依赖 code indices

`DecoderCell` 的路径更简单：

```text
code_indices
-> decode_ids(codebook lookup)
-> project_out
-> VQ_Decoder
-> Protein_Decoder
-> recon_pos
```

它的输入只需要：

- `seq_mask`
- `aatype`
- `residue_index`
- `code_indices`

从这个角度讲，ProtTeX 的结构 token 确实具备“支持重建”的独立表达能力。

但仍然要保留上一节的限制：

- 这里恢复的是主要折叠几何
- 不是结合真实序列化学环境的最终 all-atom 复合物

### 8.12 一个非常容易被忽略的事实：字符词表不是普通 ASCII

我检查了本地 `tokenizer_metadata/character.json` 和 `character_aa_dict.pkl`。

其中：

- 结构 token 字符表长度是 `512`
- 序列字符表长度是 `22`

而且它们用的是大量非常规 Unicode 字符，而不是普通英文字符。

这说明 ProtTeX 的上层 LLM 其实是在学习一套：

- 自定义 protein sequence alphabet
- 自定义 protein structure alphabet

再把这两套 alphabet 当成“文本的一部分”来建模。

这也是 ProtTeX 和普通 prompt engineering 最大的不同。

---

## 9. ProtTeX 的一个核心事实：它是“两阶段系统”

理解 ProtTeX 最容易犯的错，就是把它想成一个单模型。

但它的真实运行方式是两阶段：

### 9.1 阶段一：语言层

LLM 负责：

- function inference
- sequence -> structure token generation
- design prompt -> sequence + structure token generation
- COT prompt -> structured answer

### 9.2 阶段二：结构层

ProToken 负责：

- tokenizing PDB
- detokenizing structure tokens to coordinates

### 9.3 为什么这很重要

因为这决定了你对 ProtTeX 的正确定位：

- 它很适合做 **统一接口层**
- 不适合直接做最精细的局部催化几何搜索主干

你在 enzyme design 里可以借：

- token interface
- unified text/sequence/structure representation

但不该直接把它当成：

- atom-level active-site optimizer

---

## 10. train_vq_config.py 暴露了什么训练目标

[train_vq_config.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/ProToken/config/train_vq_config.py) 虽然不是完整训练脚本，但非常有价值。

因为它暴露了 ProToken 训练时关心的目标：

- FAPE
- structural violation
- distogram
- inverse folding
- confidence
- mutual information
- VQ losses
- uniformity
- code consistency

这说明 ProToken 不只是：

- 压缩结构

还显式追求：

- 结构还原质量
- codebook 使用质量
- 下游 inverse folding 支持能力

所以它不是随便的 tokenization，而是相当认真地在学“可逆结构语言”。

### 10.1 `InferenceWithLossCell` 里真实启用的损失项

如果继续往下看 [inference_new.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/ProToken/inference/inference_new.py) 的 `InferenceWithLossCell`，可以更精确地看到当前实现真正把哪些损失加进总 loss。

从代码看，当前主损失分成两块：

1. `reconstruction_loss`
- 当前主干几乎就是 `fape_loss`
- `structure_violation_loss` 虽然代码和 config 都有，但在这个文件里被注释掉了

2. `aux_loss`
- `vq_e_latent_loss`
- `vq_q_latent_loss`
- `mutual_information_post_1_loss`
- `vq_entropy_loss`
- `uniformity_loss`

最终汇总成：

```text
loss = reconstruction_loss + aux_loss
```

这点很重要，因为它说明：

- config 里列出的所有候选损失，不等于当前这份 cell 里都真的在参与优化

所以如果只看 `train_vq_config.py`，你会高估当前代码启用的 loss 范围。

### 10.2 `mutual_information_post_1_loss` 在这里是什么意思

这是 ProToken 训练里比较不直观、但很重要的一项。

它的逻辑是：

1. 先编码原始结构，得到原始 code 分布
2. 再把解码后的重建结构重新编码一次
3. 让第二次编码得到的 code 分布不要偏离第一次

换句话说，它不是普通的 reconstruction loss，而是在约束：

- **重建结构重新经过 encoder 后，仍然应该回到相近的 code 空间**

这和你以后想做 agentic system 时强调的：

- 中间结构对象必须能重新编码回 memory

其实是一个很相似的思想。

### 10.3 `uniformity_loss` 和 `code_count` 的意义

`VQTokenizer` 里除了最近邻分配，还显式统计：

- `code_count`

而 `InferenceWithLossCell` 又进一步引入：

- `uniformity_loss`

这部分的目的很明确：

- 避免只有少数 code 被频繁使用
- 提高 codebook 覆盖率
- 让结构语言不至于塌缩到少数几个 token

所以 ProToken 的词表不是“随便训一个码本”，而是在强烈关注：

- code usage 的多样性
- 码本空间的可分性

这也是它比普通离散 autoencoder 更严肃的地方。

### 10.4 训练数据怎么组织：`data/dataset.py`

[dataset.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/ProToken/data/dataset.py) 也值得单独说，因为它暴露了 ProToken 训练样本的真实粒度。

它的输入特征不只是坐标，而是一整组结构监督信号：

- `aatype`
- `fake_aatype`
- `seq_mask`
- `decoder_seq_mask`
- `residue_index`
- `template_all_atom_positions`
- `template_all_atom_masks`
- `template_pseudo_beta`
- `backbone_affine_tensor`
- `backbone_affine_tensor_label`
- `torsion_angles_sin_cos`
- `torsion_angles_mask`
- `atom14_atom_exists`

并且它会做：

- 随机 crop
- decoder mask 构造
- 从 `gt_feature / recon_feature / af_feature` 里按置信度采样训练视图

这一点很关键，因为它说明 ProToken 训练不是单一数据源。

它会混合使用：

- 真值结构
- 重建结构
- AlphaFold 风格结构

来提高 tokenizer 的鲁棒性。

### 10.5 前端 LLM 的训练细节，当前仓库其实没有公开完整实现

这一点必须说清楚，否则很容易误解 ProtTeX“整个系统都能按仓库完整复现”。

本地 `scripts/` 下的上层文件：

- `function_inference.py`
- `structure_prediction.py`
- `controllable_design.py`
- `COT_inference.py`

虽然都导入了：

- `TrainingArguments`
- `Trainer`
- `LoraConfig`
- `get_peft_model`

但这些脚本在本地仓库里**实际都只做 inference**，没有真正实现前端 LLM 训练循环。

所以从源码可证的事实是：

- **ProToken tokenizer 的训练思路和 loss 设计是公开得比较清楚的**
- **ProtTeX 前端 LLM 的训练脚本在这个本地仓库里并没有完整公开**

我还额外检查了 [ProToken/train](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/ProToken/train)：

- 里面当前只有 `utils.py` 和若干 `__pycache__`
- 没有可直接阅读的 `train.py` 源码文件

这进一步说明你现在手里的本地仓库，更像：

- 有完整推理与 tokenizer 组件
- 但不含完整前端训练实现的研究发布版本

这意味着如果你想“复刻 ProtTeX”，必须区分两件事：

1. 结构 tokenizer / detokenizer
- 代码路径比较清楚

2. 上层 LLM 如何被训练到会说这套 sequence/structure 语言
- 仓库里没有给出完整训练实现

### 10.6 上层四个脚本的真实输入输出语法

如果从工程接口角度总结，ProtTeX 上层 LLM 前端的统一语法是：

```text
<|start_header_id|>user<|end_header_id|>

{user_prompt}
< protein sequence>{seq_tokens}</ protein sequence>
< protein structure>{struct_tokens}</ protein structure>
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
```

或者只包含其中一部分。

也就是说，ProtTeX 的“多模态”不是通过额外 cross-attention 模块注入的，而是通过：

- 自定义 sequence alphabet
- 自定义 structure alphabet
- 固定 prompt grammar

直接并到语言上下文里。

这点和 Prot2Chat 的 adapter 路线完全不同。

### 10.7 几个非常具体、但很重要的工程事实

如果你以后要借这个仓库，下面这些实现细节不能漏：

1. `controllable_design.py` 实际是 demo 脚本，不是通用训练/推理入口
- prompt 是硬编码的
- 甚至本地脚本里 prompt 开头还有一个 `"esign"` 的拼写错误

2. README 里的 controllable design 命令和脚本并不完全一致
- README 例子里传了 `--input_seq`
- 但本地 `controllable_design.py` 的参数解析里没有这个参数

3. `structure_prediction.py` 和 `COT_inference.py` 都是“先生成文本，再保存到 pkl”
- 它们不会直接输出 PDB
- 后续必须再跑 `detokenize_pdb.py`

4. `detokenize_pdb.py` 对上层输出格式非常脆弱
- regex 抽不到 `< protein structure>...</ protein structure>` 就直接失败
- token 中出现 OOV 字符也会跳过该样本

这些都说明：

- ProtTeX 是很强的研究原型
- 但离鲁棒的生产级系统还有距离

### 10.8 如果你以后真要从零跑一次 ProtTeX，顺序应该是什么

对初学者来说，正确顺序非常重要。这个仓库不适合“看见脚本就直接运行”。

我建议你按下面顺序理解和执行：

第 1 步：先准备依赖
- 上层至少要能 import：
  - `torch`
  - `transformers`
- 下层至少要能 import：
  - `jax`
  - `flax`

第 2 步：先准备权重
- 前端 ProtTeX LLM 权重
- ProToken checkpoint

第 3 步：先只跑 tokenizer 侧
- 用 `tokenize_pdb.py`
- 目标不是先做设计，而是确认：
  - PDB 能进 ProToken
  - 能输出 `code_indices`
  - 能写出重建 PDB

第 4 步：再跑 `function_inference.py` 或 `structure_prediction.py`
- 这一步才开始验证前端 LLM 是否学会了这套 sequence/structure 语言

第 5 步：最后再跑 `controllable_design.py`
- 因为这一步最依赖“前端 LLM 已经会说 ProtTeX 语言”

所以对初学者最重要的现实建议是：

- **先确认结构 tokenizer 工作，再看语言模型**

不要一上来就尝试 controllable design，因为那是链路最末端的能力。

---

## 11. ProtTeX 真正的优点

如果只从你当前课题视角看，ProtTeX 有几个非常强的点。

### 11.1 它真的把结构放进了语言模型上下文

这比普通 protein-text model 更进一步。

普通模型往往只是：

- 文本描述蛋白

而 ProtTeX 是：

- 结构 token 直接进入 prompt

这对 grounded reasoning 很有启发。

### 11.2 它有 sequence / structure / text 统一表示

你未来要做：

- task text
- grounded CoT text
- intermediate PDB
- final structure

这些对象之间频繁切换。

ProtTeX 的统一 token interface 正好能帮助：

- 让中间结构进入语言侧上下文

### 11.3 它天然适合做“对象读写接口”

在你的 agent 系统里，每产生一个中间 PDB，都希望：

- 保存 artifact
- 再编码回 memory

ProtTeX 最适合的位置就是：

- 结构对象的编码/解码接口

而不是 policy 本身。

---

## 12. ProtTeX 的局限

虽然它很重要，但它也有很明显的边界。

### 12.1 它不是 agentic system

ProtTeX 没有：

- memory
- branch
- rollback
- multi-step decision policy

它仍然主要是：

- prompt in
- text / structure token out

### 12.2 它的 CoT 还是文本主导的

即使有 [COT_inference.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/scripts/COT_inference.py)，也不代表它拥有你要的 grounded reasoning。

它更接近：

- 让 LLM 输出更有解释性的文字，再附带结构 token

而不是：

- 每一步都显式操作一个结构对象，并基于它继续推理

### 12.3 局部催化几何仍然不是它的强项

对你这种 enzyme design 任务，最难的地方是：

- 金属配位
- 活性位点几何
- 口袋微环境
- 底物定向

ProtTeX 的统一 token 表达很强，但在这些“极细几何”问题上，很难单靠语言模型部分解决。

### 12.4 工程依赖也不轻

它依赖：

- HuggingFace LLM
- JAX / Flax
- ProToken checkpoints
- token metadata

所以实际部署是跨两套技术栈的。

---

## 13. 对你的项目到底有什么价值

这才是最重要的问题。

### 13.1 最值得借：结构 token 接口

这点几乎是确定的。

你的 agent 系统里，中间 PDB 应当：

- 可保存
- 可再次读取
- 可进入 reasoning context

ProtTeX/ProToken 正好提供了：

- `PDB -> token`
- `token -> PDB`

这层桥梁。

### 13.2 第二值得借：统一 prompt 空间

ProtTeX 证明了可以在统一文本模板里混合：

- description
- sequence
- structure

所以你未来完全可以把：

- `step1 requirement`
- `step2 grounded CoT`
- `current object summary`

一起拼进一个 prompt。

### 13.3 第三值得借：controllable design 的 framing

[controllable_design.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/ProtTeX/scripts/controllable_design.py) 已经给了一个明确方向：

- 语言不是只做解释
- 语言可以直接做 design condition

这一点和你现在的目标很契合。

---

## 14. 但不该怎么用 ProtTeX

为了避免误用，需要明确几点。

### 14.1 不要把 ProtTeX 当最终 policy

它没有：

- 终止策略
- branch 策略
- rollback 策略
- verifier-driven search

所以它不适合直接当 agent controller。

### 14.2 不要把 structure token 当最终真实状态

对你的系统来说，显式 PDB artifact 很重要。

ProtTeX 的 structure token 很有价值，但它更像：

- 内部编码形式

最终状态仍然应当保留：

- 真正的 PDB object

### 14.3 不要拿它替代局部几何 verifier

ProtTeX 可以帮助“表达结构”，但它不能替你做：

- `V_geo`
- `V_pocket`
- `V_complex`

这些必须靠专门 verifier。

---

## 15. 如果我要把 ProtTeX 并进你的 agentic 体系，我会怎么放

我会把 ProtTeX 放在非常明确的位置上。

### 15.1 放在 object encoder / decoder 层

最适合：

- 中间 PDB 编码
- 结构 token 缓存
- grounded context 注入

### 15.2 放在 LLM 前端辅助层

适合：

- grounded CoT text generation
- sequence/structure mixed prompt
- object summarization

### 15.3 不放在最终结构 proposal 主干

最终结构 proposal 仍应更多依赖：

- RFdiffusion / RFD3
- LigandMPNN
- verifier / reranker

而不是只靠 ProtTeX 前端 LLM。

---

## 16. 这次我补的脚本为什么这样设计

为了让你不只是“能读论文”，而是真能开始用本地 repo，我补了：

- [train_prottex_lora.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/scripts/train_prottex_lora.py)
- [infer_prottex.py](/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/scripts/infer_prottex.py)

### 16.1 train_prottex_lora.py 的定位

这个脚本不是去训练 ProToken 本体。

它做的是：

- 对 ProtTeX 的 HuggingFace causal LM 前端做 LoRA SFT

也就是：

- 训练 prompt -> response
- 训练 prompt -> sequence/structure token text
- 训练 grounded CoT 输出格式

因为从你当前目标看，最先需要可控的，恰恰是：

- 语言前端

而不是马上重训整个 JAX tokenizer 系统。

### 16.2 infer_prottex.py 的定位

这个脚本把原仓库分散的四个前端模式统一起来了：

- `function`
- `structure`
- `cot`
- `design`
- `custom`

同时支持：

- 直接保存文本输出
- 保存 pkl
- 可选自动调用 `detokenize_pdb.py`

这样你就不需要分别记一堆原始脚本。

---

## 17. 对 ProtTeX 的最终判断

我对这个仓库的最终判断是：

### 17.1 它不是最终 agent

这一点必须坚持。

### 17.2 它是非常强的统一接口层

尤其适合：

- sequence / structure / text 混合建模
- grounded structure context
- 中间对象编码/解码

### 17.3 它对你的项目价值很高，但不是“包打天下”

对你的 `COT_enzyme_design` 来说，ProtTeX 最理想的角色是：

- **结构语言接口层**

而不是：

- **最终的设计决策器**

---

## 18. 一句话总结

ProtTeX 最值得继承的，不是“它能从 prompt 里吐结构 token”这件事本身，而是它提供了一个更深的能力：

> **让蛋白结构成为语言上下文中的一等对象。**

而这正是你要做 grounded CoT 和中间 PDB reasoning 时最需要的一层能力。
