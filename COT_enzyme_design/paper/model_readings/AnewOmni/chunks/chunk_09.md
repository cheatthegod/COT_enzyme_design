# 片段定位
该片段位于论文 **pp.23-25**，属于偏**实验方法与数据可得性**的部分，而不是模型方法主体。内容依次包括：

- **pp.23**：nanobody 的合成、表达、纯化；针对 **KRAS G12D** 的 **HTRF binding assay**
- **pp.24**：针对 **KRAS G12D** 的 **BLI** 和 **SPR**；针对 **PCSK9** 的 **SPR**
- **pp.25**：**LDLR ELISA**、**PCSK9 secretion AlphaLISA**、**PCSK9–compound 3** 复合物晶体结构测定，以及训练数据公开性说明

从论文整体结构推断，这一段主要承担“**把前文得到的候选设计结果做湿实验验证**”的角色。至于这些候选物是否由 AnewOmni 直接生成、由哪个模块输出、对应什么训练范式，**该片段未给出**。

# 这部分在整篇论文里解决什么问题
这部分解决的是：**如何用实验方法验证候选蛋白/结合分子是否真实可制备、可结合、可产生功能效应，并在必要时获得结构证据**。其作用更接近“实验闭环”：

1. **制备层**：nanobody 能否稳定表达并纯化出来  
2. **结合层**：是否能与目标蛋白结合，亲和力和动力学如何  
3. **功能层**：在细胞中是否引起预期生物学效应  
4. **结构层**：复合物构象是否能被晶体学支持

因此，这里是论文从“设计/筛选”走向“实验确认”的关键环节。  
但关于整篇论文中的**模型结构、模块关系、输入输出定义、训练目标、生成范式（例如是否联合建模序列/结构/文本）**，**该片段未给出**。

# 关键方法与技术细节
## 1. Nanobody synthesis and purification（pp.23）
- nanobody 由 **GenScript** 制备。
- DNA 序列先做**密码子优化**，再合成并亚克隆进**哺乳动物表达载体**。
- 使用 **CHO 悬浮细胞**表达，条件：**37°C、5% CO₂、振荡培养**。
- 转染前一天铺细胞以达到最优密度；转染当天按优化比例混合质粒和转染试剂。
- **转染后 24 h 加 feed supplement**，用于支持细胞生长和蛋白生产。
- 上清经**离心+过滤**澄清后进入**亲和纯化柱**；洗涤去除非特异杂质后洗脱，并做缓冲液置换。
- 纯化后通过 **SDS-PAGE** 和 **SEC-HPLC** 评估分子量及单体纯度；浓度通过 **A280** 测定。
- nanobody 序列位于 **Supplementary Table 9**。

## 2. HTRF binding assay for KRAS G12D（pp.23）
- 测试化合物做 **3-fold、10 点稀释**，从 **20 mM stock** 转移 **100 nL**，得到最高终浓度 **100 µM**。
- 反应缓冲液：**50 mM HEPES (pH 7.5), 5 mM MgCl₂, 1 mM DTT**。
- 靶蛋白为重组人 **KRAS**（aa1-169），来自 SinoBiological，带 **C 端 Avi 生物素化标签**。
- 每孔加入：
  - **5 µL 的 5 nM KRAS G12D**
  - **5 µL 的 100 nM Tracer（文本中排版为“Compound 45 22”，具体身份需核对）**
  - **10 µL 的 0.125 nM Tb-SA**
- 反应在 **25°C 孵育 1 h** 后，用 **PHERAstar** 在时间分辨荧光模式下检测；通道为 **EX337 nm, EM665/620 nm**。
- HTRF ratio 定义为 **Emission665 / Emission620 × 100%**。
- 数据用 **固定 Hill 系数 = 1** 的 Hill 方程在 Xlfit 中做非线性回归，求 **IC50**；分析模型为 “log(inhibitor) vs. normalized response - Variable slope”，Hill slope 初始值设为 **-1**。
- 实验以**生物学独立样本重复两次**完成。

## 3. BLI assay for KRAS G12D（pp.24）
- 仪器：**Octet R8**，温度 **30°C**。
- **生物素化 KRAS-G12D** 固定于 **SSA biosensors**。
- 传感器先在 assay buffer 中预水化至少 **10 min**。
- 固定条件：蛋白 **50 µg/mL**，加载 **600 s**。
- nanobody 在 **PBST（无 DMSO）** 中按 **2-fold dilution series** 测定。
- 周期包括：baseline **60 s**，association **300 s**，dissociation **300 s**。
- 数据经**双重参比校正**后，全局拟合至 **1:1 Langmuir** 模型，得到 **Kd、kon、koff**。

## 4. SPR assay for KRAS G12D（pp.24）
- 仪器：**Biacore 8K**。
- 缓冲液：**PBS-P (pH 7.4, 0.05% Surfactant P20)**。
- KRAS G12D 蛋白经 **amide coupling** 固定到 **CM5 芯片**。
- 条件：**10 mM NaOAc (pH 4.5)**，固定 **420 s**，流速 **10 µL/min**。
- 设计的 binders 作为 analyte：
  - 预筛：**单点 150 nM**
  - 动力学测定：**serial dilutions**
- 注射条件：流速 **30 µL/min**，association **120 s**，dissociation **600 s**。
- 表面再生：**3 mM NaOH，30 s，30 µL/min**。
- 拟合模型：**1:1 Langmuir**。

## 5. SPR assay for PCSK9（pp.24）
- 同样使用 **Biacore 8K**，温度 **25°C**。
- **Biotinylated PCSK9** 捕获到 **SA 芯片**。
- flow cell 1 为参考面，flow cell 2 为靶蛋白面。
- 活性通道固定量约 **4570-4715 RU**。
- running buffer：**10 mM HEPES (pH 7.4), 150 mM NaCl, 0.2% P20, 5% DMSO**。
- analyte 在同一 running buffer 中配制以维持恒定 DMSO；并使用 **DMSO standards** 做溶剂校正。
- 采用 **single-cycle kinetics (SCK)**；分析物为 **2-fold、9 个浓度点**。
- 注射：**30 µL/min**，每个浓度接触 **120 s**，最后统一解离 **1200 s**。
- 数据做**双重参比 + 溶剂校正**，再以 **1:1 结合模型**拟合，得到 **Kd、kon、koff**。

## 6. 细胞功能实验（pp.25）
### LDLR ELISA assay
- 细胞：**HepG2**
- 接种：96 孔板，每孔 **25,000 个细胞 / 100 µL**
- 培养基：MEM + **10% lipid-depleted FBS** + 青链霉素
- 次日更换为含**serial diluted compounds** 的新鲜 assay medium
- 另加入含 **2 µg/mL recombinant human PCSK9** 的培养基，继续孵育 **48 h**
- 之后用 **RIPA + 1.5× 蛋白酶/磷酸酶抑制剂** 裂解，室温振荡 **60 min**
- 上清转移并做 **4-fold 稀释**，采用 **human LDLR ELISA kit** 定量
- 输出指标为相对 VC 的 **Expression ratio % = SampleLDLR / VCLDLR × 100%**

### PCSK9 secretion AlphaLISA assay
- HepG2 以 **2.5×10⁴ cells/well** 接种于 96 孔板
- 次日更换为含**serially diluted compounds** 的 200 µL assay medium，孵育 **48 h**
- 离心后收集上清，每孔取 **4.5 µL** 到 384 孔板
- 使用 **PCSK9 AlphaLISA kit** 测定分泌水平

## 7. 蛋白结晶与结构测定（pp.25）
- 对象：**PCSK9–compound 3 complex**
- 初始混合摩尔比 **1:3**，结晶浓度 **10.3 mg/mL**
- 方法：**sitting-drop vapor diffusion**，**20°C**
- 储液：**0.1 M HEPES (pH 7.5) + 20% PEG 10,000**
- 晶体用 **2 mM Compound 3** 浸泡 **18 h**
- 冷冻保护液：储液 + **25% glycerol**
- 数据采集于 **SSRF BL10U2**，温度 **100 K**
- 数据处理和建模：
  - **XDS、Aimless**
  - **Phaser** 分子置换
  - **Coot、Refmac5** 建模与精修
  - **MolProbity** 评估最终模型质量

# 数据、任务与实验设定
本段涉及的任务主要是：
- **蛋白表达与纯化**
- **体外结合测定**：HTRF、BLI、SPR
- **细胞功能测定**：LDLR 水平、PCSK9 分泌
- **结构确认**：晶体结构解析

训练数据方面，**pp.25** 仅明确说：
- “**All datasets used for model training are publicly available**”
- 并点名 **BioLiP2** 可获取

但以下关键信息都**该片段未给出**：
- 训练数据的完整列表
- 数据规模、过滤标准、划分方式
- 监督任务或预训练任务形式
- 模型输入是否包含序列、结构、文本及其配对方式
- 模型输出是序列、结构、结合位点、文本描述，还是多任务联合输出
- 是否有 baseline、ablation、negative controls、错误案例分析

值得单独指出的是，这一段虽然实验步骤详细，但**几乎没有报告 baseline/对照模型/消融实验/失败案例**。  
唯一明确的“对照”主要体现在实验读数层面：
- LDLR ELISA 中采用 **vehicle control (VC)** 做归一化
- BLI/SPR 中有**参考传感器/参考流道/空白 buffer 注射**用于双重参比
- HTRF 中有标准浓度梯度和归一化响应拟合  
但这些属于 assay 内部控制，不等同于模型层面的 baseline 或 ablation。

# 关键结果或作者论证
该片段基本是**方法描述**，不是结果展示，因此以下内容均**该片段未给出**：
- 哪些 nanobody 或 binder 成功命中
- KRAS G12D / PCSK9 的实际 **IC50、Kd、kon、koff**
- LDLR 或 PCSK9 分泌的具体变化幅度
- 结构解析的分辨率、R-work/R-free、关键结合残基
- 与已有方法相比是否更优
- 失败样本或错误案例

从作者的方法链条看，能推断出的论证逻辑是：  
**候选设计结果经过了正交生物物理实验、细胞实验和部分结构实验验证**，因此不仅是计算上的预测。

# 对 COT enzyme design / enzyme design 的直接启发
尽管本段对象主要是 **nanobody / binder / 小分子-蛋白结合**，不直接是催化酶设计，但对酶设计工作流有较强可迁移性：

1. **建立分层验证链条**
   - 本段验证顺序很清晰：**表达纯化 → 结合 → 细胞功能 → 结构**
   - 对酶设计可迁移为：**表达纯化 → 折叠/稳定性 → 底物结合 → 催化参数（kcat/Km）→ 体系功能 → 结构确认**

2. **采用正交 assay，避免单指标决策**
   - 这里同一目标用了 **HTRF + BLI + SPR**
   - 酶设计中也应避免仅凭 docking score 或单次活性读数，应结合**热稳定性、底物亲和、催化效率、产物选择性**等多维指标

3. **重视动力学而非只看终点活性**
   - 本段明确估计 **kon/koff/Kd**
   - 对酶设计尤其重要：不仅要看是否“有活性”，还要看**底物进入、产物释放、抑制剂结合**等动力学特征

4. **实验内控和数据处理流程要标准化**
   - 双重参比、DMSO 校正、固定 1:1 拟合模型、统一 association/dissociation 时间
   - 对酶设计高通量筛选同样重要，能减少假阳性并提高不同批次的可比性

5. **结构闭环是最强证据之一**
   - 这里用晶体学确认 PCSK9–compound 3 复合物
   - 对 enzyme design，若能拿到酶-底物/抑制剂/过渡态类似物复合物结构，能直接定位设计成败原因，指导下一轮 COT 式推理和迭代优化

6. **表达系统选择需与分子类型匹配**
   - nanobody 使用 CHO 表达，说明作者并非只追求快速表达，而是考虑正确折叠和后续应用兼容性
   - 酶设计中也应根据是否需要翻译后修饰、分泌表达、膜定位等决定宿主系统

# 该片段没有说明清楚、后续需要核对的点
1. **AnewOmni 的模型结构、模块关系、输入输出、训练范式**：**该片段未给出**。  
2. 这些 **nanobody / designed binders / compounds** 是否由模型直接生成、如何筛选出来：**该片段未给出**。  
3. 是否存在**序列-结构-文本多模态联合建模**，以及本段实验样本与该框架的对应关系：**该片段未给出**。  
4. 模型层面的 **baseline、ablation、benchmark、错误案例分析**：**该片段未给出**。  
5. HTRF 中 **Tracer（“Compound 45 22”）** 的准确定义、作用位点和竞争机制：文本存在排版断裂，需回原文核对。  
6. **Supplementary Table 9** 中 nanobody 序列的具体内容及其设计来源：**该片段未给出**。  
7. 各 assay 的实际结果数值和统计显著性：**该片段未给出**。  
8. 晶体结构的关键相互作用、分辨率和是否支持模型预测：**该片段未给出**。  
9. 数据可得性部分仅看到 **BioLiP2**，其余训练数据源和预处理细节因文本截断而**该片段未给出**。  
10. 若从 enzyme design 角度关心**催化活性、底物谱、反应选择性、过渡态稳定**等核心信息，**该片段未给出**。
