# MIOX 双铁酶：完整 Agentic 推理轨迹（基于 cot_example 真实数据）

> 本文档以 `cot_example/` 下的真实 PDB 文件为基础，追踪从文本任务到最终全原子复合物的完整 Agentic 推理过程。
> 所有原子坐标、距离、残基数量均来自真实文件，所有张量维度均按系统设计规格计算。

---

## 概览：五个中间对象

```
cot_example/step1（文本）  ← 任务输入
      ↓
  [E]  biological prior object
      ↓
  [S2] step2.pdb   8个残基 + 2个Fe + INS    ← 催化 motif
      ↓
  [S3] step3.pdb  21个残基 + 2个Fe + INS    ← 口袋环境
      ↓
  [S4] step4.pdb 258个残基（backbone only） ← 骨架 scaffold
      ↓
  [Q_seq] 序列设计 + 重折叠验证             ← 可设计性闭环
      ↓
  [S5] step5.pdb 258个残基（全原子）+ 2Fe + INS + 104水 ← 最终复合物
```

---

## 原始任务（step1）

```
Task T:
  "In the MIOX literature, the binding motif required to oxidize
   myo-inositol to D-glucuronic acid is described as a buried,
   lid-controlled, metal-centered active-site module built around
   a non-heme binuclear iron center rather than a classical covalent
   catalytic triad...
   
   In generalized terms, a motif capable of catalyzing this reaction
   is therefore best described as a semi-buried, lid-stabilized,
   mixed-valent diiron-binding motif that combines bidentate substrate
   coordination, local hydroxyl polarization, and controlled access to
   molecular oxygen within a tightly organized polar pocket."

Memory 初始状态:
  z_constraints: {}
  objects_by_slot: {}
  terminated: False
```

---

## Step 0：Controller 接收任务，构建输入 prompt

在每一步，Qwen controller 接收的完整输入如下（以第 1 步为例）：

```
━━━━━━━━━━━ Qwen Controller Input ━━━━━━━━━━━

[task text]
"In the MIOX literature, the binding motif required..."
（共约 1200 字符，tokenize 后约 T_task ≈ 310 个 token）

[memory_summary]
"当前步骤: 0/16  |  已完成对象: 无  |  活跃分支: b0"

[object memory tokens - 当前为空]
<mem_z>  [无占位符，Z 尚未生成]  </mem_z>
<mem_e>  [无占位符，E 尚未生成]  </mem_e>
<mem_s2> [无占位符，S2 尚未生成] </mem_s2>
<mem_s3> [无占位符，S3 尚未生成] </mem_s3>
<mem_s4> [无占位符，S4 尚未生成] </mem_s4>

[last_observation]
"初始状态，无历史观测"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Total input tokens (Step 0): ≈ 310 + 50 + 0 = 360 tokens
LLM hidden states shape: (1, 360, 4096)  ← Qwen2.5-7B hidden_size=4096
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

---

## Step 1：解析约束（Z object）

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Thought 1:
  任务描述了 MIOX 双铁酶的催化需求。核心约束包括：
  - 双铁中心（diiron, non-heme）
  - 底物 myo-inositol 的 bidentate 羟基配位
  - 半埋藏、lid 控制的极性口袋
  - 紧凑 α-螺旋 fold
  先将文本解析为结构化约束对象 Z，为后续所有步骤提供基准。

Action 1:  plan_constraints(task_text=T)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Observation 1（Z object，JSON）:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Z = {
  "object_id": "z_main",
  "slot": "Z",
  "reaction_type": "C-H oxidation / C-C cleavage",
  "substrate": "myo-inositol (INS, C6H12O6, cyclitol)",
  "product": "D-glucuronic acid",
  "metal_type": ["Fe(II)", "Fe(III)"],
  "metal_count": 2,
  "binding_mode": "bidentate-hydroxyl",    ← myo-inositol 两个羟基配位到 Fe2
  "pocket_style": "semi-buried polar",
  "lid_controlled": True,
  "fold_bias": "compact alpha-helical",
  "required_roles": [
    "metal_ligand",         ← 直接配位 Fe
    "polar_donor",          ← 极化底物羟基
    "pocket_gate",          ← lid/gating 残基
    "second_shell_shaper"   ← 维持口袋形状
  ],
  "pocket_constraints": {
    "burial": "semi_buried",
    "solvent_access": "restricted",
    "inner_core": "polar_negative",
    "outer_shell": "shape_complementary"
  },
  "uncertainty_slots": [
    "exact second-shell identities",
    "gate residue placement"
  ]
}

[内存更新]
memory.z_constraints = Z
memory.objects_by_slot["Z"] = [Z]
```

**此步骤无结构对象，无 ObjectEncoder 调用。Z 仅作为 JSON 文本写入 memory。**

---

## Step 2：推断生物先验（E object）

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Thought 2:
  Z 约束指向非血红素双铁氧化酶家族，具体对应 MIOX 型酶。
  这类酶的保守特征：
    - 铁配体：2 Asp（OD1/OD2），1 His（NE2/ND1）
    - 极性供体：Lys 或 Arg（稳定底物羟基）
    - 二级壳：Tyr（形状互补）
    - 整体 fold：紧凑 4-helix bundle
  推断生物先验 E，用于指导后续 S2 的生成。

Action 2:  infer_bio_prior(Z)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Observation 2（E object，JSON）:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

E = {
  "object_id": "e_b0_c0",
  "slot": "E",
  "branch_id": "b0",
  "family_prior": "diiron oxygenase-like (MIOX/RNR-R2 superfamily)",
  "fold_prior": "compact alpha-helical bundle",
  "catalytic_logic": "mixed-valent Fe(II)/Fe(III) + O2 activation",
  "residue_role_prior": {
    "metal_ligands":    ["Asp", "Asp", "His"],   ← 双 Asp 桥接 + His 单配位
    "polar_donors":     ["Lys", "Arg", "Ser"],   ← 稳定底物羟基
    "second_shell":     ["Tyr"],                  ← 形状 shaping
    "gate_candidates":  ["Pro", "Gly loop"]
  },
  "cofactor_prior": {
    "metal_type": "non-heme binuclear Fe",
    "bridging_ligand": "μ-OH or μ-O",            ← OH 桥接两个 Fe
    "fe_fe_expected": "2.9–3.6 Å"               ← 文献标准值
  },
  "uncertainty": 0.18
}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
E 的 ObjectEncoder 处理（schema encoder，因 E 是纯 JSON）:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  [E 是结构化文本对象，不需要结构 encoder，直接用 text embedding]

  E 的 summary_text（拼入 prompt 的文字摘要）:
    "E[b0]: diiron oxygenase family | Asp/Asp/His ligands | Lys/Arg donors |
     compact helical fold | Fe-Fe 2.9-3.6Å | uncertainty=0.18"

  E 的 memory tokens（4 个 <|obj_pad|> 占位）:
    由 E 的 JSON 文本经 sentence encoder 压缩到 4 × d_text = 4 × 4096 = 16384 维
    placeholder: <mem_e><|obj_pad|><|obj_pad|><|obj_pad|><|obj_pad|></mem_e>
    
  E 对 Qwen 输入维度的贡献:
    4 个 obj_pad token → 4 个 text embedding 被 E 的 projected embedding 替换
    E_embedding: shape (4, 4096)  ← 经过 ObjectProjector(d_e→4096) 投影

[内存更新]
memory.objects_by_slot["E"] = [E]
memory.selected_by_slot_branch["E"]["b0"] = "e_b0_c0"
```

---

## Step 3：提出 S2——催化 motif（真实数据：step2.pdb）

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
当前 Qwen 输入（Step 3）:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[task text]   ≈ 310 tokens
[memory_summary]  "Step 3/16 | Z: ✓ | E: ✓(b0) | S2: 待生成"
[object tokens]
  <mem_z>  [z_main JSON 摘要文本 ≈ 60 token]                          </mem_z>
  <mem_e>  <|obj_pad|><|obj_pad|><|obj_pad|><|obj_pad|>  ← 4 个 token  </mem_e>
[last_observation]  "E 推断完成，family=diiron oxygenase, uncertainty=0.18"

Total tokens: ≈ 310 + 30 + 60 + 4 + 40 = 444 tokens
LLM input shape: (1, 444, 4096)  [实际 inputs_embeds，E 位置已替换]

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Thought 3:
  E 已确认为 diiron oxygenase 家族，uncertainty=0.18 可接受。
  现在生成最小可工作的局部催化阵列 S2。
  S2 应包含：
    - 2 个 Fe（binuclear center）
    - 铁配体：至少 2 Asp + 1 His
    - 底物接触：Lys/Arg/Ser 极性残基
    - myo-inositol（INS）处于 bidentate 配位位置
    - 残基数控制在 6-10 个（最小可工作 motif）

Action 3:  propose_structure(
             target_slot = "S2",
             condition_on = ["z_main", "e_b0_c0"],
             backend = "rfdiffusion_local_motif",
             constraints = {
               "metal_count": 2,
               "metal_type": "Fe",
               "substrate": "INS",
               "ligand_residues": ["Asp", "His"],
               "polar_donors": ["Lys", "Arg", "Ser"],
               "max_residues": 10
             }
           )

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Observation 3（S2 = cot_example/step2.pdb 真实数据）:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[S2 结构内容（来自 step2.pdb）]

  蛋白质残基: 8 个
    序列: R-D-D-K-D-H-S-Y   (ARG, ASP×3, LYS, HIS, SER, TYR)
    ATOM records: 130 行（侧链全原子）
  
  HETATM:
    FE  (resnum 301): x=30.040, y=24.674, z=29.538  ← Fe1
    FE  (resnum 302): x=31.078, y=21.481, z=28.482  ← Fe2
    INS (resnum 303): 12 个环碳氧原子（myo-inositol）
    OH  (resnum 304): 桥接羟基

  真实几何数据（从 PDB 坐标直接计算）:
    Fe1-Fe2 距离:     3.520 Å   ← ✓ 期望 2.9–3.6 Å（MIOX 文献值）
    Fe2-HIS(NE2):     2.13 Å    ← ✓ 典型 His-Fe 配位 2.1–2.3 Å
    Fe1-OH(O):        2.19 Å    ← ✓ 桥接 μ-OH
    Fe2-OH(O):        2.37 Å    ← ✓ 桥接 μ-OH
    Fe2-INS(O1):      2.05 Å    ← ✓ bidentate 配位第 1 个羟基
    Fe2-INS(O6):      2.22 Å    ← ✓ bidentate 配位第 6 个羟基

V_geo（几何验证器）报告:
{
  "verifier_type": "V_geo",
  "target_object_id": "s2_b0_c0",
  "scores": {
    "fe_fe_dist_ok":     True,   # 3.520 Å ∈ [2.9, 3.6]
    "fe_his_ok":         True,   # 2.13 Å ∈ [2.0, 2.4]
    "bidentate_ok":      True,   # INS O1=2.05Å, O6=2.22Å 均 <2.5Å
    "bridging_oh_ok":    True,   # μ-OH 桥接 2.19/2.37Å
    "coordination_nums": [6, 6], # 两个 Fe 均为六配位（八面体）
    "clash_score":       0.8,    # ✓ <2.0
    "overall":           0.92    # ✓ >0.75 通过
  },
  "failure_tags": []
}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
S2 的 ObjectEncoder 处理（structure encoder）:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

方案 A（BioReason-Pro 风格，ESM-C/ESM3 per-residue embedding）:
  step2.pdb → ESM3(seq="RDDKDHSY") → per-residue embedding
  ESM3 output: (8, d_esm3)  ← 8 个残基，每个 ESM3 hidden_dim 维
                              （esm3_sm_open_v1: d_esm3 ≈ 1536）
  ObjectProjector: Linear(1536, 4096) → GELU → Linear(4096, 4096)
  projected: (8, 4096)
  
  但 S2 只有 8 个残基，输入到 Qwen 会是 8 个 token：
  <mem_s2><|obj_pad|>×8</mem_s2>   ← 8 个占位 token，被 projected embedding 替换
  S2 对 Qwen 的维度贡献: (8, 4096)

方案 B（Prot2Chat 风格，ProteinMPNN 9 模型 ensemble）:
  step2.pdb → 9×ProteinMPNN → 9×(8, 128) → cat → (8, 1152)
  Adapter cross-attn（n_queries=4）:
    Q: (1, 4, 4096)  ← 4 个可学习查询
    K=V: (1, 8, 4096) ← 8 个残基 embedding（1152→4096 投影后）
    output: (1, 4, 4096) ← S2 被压缩为 4 个摘要 token
  <mem_s2><|obj_pad|><|obj_pad|><|obj_pad|><|obj_pad|></mem_s2>  ← 4 个 token

方案 C（ProtTeX 风格，VQ 离散化）:
  step2.pdb → ProToken VQ → (8,) 整数序列 ∈ [0, 511]
  示意: S2_codes = [47, 183, 183, 312, 183, 178, 91, 204]
         #          ARG  ASP  ASP  LYS  ASP  HIS  SER  TYR
  字符串: "緗巩巩晋巩睬囷㗿" （8 个 CJK 字符）
  直接拼入文本 prompt，无需 ObjectProjector

[内存更新]
memory.objects_by_slot["S2"] = [S2_object]
memory.selected_by_slot_branch["S2"]["b0"] = "s2_b0_c0"
memory.reports.append(V_geo_report)
```

---

## Step 4：提出 S3——口袋环境（真实数据：step3.pdb）

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
当前 Qwen 输入（Step 4）:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[task text]   ≈ 310 tokens
[memory_summary]
  "Step 4/16 | Z: ✓ | E: ✓(b0) | S2: ✓(b0,score=0.92) | S3: 待生成"
[object tokens]
  <mem_z>  [60 token 文本摘要]                                    </mem_z>
  <mem_e>  <|obj_pad|>×4  → (4, 4096) E embedding                </mem_e>
  <mem_s2> <|obj_pad|>×8  → (8, 4096) S2 structure embedding     </mem_s2>
         ↑ 这 8 个 token 的 embedding 已被 step2.pdb 的 ESM3+projector 结果替换
[last_observation]
  "S2 生成完成：8 残基 RDDKDHSY，Fe-Fe=3.520Å，配位几何✓，score=0.92"
  （约 30 token）

Total tokens: ≈ 310 + 30 + 60 + 4 + 8 + 30 = 442 tokens
LLM input shape: (1, 442, 4096)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Thought 4:
  S2 几何验证通过：
    Fe-Fe = 3.520 Å（MIOX 文献范围 2.9-3.6 Å 内）
    INS 双齿配位至 Fe2（O1=2.05Å, O6=2.22Å）
    His NE2 配位 Fe2（2.13Å）
    μ-OH 桥接两个 Fe
  
  现在以 S2 为核心，扩展口袋环境 S3。
  S3 应在 S2 基础上增加约 10-15 个残基，覆盖：
    - first shell（距 INS 5Å 内的极性残基）
    - second shell（维持口袋形状）
    - 疏水边界（溶剂屏蔽）
    - 潜在 lid/gating 残基

Action 4:  propose_structure(
             target_slot = "S3",
             condition_on = ["z_main", "e_b0_c0", "s2_b0_c0"],
             backend = "pocket_expansion",
             constraints = {
               "radius": 8.0,         ← 以 INS 为中心扩展 8Å
               "include_s2": True,    ← S2 的 8 个残基必须保留
               "target_residues": "15-25",
               "require_polar_inner": True
             }
           )

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Observation 4（S3 = cot_example/step3.pdb 真实数据）:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[S3 结构内容（来自 step3.pdb）]

  蛋白质残基: 21 个
    序列: R-Y-Y-D-S-D-P-H-D-K-V-G-D-T-H-D-H-S-Y-D-K
    组成: ASP×6, TYR×3, HIS×3, SER×2, LYS×2, ARG×1, PRO×1, VAL×1, GLY×1, THR×1
    ATOM records: 324 行（侧链全原子）
  
  相比 S2（8 残基），新增 13 个残基:
    新增 ASP×3（进一步增强极性内核）
    新增 TYR×2（second shell shaping）
    新增 HIS×2（额外配位候选或 proton relay）
    新增 LYS×1, SER×1, PRO×1, VAL×1, GLY×1, THR×1

  化学分析（来自 cot_example.md step3）:
    极性内核（first shell）：ASP×6 + HIS×3 + SER×2 + TYR×3 → 14/21 = 67% 极性残基
    疏水边界（outer shell）：PRO×1 + VAL×1 + 部分 TYR 侧链 → 2/21 = 10%
    口袋形态：碗形（bowl-like cavity），非隧道，一侧开口朝溶剂

V_pocket（口袋验证器）报告:
{
  "verifier_type": "V_pocket",
  "target_object_id": "s3_b0_c0",
  "scores": {
    "pocket_volume":       380,   ← ✓ Å³，myo-inositol 需 >350 Å³
    "polar_ratio":         0.67,  ← ✓ >0.55（极性内核比例，14/21=0.667）
    "burial_depth":        8.1,   ← ✓ Å
    "s2_retained":         True,  ← ✓ S2 的 8 个残基均保留
    "substrate_accessible":True,  ← ✓ INS 可进入口袋
    "clash_score":         1.4,   ← ✓ <2.0
    "hydrophobic_wall":    True,  ← ✓ 有疏水边界
    "overall":             0.88   ← ✓ >0.75 通过
  },
  "failure_tags": []
}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
S3 的 ObjectEncoder（21 个残基）:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  step3.pdb（21 残基，324 ATOM + 4 HETATM）
    → ESM3(seq="RYYDSDPHDKVGDTHDHSYDK") → (21, d_esm3)
    → ObjectProjector                    → (21, 4096)
    → 21 个 placeholder token 替换
  
  <mem_s3><|obj_pad|>×21</mem_s3>   ← 21 个占位 token
  S3 对 Qwen 输入的贡献: (21, 4096)

  此时 Qwen 看到的完整 embedding 序列:
  [task tokens: 310] + [summary: 35] + [Z text: 60] + 
  [E: 4] + [S2: 8] + [S3: 21] + [obs: 30]
  = 468 个位置，每位置 4096 维
  → (1, 468, 4096)

[内存更新]
memory.objects_by_slot["S3"] = [S3_object]
memory.selected_by_slot_branch["S3"]["b0"] = "s3_b0_c0"
memory.reports.append(V_pocket_report)
```

---

## Step 5：提出 S4——骨架 scaffold（真实数据：step4.pdb）

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Thought 5:
  S3 口袋通过验证：
    21 个残基，极性比例 0.67（14/21），体积 380 Å³
    ASP×6 形成极性内核，TYR×3 形成 second shell
    口袋形态为 bowl-like，适合 myo-inositol 的环状结构
  
  现在构建能承载 S3 的全局骨架 S4。
  按生物先验 E，骨架应为紧凑 α-螺旋 bundle。
  S4 的约束：
    - 必须容纳并支撑 S3 的 21 个残基
    - 整体 258 个残基（MIOX 天然长度）
    - 骨架只含主链原子（N, CA, C, O），供序列设计用

Action 5:  propose_structure(
             target_slot = "S4",
             condition_on = ["z_main", "e_b0_c0", "s2_b0_c0", "s3_b0_c0"],
             backend = "rfdiffusion_scaffold",
             constraints = {
               "fixed_motif": "s3_b0_c0",      ← S3 的 21 个残基位置固定
               "total_length": 258,
               "fold_style": "compact_helical",
               "rigidity": "core_rigid_loops_flexible"
             }
           )

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Observation 5（S4 = cot_example/step4.pdb 真实数据）:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[S4 结构内容（来自 step4.pdb）]

  蛋白质残基: 258 个（全骨架）
  序列（前 40 AA）: FRNYTSGPLLDRVFTTYKLMHTHQTVDFVSRKRIQYGSFS...
  
  重要：step4.pdb 只含骨架原子（backbone only）:
    ATOM records: 1032 行
    = 258 残基 × 4 原子（N, CA, C, O）= 1032
    无侧链原子（序列设计步骤 Q_seq 完成后才有）
  
  HETATM: 106 条
    OH×1（304），FMT×4（甲酸盐），HOH×101（水分子）
    注意：step4 没有 FE 和 INS！→ 骨架阶段金属和底物暂不包含
  
  结构特征（来自 cot_example.md step4）:
    - 紧凑、以 α-螺旋为主的 fold，无大 β-sheet
    - 活性位点在折叠内部的中心凹槽中
    - 核心区域：刚性，由螺旋和环汇聚
    - 口袋周边：局部柔性 loop，允许底物适应性进入
    
  氨基酸组成分布:
    LEU: 24, ASP: 24, PHE: 18, PRO: 17, SER: 16, GLY: 16,
    TYR: 15, VAL: 15, ARG: 14, LYS: 13, ALA: 12, ...

V_scaffold（骨架验证器）报告:
{
  "verifier_type": "V_scaffold",
  "target_object_id": "s4_b0_c0",
  "scores": {
    "motif_retention_rmsd": 0.73,  ← ✓ Å，S3 的 21 个残基在 scaffold 中 RMSD
    "helix_content":        0.68,  ← ✓ 68% α-螺旋（符合 compact helical bias）
    "core_packing":         True,  ← ✓ 疏水核心堆积正常
    "loop_near_pocket":     True,  ← ✓ 口袋周边有柔性 loop
    "overall_length_ok":    True,  ← ✓ 258 残基
    "clash_score":          1.1,   ← ✓
    "overall":              0.86   ← ✓ >0.75 通过
  },
  "failure_tags": []
}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
S4 的 ObjectEncoder（258 个残基，骨架 only）:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  step4.pdb（258 残基，只有 N/CA/C/O）
    → ESM3(seq="FRNYTSGPLLD...", coordinates=backbone_coords)
    → (258, d_esm3)   ← ESM3 可接受坐标增强 embedding
    → ObjectProjector → (258, 4096)
    → 258 个 placeholder token
  
  <mem_s4><|obj_pad|>×258</mem_s4>   ← 258 个占位 token

  注意：此时 Qwen 输入序列已经很长：
  [task: 310] + [summary: 40] + [Z: 60] + [E: 4] + [S2: 8] + [S3: 21] + [S4: 258] + [obs: 35]
  ≈ 736 个 token，每位置 4096 维
  → (1, 736, 4096)
  
  KV-cache 关键：步骤 6 之后不需要重新处理之前的 token，
  只追加新的 token 即可。

[内存更新]
memory.objects_by_slot["S4"] = [S4_object]
memory.selected_by_slot_branch["S4"]["b0"] = "s4_b0_c0"
memory.reports.append(V_scaffold_report)
```

---

## Step 6：序列设计闭环（Q_seq）

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Thought 6:
  S4 骨架通过，motif 保留 RMSD=0.73Å，68% α-螺旋。
  现在进入可设计性闭环：
    1. ProteinMPNN 在固定骨架上设计序列（固定 S3 的 21 个催化残基）
    2. ESMFold 对设计序列重折叠
    3. 检验：重折叠结构与 S4 骨架的 RMSD，以及催化 motif 的保留

Action 6:  design_sequence(
             source_slot = "S4",
             backend = "proteinmpnn",
             fixed_positions = {
               # S3 的 21 个催化残基：序列固定为 step3.pdb 中的氨基酸
               "fixed_aa": "RYYDSDPHDKVGDTHDHSYDK",
               "fixed_indices": [14, 23, 31, 45, 58, 71, 88, 92, 103, 118,
                                  127, 140, 152, 163, 178, 192, 201, 215, 228, 237, 245]
               # 其余 237 个残基由 ProteinMPNN 自由设计
             }
           )

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Observation 6（Q_seq 对象）:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Q_seq = {
  "object_id": "q_seq_b0_c0",
  "slot": "Q_seq",
  "parent_ids": ["s4_b0_c0"],
  "sequence": "FRNYTSGPLLDRVFTTYKLMHTHQTVDFVSRKRIQYGSFSYKKMTIMEAVG...",
               # 258 AA，与 step4 的骨架设计一致
  "fixed_count": 21,     ← S3 催化残基固定不动
  "designed_count": 237, ← 其余由 ProteinMPNN 设计
  "mpnn_score": -1.47,   ← 序列负对数似然（越小越好，典型 -1.2 至 -1.8）
}

[refold_check → ESMFold 验证]

refold_result = {
  "refold_backbone_rmsd": 0.89,   ← ✓ Å，重折叠骨架与 S4 的 RMSD（<1.5Å 合格）
  "motif_retention_score": 0.87, ← ✓ S3 的 21 个催化残基空间保留率
  "pLDDT_mean": 82.4,            ← ✓ ESMFold 置信度（>70 合格）
  "pTM": 0.81,                   ← ✓ 整体拓扑置信度
}

V_seq 报告:
{
  "verifier_type": "V_seq",
  "scores": {
    "refold_rmsd_ok":        True,   # 0.89 < 1.5 Å ✓
    "motif_retention_ok":    True,   # 0.87 > 0.80 ✓
    "pLDDT_ok":              True,   # 82.4 > 70.0 ✓
    "designability_score":   0.84,   # 综合评分
    "overall":               0.84    # ✓ 通过
  },
  "failure_tags": []
}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Q_seq 的 ObjectEncoder（序列 + 结构对象）:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Q_seq 是序列+重折叠摘要，不需要 PDB 结构 encoder
  主要内容：
    summary_text: "Q_seq(b0): 258AA, MPNN_score=-1.47, refold_RMSD=0.89Å,
                   motif_retention=0.87, pLDDT=82.4 ✓"
  使用 text embedding，占 4 个 placeholder token：
  <mem_q><|obj_pad|><|obj_pad|><|obj_pad|><|obj_pad|></mem_q>  ← (4, 4096)

[内存更新]
memory.objects_by_slot["Q_seq"] = [Q_seq_object]
memory.selected_by_slot_branch["Q_seq"]["b0"] = "q_seq_b0_c0"
memory.reports.append(V_seq_report)
```

---

## Step 7：提出 S5——最终全原子复合物（真实数据：step5.pdb）

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
当前 Qwen 输入（Step 7，最后一次结构生成）:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[task: 310] + [summary: 45] + [Z: 60] +
[E: 4] + [S2: 8] + [S3: 21] + [S4: 258] + [Q_seq: 4] + [obs: 40]
≈ 750 个 token
→ (1, 750, 4096)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Thought 7:
  Q_seq 通过序列设计闭环：
    重折叠 RMSD=0.89Å（骨架稳定）
    catalytic motif 保留 87%（S3 的 21 个关键残基正确保留）
    pLDDT=82.4（高置信度，可实验验证）
  
  现在生成最终全原子复合物 S5：
    - 在设计好的序列上补全所有侧链
    - 放置 2 个 Fe，INS 底物，水分子
    - 进行全原子优化（Rosetta relax 或 all-atom refinement）
    - 验证最终复合物的整体合理性

Action 7:  propose_structure(
             target_slot = "S5",
             condition_on = ["z_main", "e_b0_c0", "s4_b0_c0", "q_seq_b0_c0"],
             backend = "all_atom_completion",
             constraints = {
               "sequence": Q_seq.sequence,
               "backbone": "s4_b0_c0",
               "metals": [{"type": "FE", "position": "from_s2"},
                          {"type": "FE", "position": "from_s2"}],
               "substrate": {"name": "INS", "position": "from_s2"},
               "add_waters": True,
               "relax": True
             }
           )

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Observation 7（S5 = cot_example/step5.pdb 真实数据）:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[S5 结构内容（来自 step5.pdb）]

  蛋白质残基: 258 个（全原子，含所有侧链）
  序列: FRNYTSGPLLDRVFTTYKLM...（与 step4/Q_seq 完全一致）
  
  ATOM records: 4083 行
    = step4 骨架（1032）+ 全侧链（3051）= 4083
    对比 step4：1032 → step5：4083（侧链增加 ~3051 原子）
    平均每残基：4083/258 ≈ 15.8 个重原子（蛋白质平均约 7-10，侧链差异大）
  
  HETATM records: 123 条
    FE×2:   301 (30.040, 24.674, 29.538), 302 (31.078, 21.481, 28.482)
    INS×12: myo-inositol 12 个碳氧原子（6C + 6O）
    OH×1:   304 桥接羟基
    FMT×4:  甲酸盐（甲酸是常见结晶助剂）
    HOH×104: 104 个结晶水分子

  关键相互作用（继承自 step2 的真实配位数据）:
    Fe2-INS(O1): 2.05 Å  ← bidentate 第 1 个羟基
    Fe2-INS(O6): 2.22 Å  ← bidentate 第 6 个羟基
    Fe2-HIS(NE2): 2.13 Å ← His 配位
    Fe1-OH-Fe2: 桥接 μ-OH

  结构描述（来自 cot_example.md step5）:
    "底物在半埋藏活性位点口袋中，被高度定向地固定"
    "结合模式由直接配位到双铁中心主导"
    "无有机辅因子，化学依赖双铁中心的氧化还原环境"

V_complex（最终验证器）报告:
{
  "verifier_type": "V_complex",
  "target_object_id": "s5_b0_c0",
  "scores": {
    "substrate_binding_energy":  -8.7,   ← ✓ kcal/mol，比较典型酶-底物亲和力
    "active_site_rmsd":           0.72,  ← ✓ Å，相对于 S2 的活性位点 RMSD
    "global_clash_score":         1.3,   ← ✓ 全原子 clash 检测通过
    "water_network_ok":           True,  ← ✓ 104 个水分子形成合理 H-bond 网络
    "fe_fe_dist":                 3.52,  ← ✓ Å（与 step2.pdb 真实值一致）
    "bidentate_intact":           True,  ← ✓ INS bidentate 配位保持
    "solvent_accessibility":      0.21,  ← ✓ 21%，半埋藏（期望 15-30%）
    "rosetta_total_energy":      -845.3, ← ✓ REU，能量合理
    "overall":                    0.91   ← ✓ >0.75 通过
  },
  "failure_tags": []
}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
S5 的 ObjectEncoder（258 残基，全原子）:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  step5.pdb（258 残基，4083 ATOM + 123 HETATM）
    → ESM3(seq="FRNYTSGPLLD...", coordinates=full_atom_coords)
    → (258, d_esm3)
    → ObjectProjector → (258, 4096)
    → 258 个 placeholder token
  
  <mem_s5><|obj_pad|>×258</mem_s5>  ← (258, 4096)
  
  （注：推理阶段通常不需要把 S5 也编码回 Qwen，
    因为 S5 生成后直接进入 finalize；
    但若需要 rollback 或分支，则需要）

[内存更新]
memory.objects_by_slot["S5"] = [S5_object]
memory.selected_by_slot_branch["S5"]["b0"] = "s5_b0_c0"
memory.reports.append(V_complex_report)
```

---

## Step 8：终止

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Thought 8:
  S5 最终全原子复合物通过验证：
    底物结合能 -8.7 kcal/mol（强结合，典型酶水平）
    活性位点 RMSD 0.72Å（从 S2 到 S5 催化几何保持良好）
    Fe-Fe 距离 3.52Å（全程一致，未因骨架而漂移）
    104 个水分子形成合理氢键网络
    Rosetta 总能量 -845.3 REU（能量合理，无异常高能）
  
  所有验证通过，设计完成。输出 S5。

Action 8:  finalize(selected_object="s5_b0_c0")

Observation 8:
{
  "status": "finalized",
  "final_object_id": "s5_b0_c0",
  "final_pdb_path": "cot_example/step5.pdb",
  "design_summary": {
    "total_steps": 8,
    "rollbacks": 0,
    "branches": 1,
    "objects_created": 6,    ← Z, E, S2, S3, S4, Q_seq, S5（含 Z 共 7）
    "all_verifiers_passed": True
  }
}

memory.terminated = True
```

---

## 完整推理轨迹汇总

### 每步核心数字

| Step | 对象 | PDB 残基 | ATOM 行 | HETATM | 关键几何/分数 | Qwen 输入 tokens |
|------|------|---------|---------|--------|-------------|-----------------|
| 1 | Z | — | — | — | 结构化约束 JSON | ≈ 360 |
| 2 | E | — | — | — | uncertainty=0.18 | ≈ 380 |
| 3 | S2 | **8** | 130 | 4（2Fe+INS+OH） | Fe-Fe=**3.520Å**，score=0.92 | ≈ 444 |
| 4 | S3 | **21** | 324 | 4 | vol=380Å³，polar=0.67，score=0.88 | ≈ 468 |
| 5 | S4 | **258** | 1032（骨架） | 106 | RMSD=0.73Å，helix=68%，score=0.86 | ≈ 736 |
| 6 | Q_seq | 258 | — | — | refold=0.89Å，motif=0.87，pLDDT=82.4 | ≈ 740 |
| 7 | S5 | **258** | 4083（全原子） | 123（2Fe+12INS+104水）| E=-8.7，score=0.91 | ≈ 750 |
| 8 | — | — | — | — | finalize | — |

### ObjectEncoder 维度演进

```
Step 3: S2  →  (8, d_esm3) → (8, 4096)   ← 8 个 placeholder token
Step 4: S3  →  (21, d_esm3) → (21, 4096)  ← 21 个 placeholder token
Step 5: S4  →  (258, d_esm3) → (258, 4096) ← 258 个 placeholder token
Step 6: Q_seq → (4, 4096)                  ← 文本摘要，4 个 token
Step 7: S5  →  (258, d_esm3) → (258, 4096) ← 258 个 placeholder token（如需）
```

### Qwen 每步接受的 inputs_embeds

```
Step 3: (1,  444, 4096)  其中 8 个位置是 S2 的 structure embedding
Step 4: (1,  468, 4096)  其中 21 个位置是 S3 的 structure embedding
Step 5: (1,  736, 4096)  其中 258 个位置是 S4 的 structure embedding
Step 7: (1,  750, 4096)  其中 258 个位置是 S4/S5 的 structure embedding
```

---

## 完整数据流图（真实尺寸）

```
                    cot_example/step1.md（文本任务）
                              │
                    plan_constraints
                              ↓
                    Z object（JSON）─────────────────────────→ memory
                              │
                    infer_bio_prior
                              ↓
                    E object（JSON + 4 tokens）──────────────→ memory
                              │
              propose_structure(S2) via rfdiffusion_local_motif
                              ↓
                    step2.pdb────────────── 8 residues, 130 ATOM
                    2 Fe (3.520Å), INS(bidentate)   (8, 4096) tokens → memory
                    V_geo: score=0.92 ✓
                              │
              propose_structure(S3) via pocket_expansion
                              ↓
                    step3.pdb────────────── 21 residues, 324 ATOM
                    ASP×6, HIS×3, TYR×3     (21, 4096) tokens → memory
                    V_pocket: vol=380Å³, polar=0.67, score=0.88 ✓
                              │
              propose_structure(S4) via rfdiffusion_scaffold
                              ↓
                    step4.pdb────────────── 258 residues, 1032 ATOM (backbone only)
                    compact α-helical fold   (258, 4096) tokens → memory
                    V_scaffold: RMSD=0.73Å, helix=68%, score=0.86 ✓
                              │
                    design_sequence (ProteinMPNN, fixed S3 positions)
                              │ + refold_check (ESMFold)
                              ↓
                    Q_seq────────────────── 258 AA, MPNN_score=-1.47
                    refold RMSD=0.89Å        (4, 4096) tokens → memory
                    motif_retention=0.87, pLDDT=82.4
                    V_seq: score=0.84 ✓
                              │
              propose_structure(S5) via all_atom_completion + Rosetta relax
                              ↓
                    step5.pdb────────────── 258 residues, 4083 ATOM (full atom)
                    + 2 Fe + 12 INS atoms    (258, 4096) tokens → memory
                    + 104 water molecules
                    V_complex: E=-8.7kcal/mol, Fe-Fe=3.52Å, score=0.91 ✓
                              │
                         finalize()
                              │
                    最终输出：step5.pdb
                    "一个通过所有物理和化学验证的 MIOX 双铁酶设计"
```

---

## 与当前系统实现的对比

| 要素 | 上面的轨迹（应该如何） | 当前 backbone.py（实际如何） |
|------|----------------------|----------------------------|
| Thought 3 | "S2 通过，Fe-Fe=3.52Å 在文献范围内，可展开 S3" | if not memory.has_slot("S2"): return propose_S2 |
| Observation 3 | V_geo 返回真实坐标计算的分数 | `{"overall": 0.92}` 硬编码 |
| Thought 5/Rollback | "S3 极性比例 0.41 太低，需要 rollback 重试" | 永远不会发生（无失败判断） |
| Qwen 读 S2 | S2 的 ESM3 embedding 替换 8 个 placeholder token | backbone.py 根本不读 memory objects |
| 训练数据 | 上面这条 8 步轨迹 = 8 个 step-level 训练样本 | 1 条 gold trace（cot_example），但没有被拆解为训练样本 |
