## 中文题注

**PAD 目标报警比例对 AT-SR 验证集表现的影响。** 在 Volleyball 验证集的 8 个视频、773 个片段上，仅调整训练集标定用的目标报警比例。含球 MP-GCN 固定使用第 41 轮权重。空心圆和实心方块分别标出原档 0.5% 与验证集所选档 1.5%。

(a) 五种扰动条件的平均多类准确率（MCA）。(b、c) 原始输入（C0）的 MCA 与全窗未扰动点修改率（UMR），各测一次。(d–g) 五种扰动条件的召回率、检测 F₁、中心区未扰动点报警率和偏移修复躯干归一化平均误差。召回率和修复误差均计入所有人工偏移点。F₁ 为精确率与召回率的调和平均。箭头指示指标改善方向。差值为所选档减原档，比例差用百分点（pp）表示，修复误差无量纲。

五种条件（C3–C7）依次为 Off-1L、Off-2L、Rand + Off-2L、Part-5f + Off-2L 和 Rand + Off-1L。L 表示参考躯干尺度，Rand 表示离散随机缺失，Part-5f 表示连续 5 帧部位缺失。每轮先对五种条件等权平均，点和误差线分别表示三轮均值与样本标准差。所选档按 (a) 最高、(b) 最高、(c) 最低依次确定。

## English caption

**Effect of the PAD target alarm rate on AT-SR validation performance.** The comparison uses 773 clips from eight Volleyball validation videos. Only the target rate used for training-set calibration varies. MP-GCN uses ball trajectories and the same epoch-41 checkpoint throughout. The open circle marks the original 0.5% setting and the filled square marks the validation choice of 1.5%. 

(a) Mean multiclass accuracy (MCA) over five perturbation conditions. (b, c) MCA and the full-window modification rate of unperturbed points (UMR) on the original input (C0), evaluated once. (d–g) Recall, detection F₁, the alarm rate of unperturbed points in the central frames, and mean torso-normalized offset repair error over the five conditions. Recall and repair error include all injected offsets. F₁ is the harmonic mean of precision and recall. Arrows indicate the preferred direction. Differences subtract the original setting from the selected setting. Rate differences are in percentage points (pp). Repair error is dimensionless.

Conditions C3–C7 are Off-1L, Off-2L, Rand + Off-2L, Part-5f + Off-2L and Rand + Off-1L, respectively. L is the reference torso scale. Rand indicates random missing points and Part-5f indicates a missing body part over five consecutive frames. Each draw gives equal weight to the five conditions. Points and error bars show the mean and sample standard deviation of the three draw means. Selection maximizes (a), breaking ties by maximizing (b) and then minimizing (c).
