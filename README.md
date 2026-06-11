# PINN-BIO: LFNO胰岛素-葡萄糖反应扩散仿真

该目录包含一个基于LFNO（3D Fourier Neural Operator）的胰岛素-葡萄糖系统PINN示例：

- 脚本：`insulin_glucose_rd_lfno.py`
- 空间维度：`x, y, z`
- 时间维度：`t`
- 网络输入通道：`[x, y, z, t]`
- 网络输出通道：`[G, I]`（葡萄糖/胰岛素）

## 模型方程

\[
\frac{\partial G}{\partial t} = D_g\nabla^2 G + \frac{hgp_0}{1+\alpha_i I} + M(t) - (u_b+s_i I)G - k_{g,clear}(G-G_{basal})
\]

\[
\frac{\partial I}{\partial t} = D_i\nabla^2 I + \sigma_{max}\frac{G^n}{K_g^n+G^n} - k_{i,clear}I
\]

其中 `M(t)` 是进食脉冲输入。

## 运行

```bash
source /home/xing/anaconda3/etc/profile.d/conda.sh
conda activate ann
cd /home/xing/work/pinn-bio
python insulin_glucose_rd_lfno.py
```

## 输出

训练阶段每20步打印：

- `loss`: 总损失
- `pde`: PDE残差损失
- `ic`: 初值损失

训练结束后会打印 `t=0.0/0.3/0.6/1.0` 时刻的 `G/I` 均值、最小值、最大值。

## 化学反应项改造 + ODE对比

新增脚本：`insulin_glucose_rd_vs_ode.py`

- 保留时间导数与空间导数：
	- `∂G/∂t = D_g ∇²G + R_G(G, I, t)`
	- `∂I/∂t = D_i ∇²I + R_I(G, I, t)`
- 反应项由化学反应网络给出（质量作用律）：
	- `R1: ∅ -> G`，速率 `p0`
	- `R2: G -> ∅`，速率 `k1*G`
	- `R3: G + I -> I`，速率 `k2*G*I`
	- `R4: G -> G + I`，速率 `k3*G`
	- `R5: I -> ∅`，速率 `k4*I`
	- 外源进食脉冲 `M(t)`

因此：

- `R_G = p0 + M(t) - k1*G - k2*G*I`
- `R_I = k3*G - k4*I`

脚本会与“仅时间偏导”的均匀混合 ODE 版本进行对比（去掉扩散项），并输出：

- `RMSE(G_mean)`：PDE 空间均值与 ODE 的葡萄糖误差
- `RMSE(I_mean)`：PDE 空间均值与 ODE 的胰岛素误差

运行：

```bash
source /home/xing/anaconda3/etc/profile.d/conda.sh
conda activate ann
cd /home/xing/work/pinn-bio
python insulin_glucose_rd_vs_ode.py
```

## STAT5A/STAT5B 八物种反应扩散 + PINN + ODE 对照

新增脚本：`stat5_rd_pinn_vs_ode.py`

注意：脚本按以下 8 个物种建模：

- `nucpApA`
- `pApA`
- `STAT5A`
- `pApB`
- `nucpApB`
- `STAT5B`
- `nucpBpB`
- `pBpB`

这组物种对应的是 `STAT5A/STAT5B` 二聚与入核网络，而不是经典糖酵解代谢物网络。脚本中使用质量作用律构造化学反应：

- `2 STAT5A -> pApA`
- `STAT5A + STAT5B -> pApB`
- `2 STAT5B -> pBpB`
- `pApA -> nucpApA`
- `pApB -> nucpApB`
- `pBpB -> nucpBpB`
- `nucpApA -> 2 STAT5A`
- `nucpApB -> STAT5A + STAT5B`
- `nucpBpB -> 2 STAT5B`

并据此建立 1D 反应扩散方程：

- `∂u_i/∂t = D_i ∂²u_i/∂x² + R_i(u)`

其中 `R_i(u)` 由上面的质量作用律反应项给出，边界条件为零通量 `∂u_i/∂x = 0`。

脚本会：

- 用 PINN 求解这组 8 变量 PDE
- 用相同反应项构造均匀混合 ODE 基准
- 比较 `PINN` 空间均值轨迹与 `ODE` 轨迹
- 输出每个物种的 `RMSE`

运行：

```bash
source /home/xing/anaconda3/etc/profile.d/conda.sh
conda activate ann
cd /home/xing/work/pinn-bio
python stat5_rd_pinn_vs_ode.py --device cpu
```

快速 smoke test：

```bash
python stat5_rd_pinn_vs_ode.py --device cpu --epochs 20 --n-interior 128 --n-initial 64 --n-boundary 64 --eval-nx 41 --eval-nt 41
```

输出文件位于 `outputs/`：

- `stat5_rd_pinn_vs_ode.csv`
- `stat5_rd_pinn_vs_ode.png`
- `stat5_rd_pinn_heatmaps.png`
- `stat5_rd_pinn_loss.csv`
- `stat5_rd_pinn_report.txt`

## 3D STAT5A/STAT5B 反应扩散 PINN + ODE 对照

新增脚本：`stat5_rd_3d_pinn_vs_ode.py`

这个版本将相同的 8 物种 `STAT5A/STAT5B` 反应网络扩展到三维空间：

- `u_i = u_i(x, y, z, t)`
- `∂u_i/∂t = D_i ∇²u_i + R_i(u)`

与 1D 脚本不同，这个 3D 实现为了复用 `LFNO` 谱卷积与谱拉普拉斯，采用的是**周期边界条件**，不是零通量边界。

当前 3D 脚本还加入了几项稳定化处理，专门用于改善 GPU 训练时的损失饱和问题：

- 输出参数化改为“以初值为锚点”的对数扰动形式，因此在 `t=0` 时严格满足初值
- PDE 残差按初始特征尺度归一化，降低不同物种量级差异带来的训练失衡
- PDE 损失使用平滑上限而不是硬裁剪，避免出现长时间平台
- 训练前期对 PDE 权重进行 warmup，减少初期大残差导致的不稳定更新
- 对更大的 `30 x 30 x 30` 网格，推荐使用顺序时间批次累积，避免把多个时间样本的完整计算图同时压进显存

此外，脚本现在还支持针对 `STAT5B` 分支单独调参：

- 残差权重：
	- `--residual-weight-stat5b`
	- `--residual-weight-nucpbpb`
	- `--residual-weight-pbpb`
	- `--residual-weight-papb`
	- `--residual-weight-nucpapb`
- 反应项尺度：
	- `--scale-ab-forward`
	- `--scale-bb-forward`
	- `--scale-ab-release`
	- `--scale-bb-release`

其中：

- `forward` 控制二聚/入核等消耗自由 `STAT5B` 的前向支路强度
- `release` 控制核内复合体释放回自由 `STAT5A/STAT5B` 的支路强度

脚本会：

- 训练 3D `PINN/LFNO` 模型
- 计算 3D 空间均值轨迹
- 与相同反应网络的均匀混合 `ODE` 做对比
- 输出每个物种的 `RMSE`
- 输出若干物种在最终时刻中间 `z` 切片的二维图像

运行：

```bash
source /home/xing/anaconda3/etc/profile.d/conda.sh
conda activate ann
cd /home/xing/work/pinn-bio
python stat5_rd_3d_pinn_vs_ode.py --device cpu
```

快速 smoke test：

```bash
python stat5_rd_3d_pinn_vs_ode.py --device cpu --nx 8 --ny 8 --nz 8 --width 16 --depth 2 --modes-x 4 --modes-y 4 --modes-z 4 --steps 20 --time-batch 4
```

推荐的较稳定 GPU 基线：

```bash
python stat5_rd_3d_pinn_vs_ode.py --device cuda --nx 30 --ny 30 --nz 30 --width 64 --depth 4 --modes-x 10 --modes-y 10 --modes-z 10 --steps 400 --time-batch 4 --time-batch-strategy sequential --lr 2e-4 --pde-weight 1.0 --ic-weight 1.0 --pde-warmup-steps 120 --grad-clip 0.5 --max-log-deviation 1.10
```

对这套更大网格，当前推荐范围是：

- `modes-x/y/z = 10`
	- 比之前的 `8` 更能利用 `30^3` 网格分辨率，但又不会像更高模态那样明显放大显存和 FFT 代价
- `time-batch = 4`
	- 比之前的 `8` 更适合 `30 x 30 x 30` 与 `width 64` 的组合
- `time-batch-strategy = sequential`
	- 逐个时间样本回传 PDE 残差梯度，再统一叠加 `ic/ode/data/reg` 项，等效保留一个较小时间批次，同时降低峰值显存压力

输出文件位于 `outputs/`：

- `stat5_rd_3d_pinn_vs_ode.csv`
- `stat5_rd_3d_pinn_vs_ode.png`
- `stat5_rd_3d_pinn_slices.png`
- `stat5_rd_3d_pinn_loss.csv`
- `stat5_rd_3d_pinn_report.txt`

## PEtab 实验数据转简化 CSV

新增脚本：`prepare_boehm2014_petab_csv.py`

该脚本会把 `external_data/petab_boehm2014/` 下的 PEtab 文件整理成当前 3D PINN 更容易直接读取的简化 CSV：

- `boehm2014_experiment_observations.csv`
	- 宽表格式
	- 包含 `time_minutes`、`time_normalized`
	- 以及 `pSTAT5A_rel`、`pSTAT5B_rel`、`rSTAT5A_rel` 和对应的 `*_sigma`
- `boehm2014_observable_definitions.csv`
	- 包含每个观测量的公式
	- 同时附带固定参数 `ratio`、`specC17`
- `boehm2014_model_parameters.csv`
	- 参数名、名义值、是否估计、上下界

运行：

```bash
source /home/xing/anaconda3/etc/profile.d/conda.sh
conda activate ann
cd /home/xing/work/pinn-bio
python prepare_boehm2014_petab_csv.py
```

## 3D PINN 直接拟合 PEtab 实验观测

`stat5_rd_3d_pinn_vs_ode.py` 现在除了和 Boehm 2014 ODE 做空间积分对照之外，还支持直接对实验观测进行监督。

新增参数：

- `--experiment-weight`
- `--experiment-data-csv`
- `--experiment-observable-csv`
- `--experiment-focus-observables`
- `--experiment-focus-multiplier`
- `--experiment-peak-weight`
- `--experiment-peak-window-weight`
- `--experiment-peak-window-radius`
- `--phospho-papa-init-boost`
- `--phospho-papb-init-boost`
- `--phospho-pbpb-init-boost`
- `--phospho-bias-decay`
- `--phospho-bias-papa`
- `--phospho-bias-papb`
- `--phospho-bias-pbpb`

当 `--experiment-weight > 0` 时，脚本会：

- 读取简化实验 CSV
- 把 3D 场在空间上取均值得到 `U(t)`
- 用 `boehm2014_observable_definitions.csv` 中的观测公式计算 `z_k(t)`
- 以实验噪声尺度 `sigma` 对观测残差加权

如果要优先恢复 `pSTAT5A_rel` 和 `pSTAT5B_rel` 的峰值，新增的峰值相关参数可直接使用：

- `--experiment-focus-observables`
	- 逗号分隔的观测量列表，默认是 `pSTAT5A_rel,pSTAT5B_rel`
- `--experiment-focus-multiplier`
	- 对这些重点观测量的逐点残差做额外放大
- `--experiment-peak-weight`
	- 约束重点观测量的峰高与峰点值
- `--experiment-peak-window-weight`
	- 约束重点观测量峰值附近窗口内的局部曲线形状
- `--experiment-peak-window-radius`
	- 峰值窗口半径，例如 `1` 表示使用峰点前后各一个采样点

如果当前模型长期停留在“几乎不产生 pApA / pApB / pBpB”的区域，现在还可以直接打开早期磷酸化激活参数：

- `--phospho-papa-init-boost`
	- 放大 `STAT5A + STAT5A -> pApA` 对应的 Boehm 初始化生成系数
- `--phospho-papb-init-boost`
	- 放大 `STAT5A + STAT5B -> pApB` 对应的 Boehm 初始化生成系数
- `--phospho-pbpb-init-boost`
	- 放大 `STAT5B + STAT5B -> pBpB` 对应的 Boehm 初始化生成系数
- `--phospho-bias-decay`
	- 早期时间门控偏置的衰减速率；默认峰值落在归一化时间约 `1 / decay`
- `--phospho-bias-papa`
- `--phospho-bias-papb`
- `--phospho-bias-pbpb`
	- 对 `pApA`、`pApB`、`pBpB` 的输出分支施加只在早期时间窗生效的正偏置，同时保持 `t=0` 初值严格不变

训练日志和 `stat5_rd_3d_pinn_report_*.txt` 现在会额外写出：

- `data_pointwise`
- `data_peak`
- `data_peak_window`
- `peak_obs(pSTAT5A_rel)` / `peak_obs(pSTAT5B_rel)`

其中 `peak_obs(...)` 会报告预测峰高、实验峰高、预测峰时和实验峰时，便于直接判断峰值恢复是否改善。

推荐的实验拟合起步命令：

```bash
python stat5_rd_3d_pinn_vs_ode.py \
	--device cuda \
	--nx 30 --ny 30 --nz 30 \
	--width 64 --depth 4 \
	--modes-x 10 --modes-y 10 --modes-z 10 \
	--steps 400 --time-batch 4 --time-batch-strategy sequential \
	--pde-weight 1.0 --ic-weight 1.0 \
	--boehm-weight 1.0 \
	--experiment-weight 1.0 \
	--experiment-focus-multiplier 3.0 \
	--experiment-peak-weight 2.0 \
	--experiment-peak-window-weight 1.0 \
	--phospho-papa-init-boost 1.5 \
	--phospho-papb-init-boost 2.0 \
	--phospho-pbpb-init-boost 1.5 \
	--phospho-bias-decay 12.0 \
	--phospho-bias-papa 0.6 \
	--phospho-bias-papb 0.9 \
	--phospho-bias-pbpb 0.6 \
	--output-tag petab_fit
```

如果只想做数据拟合、不想在训练阶段再加 ODE 轨迹约束，可以把：

- `--boehm-weight 0.0`

如果还想跳过训练后的 ODE 对照导出，以便更快拿到实验拟合结果，可以再加：

- `--skip-ode-eval`

脚本仍然会在训练后导出与 ODE 的对照结果，同时额外导出实验拟合文件：

- `stat5_rd_3d_pinn_experiment_fit_*.csv`
- `stat5_rd_3d_pinn_experiment_fit_*.png`

## 严格 Boehm 2014 ODE 与当前 3D PINN 对比

新增脚本：`stat5_boehm2014_ode_compare.py`

该脚本会：

- 使用 BioModels `BIOMD0000000591` 对应的 Boehm 2014 ODE 右端项与参数
- 读取当前 3D PINN 导出的 CSV
- 生成两类 ODE 对照：
	- 文献默认初值
	- 使用 3D PINN 在 `t=0` 的空间均值作为匹配初值
- 输出与 3D PINN 均值轨迹的并排比较图和误差报告

运行：

```bash
source /home/xing/anaconda3/etc/profile.d/conda.sh
conda activate ann
cd /home/xing/work/pinn-bio
python stat5_boehm2014_ode_compare.py --pinn-csv outputs/stat5_rd_3d_pinn_vs_ode_tuned_global_best.csv --output-tag tuned_global_best
```

输出文件位于 `outputs/`：

- `stat5_boehm2014_ode_vs_3d_pinn_tuned_global_best.csv`
- `stat5_boehm2014_ode_vs_3d_pinn_tuned_global_best.png`
- `stat5_boehm2014_ode_vs_3d_pinn_tuned_global_best.md`
