# 24 AP、16 UE 的 TD3-CMT 仿真

在本文件所在目录用 PowerShell 执行。依赖见 requirements.txt。

## 系统配置

- settings.py 中 GRID_X=6、GRID_Y=4，共 24 个 AP，N_UE=16。主 AP 为 bs，23 个小型 AP 编号为 ap_0 至 ap_22。原有 4 AP 权重和轨迹不可混用。
- 房间为 10 m × 10 m × 3 m。主 AP 从原网格角点移至 (0, 0, 2.4) m，23 个小 AP 保留原坐标。旧模型和旧布局路径损耗不能用于新训练。
- 主 AP 服务全部 16 个用户。每帧通过五轮线性分配为每个用户选择五个不同的小 AP，每个小 AP 最多服务四个用户。各候选槽位成本为大尺度功率增益的倒数乘以（已有负载 + 槽位序号），槽位从 1 起算。未激活节点不发射。

## 离线配对试验

    python offline_tracks.py
    python offline_compare.py
    python verify_offline.py
    python plot_offline.py

后两条指令分别验证默认参数的结果和生成对照图与配对差值表。第一条指令调用 trajectory_v2 生成五条轨迹，第二条指令回放并覆盖 offline_center 下的 CSV。默认实验为 16 UE、15/10 dBm、2.0～2.1 m/s，200 ms。frame 是从零开始的决策帧，center 为 0 表示原角点，1 表示中心。side 表示小 AP 方阵边长，k 为 0 表示原最近两节点策略，4 和 5 表示全覆盖主 AP 加指定数量的小 AP。SE 为系统总频谱效率，单位 bit/s/Hz。sd 是五条轨迹均值的样本标准差。no_interference 和 no_reradiation 分别在计算分母时移除多用户干扰或再辐射项，仅用于诊断。
全数字 CMT 用单位阵替代射频矩阵，保留展宽 0.08 的原协方差截断秩、原服务集合、相位跟踪和混合 0.01 参考流功率。每个 AP 独立求解，未采用全网联合优化。8×8 混合阵列仍用四条射频链。所有测试使用帧初信息设计并在帧末计算性能。

## 训练参数

- 训练状态为两帧三维位置、两帧各 AP 路径损耗及一帧 SINR，共 880 维。动作按主 AP 在前、小型 AP 在后的顺序，每个 AP 水平和垂直各一维，共 48 维。路径损耗矩阵沿用小型 AP 在前、主 AP 在最后的列顺序。
- 更新周期 200 ms，默认主 AP 15 dBm，各小型 AP 10 dBm。原工程当前速度配置为 2.0～2.1 m/s。以下示例使用该范围。可通过 --v 修改速度，不需改源码。六档展宽、同帧参考流功率份额及物理层参数沿用原配置。

## 正式训练与测试

    python experiment.py train --ue 16 --bs 15 --ap 10 --v 2.0 2.1 --workers 1
    python trajectory_v2.py --ue 16 --v 2.0 2.1 --episodes 20
    $folder = "gen_trajectories_nu16_nap23_v2.0_v2.1"
    $model = (Get-ChildItem "experiments/AP24_grid6x4_centerK5_UE16_PowerBS15_AP10_v2-2.1/train_*/READY" | Sort-Object LastWriteTime -Descending | Select-Object -First 1).DirectoryName
    python experiment.py test --model $model --folder $folder
    python slnr.py --folder $folder --bs 15 --ap 10 --workers 1

上述命令选择对应参数下最近完成的正式模型。也可以直接将 --model 设为含 READY 的训练目录。--ap 表示每个小型 AP 的功率，节点总数在 settings.py 配置。若改变速度或功率，请同步调整命令中的路径和标签。默认训练使用 100 条训练轨迹、4 条验证轨迹、50 轮预训练和 3 个模型种子。训练缓存采用无损压缩，建议为每组训练预留至少 6 GB 磁盘空间。建议先用单进程，确认内存充足后再增加并行数。

轨迹文件名仍为 trajectory_ep_0000.npz 等。nap23 和 num_aps 均只统计小型 AP，total_aps 统计全部节点。每条轨迹含 200 个位置采样点、199 个评估帧。可核对关联和网络维数。

    python check_layout.py "$folder/trajectory_ep_0000.npz"

固定 CMT、预训练策略和 TD3 结果在 experiments 下，SLNR 在 slnr_tests 下。各结果按布局、用户数、主 AP 功率、小型 AP 功率、速度和时间戳分目录。summary.csv 中速率为系统和速率，单位 Gbps。除以 0.8 得到系统总频谱效率，单位 bit/s/Hz。

训练和测试评估均调用 joint_cmt.py 的 global_cmt：每帧先由各 AP 的射频子空间构造预测信道块，再对每个用户联合求解所服务 AP 的基带权，跨 AP 统一泄漏项由各 AP 的本地 CMT 展宽协方差块组成。channels.device_design、env_v._solve_mmse_precoder 中的逐 AP 求解仅保留作离线基线对照，不再进入训练或测试主链路；slnr.py 仍为逐 AP SLNR 基线。默认只使用一个种子，训练阶段不做验证/测试，训练结束保存最终模型 model{seed}.pt 及同名 JSON 元数据。结果目录按 AP-UE 数量命名（如 experiments/AP24_UE16），不含功率和速度；测试未指定 --model 时自动选择该目录下最近完成的训练模型，并按 --folder 中的轨迹文件名逐条评估。

## 验证范围

旧角点布局的 smoke_check 仅为功能验证，使用一条训练轨迹、一轮预训练、一个种子和一条独立测试轨迹。未完成正式训练，不能用于论文性能对比。短训练策略选取同一展宽，需正式训练后重新分析动作分布。源码压缩包不含测试模型或轨迹。
