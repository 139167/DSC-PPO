# 相关工作与本文定位

[English](RELATED_WORK.md) | **简体中文**

本文件把 DSC-PPO 放进已有文献的坐标系中：每个方向先概括代表性工作，再说明它对本研究的影响与差异。文末给出完整参考文献。所有文献信息以 arXiv / DOI / 出版社页面为准（检索时间：2026-12）。

---

## 1. 端到端操作学习与视觉抓取

**Levine et al. (2017)** 用 6–14 台机械臂、约 80 万次抓取尝试训练手眼协调网络，把视觉观测直接映射为末端运动，证明了大规模自监督数据可以绕开手工建模 [9]。**QT-Opt (Kalashnikov et al., 2018)** 进一步用 580 次试验量级的分布式 Q-learning 训练视觉抓取，强调"大规模 + 离策略"的可扩展性 [10]。

这类系统在实机上对应"像素偏置 → 手眼变换 → 逆解"的视觉伺服链路 [22]，其标定误差也是本文实机失败的主要来源。

**对本文的影响**：这类工作确立了"闭环反馈优于开环规划"的基本判断，是本文 H1 假设的背景。**差异**：本文不做视觉端到端——仿真观测是 21 维低维状态（目标、TCP、关节角、指令、误差），实机仍走"RGB-D 定位 → 手眼变换 → 逆解 → 舵机"的传统链路。这样做的代价是放弃视觉泛化，收益是能在 400k 步、纯 CPU 的预算内把"末段稳态"这一控制问题单独隔离出来研究。

## 2. 策略梯度：TRPO / PPO / SAC / TD3

**TRPO (Schulman et al., 2015)** 用 KL 约束保证策略更新的单调改进 [2]；**PPO (2017)** 用裁剪的重要性采样比近似信赖域，实现简单、调参稳健，成为连续控制的事实标准 [1]。**SAC (Haarnoja et al., 2018)** 用最大熵目标与双 Q 网络提升样本效率 [3]；**TD3 (Fujimoto et al., 2018)** 用双 critic、目标策略平滑与延迟更新缓解 Q 值过估计 [4]。

**对本文的影响**：PPO 的 clip 目标（论文式 2.4）是 DSC-PPO 的优化器基础；网络、预算与超参刻意保持"原版不动"，以便把改进归因到奖励与判据，而不是调参。**差异**：本文没有采用 SAC/TD3 作为最终对照（早期 `train_sac.py` 有 100k 步存档），因为在 400k 预算、纯 CPU、单环境采样的条件下，PPO 的稳定性与复现成本更可控；这也意味着本文不能声称 PPO 优于所有 off-policy 方法。

## 3. 无梯度策略搜索：CEM 与进化策略

**CEM** 由 Rubinstein 提出、de Boer et al. (2005) 系统整理为"采样 → 选精英 → 更新分布"的迭代框架 [13]。在 RL 中，**PETS (Chua et al., 2018)** 把 CEM 用作模型预测控制的动作优化器 [14]；**Salimans et al. (2017)** 的进化策略在 Atari/MuJoCo 上展示了与策略梯度可比的并行扩展性 [20]。

**对本文的影响**：CEM 是"不用梯度也能学连续控制"的最直接对照。本文实现的是**同任务** CEM（21 维观测 → 6 维动作的 132 参数线性策略，种群 25/精英 5，预算与 PPO 对齐 400k 步），而不是早期流程里的抓取-抬升 CEM。**差异/教训**：早期版本把 CEM（抓取-抬升）与 PPO（末端到达）的成功率直接相除，得出"PPO 好 25 倍"的结论；同任务重做后差距是 21.3 个百分点。这说明**基线必须同任务、同预算、同评价口径**，本文把这一点写进了实验设计。

## 4. 域随机化与 sim-to-real

**Tobin et al. (2017)** 在仿真中随机化纹理、光照、相机位姿，使策略零样本迁移到真实抓取 [5]；**Peng et al. (2018)** 随机化动力学参数（质量、摩擦、电机强度）实现四足/机械臂的动力学迁移 [6]；**Muratore et al. (2022)** 的综述把随机化分为动力学、观测、任务三类，并讨论"随机化分布如何选"这一核心难题 [19]。

**对本文的影响**：本文的四类扰动（视觉偏置、关节零位、连杆长度、执行噪声）可视为**结构化、可解释的随机化**，并用 0×–2.0× 全局倍率做敏感性扫描，而不是凭经验设一个分布。**差异**：本文没有做真实迁移的域随机化训练（实机不跑策略），因此结论限于"仿真内扰动鲁棒 + 实机开环基线"，不外推为 sim-to-real 成功。负结果（扰动训练无增益）也提醒：当观测已含真实末端反馈时，随机化训练的边际收益可能被闭环本身吃掉。

## 5. 运动学先验与残差强化学习

**Johannink et al. (2019)** 让传统控制器输出基础动作、RL 学习残差修正，在插孔、堆叠等接触任务上显著提升样本效率 [7]；**Silver et al. (2018)** 把残差策略学习形式化为"在已有控制器附近学习修正量" [8]；**Kwon et al. (2025)** 将 RL 用于负载变化与奇异位形下的逆解补偿（见论文参考文献 [9]）。

**对本文的影响**：这是论文"后续工作"明确采用的路线（`u = u_base + Δu`）。**差异**：本文的仿真策略是**直接输出关节增量**，没有叠加解析 IK 基座；实机则完全是解析 IK，没有 RL。也就是说，本文用"仿真纯 RL / 实机纯 IK"的对照凸显了闭环反馈的价值，但真正把两者结合起来的残差方案留给了后续。

## 6. 安全约束、稳态与超调

**CBF-QP (Ames et al., 2017)** 用控制屏障函数把安全集变成二次规划约束，在模型已知时提供可证明的安全性 [17]。经典控制教材（Åström & Murray）则把超调、稳态误差与积分/阻尼设计作为频域/状态空间的基本问题 [21]。

**对本文的影响**：DSC-PPO 的"关节软限位裕度"本质上是把硬约束软化为惩罚项（`v_i = max(0, 0.20 - m_i)`，`Σ(3v_i + 10v_i²)`），并用末段阻尼项抑制到达后的反弹。**差异**：这不是 CBF，没有形式化安全保证；它的优势是不需要精确模型、可直接塞进 PPO 奖励。本文的贡献在于**用实验说明"首次到达成功率"会掩盖末段超调**：同一批策略在单步判据下 95%–100%，在 0.4 s 保持判据下只有 21%–28%。

## 7. 足式/动态系统的扰动鲁棒性（方法学借鉴）

**Hwangbo et al. (2019)** 用执行器网络 + 仿真训练实现四足机器人的敏捷运动与零样本迁移 [16]；**RMA (Kumar et al., 2021)** 用历史观测在线估计环境潜变量，实现快速运动适应 [15]；**Lee et al. (2020)** 把扰动估计与步态控制结合，实现复杂地形行走 [23]。

**对本文的影响**：这些工作证明"训练时注入扰动 + 在线估计/反馈"是处理执行器误差与外部扰动的有效范式，本文的四类扰动设计与其同源。**差异**：足式工作通常有高维本体感知与数千 Hz 控制，本文是 5 Hz 级的桌面臂位置控制，扰动为静态/缓变偏置而非连续随机动力学；因此本文的"鲁棒"更接近**标定误差容忍**，而非动态扰动抑制。

## 8. 仿真与工具链

**MuJoCo (Todorov et al., 2012)** 提供接触丰富、速度快的刚体仿真，是 RL 连续控制的标准平台 [11]；**Isaac Gym (Makoviychuk et al., 2021)** 用 GPU 并行把训练吞吐提升数个量级 [18]；**Stable-Baselines3 (Raffin et al., 2021)** 提供经过验证的 PPO/SAC/TD3 实现 [12]。

**对本文的影响**：本文选择 MuJoCo + SB3 + 纯 CPU，是为了让结果在普通笔记本/实验机上可复现（`run_all.sh` 约 1 小时 / 12 核）。**差异**：没有用 GPU 并行或大规模超参搜索，因此结论的统计功效受限于 3 个训练种子；这一点在论文局限中已说明。

## 9. 与代表性工作的对比

| 工作 | 任务 / 平台 | 扰动处理 | 评价口径 | 与 DSC-PPO 的差异 |
|---|---|---|---|---|
| Levine 2017 [9] | 视觉抓取 / 多机械臂 | 数据规模覆盖 | 抓取成功率 | 端到端视觉；本文低维状态、专注稳态 |
| QT-Opt 2018 [10] | 视觉抓取 / 7-DOF | 大规模离策略 | 抓取成功率 | 同上；本文预算小 3 个量级 |
| PPO 2017 [1] | 通用连续控制 | 无显式扰动建模 | 回合回报 | 本文在其上改奖励与判据 |
| CEM 2005 [13] / PETS 2018 [14] | 优化 / MPC | 采样鲁棒性 | 回报/成功率 | 本文做同任务 CEM 基线，并报告其不稳定性 |
| Tobin 2017 [5] / Peng 2018 [6] | sim-to-real | 域随机化 | 迁移后成功率 | 本文不迁移，只做仿真内倍率扫描 |
| Johannink 2019 [7] | 接触操作 | 残差学习 | 任务成功率 | 本文未实现残差叠加，列为后续 |
| Hwangbo 2019 [16] / RMA 2021 [15] | 四足运动 | 执行器网络 / 在线适应 | 跟踪误差、成功率 | 本文为桌面臂静态偏置，控制频率低 |
| CBF-QP 2017 [17] | 安全控制 | 硬约束 | 安全性证明 | 本文用软惩罚，无形式化保证 |
| **DSC-PPO（本文）** | **5-DOF 桌面臂到达 + 稳态保持** | **四类结构化扰动 + 0–2× 扫描** | **首次到达 + 0.4 s 保持 + 反弹/限位饱和** | — |

## 10. 本文的边界与可证伪点

- **不外推为通用操作策略**：任务是末端到达，不含接触、抓持与物体动力学；"抓取"只出现在实机开环链路与实机成功率统计中。
- **不声称扰动训练普遍无效**：结论限定在"观测含真实 TCP、视觉偏置上限 15.4 mm < 25 mm 容差"的设定；若观测只有带偏置的编码器或视觉偏置更大，结论可能反转。
- **不声称 DSC-PPO 有安全保证**：软限位裕度是奖励项，不是约束；0% 限位饱和是实验结果，不是定理。
- **统计功效有限**：3 个训练种子、39 次实机记录；论文对实机差异使用了 Fisher 精确检验（p=0.333）并明确"不显著"。

## 参考文献

1. Schulman J, Wolski F, Dhariwal P, Radford A, Klimov O. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017. <https://arxiv.org/abs/1707.06347>
2. Schulman J, Levine S, Abbeel P, Jordan M, Moritz P. *Trust Region Policy Optimization.* arXiv:1502.05477, 2015. <https://arxiv.org/abs/1502.05477>
3. Haarnoja T, Zhou A, Abbeel P, Levine S. *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor.* arXiv:1801.01290, 2018. <https://arxiv.org/abs/1801.01290>
4. Fujimoto S, van Hoof H, Meger D. *Addressing Function Approximation Error in Actor-Critic Methods.* arXiv:1802.09477, 2018. <https://arxiv.org/abs/1802.09477>
5. Tobin J, Fong R, Ray A, Schneider J, Zaremba W, Abbeel P. *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World.* IROS 2017. arXiv:1703.06907. <https://arxiv.org/abs/1703.06907>
6. Peng X B, Andrychowicz M, Zaremba W, Abbeel P. *Sim-to-Real Transfer of Robotic Control with Dynamics Randomization.* ICRA 2018. arXiv:1710.06537. <https://arxiv.org/abs/1710.06537>
7. Johannink T, Bahl S, Nair A, Luo J, Kumar A, Loskyll M, Ojea J A, Solowjow E, Levine S. *Residual Reinforcement Learning for Robot Control.* ICRA 2019. arXiv:1812.03201. <https://arxiv.org/abs/1812.03201>
8. Silver T, Allen K, Tenenbaum J, Kaelbling L. *Residual Policy Learning.* arXiv:1812.06298, 2018. <https://arxiv.org/abs/1812.06298>
9. Levine S, Pastor P, Krizhevsky A, Quillen D. *Learning Hand-Eye Coordination for Robotic Grasping with Deep Learning and Large-Scale Data Collection.* IJRR 37(4–5), 2018. arXiv:1703.07176. <https://arxiv.org/abs/1703.07176>
10. Kalashnikov D, Irpan A, Pastor P, et al. *QT-Opt: Scalable Deep Reinforcement Learning for Vision-Based Robotic Manipulation.* arXiv:1806.10293, 2018. <https://arxiv.org/abs/1806.10293>
11. Todorov E, Erez T, Tassa Y. *MuJoCo: A Physics Engine for Model-Based Control.* IROS 2012. <https://doi.org/10.1109/IROS.2012.6386109>
12. Raffin A, Hill A, Gleave A, Kanervisto A, Ernestus M, Dormann N. *Stable-Baselines3: Reliable Reinforcement Learning Implementations.* JMLR 22(268), 2021. <https://jmlr.org/papers/v22/20-1364.html>
13. de Boer P-T, Kroese D P, Mannor S, Rubinstein R Y. *A Tutorial on the Cross-Entropy Method.* Annals of Operations Research 134(1):19–67, 2005. <https://doi.org/10.1007/s10479-005-5724-z>
14. Chua K, Calandra R, McAllister R, Levine S. *Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models.* NeurIPS 2018. arXiv:1805.12114. <https://arxiv.org/abs/1805.12114>
15. Kumar A, Fu Z, Pathak D, Malik J. *RMA: Rapid Motor Adaptation for Legged Robots.* RSS 2021. arXiv:2107.04034. <https://arxiv.org/abs/2107.04034>
16. Hwangbo J, Lee J, Dosovitskiy A, et al. *Learning Agile and Dynamic Motor Skills for Legged Robots.* Science Robotics 4(26):eaau5872, 2019. <https://doi.org/10.1126/scirobotics.aau5872>
17. Ames A D, Xu X, Grizzle J W, Tabuada P. *Control Barrier Function Based Quadratic Programs for Safety Critical Systems.* IEEE TAC 62(8):3861–3876, 2017. arXiv:1609.06408. <https://arxiv.org/abs/1609.06408>
18. Makoviychuk V, Wawrzyniak L, Guo Y, et al. *Isaac Gym: High Performance GPU-Based Physics Simulation for Robot Learning.* NeurIPS Datasets & Benchmarks 2021. arXiv:2108.10470. <https://arxiv.org/abs/2108.10470>
19. Muratore F, Ramos F, Turk G, Yu W, Gienger M, Peters J. *Robot Learning from Randomized Simulations: A Review.* Frontiers in Robotics and AI 9:799893, 2022. <https://doi.org/10.3389/frobt.2022.799893>
20. Salimans T, Ho J, Chen X, Sidor S, Sutskever I. *Evolution Strategies as a Scalable Alternative to Reinforcement Learning.* arXiv:1703.03864, 2017. <https://arxiv.org/abs/1703.03864>
21. Åström K J, Murray R M. *Feedback Systems: An Introduction for Scientists and Engineers.* 2nd ed., Princeton University Press, 2021. <https://fbsbook.org/>
22. Chaumette F, Hutchinson S. *Visual Servo Control, Part I: Basic Approaches.* IEEE Robotics & Automation Magazine 13(4):82–90, 2006. <https://doi.org/10.1109/MRA.2006.250573>
23. Lee J, Hwangbo J, Wellhausen L, Koltun V, Hutter M. *Learning Quadrupedal Locomotion over Challenging Terrain.* Science Robotics 5(47):eabc5986, 2020. <https://doi.org/10.1126/scirobotics.abc5986>
