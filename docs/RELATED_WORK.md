# RELATED WORK AND POSITIONING

[**English**](RELATED_WORK.md) | [简体中文](RELATED_WORK.zh-CN.md)

This document places DSC-PPO in the existing literature: each direction first summarizes representative work, then states how it relates to and differs from this study. Full references are listed at the end. Bibliographic details follow arXiv / DOI / publisher pages (retrieved 2026-12).

---

## 1. End-to-end manipulation learning and visual grasping

**Levine et al. (2017)** trained a hand-eye coordination network on 6–14 robot arms and about 800k grasp attempts, mapping visual observations directly to end-effector motion; this showed that large-scale self-supervised data can bypass hand-engineered models [9]. **QT-Opt (Kalashnikov et al., 2018)** scaled this to distributed Q-learning over roughly 580k trials, emphasizing "scale + off-policy" [10].

On the real robot these systems correspond to the visual-servo chain "pixel offset → hand-eye transform → IK" [22]; its calibration error is also the main source of real-robot failures in this work.

**Relation:** this line of work establishes the premise that closed-loop feedback beats open-loop planning, which is the background of hypothesis H1. **Difference:** this study does not do end-to-end vision — the simulated observation is a 21-D low-dimensional state (target, TCP, joint angles, commands, error), and the real robot still runs the conventional "RGB-D detection → hand-eye transform → IK → servo" chain. The cost is giving up visual generalization; the benefit is isolating the terminal-steady-state control problem within a 400k-step, CPU-only budget.

## 2. Policy gradient: TRPO / PPO / SAC / TD3

**TRPO (Schulman et al., 2015)** enforces a KL trust region for monotonic policy improvement [2]; **PPO (2017)** approximates it with a clipped importance ratio, which is simple and robust and has become the de facto standard for continuous control [1]. **SAC (Haarnoja et al., 2018)** adds a maximum-entropy objective and twin Q-networks for sample efficiency [3]; **TD3 (Fujimoto et al., 2018)** uses twin critics, target policy smoothing and delayed updates to reduce Q overestimation [4].

**Relation:** the PPO clipped objective (paper Eq. 2.4) is the optimizer of DSC-PPO; the network, budget and hyper-parameters are deliberately kept unchanged so that improvements can be attributed to the reward and the criterion rather than to tuning. **Difference:** SAC/TD3 are not the final comparison (an early `train_sac.py` archive exists at 100k steps), because under a 400k budget, CPU-only, single-environment sampling, PPO offers more predictable stability and reproduction cost. This also means the paper cannot claim PPO beats all off-policy methods.

## 3. Gradient-free policy search: CEM and evolution strategies

**CEM** was introduced by Rubinstein and formalized by de Boer et al. (2005) as "sample → select elites → update distribution" [13]. In RL, **PETS (Chua et al., 2018)** uses CEM as the action optimizer of model-predictive control [14]; **Salimans et al. (2017)** showed that evolution strategies scale comparably to policy gradients on Atari/MuJoCo [20].

**Relation:** CEM is the most direct "no gradient needed" control for continuous actions. This work implements a **same-task** CEM (a 132-parameter linear policy mapping 21-D observations to 6-D actions, population 25 / elites 5, budget aligned to 400k steps), not the grasp-and-lift CEM of the early flow. **Difference/lesson:** the early version divided the success rates of a grasp-and-lift CEM and a reaching PPO and concluded "PPO is 25× better"; after matching the task, the gap is 21.3 percentage points. Baselines must share the task, budget and evaluation criterion — this is now part of the experimental design.

## 4. Domain randomization and sim-to-real

**Tobin et al. (2017)** randomized textures, lighting and camera poses in simulation so that a policy transfers zero-shot to real grasping [5]; **Peng et al. (2018)** randomized dynamics (mass, friction, motor strength) for legged and arm control [6]; **Muratore et al. (2022)** review randomization as dynamics/observation/task and discuss how to choose the randomization distribution [19].

**Relation:** the four disturbances here (visual bias, joint zero offset, link-length error, execution noise) are **structured, interpretable randomization**, and the 0×–2.0× global scale provides a sensitivity sweep rather than an ad-hoc distribution. **Difference:** no real transfer experiment is performed (the real arm does not run the policy), so the conclusions are limited to "robust in simulation + open-loop real baseline" and are not extrapolated to sim-to-real success. The negative result (no gain from disturbance training) also suggests that when the observation already contains true end-effector feedback, the marginal value of randomization training can be absorbed by the closed loop.

## 5. Kinematic priors and residual reinforcement learning

**Johannink et al. (2019)** let a conventional controller produce the base action while RL learns a residual, improving sample efficiency on peg-in-hole and stacking [7]; **Silver et al. (2018)** formalized residual policy learning as learning a correction around an existing controller [8]; **Kwon et al. (2025)** applied RL to IK compensation under payload variation and singularities (paper Ref. [9]).

**Relation:** this is explicitly the follow-up route of the paper (`u = u_base + Δu`). **Difference:** the simulated policy outputs joint increments directly without an analytic IK base, while the real robot is pure analytic IK with no RL. The "simulation pure RL / real pure IK" contrast highlights the value of closed-loop feedback, but the combination is left to future work.

## 6. Safety constraints, steady state and overshoot

**CBF-QP (Ames et al., 2017)** turns the safe set into a quadratic-program constraint and provides provable safety when the model is known [17]. Classical control texts (Åström & Murray) treat overshoot and steady-state error as basic problems of damping and integral action [21].

**Relation:** DSC-PPO's joint soft-limit margin softens hard constraints into a penalty (`v_i = max(0, 0.20 - m_i)`, `Σ(3v_i + 10v_i²)`), and the terminal damping term suppresses post-arrival rebound. **Difference:** this is not a CBF and provides no formal guarantee; its advantage is that it needs no accurate model and plugs directly into the PPO reward. The contribution is the empirical demonstration that "first-arrival success" hides terminal overshoot: the same policies score 95%–100% under the single-step criterion but only 21%–28% under a 0.4 s hold.

## 7. Disturbance robustness in legged/dynamic systems (methodological reference)

**Hwangbo et al. (2019)** combined actuator networks with simulation training for agile quadruped locomotion and zero-shot transfer [16]; **RMA (Kumar et al., 2021)** estimates environment latents from observation history for rapid adaptation [15]; **Lee et al. (2020)** combined disturbance estimation with gait control for challenging terrain [23].

**Relation:** this line shows that "inject disturbances during training + online estimation/feedback" is an effective paradigm for actuator error and external disturbance; the four disturbances here share that origin. **Difference:** legged work usually has high-dimensional proprioception at kHz rates, whereas this work is position control of a desktop arm at ~5 Hz, with static/slowly varying biases rather than continuous stochastic dynamics; its "robustness" is closer to **calibration-error tolerance** than to dynamic disturbance rejection.

## 8. Simulation and toolchain

**MuJoCo (Todorov et al., 2012)** provides fast, contact-rich rigid-body simulation and is a standard RL platform [11]; **Isaac Gym (Makoviychuk et al., 2021)** uses GPU parallelism to raise training throughput by orders of magnitude [18]; **Stable-Baselines3 (Raffin et al., 2021)** provides validated PPO/SAC/TD3 implementations [12].

**Relation:** MuJoCo + SB3 + CPU was chosen so results can be reproduced on an ordinary laptop or lab machine (`run_all.sh` takes about 1 hour on 12 cores). **Difference:** no GPU parallelism or large hyper-parameter search, so statistical power is limited to 3 training seeds; this is stated in the paper's limitations.

## 9. Comparison with representative work

| Work | Task / platform | Disturbance handling | Evaluation | Difference from DSC-PPO |
|---|---|---|---|---|
| Levine 2017 [9] | Visual grasping / multiple arms | Data scale | Grasp success | End-to-end vision; this work uses low-D state and focuses on steady state |
| QT-Opt 2018 [10] | Visual grasping / 7-DOF | Large-scale off-policy | Grasp success | Same; this work uses a budget 3 orders of magnitude smaller |
| PPO 2017 [1] | General continuous control | No explicit disturbance model | Episode return | This work changes the reward and criterion on top of it |
| CEM 2005 [13] / PETS 2018 [14] | Optimization / MPC | Sampling robustness | Return / success | This work runs a same-task CEM baseline and reports its instability |
| Tobin 2017 [5] / Peng 2018 [6] | Sim-to-real | Domain randomization | Post-transfer success | This work does not transfer; it sweeps scales in simulation |
| Johannink 2019 [7] | Contact manipulation | Residual learning | Task success | This work does not implement the residual and lists it as future work |
| Hwangbo 2019 [16] / RMA 2021 [15] | Legged locomotion | Actuator network / online adaptation | Tracking error, success | This work uses static biases at a lower control rate |
| CBF-QP 2017 [17] | Safety control | Hard constraints | Safety proof | This work uses soft penalties without formal guarantees |
| **DSC-PPO (this work)** | **5-DOF desktop arm reaching + steady holding** | **Four structured disturbances + 0–2× sweep** | **First arrival + 0.4 s hold + rebound/limit saturation** | — |

## 10. Boundaries and falsifiable points

- **Not a general manipulation policy**: the task is end-effector reaching, without contact, grasping or object dynamics; "grasping" appears only in the real open-loop pipeline and the real success statistics.
- **Not claiming disturbance training is universally useless**: the conclusion is limited to "observation contains the true TCP and the visual bias is at most 15.4 mm < 25 mm tolerance"; if the observation only had biased encoders or the bias were larger, the conclusion could reverse.
- **Not claiming a safety guarantee**: the soft-limit margin is a reward term, not a constraint; 0% limit saturation is an empirical result, not a theorem.
- **Limited statistical power**: 3 training seeds and 39 real trials; the real-robot difference uses Fisher's exact test (p=0.333) and is explicitly reported as non-significant.

## References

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
