# Uncertainty-Aware Sensor Placement for Barrier Coverage with Drifted Robot Trajectory Observations

## 1. Motivation

Kim et al. study where to place a finite set of sensors so that stochastic target trajectories crossing a 2D barrier are likely to be detected. The assigned paper assumes that historical target trajectories can be mapped into a representation space and used to estimate a trajectory intensity model. I used that formulation as the starting point, but focused on a smaller question that connects more directly to my robotics background: what changes if the historical trajectories themselves are uncertain because they come from a robot perception or state-estimation stack?

In GPS-denied robotics, trajectories from SLAM, VIO, or LiDAR fusion are not exact observations. Drift can grow with path length or time since correction, and heading estimates can be biased when sensing is weak. A sensor placement method that only optimizes against mean historical trajectories may therefore place sensors too tightly around observed modes. My prototype extension tests whether uncertainty-aware greedy placement can reduce missed detections when future trajectories are perturbed by similar drift.

## 2. Original Paper Formulation

The assigned paper maps each linear trajectory in inertial space to a point in a representation space. The paper writes this space as

```text
C = (alpha, p),  alpha in [0, pi), p in R,
```

where `alpha` is the trajectory angle and `p` is a signed shortest-distance parameter. A historical collection of linear trajectories is therefore treated as a point pattern in the representation space. The paper models the trajectory intensity as `lambda(l)` for `l in C`, with the logarithm of the intensity modeled as a Gaussian process and estimated using INLA.

For a sensor set `a = {a_1, ..., a_M}`, the probability that a trajectory represented by `l` is not detected is

```text
pi_C(l,a) = product_i (1 - gamma_C(l,a_i)),
```

where `gamma_C(l,a_i)` is the mapped probability that sensor `i` detects trajectory parameter `l`. The paper maximizes the void probability, meaning the probability that the number of undetected trajectories is zero:

```text
P(Nbar(Theta)=0) =
E_lambda[ exp(- integral_Theta (1/Tc) lambda(l) pi_C(l,a) dl) ].
```

Since optimizing this objective directly is hard, the paper uses a Jensen lower-bound approximation:

```text
nu(a) = exp(- integral_Theta (1/Tc) E_lambda[lambda(l)] pi_C(l,a) dl).
```

The interpretation is useful: sensor placement tries to thin the expected intensity of undetected trajectories. The paper states that the exact placement problem is NP-hard and uses greedy selection for the approximate objective, with a `(1 - 1/e)` reward guarantee stated through prior work.

## 3. Proposed Simplified Extension

My prototype is **uncertainty-aware empirical sensor placement for drifted robot trajectory observations**. It preserves the paper's structure of trajectory parameters, set-based detection failure, and greedy placement, but it does not reproduce the full Cox line process, exact `(alpha,p)` mapping, INLA intensity estimation, AIS data pipeline, Jensen gap analysis, or nonlinear refinement.

For the toy simulation, I represent a line trajectory by

```text
l_i = [s_i, theta_i],
```

where `s_i` is the coordinate where the line crosses a vertical barrier `x=0`, and `theta_i` is the heading angle. This simplified parameterization makes it easy to generate trajectories, perturb them with drift, and map them back into line geometry.

The observed historical trajectory parameter is

```text
hat_l_i = l_i + eta_i,      eta_i ~ N(0, Sigma_i),
```

with diagonal covariance

```text
Sigma_i = diag(sigma_s,i^2, sigma_theta,i^2)
sigma_s,i = sigma_s0 + alpha d_i
sigma_theta,i = sigma_theta0 + beta d_i.
```

Here `d_i` is a drift proxy based on path geometry. This is a deliberately simple stand-in for uncertainty that could eventually come from a SLAM back-end, VIO covariance estimate, or localization health metric.

## 4. Empirical Objective

The paper's integral objective can be approximated by an empirical sum over observed trajectory parameters. In this toy model, I do not estimate `E[lambda(l)]`; instead, the observed synthetic trajectories act as equal-weight intensity samples. With `w_i = 1`, maximizing the exponential lower-bound-style objective is equivalent to minimizing the summed missed-detection term.

For a candidate sensor set `A`, I use

```text
pi_C(l,A) = product_{a_j in A} (1 - p_det(l,a_j)).
```

The mean greedy baseline minimizes

```text
J_mean(A) = sum_i pi_C(hat_l_i,A).
```

The risk-aware method minimizes

```text
J_risk(A) = sum_i E_{eta_i ~ N(0,Sigma_i)}
            [pi_C(hat_l_i + eta_i,A)],
```

where the expectation is estimated with Monte Carlo samples. The intuition is that uncertainty averaging can move sensors away from only the observed empirical modes and toward placements that reduce failure over a neighborhood of plausible trajectory parameters. This can help when future trajectories are drifted, but it can also hurt if the assumed covariance is too broad or mismatched.

## 5. Simulation Setup

I implemented a deterministic Python simulation using NumPy and Matplotlib. The simulation generates clustered synthetic line trajectories crossing a rectangular region. Candidate sensors lie along the barrier. Detection probability is a smooth function of the minimum geometric distance between a sensor and the line induced by `[s, theta]`, with a mild heading-dependent term so the setup is not purely one-dimensional.

The three compared methods are:

```text
uniform baseline
mean greedy placement
risk-aware greedy placement
```

All methods use the same candidate sensor set, number of sensors, training observations, random seed, and held-out evaluation set. The risk-aware method only sees the noisy training observations and their training covariance model; it does not access held-out true trajectories or test-regime parameters while placing sensors.

The latest run used seed `17`, `K=5` sensors, 450 training trajectories, 1400 held-out test trajectories, 81 candidate sensor locations, 64 Monte Carlo samples for risk-aware placement, and 24 perturbation samples per held-out test trajectory. The exact command was:

```bash
.venv/bin/python sensor_placement_sim.py --output-dir results --seed 17
```

![Geometry and selected sensors](results/figures/geometry_selected_sensors.png)

Figure 1. Synthetic barrier geometry, sampled true/observed trajectories, and selected sensor locations. Sensor markers are horizontally offset only for visual separation.

## 6. Results

The selected sensor locations were:

```text
uniform     : -8.00, -4.00, +0.00, +4.00, +8.00
mean_greedy : -1.75, -6.00, +4.00, -1.00, -5.75
risk_aware  : -1.75, -5.75, +4.00, -0.75, -6.25
```

The greedy methods concentrated sensors near the three synthetic traffic corridors, while the uniform baseline spread them evenly along the barrier. The risk-aware locations were close to the mean-greedy locations but shifted slightly, especially around the lower corridor.

![Performance versus drift](results/figures/performance_vs_drift.png)

Figure 2. Mean detection probability under matched and mismatched drift settings.

At the training-scale matched drift setting `alpha = 0.42`, mean detection was:

```text
uniform     : 0.7657
mean_greedy : 0.8724
risk_aware  : 0.8735
```

At the strongest matched drift setting `alpha = 0.90`, mean detection was:

```text
uniform     : 0.7681
mean_greedy : 0.8314
risk_aware  : 0.8342
```

In the mismatched anisotropy setting at `alpha = 0.90`, mean detection was:

```text
uniform     : 0.7697
mean_greedy : 0.8321
risk_aware  : 0.8349
```

The risk-aware gain is small. For seed `17`, it improves mean detection over mean-greedy by about `0.0028` at `alpha = 0.90`. A 10-seed check using seeds `10-19` found a positive risk-aware margin in 8 of 10 seeds, with average mean-detection gain about `0.0020`, minimum `-0.0006`, and maximum `+0.0046`. I would interpret this as a modest and mostly consistent gain in this toy setting, not as a general dominance claim.

![Risk-aware margin](results/figures/risk_margin_vs_drift.png)

Figure 3. Absolute mean-detection margin of risk-aware greedy placement over mean-greedy placement.

## 7. Discussion

The main result is that uncertainty-aware placement changes the selected sensors only slightly, but those shifts become more useful as the evaluation drift increases. That matches the intended behavior of the objective: it does not simply chase the observed trajectory modes, but evaluates missed-detection probability over local uncertainty neighborhoods around those modes.

The negative side is equally important. The effect size is small, and the simulation is synthetic. The uniform baseline is intentionally simple, and the mean-greedy baseline is already strong because the training and test distributions share the same clustered corridor structure. The multi-seed check also shows that risk-aware placement is not guaranteed to win on every random draw. This makes the result more useful as a formulation check than as a claim of a finished sensor-placement method.

## 8. Limitations and Next Steps

This prototype has several limitations. First, `[s, theta]` is a simplified representation and not the assigned paper's exact `(alpha,p)` mapping. Second, the trajectory covariance is hand-designed rather than estimated from a real SLAM or VIO back-end. Third, the synthetic training and test trajectories come from the same mixture family, so the experiment does not stress domain shift beyond the matched and mismatched drift perturbations. Fourth, I did not implement INLA, a log-Gaussian Cox line process, Jensen gap sampling over intensity fields, or nonlinear refinement after greedy placement.

The most direct next step would be to replace the hand-designed covariance with uncertainty from a state-estimation pipeline, such as EKF/VIO covariance or SLAM pose-graph residuals. A second step would be to implement the exact `(alpha,p)` representation from the paper and compare whether the same uncertainty-aware objective behaves similarly. A robotics-oriented version could use CARLA trajectories or robot logs, estimate drift from localization health metrics, and test whether uncertainty-aware placement helps when historical trajectories are spatially biased or only partially observed.

## Reproducibility Artifacts

Code, figures, and tables are stored in the same folder as this report draft:

```text
sensor_placement_sim.py
requirements.txt
results/results_table.csv
results/multi_seed_check.csv
results/run_summary.json
results/figures/geometry_selected_sensors.png
results/figures/performance_vs_drift.png
results/figures/risk_margin_vs_drift.png
results/figures/representation_uncertainty.png
```

## Reference

[1] M. Kim, D. J. Stilwell, H. Yetkin, and J. Jimenez, "Near-optimal Sensor Placement for Detecting Stochastic Target Trajectories in Barrier Coverage Systems," arXiv:2505.00825v2, 2025.
