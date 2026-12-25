# Simulation results

Through 25 December 2026 · [Hardware flights](../hardware/)

Position errors are 3D RMSE in centimetres. EE means end effector. Compare controllers within the same test.

## Direct motor actions and learned policies

The first JEPA model used four motor throttles, two joint goals and a gripper command. At 800 ms, its relative latent error was **0.063** against **0.108** for persistence on 8,192 held-out windows. On 793 Gazebo windows, the prober’s 400 ms thrust RMSE was **0.19 N**.

The direct policy sent body rates and collective thrust to PX4. Each Gazebo mission lasted 120 s.

| Gazebo test | PX4 | JEPA policy | JEPA peak error |
|---|---:|---:|---:|
| Original policy | 18.44 | 9.83 | 35.07 |
| Rate and thrust model, set 2 | 14.13 | 8.80 | 32.27 |

In a separate six-second simulator test, a policy trained directly through the world model exceeded 45° tilt in all three trials. JEPA-based MPC finished 3/3 with 2.91 cm mean EE RMSE.

## Body rates and collective thrust

**Tarot simulator** · 45,419 prediction windows from 1,968 held-out trajectories. Each controller flew 112 cases with arm motion, hover, randomized plants, delays and pushes.

| Model | Position at 400 ms | Completed | Median tracking error¹ |
|---|---:|---:|---:|
| Full25, with IMU sample age | **4.80** | **109/112** | **4.32** |
| Full24, repository default | 4.97 | **109/112** | 4.65 |
| Slim24 | 4.96 | 107/112 | 4.73 |
| Early25, 1,000 steps | 6.23 | 103/112 | 9.34 |
| Prober without JEPA | 6.84 | 100/112 | — |

¹ Median across the 102 flights completed by all four JEPA controllers. The separate no-latent comparison had 100 shared completions, with medians of 4.65 cm for Full24 and 6.67 cm without JEPA.

**CAD arm** · On 7,456 simulator windows, 400 ms position RMSE was 4.10 cm for the residual MLP, 4.52 cm for the residual GRU and 4.68 cm for the SkyJEPA-style GRU.

**Gazebo, CAD arm** · Mean flight RMSE over 16 trials per controller, including fallback periods.

| Controller | Without fallback | Body | EE |
|---|---:|---:|---:|
| PX4 | 16/16 | 7.39 | 8.22 |
| Nominal MPC | 16/16 | 6.41 | 6.47 |
| Whole-body MPC without JEPA | 8/16 | 52.08 | 53.07 |
| Whole-body MPC with JEPA | 16/16 | **5.49** | **5.81** |

On the Tarot Gazebo model, Full24 completed all six circle and figure-eight flights at joint weight 30. Median tracking error was **6.28 cm**. In delayed hover, v1 fell back after 2.5 s at +30 ms. Both v2 runs at +30 ms finished. At +50 ms, v2 fell back after 6.2 s.

## Acceleration MPC

The planner optimizes desired acceleration and converts it to rates and thrust for PX4. All eight training-simulator runs finished at 20–60 ms command delay, with **2.98–5.51 cm** position RMSE.

| Gazebo controller | Flight IDs | Arm only, 30 s | Vehicle and arm, 30 s |
|---|---|---:|---:|
| PX4 | 2 | 5.19 | 9.45 |
| Rate and thrust planning | 11, 15, 16 | 9.38–15.94 | 11.52–14.02 |
| Acceleration planning | 28, 31 | **3.39–3.98** | **4.48–4.82** |

![Position error on Gazebo flights 11 and 28](tracking.png)

Flights 29 and 30 fell back to PX4 during one phase each. Flight 32 fell back during the agile phase. The onboard package tracked hover at 3.7 cm RMSE in Gazebo. Late answers triggered fallback in the arm and circle tests.

In replay of flight 1, fixing IMU sample age to the training mean reduced the `accel3_rates` prober’s 400 ms vertical acceleration RMSE from 387.50 to 0.24 m/s².

## Payload control

Separate load-aware controller, 400 g payload. Values are EE RMSE in cm.

| Test | PX4 | Load-aware, stock PX4 | With torque feedforward |
|---|---:|---:|---:|
| Simulator, carrying | 12.2 | 6.4 | 3.7 |
| Simulator, after pickup | 13.4 | 7.3 | 3.5 |
| Simulator, after release | 14.5 | 8.3 | 4.1 |
| Gazebo, arm motion | 11.9–12.5 | 6.6–7.0 | 4.6–5.0 |
| Gazebo, hover | 6.8 | 2.7 | 2.2 |

In Gazebo with the hardware servo settings, the revised handback reduced peak position error in the first 4 s from 27.2 to 3.8 cm. Torque feedforward was tested in simulation only.

**Archived measurements** · [Prober errors by horizon](probers.csv) · [Simulator runs by configuration](simulator.csv) · [Gazebo flights and phases](gazebo.csv)

Simulator averages use completed runs. One tick is 10 ms. Blank cells mean the metric was unavailable. The Tarot comparison above uses the full held-out evaluation from 15 December.
