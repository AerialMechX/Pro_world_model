# Hardware results

Tarot aerial manipulator · [Simulation and Gazebo](../simulation/)

## Onboard hover

Both tests are scored from MPC engagement until pilot takeover. The direct motor-action model has no recorded hardware flight.

| Controller | Time under MPC | Position RMSE | Height RMSE | Peak position error |
|---|---:|---:|---:|---:|
| Body rates + collective thrust (v1) | 4.23 s | 4.49 cm | 3.37 cm | 13.07 cm |
| Acceleration MPC | 5.33 s | 7.70 cm | 3.55 cm | 12.00 cm |

![Measured position and height error until pilot takeover](hover.png)

The v1 controller developed a 1.5 Hz height oscillation. Its errors use the onboard state and reference. Acceleration MPC errors use PX4 odometry and the last commanded hover position. The tests started from different positions.

## Prediction on recorded flights

PX4 flew ten hover, line and figure-eight trajectories with the arm held or swinging. The models replayed the recorded commands. Position RMSE at 400 ms uses 7,371 windows and motion-capture displacement.

| Predictor | Position RMSE |
|---|---:|
| Constant velocity | 1.65 cm |
| Nominal Tarot dynamics | 2.29 cm |
| Early25 | 3.14 cm |
| Slim24 | 3.99 cm |
| Full25 | 4.00 cm |
| Full24 | 4.49 cm |
| CAD model | 7.14 cm |
| Full24 prober without JEPA | 8.77 cm |

[Per-flight prediction errors](replay.csv) include a nine-flight sensitivity check that excludes the swinging-arm hover. The table retains all ten flights.

## Payload tests

The load-aware controller used stock PX4. In shadow mode, PX4 flew the vehicle. Errors below cover the last 18 s of each 20 s test. EE means end effector.

| Payload | Test | Body RMSE | EE RMSE | Peak EE error |
|---|---|---:|---:|---:|
| Empty | PX4 hover, shadow | 3.0 cm | 3.0 cm | 4.6 cm |
| Empty | Load-aware hover | 2.8 cm | 4.0 cm | 6.3 cm |
| Empty | Load-aware arm motion | 2.8 cm | 3.0 cm | 5.1 cm |
| ~125 g | PX4 hover, shadow | 2.9 cm | 2.9 cm | 5.9 cm |
| ~125 g | Load-aware hover | 3.3 cm | 6.3 cm | 10.9 cm |
| ~125 g | Load-aware arm motion | 3.8 cm | 6.9 cm | 12.0 cm |

With the 125 g payload, the load estimate cycled between 20 and 180 g during hover. Shoulder RMSE reached 3.8° in hover and 4.2° during arm motion. There was no weighted PX4 arm-motion baseline.

### Calibration and interrupted tests

- **Taped load** · Adding 225 g increased the current-based estimate by 119 g. Shoulder sag increased from 1.67° to 3.88°.
- **Gripped load** · With 225 g in the jaw, the shoulder lost holding torque during shadow hover.
- **Aborted takeoff** · A separate attempt reached only 0.16 m.
