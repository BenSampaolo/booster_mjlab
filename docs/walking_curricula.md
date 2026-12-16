# Walking solver, schedules, and effort penalties

The shared velocity configuration uses CG with six solver iterations. Flat,
rough, arm-control, AMP, and parallel-ankle variants inherit it. Flat walking uses
`njmax=192`; rough retains 1500, and parallel ankles retain their extra 100 slots.
The head collision mesh is replaced with the goalkeeper's bounding box.

Actor history is five frames. Both actor and critic use hidden layers
256–128–64 (including AMP variants; the discriminator is unchanged). These input
and network changes require fresh training, not direct resume of old checkpoints.
Non-DA walking tasks set `symmetry_cfg=None`, skipping symmetry diagnostics and
extra mirrored-policy evaluation. DA tasks retain their augmentation and metrics.
Existing action-rate penalties and the separate kicking task are unchanged.

## Motor-only walking (no gait clock)

Walking has no gait phase/frequency observations and no gait-frequency action.
The actor uses the standard Gaussian distribution for motor actions only. The
phase-window swing reward, ongoing airtime reward, and both frequency smoothness
penalties are removed; there is no positive stepping reward or forced alternation.
A per-foot prolonged-contact ("floor is lava") penalty discourages long stances:
zero for the first 0.3 s, smoothstep to -0.5 per foot per second at 0.6 s, capped
at -1.0 total. Each foot must be airborne for at least 60 ms to reset its timer;
shorter dropouts preserve accumulated grounded time. Airborne feet incur no cost.
The term is enabled only for command norm >0.05 (including yaw) and tilt <=45°;
inactive rows clear their timers, so movement starts receive the full grace period.
This is a contact-duration ramp, not a training curriculum. Existing positive
rewards and other penalties are unchanged. Velocity tracking and existing clearance, swing-height,
slip, and landing penalties remain. Measured foot airtime/contact information in
the critic is retained; it is not a commanded gait phase.

With five actor history frames:

| Variant | Actor inputs | Critic inputs | Motor actions |
| --- | ---: | ---: | ---: |
| Standard / parallel | 345 | 84 | 20 |
| ArmTakeover | 350 | 85 | 20 |
| ExternalArms | 305 | 76 | 12 |

AMP's separate discriminator observations are unchanged. Symmetry supports both
these motor-only layouts and the legacy gait layouts. Kicking explicitly retains
its gait observations/action and MotorGaitDistribution, including their ordering.

Pre-removal WIP commit: `2aa38e4`. Old walking checkpoints cannot directly resume
or play with the smaller interface; use fresh training or the old code. The
existing walking-to-kick checkpoint converter rejects the new action layout;
conversion for this layout is not implemented.

## Schedules

Environment schedules use restored `common_step_counter`, with 24 policy steps
per nominal iteration (independent of environment count).

- Commands: same piecewise-linear ranges at iterations 0, 625, 1,250, 1,875.
- External arms: linear speed/reversal progression reaches its endpoint at 2,500.
- Soft landing: weight -0.001 through iteration 250, linearly interpolated to
  -0.01 at iteration 1,750, then held. Updated through the curriculum manager
  at episode resets, like command ranges.
- Rough terrain: easiest row at iteration zero, increasing to the hardest row
  at iteration 2,500, independent of performance. The ten pre-generated rows
  quantize the linear target: `floor(9 * clamp(iteration / 2500, 0, 1))`.
  Only resetting environments move to their new terrain origins; live episodes
  stay on their current patches. Flat terrain has no terrain schedule. Play's
  disabled terrain curriculum remains disabled.
- Entropy: linear decrease from 0.01 at iteration zero to 0.0005 at
  1,500, then held. Its iteration clock uses the runner's actual rollout length.

## Intermittent arm takeover

Walking ArmTakeover variants select each reset episode independently with 20%
probability for **one** external takeover. Selected episodes keep the 3–8 second
initial delay, existing movement, 0.5–2 second hold, and return trajectory. After
handback, the policy controls the arms until reset. Unselected episodes remain
policy-controlled throughout. Episodes ending before the delay expires never
reach takeover, so the realized fraction can be below 20%. Partial resets only
resample the affected environments.

This is configured by `single_takeover_probability=0.2` on the walking action.
`None` retains the previous repeating behavior; continuous ExternalArms variants
and the separate kicking task retain their existing behavior. Viewer/manual
randomization controls are unchanged.

## Command sampling and horizon

Walking PPO and AMP use `gamma=0.995` (about a four-second discount time constant
at 50 Hz); GAE lambda is unchanged. Kicking stays at
0.99. The current velocity curriculum still determines the sampled ranges.

Each ordinary resample chooses one body-frame mode: 20% standing, 10% turning in
place, 20% forward/backward only, 10% sideways only, and 40% combined motion.
Half the combined samples limit yaw to +/-0.5 rad/s; the other half uses the wider
current yaw range. Both sample yaw uniformly inside the intersection with
`abs(yaw_rate) * translation_speed <= 3 m/s²`, rather than clipping samples onto
the boundary. The acceleration budget is a provisional sampling heuristic, not
a verified capability envelope or a runtime limit on manual commands. Random
heading/world-frame modes are disabled. Recovery and manual overrides retain
precedence. The mixture is defined in `mdp/recovery.py`.

## Scheduled effort penalties

Acceleration and load multiply their raw cost by
`1 + 2 * clamp(common_step_counter / 60000, 0, 1)` on every policy step.
Mechanical power uses `1 + 1.5 * clamp(common_step_counter / 60000, 0, 1)`.
Existing reward-manager timestep scaling still applies.

| Term | Raw cost | Initial effective weight | Final effective weight |
| --- | --- | --- | --- |
| `joint_acceleration` | Sum of squared joint accelerations | -1e-7 | -3e-7 |
| `torque_load` | Sum of per-joint two-second EMA squared actuator torque | -1e-4 | -3e-4 |
| `mechanical_power` | Sum of absolute actuator torque × joint velocity | -2e-4 | -5e-4 |

These terms cover robot joint coordinates, including externally controlled head
and arms. Passive coordinates have no actuator torque. Load is cleared only for
resetting environments and advances once per simulation/policy step. It is a
sustained-load proxy, **not a calibrated motor-temperature model**. Absolute
mechanical power is not an electrical-power estimate; regenerative effects are
not modeled. Coefficients are starting values, not walking-tuned results.

## Acceleration-aligned upright reward

The +1 upright reward aligns the Trunk's up axis with a requested-acceleration
target, replacing the old direction-independent, speed-based lean allowance.
In the level heading frame, using measured horizontal velocity `v`:

```
a = (command_xy - v) / 0.5 + command_yaw_rate * [-v_y, v_x]
angle = radians(25) * tanh(atan(norm(a) / g) / radians(25))
target_up = [sin(angle) * unit(a), cos(angle)]
```

Zero acceleration targets vertical. Acceleration forward/backward targets lean
in that direction; braking targets the opposite of current motion. The turning
term supplies centripetal acceleration even when the velocity components are
already tracked. The smooth saturation stays below 25 degrees. The reward is
one within 5 degrees of the target and decays as a Gaussian beyond that, retaining
its previous standard deviation of `sqrt(0.20)` radians. Vertical bounce does not
enter the requested horizontal acceleration. The existing 45-degree fall hazard
is unchanged. This is a torso-orientation heuristic, not a balance controller or
a guarantee of faster running. Kicking's separate upright reward is unchanged.

## Low ground-supported height penalty

Existing positive rewards are retained. `low_ground_supported_height` ramps its
weight linearly from -0.3 at iteration zero to -3 at iteration 2,500, then holds.
The existing reward-weight curriculum updates it at episode resets using restored
`common_step_counter` (24 steps per nominal iteration). At full height severity,
these weights mean -0.3 to -3 reward/second, before manager timestep scaling.
A single downward terrain-only ray measures Trunk clearance, including on rough
terrain. Height severity is smoothstep from zero at 0.40 m to full at 0.20 m.

Severity is multiplied by the larger of:
- Any non-foot ground contact, including legs flat on the ground with an upright
  torso; or
- Smoothstep tilt severity from zero at 45 degrees to full at 60 degrees.

Thus feet-supported low running/crouching at up to 45 degrees tilt has **zero**
height cost, regardless of height. Even tilted or non-foot-supported poses cost
nothing above 0.40 m. The penalty also applies during recovery attempts; its
thresholds and weight are initial choices, not validated get-up performance.
There is no new early termination or reward gating. Kicking has neither the term
nor its height sensor.

## Fall recovery

- Tilt beyond **45°** is eligible for stochastic termination.
- Per-policy-step termination probability is **0.02** through iteration 1,000,
  decreases linearly to **0.005** at iteration 1,875, then stays there. At 50 Hz,
  those probabilities give mean continuous-tilt survival times of one and four
  seconds respectively; they are not guaranteed grace periods.
- Illegal-ground-contact termination is disabled. Numerical safety, timeout,
  and terrain-boundary terminations remain. Contact sensors/rewards are retained.
- From iteration 1,000, each tilted policy step has a **4% chance** of latching
  the existing velocity command to `[0, 0, 0]`. There is no extra fixed delay.
  The latch survives ordinary command resampling and clears on episode reset
  or return below the tilt threshold. A fresh ordinary command is sampled on
  release. Zero-time reset updates do not draw a new recovery event.
- Manual joystick control and disabled viewer randomization bypass the override.

This is a zero movement target, not a get-up controller or a new policy input.
Recovery still has to be learned by the same walking policy. The walking-only
`RecoveryVelocityCommand` subclasses the existing command implementation without
changing shared command behavior for other tasks.

## Checks

From `booster_mjlab`:

```sh
MUJOCO_GL=disable PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p 'test_velocity_*.py'
MUJOCO_GL=disable HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONPATH=src .venv/bin/python tests/smoke_velocity_schedules.py
MUJOCO_GL=disable HF_HUB_OFFLINE=1 WANDB_MODE=disabled CUDA_LAUNCH_BLOCKING=1 PYTHONPATH=src .venv/bin/python tests/smoke_velocity_no_gait.py
```

The CUDA smoke checks serial flat/rough and parallel-flat physics, resets,
schedules, and finite observations/rewards at initial, midpoint, and final
curriculum progress. It is not a trained-policy or constraint-accuracy benchmark.

Validation encountered a native startup crash in the rough task's pseudo-inertia
randomization with asynchronous CUDA execution. Serial-flat passed normally;
rough and parallel-flat passed individually with `CUDA_LAUNCH_BLOCKING=1`.
That environment variable is a diagnostic workaround, not a training-performance
setting or a confirmed fix for the underlying crash.
