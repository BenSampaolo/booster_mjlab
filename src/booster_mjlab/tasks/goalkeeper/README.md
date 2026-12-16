# K1 goalkeeper

Task: `Mjlab-Goalkeeper-Flat-Booster-K1` (serial K1).

An optional sparse-transformer policy is registered as
`Mjlab-Goalkeeper-History-Flat-Booster-K1`; see
[architecture, training commands and checks](../../../../docs/goalkeeper_history.md).

```sh
uv run train Mjlab-Goalkeeper-Flat-Booster-K1 --env.scene.num-envs 1024
python -m unittest discover -s tests -p 'test_goalkeeper.py' -v
python tests/smoke_goalkeeper.py
```

Run checks inside the existing training environment. The smoke script needs CUDA,
constructs eight worlds, and does not train or write checkpoints. Its throughput
includes assertions/device synchronization; it is not a training benchmark.

## Geometric positioning reward

Both policy variants use the smooth target from `tools/positioning/index.html`.
In goal-local XY coordinates, `target = ball * 0.8 / sqrt(1.2² + |ball|²)`.
The target stays between goal centre and ball, within 0.8 m of goal centre.

The `positioning` reward has weight **1.0** and returns
`exp(log(0.99) * (distance_to_target / radius)⁶)`:

- At the target: 100%; at the tolerance radius: 99%.
- The radius shrinks from **2 m to 0.5 m** over **0–10,000 nominal iterations**
  (24 policy steps each), using the existing smoothstep curriculum.
- At the final tolerance, errors of 0.75 / 1.0 / 1.5 m earn approximately
  89% / 53% / 0.07% respectively.
- Active kick commands suppress this reward, including false/out-of-reach requests.
- This is a per-step position reward, not a progress bonus; the reward manager
  applies the usual timestep scaling.

Implementation: `shaping.py:positioning`; weight: `env_cfg.py`; schedule:
`curriculum.py`. Checkpoint-restored policy-step progress controls the schedule,
so resuming beyond 10,000 nominal iterations immediately uses the final tolerance.

## Increasing motion and load penalties

Both variants multiply the existing action-rate, joint-acceleration and tiredness
penalties by `1 + 2 * progress(env, "penalties")`. The multiplier smoothly rises
from **1× at iteration 0** through **2× at 5,000** to **3× at 10,000**, then holds.
Iterations again mean 24 policy steps; checkpoint-restored progress is respected.

| Penalty | Base weight | Final effective weight |
|---|---:|---:|
| Action rate | -0.015 | -0.045 |
| Joint acceleration | -1e-7 | -3e-7 |
| Tiredness | -0.0001 | -0.0003 |

The configured weights remain at their base values; `shaping.py:scheduled_penalty`
scales the term outputs before the reward manager applies weights and timestep
scaling. The original penalty definitions, arm weighting/override handling, and
sustained-load state updates are unchanged. This is joint acceleration, not a new
second-difference penalty on policy actions. The schedule is in `curriculum.py`.

## Geometry and episodes

The existing small goal uses X laterally and +Y toward the field. Its advertised
1.8 m width includes posts: the clear half-width is 0.794115 m and clear height
1.094118 m. The allowed root-position rectangle is the mouth width by 1 m forward.
Green noncolliding lines mark it in both viewers. Limbs may extend outside it.
The goal interior is outside the allowed rectangle.

Each eight-second episode contains one launch. First-contact and clearance flags
reset only with the episode. A whole-ball crossing of the mouth is interpolated
between samples and latched, even if the ball subsequently returns to the field.
Concessions incur a running penalty and a geometric termination hazard with mean
0.25 s, including the terminating step. Outside-area termination has a mean of
1 s while outside; re-entry removes that hazard. The fall threshold is 70 degrees.
Existing excessive-velocity termination remains a numerical safety stop.

## Observations and actions

Actor: IMU angular velocity/projected gravity, all joint positions/velocities,
previous policy action, ball XYZ position/velocity, and goal-relative root lateral
position/forward distance/heading error. Three frames of history, no commands or
gait inputs. Ball position is relative to the trunk in leveled heading axes;
velocity is physical world ball velocity rotated into those axes, not the time
derivative of relative position. Fifty percent of episodes zero both Z components
**after** noise. Physics is unchanged. Deployment uses the same layout in both modes.
Goal-pose noise is uniform +/-0.03 m/rad. The critic uses the same information
without observation noise or encoder bias, and one frame rather than three.

Reuse the velocity task's arm motion library and head sweeps. Ten percent of
episodes schedule an arm takeover 0.5--4 s after reset; subsequent waiting periods
are 30--80 s. Arm action-rate/posture penalties exclude externally controlled arms.
The policy does not control the head. No command manager is needed.

## Rewards and initial tuning

- Alive: +2/s; upright: at most +0.05/s.
- First robot-ball contact: +0.5 once, any body part.
- Clearance: +3 once. A contact with incoming/stationary ball enables a 0.3 s
  window for positive outward-normal velocity (>0.01 m/s numerical tolerance).
  Speed magnitude and outward angle do not scale the bonus. Already-outgoing
  touches alone do not qualify. Conceded shots cannot earn either bonus.
- Concession: -12/s; outside allowed area: -4/s.
- Failure termination: -2 at the default 50 Hz control rate; timeouts exempt.
- Goal-frame force: -0.002 times the sum of per-body peak-substep force magnitudes.
- Pose error: -0.15 times squared joint deviation, scaled from 0.2 near the ball
  to 1 at 3 m. Never switches off.
- Action differences: -0.015, with arms weighted three times legs.
- Joint acceleration: -1e-7; squared actuator effort: -1e-4; absolute mechanical
  joint power: -5e-4; two-second EMA of squared joint torque: -1e-4.
- Existing joint-limit and self-collision penalties retained.

The EMA is a sustained-load proxy, **not** a calibrated joint temperature model.
Alive reward is fixed: positive policy return and absence of suicide strategies
must be established experimentally, not inferred from these weights. Check idle,
fallen, conceding, and outside-area returns as well as a trained policy.

## Sampling and curriculum

Over 100,000 control steps, launch speed expands from 0.3--2 to 0.3--7 m/s;
forward launch distance from 1.5--4 to 1.5--8 m; lateral launch extent from +/-0.4
to +/-4 m. Easy samples remain throughout. Twenty percent of target samples span
+/-3 m (including misses), and 15 percent of shots use arbitrary horizontal
heading. Elevated launches rise to a 35 percent mixture, up to 1.2 m above the
ball's ground center height. Initial robot lateral offset and heading also broaden.

Fall survival increases from mean 0.1 s to 4 s while fallen (per-step probability
0.2 to 0.005 at 50 Hz, versus 0.02 in the reference tasks). This is a simple
step-based curriculum, not an unvalidated performance-adaptive controller.

After 30 percent curriculum progress, sparse interval events can redirect balls
more than 1 m in front of the goal. Final event probability is 30 percent for low
balls, 5 percent for airborne balls; intervals are 0.5--2 s. Redirected shots target
+/-2.5 m, including misses, and are capped at 7 m/s. These are velocity impulses,
not homing or simulated opponents, and invalidate pending clearance eligibility.
Physical ground/robot/frame collisions produce bounces and deflections. The ball's
contact damping ratio is 0.6 to permit bounces; physical collision speeds are not
artificially capped. No extra obstacle bodies or opponent policy are simulated.

Robot dynamics and ground contact are randomized. Ball size and mass are fixed.
Pushes reuse velocity-task impulse delivery with half the
impulse cap (25 Ns), nominal object speed (1 m/s), and angular impulse range
(+/-0.25 Nms), preserving duration/cooldown distributions. This is not guaranteed
half the resulting robot displacement, because contact and relative velocity matter.

## Verification status

Cloud validation on a single NVIDIA L4 (`g2-standard-8`, eight environments): all
six unit tests passed, as did environment construction, stepping, exact Z masking,
reset bookkeeping, launch-speed limits, and the full-curriculum smoke run. Headless
execution used `MUJOCO_GL=disable`; the smoke entry point now defaults to this before
importing MuJoCo, avoiding an unnecessary EGL dependency.

The synchronized diagnostic measured 335 environment steps/s and idle mean reward
+0.0241/step. These are one short run, not training throughput or evidence against
suicide policies. The first run compiled CUDA kernels; subsequent runs can reuse
the disk cache. Viewer appearance, detailed physical contact/scoring behavior, and
learning performance remain unverified. MuJoCo Warp also warned that some collider
pairs do not support multicontact CCD and produce at most one contact per pair.

Before a substantial training run, run both check commands above and visually
check scoring, contact sensors and the area marker. Compare 2D and 3D observation
modes separately, then measure end-to-end rollout/training throughput at the chosen
batch size. Actor/critic networks are (256, 128, 64), with no symmetry augmentation.
