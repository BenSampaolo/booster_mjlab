# Commanded goalkeeper clearances

The existing goalkeeper task now accepts a fixed field target (X lateral, +Y
upfield, relative to each environment origin) and desired outgoing ground speed.
The target stays fixed when the keeper translates or turns. Four new observation
values encode target XY relative to the robot heading, speed, and active state.
The actor retains three history frames.

## Compatibility

Actor input is now 249 values, critic input 83 (previously 237 and 79).
Old goalkeeper checkpoints cannot directly resume or play this observation layout.
No automatic weight/normalizer migration is provided. Start a new training run;
new checkpoints resume normally. Solver CG/6, njmax=192, 5 ms timestep and four
substeps are unchanged.

## Commands in play

Use `uv run play Mjlab-Goalkeeper-Flat-Booster-K1 --checkpoint-file PATH
--device cpu --num-envs 1 --viewer viser` with a **new-layout** checkpoint.
The “Keeper kick (field coordinates)” panel has target X/Y, speed (0.1–5 m/s),
Kick/update and Cancel buttons. Buttons affect the currently selected environment
without resetting it. Changes are queued and consumed on the simulation thread.
No incoming updates means keep the existing command, not cancel it.

Simulation-thread API:

```python
command = env.command_manager.get_term("kick")
command.set_command([0], target=(1.0, 4.0), speed=2.0)
command.cancel([0])
```

A command requests immediate execution, not a mandatory settling phase. After the
first foot-only contact, outgoing XY velocity is averaged over 0.1 s, the request
completes, and ordinary keeping resumes. Non-foot contact on the first-contact
policy step (including mixed foot/body contact across its physics substeps)
completes the request immediately with zero kick or directed-strike reward.
Ordinary uncommanded saves still accept any body part. Commands can be explicitly cancelled at any time;
no dedicated cancellation cases are sampled in training initially. Physical
abort safety remains a policy evaluation requirement, not a guarantee of the API.
Episode resets clear requests. No command timeout before the episode ends.

## Sampling and rewards

Defaults chosen for this implementation (not tuned by a training run):

- One third of episodes receive a kick command: approximately 28.2% of all
  episodes have a nearby commanded ball and 5.1% a false/out-of-reach command
  (preserving the original 55:10 ratio within commanded episodes).
- Two thirds ordinary keeping, including 10 percentage points with a nearby ball but no
  command. Nearby balls are 0.25–0.55 m ahead, +/-0.35 m lateral; 30% roll slowly.
- Ordinary incoming balls start 1–4 m upfield as difficulty grows, rather than
  1.5–8 m. Deliberate misses/outgoing shots remain, at 10%/5% respectively.
- Targets are 4 m from the initial ball position, sampled within +/-144 degrees
  of upfield, including side/backward challenges. Avoiding own goals remains rewarded.
- At 0.5–2 s intervals, 10% of active pre-contact requests are retargeted to model
  command changes. No packet loss causes cancellation. Opponent kicks don't disturb
  an actively commanded ball.
- Commanded contact suppresses the ordinary contact/clearance bonuses, including
  invalid non-foot first contact. One smooth
  command-quality bonus (weight 3) is paid after measurement, never for a conceded
  goal. Direction score is exp(-(1-cos(error))/width), width 0.8→0.15; speed score
  is exp(-((actual-requested)/width)^2), width 1.5→0.5 m/s. Scores multiply, and
  stationary balls get zero. These deliberately forgiving widths need evaluation.
- The movement box is X +/-1.5 m, Y 0–1.5 m. Outside penalty is -0.2 per second;
  outside position never terminates. Physical goal geometry and scoring are unchanged.

## Overlapping curricula

All windows are in nominal PPO iterations at 24 policy steps/iteration:

| Term | Start | End |
|---|---:|---:|
| Reset pose variation | 0 | 3000 |
| Ball spawn variation | 500 | 5000 |
| Incoming speed, max 2→7 m/s | 1000 | 6500 |
| Command speed, max 2→5 m/s | 1500 | 7500 |
| Direction precision | 2000 | 8500 |
| Airborne probability/height | 2500 | 8000 |
| Speed precision | 3500 | 10000 |
| Opponent kick probability/speed | 4000 | 9500 |
| Fall tilt tolerance (30°→70° from upright) and recovery allowance | 2000 | 7000 |

Each window uses smoothstep interpolation. Command minimum is always 0.1 m/s.
GoalkeeperRunner stores actual policy-step progress in checkpoint infos and restores
it on load (iteration*24 fallback for metadata-free compatible checkpoints).
Changing rollout length changes how many iterations those policy-step windows span.
Sampling proportions are fixed rather than ramped; near-ball practice is retained.

## Checks

```bash
MUJOCO_GL=disable .venv/bin/python -m unittest discover -s tests -p 'test_goalkeeper*.py'
MUJOCO_GL=disable .venv/bin/python tests/smoke_goalkeeper.py
```

The smoke test requires CUDA and uses eight environments, not a training run.
No trained performance, safe mid-swing cancellation, or solver-transfer accuracy is
claimed by these tests. Evaluate save rate, direction/speed errors, falls, and
cancellation at approach/wind-up/swing with a trained new-layout policy.
