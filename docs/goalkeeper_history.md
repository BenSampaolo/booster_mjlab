# Goalkeeper: sparse transformer history

Two task IDs share the same goalkeeper task builder:

- `Mjlab-Goalkeeper-Flat-Booster-K1`: unchanged three-frame dense-history MLP.
- `Mjlab-Goalkeeper-History-Flat-Booster-K1`: current observation plus a sparse-history transformer latent.

Rewards, physics, sampling, actions, critic and curriculum are unchanged. The new
variant has a separate `k1_goalkeeper_history` experiment directory. This is a
trainable architecture experiment, not evidence of improved learning or throughput.

## Train and play

Use the existing environment, as `train-goalkeeper.sh` does (no dependency install):

```bash
cd /home/ben/Programming/K1RL/booster_mjlab_goalkeeper
export PYTHONPATH="$PWD/src"
export MUJOCO_GL=disable WANDB_MODE=disabled HF_HUB_OFFLINE=1

# Baseline. Choose an environment count that fits your GPU.
../booster_mjlab/.venv/bin/python -m booster_mjlab.scripts.train \
  Mjlab-Goalkeeper-Flat-Booster-K1 \
  --env.scene.num-envs 1024 --agent.logger tensorboard

# Transformer variant: only the task ID changes.
../booster_mjlab/.venv/bin/python -m booster_mjlab.scripts.train \
  Mjlab-Goalkeeper-History-Flat-Booster-K1 \
  --env.scene.num-envs 1024 --agent.logger tensorboard
```

The existing `train-goalkeeper.sh` still selects the baseline. For play, use the
same task ID that produced the checkpoint:

```bash
../booster_mjlab/.venv/bin/python -m booster_mjlab.scripts.play \
  Mjlab-Goalkeeper-History-Flat-Booster-K1 \
  --checkpoint-file PATH --device cpu --num-envs 1 --viewer viser
```

Use the usual train `--agent.resume`, `--agent.load-run`, and
`--agent.load-checkpoint` options to resume within the history experiment. Baseline
and transformer checkpoints are not interchangeable. The runner rejects incompatible
history layouts and transformer settings before loading weights or curriculum state.

## Architecture and editing

Defaults live in **`src/booster_mjlab/rl/sparse_transformer.py:SparseTransformerCfg`**:

| Setting | Default |
|---|---|
| Sample ages, in control steps | `(0, 1, 2, 4, 8, 16, 32)` |
| Current-only terms | `("kick",)` |
| Token width / attention heads | 64 / 4 |
| Transformer blocks / feed-forward width | 1 / 128 |
| Latent width | 32 |
| Dropout | zero |

At the current 50 Hz control rate, the window spans 640 ms. Each physical/action
frame becomes one token. A learned linear embedding of its actual age in seconds
is added to the frame projection. Unmasked self-attention processes the seven
present/past tokens; the current-frame token projects to a 32-value latent.

The actor receives **current observations, including the current command, plus
that latent**. It retains the existing `(256, 128, 64)` MLP head and Gaussian action
distribution. The critic remains unchanged. The encoder learns end-to-end through
PPO, with no recurrent state, sequence minibatches, or auxiliary loss.

Today, the current observation has 83 values and each history frame has 79:

- Main actor head input: `83 + 32 = 115`, versus baseline 249.
- Packed network input / rollout storage: `83 + 7 * 79 = 636` values.

The smaller head does **not** imply smaller rollout storage or faster training:
PPO stores the sampled raw history to train the encoder. The environment also
retains 33 consecutive frames to retrieve the selected ages. Short events between
older samples can still be missed.

The variant in `tasks/goalkeeper/history.py` calls `goalkeeper_env_cfg()` rather
than copying its configuration. Editing task rewards or observations there carries
through automatically. New actor terms enter history unless explicitly excluded;
term widths and packing are inferred, not hardcoded. Edit the shared configuration
defaults to change ages or exclusions for both environment and network together.
The runner checks that these agree. `history_dt` is derived from the task timestep
and decimation; it is not an independent time-scale tuning parameter.

Network-only options can also be changed on the training command, for example:

```text
--agent.actor.token-dim 64 --agent.actor.num-heads 4 --agent.actor.latent-dim 32
```

## Observation and reset contract

`mdp/sparse_history.py` delegates noise, scaling, clipping and any sensor delay to
mjlab's observation manager. Current input and the newest history frame share the
same processed/noisy values. Repeated reads within one control step do not append
another frame or resample noise. Reset environments fill all ages with their first
post-reset frame; explicit partial resets do not alter surviving environments.

## Export

The transformer is inside the actor module, so normal JIT/ONNX export includes
it and observation normalization. The exported network is stateless: the caller
must maintain and reset the history buffer. ONNX uses mjlab's fixed batch size of
one and a single `obs` input packed as:

1. Current actor terms, in source term order.
2. Selected history frames, newest first; each contains only history terms in
   source order.

ONNX metadata `sparse_history_layout` describes term names, widths, scales, clips,
ages, timestep and encoder settings. Apply source scaling/clipping before packing;
do not apply the network's learned normalization separately. The ordinary outer
`observation_names` metadata alone does not describe this variant. Existing
three-frame deployment consumers need to implement this new input contract.

## Checks

```bash
MUJOCO_GL=disable PYTHONPATH=src ../booster_mjlab/.venv/bin/python \
  -m unittest discover -s tests -p 'test_goalkeeper*.py'

MUJOCO_GL=disable PYTHONPATH=src ../booster_mjlab/.venv/bin/python \
  tests/smoke_goalkeeper_history.py
```

The CPU tests cover age selection, shared noise, command exclusion, resets,
dimension changes, gradient flow, checkpoint layout rejection, and JIT parity.
The CUDA smoke uses two training environments and one short PPO update, verifies
that encoder weights change, restores a checkpoint/curriculum counter, loads and
steps a fresh one-environment play configuration, and compares ONNX output
numerically using ONNX's reference evaluator. Artifacts
are kept in a temporary directory and removed afterward; no network access is
needed. It is not a training-performance benchmark or learned-policy evaluation.
