"""Architecture-only goalkeeper variant; task behavior stays in env_cfg.py."""

import json
from copy import deepcopy
from dataclasses import fields

import torch
from mjlab.rl.config import RslRlModelCfg

from booster_mjlab.mdp.sparse_history import add_sparse_history
from booster_mjlab.rl.exporter_utils import attach_metadata_to_onnx
from booster_mjlab.rl.sparse_transformer import SparseTransformerCfg

from .env_cfg import goalkeeper_env_cfg
from .runner import GoalkeeperRunner


def history_env_cfg(play=False):
    cfg = goalkeeper_env_cfg(play=play)
    architecture = SparseTransformerCfg()
    return add_sparse_history(
        cfg,
        ages=architecture.history_ages,
        excluded_terms=architecture.current_only_terms,
    )


def history_rl_cfg(base):
    cfg = deepcopy(base)
    cfg.actor = SparseTransformerCfg(
        **{
            f.name: getattr(base.actor, f.name)
            for f in fields(RslRlModelCfg)
            if f.name != "class_name"
        }
    )
    env_cfg = goalkeeper_env_cfg()
    cfg.actor.history_dt = env_cfg.sim.mujoco.timestep * env_cfg.decimation
    cfg.obs_groups["actor"] = ("actor", "history")
    cfg.experiment_name = "k1_goalkeeper_history"
    return cfg


class GoalkeeperHistoryRunner(GoalkeeperRunner):
    def __init__(self, env, train_cfg, *args, **kwargs):
        history = env.unwrapped.sparse_history
        actor = train_cfg["actor"]
        names = history.manager.active_terms["current"]
        excluded = tuple(name for name in names if name not in history.history_terms)
        if (
            tuple(actor["history_ages"]) != history.ages
            or set(actor["current_only_terms"]) != set(excluded)
            or abs(actor["history_dt"] - env.unwrapped.step_dt) > 1e-9
        ):
            raise ValueError(
                "Actor and environment history settings differ; configure both together"
            )
        terms = [history.manager.get_term_cfg("current", name) for name in names]
        self.history_layout = {
            "current_terms": list(names),
            "term_scales": [
                1.0 if term.scale is None else term.scale.cpu().tolist()
                for term in terms
            ],
            "term_clips": [
                None if term.clip is None else list(term.clip) for term in terms
            ],
            "current_term_dims": [list(dim) for dim in history.term_dims],
            "history_terms": list(history.history_terms),
            "ages": list(history.ages),
            "step_dt": env.unwrapped.step_dt,
            "encoder": {
                key: actor[key]
                for key in (
                    "token_dim",
                    "num_heads",
                    "num_layers",
                    "feedforward_dim",
                    "latent_dim",
                )
            },
        }
        super().__init__(env, train_cfg, *args, **kwargs)

    def save(self, path, infos=None):
        infos = dict(infos or {})
        infos["history_layout"] = self.history_layout
        super().save(path, infos)
        _, _, onnx_path = self._get_export_paths(path)
        if onnx_path.exists():
            attach_metadata_to_onnx(
                str(onnx_path),
                {
                    "sparse_history_layout": json.dumps(self.history_layout),
                    "sparse_history_input": "current actor terms, then frame-major history; newest first",
                    "sparse_history_reset": "fill all ages with the first post-reset frame",
                },
            )

    def load(self, path, *args, **kwargs):
        # Equal-sized layout/attention changes can load successfully but change meaning.
        # Validate before the parent mutates model, optimizer and curriculum state.
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if (saved.get("infos") or {}).get("history_layout") != self.history_layout:
            raise ValueError(
                "Checkpoint history layout does not match this task configuration"
            )
        del saved
        return super().load(path, *args, **kwargs)
