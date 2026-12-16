"""Sparse actor history using mjlab's observation processing and reset lifecycle."""

from copy import deepcopy
from dataclasses import dataclass

import torch
from mjlab.managers.observation_manager import (
    ObservationGroupCfg,
    ObservationManager,
    ObservationTermCfg,
)
from mjlab.utils.buffers import CircularBuffer


@dataclass
class SparseHistoryGroupCfg(ObservationGroupCfg):
    source: ObservationGroupCfg | None = None


class SparseHistory:
    def __init__(self, cfg, env):
        source = deepcopy(cfg.params["source"])
        source.history_length = 0
        source.concatenate_terms = False
        self.manager = ObservationManager({"current": source}, env)
        self.ages = tuple(cfg.params["ages"])
        if (
            not self.ages
            or self.ages[0] != 0
            or any(a >= b for a, b in zip(self.ages, self.ages[1:]))
        ):
            raise ValueError("History ages must start at zero and strictly increase")
        excluded = set(cfg.params["excluded_terms"])
        names = self.manager.active_terms["current"]
        unknown = excluded.difference(names)
        if unknown:
            raise ValueError(
                f"Unknown current-only observation terms: {sorted(unknown)}"
            )
        self.history_terms = tuple(name for name in names if name not in excluded)
        if not self.history_terms:
            raise ValueError("History must contain at least one observation term")
        self.buffer = CircularBuffer(max(self.ages) + 1, env.num_envs, env.device)
        self.pending_reset = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
        self.tick = None
        self.current = None
        self.history = None
        self.term_dims = self.manager.group_obs_term_dim["current"]
        env.sparse_history = self

    def reset(self, env_ids=None):
        self.manager.reset(env_ids)
        self.buffer.reset(env_ids)
        self.pending_reset[slice(None) if env_ids is None else env_ids] = True

    def __call__(self, env, source, ages, excluded_terms):
        del source, ages, excluded_terms
        tick = (env._sim_step_counter, env.common_step_counter)
        new_step = tick != self.tick
        # Explicit partial resets can occur without advancing the simulation.
        ids = None if new_step else self.pending_reset.nonzero().flatten()
        if not new_step and len(ids) == 0:
            return self.current
        terms = self.manager.compute_group("current", update_history=True, env_ids=ids)
        current = torch.cat(list(terms.values()), dim=-1)
        frame = torch.cat([terms[name] for name in self.history_terms], dim=-1)
        if new_step:
            self.buffer.append(frame)
            self.current = current
        else:
            self.buffer.backfill(frame, ids)
            self.current = self.current.clone()
            self.current[ids] = current[ids]
        # Retrieve only selected ages; .buffer would copy all 33 frames first.
        self.history = torch.stack(
            [self.buffer[age] for age in self.ages], dim=1
        ).flatten(1)
        self.pending_reset.zero_()
        self.tick = tick
        return self.current


def history_observation(env):
    return env.sparse_history.history


def add_sparse_history(cfg, *, ages, excluded_terms):
    source = deepcopy(cfg.observations["actor"])
    cfg.observations["actor"] = SparseHistoryGroupCfg(
        source=source,
        terms={
            "current": ObservationTermCfg(
                func=SparseHistory,
                params={
                    "source": source,
                    "ages": ages,
                    "excluded_terms": excluded_terms,
                },
            )
        },
    )
    # The current group is evaluated first, including during dimension discovery.
    cfg.observations["history"] = ObservationGroupCfg(
        terms={"history": ObservationTermCfg(func=history_observation)}
    )
    return cfg
