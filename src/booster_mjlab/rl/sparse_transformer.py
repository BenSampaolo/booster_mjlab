"""Feed-forward PPO actor with an age-aware temporal transformer branch."""

from dataclasses import dataclass

import torch
from mjlab.rl.config import RslRlModelCfg
from rsl_rl.models import MLPModel
from torch import nn


@dataclass
class SparseTransformerCfg(RslRlModelCfg):
    class_name: str = "booster_mjlab.rl.sparse_transformer:SparseTransformerModel"
    history_ages: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32)
    current_only_terms: tuple[str, ...] = ("kick",)
    history_dt: float = 0.02
    token_dim: int = 64
    num_heads: int = 4
    num_layers: int = 1
    feedforward_dim: int = 128
    latent_dim: int = 32


class TemporalEncoder(nn.Module):
    def __init__(
        self,
        current_dim,
        frame_dim,
        ages,
        dt,
        token_dim,
        num_heads,
        num_layers,
        feedforward_dim,
        latent_dim,
    ):
        super().__init__()
        self.current_dim = current_dim
        self.frame_dim = frame_dim
        self.num_frames = len(ages)
        self.register_buffer(
            "age_seconds", torch.tensor(ages, dtype=torch.float).view(1, -1, 1) * dt
        )
        self.frame_projection = nn.Linear(frame_dim, token_dim)
        self.age_projection = nn.Linear(1, token_dim, bias=False)
        layer = nn.TransformerEncoderLayer(
            token_dim,
            num_heads,
            feedforward_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers,
            norm=nn.LayerNorm(token_dim),
            enable_nested_tensor=False,
        )
        self.latent = nn.Linear(token_dim, latent_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        current = obs[:, : self.current_dim]
        frames = obs[:, self.current_dim :].reshape(-1, self.num_frames, self.frame_dim)
        tokens = self.frame_projection(frames) + self.age_projection(self.age_seconds)
        # Every token is already present/past. Token zero summarizes context for now.
        encoded = self.transformer(tokens)
        return torch.cat((current, self.latent(encoded[:, 0])), dim=-1)


class SparseTransformerModel(MLPModel):
    def __init__(
        self,
        obs,
        obs_groups,
        obs_set,
        output_dim,
        *,
        history_ages,
        history_dt,
        current_only_terms,
        token_dim,
        num_heads,
        num_layers,
        feedforward_dim,
        latent_dim,
        **kwargs,
    ):
        del current_only_terms
        if tuple(obs_groups[obs_set]) != ("actor", "history"):
            raise ValueError(
                "Sparse transformer requires observation groups ('actor', 'history')"
            )
        self.current_dim = obs["actor"].shape[-1]
        history_dim = obs["history"].shape[-1]
        if history_dim % len(history_ages):
            raise ValueError(
                "History dimension must be divisible by the number of sample ages"
            )
        self.latent_dim = latent_dim
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        # Keep RSL-RL's normalizer, Gaussian distribution, PPO API and export wrappers.
        # Those wrappers export self.mlp, so the encoder must be part of that module.
        self.mlp = nn.Sequential(
            TemporalEncoder(
                self.current_dim,
                history_dim // len(history_ages),
                history_ages,
                history_dt,
                token_dim,
                num_heads,
                num_layers,
                feedforward_dim,
                latent_dim,
            ),
            self.mlp,
        )

    def _get_latent_dim(self):
        return self.current_dim + self.latent_dim
