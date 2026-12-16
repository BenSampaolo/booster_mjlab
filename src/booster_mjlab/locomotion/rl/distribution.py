"""Gaussian motor exploration with a bounded Beta gait-frequency offset."""

import torch
from rsl_rl.modules.distribution import (
    BetaDistribution,
    Distribution,
    GaussianDistribution,
)
from torch import nn


class MotorGaitDistribution(Distribution):
    def __init__(self, output_dim: int, init_std: float = 1.0) -> None:
        super().__init__(output_dim)
        self.motors = GaussianDistribution(output_dim - 1, init_std=init_std)
        self.frequency = BetaDistribution(1, action_range=(-0.5, 0.5))

    @property
    def input_dim(self) -> int:
        return self.motors.output_dim + 2

    def update(self, mlp_output: torch.Tensor) -> None:
        self.motors.update(mlp_output[..., : self.motors.output_dim])
        self.frequency.update(
            mlp_output[..., self.motors.output_dim :].unflatten(-1, (2, 1))
        )

    def sample(self) -> torch.Tensor:
        return torch.cat((self.motors.sample(), self.frequency.sample()), dim=-1)

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (
                mlp_output[..., : self.motors.output_dim],
                self.frequency.deterministic_output(
                    mlp_output[..., self.motors.output_dim :].unflatten(-1, (2, 1))
                ),
            ),
            dim=-1,
        )

    def as_deterministic_output_module(self) -> nn.Module:
        return _MotorGaitMean(
            self.motors.output_dim, self.frequency.as_deterministic_output_module()
        )

    @property
    def mean(self) -> torch.Tensor:
        return torch.cat((self.motors.mean, self.frequency.mean), dim=-1)

    @property
    def std(self) -> torch.Tensor:
        return torch.cat((self.motors.std, self.frequency.std), dim=-1)

    @property
    def entropy(self) -> torch.Tensor:
        # The frequency interval has width one, so its affine entropy correction is zero.
        return self.motors.entropy + self.frequency.entropy

    @property
    def params(self) -> tuple[torch.Tensor, ...]:
        return (*self.motors.params, *self.frequency.params)

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        return self.motors.log_prob(outputs[..., :-1]) + self.frequency.log_prob(
            outputs[..., -1:]
        )

    def kl_divergence(
        self,
        old_params: tuple[torch.Tensor, ...],
        new_params: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        return self.motors.kl_divergence(
            old_params[:2], new_params[:2]
        ) + self.frequency.kl_divergence(old_params[2:], new_params[2:])

    def init_mlp_weights(self, mlp: nn.Module) -> None:
        # Start the Beta head symmetrically around zero offset (1.5 Hz).
        assert isinstance(mlp, nn.Sequential)
        head = mlp[-1]
        assert isinstance(head, nn.Linear) and head.bias is not None
        nn.init.zeros_(head.weight[-2:])
        nn.init.zeros_(head.bias[-2:])


class _MotorGaitMean(nn.Module):
    def __init__(self, motor_dim: int, frequency_mean: nn.Module) -> None:
        super().__init__()
        self.motor_dim = motor_dim
        self.frequency_mean = frequency_mean

    def forward(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (
                mlp_output[..., : self.motor_dim],
                self.frequency_mean(
                    mlp_output[..., self.motor_dim :].unflatten(-1, (2, 1))
                ),
            ),
            dim=-1,
        )
