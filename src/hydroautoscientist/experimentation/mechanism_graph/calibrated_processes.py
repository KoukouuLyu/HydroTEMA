"""Optional bounded optimization coordinates for calibrated process branches.

The original branch equations are evaluated with functional scalar overrides.
Only the coordinates optimized by the ordinary training service change.
"""
from __future__ import annotations
import math
from typing import Any
import torch
from torch import nn


def _logit(value: float) -> torch.Tensor:
    if not 0 < value < 1:
        raise ValueError('Initialization must be inside the calibration domain')
    return torch.tensor(math.log(value / (1 - value)), dtype=torch.float32)


def _inverse_softplus(value: torch.Tensor) -> torch.Tensor:
    return value + torch.log(-torch.expm1(-value))


class CalibratedProcessCoordinates(nn.Module):
    """Keep the initial physical fit while permitting well-scaled gradients."""
    def __init__(self, branch: nn.Module, specification: dict[str, Any]):
        super().__init__()
        self.branch = branch.requires_grad_(False)
        self.kind = specification['kind']
        initial = specification['initial']
        parameters = dict(branch.named_parameters())
        if self.kind == 'gr4j_production':
            if set(parameters) != {'production_capacity_raw'}:
                raise ValueError('Production coordinates require the registered one-parameter branch')
            fraction = (math.log(initial['capacity_mm']) - math.log(1.01)) / math.log(2000 / 1.01)
            self.capacity_coordinate = nn.Parameter(_logit(fraction))
        elif self.kind == 'muskingum':
            if set(parameters) != {'log_k', 'x_raw'}:
                raise ValueError('Routing coordinates require the registered K/X branch')
            k, x = initial['routing_k_days'], initial['routing_x']
            fraction = (math.log(k) - math.log(.5001)) / math.log(60 / .5001)
            self.k_coordinate = nn.Parameter(_logit(fraction))
            max_x = min(.499, .5 / k, 1 - .5 / k)
            self.x_coordinate = nn.Parameter(_logit(x / max_x))
        else:
            raise ValueError('Unknown calibrated physical parameter family')

    def physical_parameters(self) -> dict[str, torch.Tensor]:
        if self.kind == 'gr4j_production':
            capacity = torch.exp(math.log(1.01) + math.log(2000 / 1.01) * self.capacity_coordinate.sigmoid())
            return {'capacity_mm': capacity}
        k = torch.exp(math.log(.5001) + math.log(60 / .5001) * self.k_coordinate.sigmoid())
        max_x = torch.minimum(torch.minimum(k.new_tensor(.499), .5 / k), 1 - .5 / k)
        return {'routing_k_days': k, 'routing_x': max_x * self.x_coordinate.sigmoid()}

    def forward(self, data: dict[str, Any]) -> dict[str, Any]:
        physical = self.physical_parameters()
        if self.kind == 'gr4j_production':
            overrides = {'production_capacity_raw': _inverse_softplus(physical['capacity_mm'] - 1)}
        else:
            # The frozen calibration uses the branch's default slope only.
            # Reject a varying slope that would alter the declared effective K.
            if isinstance(data.get('x_s'), dict) and 'slope_mean' in data['x_s']:
                raise ValueError('Calibrated effective-K coordinates require the declared no-slope input contract')
            learned_k = physical['routing_k_days'] / math.sqrt(.05 / .0501)
            overrides = {'log_k': _inverse_softplus(learned_k - .1),
                         'x_raw': torch.logit(2 * physical['routing_x'])}
        return torch.func.functional_call(self.branch, overrides, (data,))
