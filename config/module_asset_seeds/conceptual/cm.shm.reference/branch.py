"""Project-owned differentiable SHM process branch.

This is an independent PyTorch implementation of the modified SHM process
organization documented by NeuralHydrology. It uses named physical inputs and
the same batch-first output contract as the other local conceptual branches.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn

from hydroautoscientist.experimentation.feature_aliases import resolve_feature, resolve_pet


class SHMConceptualBranch(nn.Module):
    """Five-store SHM with optional time-varying neural parameters."""

    dynamic_parameter_names = (
        "dd",
        "f_thr",
        "sumax",
        "beta",
        "perc",
        "kf",
        "ki",
        "kb",
    )
    dynamic_parameter_ranges = {
        "dd": (0.0, 10.0),
        "f_thr": (10.0, 60.0),
        "sumax": (20.0, 700.0),
        "beta": (1.0, 6.0),
        "perc": (0.0, 1.0),
        "kf": (1.0, 20.0),
        "ki": (1.0, 100.0),
        "kb": (10.0, 1000.0),
    }
    supports_dynamic_parameterization = True

    def __init__(self):
        super().__init__()
        # Zero logits map every parameter to the middle of its declared range.
        self.default_parameter_logits = nn.Parameter(
            torch.zeros(len(self.dynamic_parameter_names), dtype=torch.float32)
        )

    def _decode_parameters(
        self,
        reference: torch.Tensor,
        dynamic_parameter_logits: Optional[torch.Tensor],
    ) -> tuple[Dict[str, torch.Tensor], torch.Tensor]:
        batch_size, seq_len = reference.shape[:2]
        if dynamic_parameter_logits is None:
            logits = self.default_parameter_logits.view(1, 1, -1).expand(
                batch_size, seq_len, -1
            )
        else:
            logits = dynamic_parameter_logits
            expected = (batch_size, seq_len, len(self.dynamic_parameter_names))
            if tuple(logits.shape) != expected:
                raise ValueError(
                    "SHM dynamic_parameter_logits must have shape "
                    f"{expected}, got {tuple(logits.shape)}"
                )
        logits = logits.to(device=reference.device, dtype=reference.dtype)
        decoded: Dict[str, torch.Tensor] = {}
        values = []
        for index, name in enumerate(self.dynamic_parameter_names):
            lower, upper = self.dynamic_parameter_ranges[name]
            value = lower + torch.sigmoid(logits[..., index]) * (upper - lower)
            decoded[name] = value
            values.append(value)
        return decoded, torch.stack(values, dim=-1)

    def forward(
        self,
        data: dict[str, torch.Tensor | dict[str, torch.Tensor]],
        dynamic_parameter_logits: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        dynamic_data = data["x_d"]
        precip = torch.clamp(
            resolve_feature(dynamic_data, "prcp(mm/day)").squeeze(-1), min=0.0
        )
        pet = torch.clamp(
            resolve_pet(dynamic_data, reference=precip.unsqueeze(-1)).squeeze(-1),
            min=0.0,
        )
        tmax = resolve_feature(
            dynamic_data, "tmax(C)", reference=precip.unsqueeze(-1)
        ).squeeze(-1)
        tmin = resolve_feature(
            dynamic_data, "tmin(C)", reference=precip.unsqueeze(-1)
        ).squeeze(-1)
        temperature = 0.5 * (tmax + tmin)

        parameters, parameter_tensor = self._decode_parameters(
            precip, dynamic_parameter_logits
        )
        batch_size, seq_len = precip.shape
        zero = precip.new_zeros(batch_size)

        snow_store = zero.clone()
        fast_store = precip.new_full((batch_size,), 1.0)
        unsaturated_store = precip.new_full((batch_size,), 5.0)
        interflow_store = precip.new_full((batch_size,), 10.0)
        baseflow_store = precip.new_full((batch_size,), 15.0)

        snow_states = []
        fast_states = []
        unsaturated_states = []
        interflow_states = []
        baseflow_states = []
        baseflow_fluxes = []
        predictions = []

        land_use_factor = precip.new_tensor(0.90)
        eps = torch.finfo(precip.dtype).eps
        for step in range(seq_len):
            p = precip[:, step]
            temp = temperature[:, step]
            potential_et = pet[:, step]
            solid = torch.where(temp < 0.0, p, zero)
            liquid = torch.where(temp >= 0.0, p, zero)

            potential_melt = torch.relu(temp) * parameters["dd"][:, step]
            melt = torch.minimum(snow_store, potential_melt)
            snow_store = torch.clamp(snow_store + solid - melt, min=0.0)
            liquid_available = liquid + melt

            threshold = parameters["f_thr"][:, step]
            fast_inflow = torch.relu(liquid_available - threshold)
            unsaturated_inflow = torch.minimum(liquid_available, threshold)

            fast_store = fast_store + fast_inflow
            fast_outflow = torch.minimum(
                fast_store,
                fast_store / parameters["kf"][:, step],
            )
            fast_store = torch.clamp(fast_store - fast_outflow, min=0.0)

            capacity = parameters["sumax"][:, step]
            beta = parameters["beta"][:, step]
            saturation = torch.clamp(
                unsaturated_store / (capacity + eps), min=0.0, max=1.0
            )
            bypass_fraction = saturation.pow(beta)
            tentative_store = unsaturated_store + unsaturated_inflow * (
                1.0 - bypass_fraction
            )
            overflow = torch.relu(tentative_store - capacity)
            unsaturated_store = torch.minimum(tentative_store, capacity)
            unsaturated_outflow = unsaturated_inflow * bypass_fraction + overflow

            wilting_point = 0.8 * capacity
            et_factor = torch.where(
                unsaturated_store <= wilting_point,
                torch.clamp(unsaturated_store / (wilting_point + eps), 0.0, 1.0),
                torch.ones_like(unsaturated_store),
            )
            actual_et = torch.minimum(
                unsaturated_store, potential_et * land_use_factor * et_factor
            )
            unsaturated_store = torch.clamp(
                unsaturated_store - actual_et, min=0.0
            )

            interflow_inflow = (
                unsaturated_outflow * parameters["perc"][:, step]
            )
            interflow_store = interflow_store + interflow_inflow
            interflow_outflow = torch.minimum(
                interflow_store,
                interflow_store / parameters["ki"][:, step],
            )
            interflow_store = torch.clamp(
                interflow_store - interflow_outflow, min=0.0
            )

            baseflow_inflow = unsaturated_outflow - interflow_inflow
            baseflow_store = baseflow_store + baseflow_inflow
            baseflow_outflow = torch.minimum(
                baseflow_store,
                baseflow_store / parameters["kb"][:, step],
            )
            baseflow_store = torch.clamp(
                baseflow_store - baseflow_outflow, min=0.0
            )

            prediction = torch.clamp(
                fast_outflow + interflow_outflow + baseflow_outflow, min=0.0
            )
            snow_states.append(snow_store)
            fast_states.append(fast_store)
            unsaturated_states.append(unsaturated_store)
            interflow_states.append(interflow_store)
            baseflow_states.append(baseflow_store)
            baseflow_fluxes.append(baseflow_outflow)
            predictions.append(prediction)

        conceptual_state = torch.stack(
            [
                torch.stack(snow_states, dim=1),
                torch.stack(fast_states, dim=1),
                torch.stack(unsaturated_states, dim=1),
                torch.stack(interflow_states, dim=1),
                torch.stack(baseflow_states, dim=1),
            ],
            dim=-1,
        )
        base_flow = torch.stack(baseflow_fluxes, dim=1).unsqueeze(-1)
        conceptual_prediction = torch.stack(predictions, dim=1).unsqueeze(-1)
        return {
            "conceptual_state": conceptual_state,
            "base_flow": base_flow,
            "conceptual_prediction": conceptual_prediction,
            "conceptual_parameters": parameter_tensor,
        }


ConceptualBranch = SHMConceptualBranch
