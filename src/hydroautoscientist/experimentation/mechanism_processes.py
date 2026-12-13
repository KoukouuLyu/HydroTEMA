"""Reusable differentiable hydrological process kernels.

The functions in this module are deliberately stateless.  Canonical full
models and their independently selectable process components call the same
functions so that an equation-level correction cannot silently diverge
between two module assets.
"""

from __future__ import annotations

from typing import Mapping

import torch


def hbv_snow_step(
    snowpack: torch.Tensor,
    precipitation: torch.Tensor,
    temperature: torch.Tensor,
    threshold_temperature: torch.Tensor,
    degree_day_factor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance the HBV threshold snow store by one daily time step.

    All water quantities are millimetres and temperature is degrees Celsius.
    Returns ``(snowpack, liquid_input, snowfall, melt)``.
    """

    precipitation = torch.clamp(precipitation, min=0.0)
    snowfall = torch.where(
        temperature < threshold_temperature,
        precipitation,
        torch.zeros_like(precipitation),
    )
    rainfall = precipitation - snowfall
    snowpack = snowpack + snowfall
    potential_melt = degree_day_factor * torch.relu(
        temperature - threshold_temperature
    )
    melt = torch.minimum(torch.clamp(potential_melt, min=0.0), snowpack)
    snowpack = snowpack - melt
    return snowpack, rainfall + melt, snowfall, melt


def gr4j_production_step(
    production_store: torch.Tensor,
    precipitation: torch.Tensor,
    potential_evapotranspiration: torch.Tensor,
    production_capacity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance the standard GR4J production store by one daily step.

    Returns ``(store, water_to_route, actual_evaporation, percolation)`` in
    millimetres.  The equations are the same ones used by the canonical GR4J
    full-model asset.
    """

    eps = torch.finfo(production_store.dtype).eps
    p = torch.clamp(precipitation, min=0.0)
    e = torch.clamp(potential_evapotranspiration, min=0.0)
    net_precip = torch.clamp(p - e, min=0.0)
    net_evap = torch.clamp(e - p, min=0.0)

    ratio = torch.clamp(
        production_store / (production_capacity + eps), min=0.0, max=1.0
    )
    tanh_p = torch.tanh(net_precip / (production_capacity + eps))
    stored_precip = (
        production_capacity
        * (1.0 - ratio.pow(2.0))
        * tanh_p
        / (1.0 + ratio * tanh_p + eps)
    )
    production_store = production_store + stored_precip
    effective_rain = net_precip - stored_precip

    ratio = torch.clamp(
        production_store / (production_capacity + eps), min=0.0, max=1.0
    )
    tanh_e = torch.tanh(net_evap / (production_capacity + eps))
    actual_evaporation = (
        production_store
        * (2.0 - ratio)
        * tanh_e
        / (1.0 + (1.0 - ratio) * tanh_e + eps)
    )
    production_store = torch.clamp(
        production_store - actual_evaporation, min=0.0
    )

    ratio = torch.clamp(
        production_store / (production_capacity + eps), min=0.0
    )
    percolation = production_store * (
        1.0 - (1.0 + (4.0 / 9.0 * ratio).pow(4.0)).pow(-0.25)
    )
    production_store = torch.clamp(production_store - percolation, min=0.0)
    return (
        production_store,
        effective_rain + percolation,
        actual_evaporation,
        percolation,
    )


def xaj_tension_water_step(
    upper_store: torch.Tensor,
    lower_store: torch.Tensor,
    deep_store: torch.Tensor,
    precipitation: torch.Tensor,
    potential_evapotranspiration: torch.Tensor,
    parameters: Mapping[str, torch.Tensor],
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Advance XAJ three-layer tension water and saturation-excess runoff.

    Returns updated upper/lower/deep stores, generated runoff and actual
    evapotranspiration.  Stores and fluxes use millimetres at a daily step.
    """

    eps = torch.finfo(upper_store.dtype).eps
    p = torch.clamp(precipitation, min=0.0)
    e = torch.clamp(potential_evapotranspiration, min=0.0)
    adjusted_pet = e * parameters["Kc"]

    upper_evap = torch.minimum(adjusted_pet, upper_store)
    upper_store = upper_store - upper_evap
    remaining_pet = adjusted_pet - upper_evap

    lower_ratio = torch.clamp(
        lower_store / (parameters["WLM"] + eps), min=0.0, max=1.0
    )
    lower_evap = torch.minimum(remaining_pet * lower_ratio, lower_store)
    lower_store = lower_store - lower_evap
    remaining_pet = remaining_pet - lower_evap

    deep_evap = torch.minimum(remaining_pet * parameters["C"], deep_store)
    deep_store = torch.clamp(deep_store - deep_evap, min=0.0)
    actual_evaporation = upper_evap + lower_evap + deep_evap

    maximum_store = (
        parameters["WUM"]
        + parameters["WLM"]
        + (parameters["WUM"] + parameters["WLM"])
        * parameters["WDM_ratio"]
    )
    current_store = upper_store + lower_store + deep_store
    maximum_point_capacity = maximum_store * (1.0 + parameters["B"])
    safe_store_ratio = torch.clamp(
        current_store / (maximum_store + eps), min=0.0, max=1.0 - eps
    )
    capacity_coordinate = maximum_point_capacity * (
        1.0
        - (1.0 - safe_store_ratio) ** (1.0 / (1.0 + parameters["B"]))
    )
    # Evaporation has already been removed from the three stores above.
    # Therefore the remaining storage update receives precipitation itself;
    # subtracting actual_evaporation again here would double-count ET.
    net_precipitation = p
    safe_capacity_ratio = torch.clamp(
        (net_precipitation + capacity_coordinate)
        / (maximum_point_capacity + eps),
        max=1.0 - eps,
    )
    partial_runoff = (
        net_precipitation
        - maximum_store
        + current_store
        + maximum_store
        * (1.0 - safe_capacity_ratio) ** (1.0 + parameters["B"])
    )
    partial_runoff = torch.clamp(partial_runoff, min=0.0)
    full_runoff = torch.clamp(
        net_precipitation - (maximum_store - current_store), min=0.0
    )
    generated_runoff = torch.where(
        (net_precipitation + capacity_coordinate) >= maximum_point_capacity,
        full_runoff,
        partial_runoff,
    )

    current_store = torch.clamp(
        current_store + net_precipitation - generated_runoff, min=0.0
    )
    current_store = torch.minimum(current_store, maximum_store)
    store_fraction = torch.clamp(
        current_store / (maximum_store + eps), max=1.0
    )
    upper_store = store_fraction * parameters["WUM"]
    lower_store = store_fraction * parameters["WLM"]
    deep_store = store_fraction * (
        (parameters["WUM"] + parameters["WLM"])
        * parameters["WDM_ratio"]
    )
    return (
        upper_store,
        lower_store,
        deep_store,
        generated_runoff,
        actual_evaporation,
    )


def dryp_infiltration_partition_step(
    soil_storage: torch.Tensor,
    precipitation: torch.Tensor,
    soil_capacity: torch.Tensor,
    infiltration_rate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Partition daily rainfall into infiltration and infiltration excess.

    ``soil_storage`` is read only: the caller owns the water-balance store and
    decides how infiltrated water is subsequently depleted by ET or recharge.
    This lets the standalone infiltration component and a DRYP-derived
    composite share the equation without creating two copies of soil water.
    """

    rainfall = torch.clamp(precipitation, min=0.0)
    deficit = torch.clamp(soil_capacity - soil_storage, min=0.0)
    cumulative_capacity = deficit * (1.0 - torch.exp(-infiltration_rate))
    eps = torch.finfo(rainfall.dtype).eps
    infiltration = rainfall * cumulative_capacity / (
        rainfall + cumulative_capacity + eps
    )
    infiltration = torch.minimum(
        rainfall,
        torch.clamp(infiltration, min=0.0),
    )
    runoff = torch.clamp(rainfall - infiltration, min=0.0)
    return infiltration, runoff, cumulative_capacity


def dryp_unsaturated_zone_step(
    soil_storage: torch.Tensor,
    water_input: torch.Tensor,
    potential_evapotranspiration: torch.Tensor,
    field_capacity: torch.Tensor,
    total_capacity: torch.Tensor,
    evapotranspiration_shape: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance the lumped DRYP-derived unsaturated-zone balance one day."""

    available = torch.clamp(soil_storage + water_input, min=0.0)
    wetness = torch.clamp(available / field_capacity, 0.0, 1.0)
    actual_et = torch.minimum(
        available,
        torch.clamp(potential_evapotranspiration, min=0.0)
        * wetness.pow(evapotranspiration_shape),
    )
    after_et = torch.clamp(available - actual_et, min=0.0)
    soil_excess = torch.relu(after_et - total_capacity)
    bounded_soil_water = after_et - soil_excess
    diffuse_recharge = torch.relu(bounded_soil_water - field_capacity)
    soil_storage = torch.minimum(
        torch.clamp(bounded_soil_water - diffuse_recharge, min=0.0),
        total_capacity,
    )
    return soil_storage, actual_et, diffuse_recharge, soil_excess


def dryp_ephemeral_channel_step(
    channel_storage: torch.Tensor,
    inflow: torch.Tensor,
    remaining_loss_capacity: torch.Tensor,
    routing_fraction: torch.Tensor,
    loss_fraction: torch.Tensor,
    focused_recharge_fraction: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Advance DRYP-derived ephemeral-channel storage and losses one day."""

    available = torch.clamp(channel_storage + inflow, min=0.0)
    potential_loss = available * loss_fraction
    transmission_loss = torch.minimum(
        potential_loss,
        remaining_loss_capacity,
    )
    remaining_loss_capacity = torch.clamp(
        remaining_loss_capacity - transmission_loss,
        min=0.0,
    )
    after_loss = torch.clamp(available - transmission_loss, min=0.0)
    outflow = after_loss * routing_fraction
    channel_storage = torch.clamp(after_loss - outflow, min=0.0)
    focused_recharge = transmission_loss * focused_recharge_fraction
    return (
        channel_storage,
        outflow,
        transmission_loss,
        focused_recharge,
        remaining_loss_capacity,
    )


def muskingum_routing_sequence(
    inflow: torch.Tensor,
    travel_time: torch.Tensor,
    weighting: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route a batch-first daily inflow sequence with Muskingum recurrence.

    Parameters use days and dimensionless weighting. ``inflow`` is
    ``[batch, sequence]`` in mm/day. Returns outflow and routing storage with
    the same two-dimensional layout.
    """

    inflow = torch.clamp(inflow, min=0.0)
    batch_size, sequence_length = inflow.shape
    k = travel_time
    x = weighting
    denominator = 2.0 * k * (1.0 - x) + 1.0
    c1 = (1.0 - 2.0 * k * x) / denominator
    c2 = (1.0 + 2.0 * k * x) / denominator
    c3 = (2.0 * k * (1.0 - x) - 1.0) / denominator

    previous_inflow = inflow.new_zeros(batch_size)
    previous_outflow = inflow.new_zeros(batch_size)
    outflow_steps = []
    storage_steps = []
    for step in range(sequence_length):
        current_inflow = inflow[:, step]
        current_outflow = torch.clamp(
            c1 * current_inflow
            + c2 * previous_inflow
            + c3 * previous_outflow,
            min=0.0,
        )
        current_storage = k * (
            x * current_inflow + (1.0 - x) * current_outflow
        )
        outflow_steps.append(current_outflow)
        storage_steps.append(current_storage)
        previous_inflow = current_inflow
        previous_outflow = current_outflow
    return torch.stack(outflow_steps, dim=1), torch.stack(storage_steps, dim=1)
