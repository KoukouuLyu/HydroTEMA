"""Centralised input feature aliases for cross-dataset compatibility.

Every conceptual model branch and coupling renderer resolves dynamic
forcing variables through the functions in this module.  When a new
dataset is added, only this file needs updating — no branch.py or
renderer.py changes are required.
"""

from typing import Any, Dict, Iterable, List, Optional, Sequence


# Bump this identifier whenever a dataset-native forcing is reinterpreted or
# converted before it enters a physical branch.  Controlled intervention
# evidence records it alongside the generated model so a later audit never
# silently pools results produced under incompatible input units.
PHYSICAL_INPUT_SEMANTICS_VERSION = "caravan_dewpoint_to_vapor_pressure_magnus_v1"
CANONICAL_DYNAMIC_FEATURES = (
    "prcp(mm/day)",
    "srad(W/m2)",
    "srad_max(W/m2)",
    "srad_min(W/m2)",
    "tmax(C)",
    "tmin(C)",
    "tmean(C)",
    "vp(Pa)",
    "pet(mm/day)",
    "pet_era5(mm/day)",
    "swe(mm)",
    "wind_u_mean(m/s)",
    "wind_v_mean(m/s)",
    "upstream_inflow(mm/day)",
    "generated_runoff(mm/day)",
    "infiltration(mm/day)",
    "transmission_loss(mm/day)",
)


def physical_input_semantics_contract() -> Dict[str, Any]:
    """Return the serialisable physical-input interpretation contract.

    This is deliberately narrower than the ordinary feature-alias map: it
    records only unit transformations that change the meaning of a forcing in
    a physical formula.  NeuralHydrology's normal feature standardisation is
    not an intervention and is therefore not part of this contract.
    """

    return {
        "version": PHYSICAL_INPUT_SEMANTICS_VERSION,
        "conversions": {
            "caravan:dewpoint_temperature_2m_mean->vp(Pa)": (
                "magnus_dewpoint_vapor_pressure"
            ),
        },
    }


def canonical_dynamic_input_name(value: Any) -> str:
    """Return a dataset-independent semantic identity for one forcing.

    Controlled evidence stores input *meaning*, not a dataset-specific column
    spelling.  This lets a task configuration that says ``vp(Pa)`` match a
    generated Caravan config that contains
    ``dewpoint_temperature_2m_mean`` while retaining the strict distinction
    between, for example, PET and temperature inputs.
    """

    text = str(value or "").strip()
    normalized = text.lower()
    if not normalized:
        return ""
    for standard_name in CANONICAL_DYNAMIC_FEATURES:
        aliases = {
            str(alias).strip().lower()
            for alias in _all_aliases(standard_name)
        }
        aliases.add(standard_name.lower())
        if normalized in aliases:
            return standard_name
    return normalized


def canonical_dynamic_input_sequence(values: Sequence[Any] | None) -> List[str]:
    """Canonicalise an ordered primary neural-input contract."""

    return [
        canonical
        for canonical in (canonical_dynamic_input_name(value) for value in values or ())
        if canonical
    ]

# ---------------------------------------------------------------------------
# Per-dataset alias maps.  "camels_us" is treated as the canonical baseline
# and is searched first.  Other datasets are searched in definition order
# and their keys only need to list the dataset-specific aliases (not the
# CAMELS-standard names, which are inherited from the baseline).
# ---------------------------------------------------------------------------

DATASET_FEATURE_ALIASES: Dict[str, Dict[str, List[str]]] = {
    # ---- CAMELS-US (Daymet/Maurer/NLDAS) baseline ----
    "camels_us": {
        "prcp(mm/day)": ["prcp(mm/day)", "prcp", "precipitation"],
        "tmax(C)":      ["tmax(C)", "tmax"],
        "tmin(C)":      ["tmin(C)", "tmin"],
        "srad(W/m2)":   ["srad(W/m2)", "srad"],
        "vp(Pa)":       ["vp(Pa)", "vp"],
        "pet(mm/day)":  ["pet(mm/day)", "pet", "potential_evapotranspiration"],
        "upstream_inflow(mm/day)": ["upstream_inflow(mm/day)", "upstream_inflow", "channel_inflow"],
        "generated_runoff(mm/day)": ["generated_runoff(mm/day)", "generated_runoff", "runoff_input"],
        "infiltration(mm/day)": ["infiltration(mm/day)", "infiltration"],
        "transmission_loss(mm/day)": ["transmission_loss(mm/day)", "transmission_loss"],
    },

    # ---- Caravan (ERA5-Land NetCDF) ----
    "caravan": {
        "prcp(mm/day)": ["total_precipitation_sum"],
        "tmax(C)":      ["temperature_2m_max"],
        "tmin(C)":      ["temperature_2m_min"],
        "tmean(C)":     ["temperature_2m_mean"],
        "srad(W/m2)":   ["surface_net_solar_radiation_mean"],
        "srad_max(W/m2)":  ["surface_net_solar_radiation_max"],
        "srad_min(W/m2)":  ["surface_net_solar_radiation_min"],
        "pet(mm/day)":  [
            "potential_evaporation_sum_FAO_PENMAN_MONTEITH",
            "potential_evaporation_sum_ERA5_LAND",
        ],
        "pet_era5(mm/day)": ["potential_evaporation_sum_ERA5_LAND"],
        # Caravan provides dewpoint temperature rather than vapor pressure.
        # ``resolve_feature(..., "vp(Pa)")`` converts this source to Pa at
        # read time, so existing mechanism equations retain their documented
        # physical unit without requiring a NeuralHydrology source change.
        # DatasetCapabilityStore reports this source as ``dewpoint_mean(C)``
        # after canonicalisation, whereas an NH config must use the native
        # NetCDF name.  Keep both spellings here so a requested ``vp(Pa)`` is
        # recognised as available without turning the physical-only copy into
        # an accidental neural-input change.
        "vp(Pa)":       [
            "dewpoint_temperature_2m_mean",
            "dewpoint_mean(C)",
            "dewpoint_mean",
        ],
        "swe(mm)":      ["snow_depth_water_equivalent_mean"],
        "wind_u_mean(m/s)": ["u_component_of_wind_10m_mean"],
        "wind_v_mean(m/s)": ["v_component_of_wind_10m_mean"],
    },
}

# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------


def resolve_feature(
    dynamic_data: Dict[str, Any],
    standard_name: str,
    *,
    reference: Optional[Any] = None,
) -> Any:
    """Return the tensor for *standard_name* from *dynamic_data*.

    Searches through ``DATASET_FEATURE_ALIASES``, trying CAMELS-US
    aliases first, then other datasets in definition order.  This
    allows a single branch implementation to work across multiple
    datasets without hard-coding dataset-specific column names.

    Parameters
    ----------
    dynamic_data: dict
        The ``data["x_d"]`` dict from an NH model forward pass.
    standard_name: str
        The CAMELS-standard feature name (e.g. ``"prcp(mm/day)"``).
    reference: Tensor or None
        If provided and the feature is not found, a zero-filled tensor
        with the same shape/dtype/device as *reference* is returned
        instead of raising ``KeyError``.

    Returns
    -------
    Tensor
        The matching feature tensor.

    Raises
    ------
    KeyError
        If the feature is not found and no *reference* is given.
    """
    # 0. Physical-value duplicates first. NH's duplicate_features mechanism
    # copies the raw (un-normalized) column to ``{feature}_copy1`` for
    # conceptual branches and physics constraints.  Prefer those because the
    # original columns are standardized by NH and would break physical
    # formulas that assume mm/day, degC, W/m2, etc.
    for alias in _all_aliases(standard_name):
        if f"{alias}_copy1" in dynamic_data:
            return _coerce_feature_units(
                standard_name,
                alias,
                dynamic_data[f"{alias}_copy1"],
            )

    # 1. CAMELS-US baseline (fast path)
    for alias in _aliases_for("camels_us", standard_name):
        if alias in dynamic_data:
            return _coerce_feature_units(standard_name, alias, dynamic_data[alias])

    # 2. All other datasets in definition order
    for dataset_key in DATASET_FEATURE_ALIASES:
        if dataset_key == "camels_us":
            continue
        for alias in _aliases_for(dataset_key, standard_name):
            if alias in dynamic_data:
                return _coerce_feature_units(standard_name, alias, dynamic_data[alias])

    # 3. Not found
    if reference is not None:
        import torch
        return torch.zeros_like(reference)

    all_tried = _aliases_for("camels_us", standard_name)
    for dataset_key in DATASET_FEATURE_ALIASES:
        if dataset_key == "camels_us":
            continue
        all_tried = all_tried + _aliases_for(dataset_key, standard_name)
    raise KeyError(
        f"Missing required dynamic input. Tried: {all_tried}"
    )


def _coerce_feature_units(standard_name: str, source_name: str, value: Any) -> Any:
    """Convert dataset-native source units to a branch's declared unit.

    Caravan's ``dewpoint_temperature_2m_mean`` is a dewpoint temperature in
    degrees Celsius, whereas the common CAMELS input ``vp(Pa)`` represents
    vapor pressure.  Treating the former as Pa silently corrupts the ET proxy
    in HBV/GR4J/XAJ and water-balance formulas.  The Magnus relation produces
    the corresponding saturation vapor pressure at the dewpoint, which is the
    ambient vapor pressure by definition.  Direct CAMELS ``vp(Pa)`` values are
    returned unchanged.
    """

    if str(standard_name).strip().lower() != "vp(pa)":
        return value
    if str(source_name).strip().lower() not in {
        "dewpoint_temperature_2m_mean",
        "dewpoint_mean(c)",
        "dewpoint_mean",
    }:
        return value

    import torch

    # Valid terrestrial dewpoints are far inside this range.  Clamping keeps
    # malformed/missing extreme values from overflowing the exponential while
    # preserving all realistic observations.
    dewpoint_c = torch.clamp(value, min=-100.0, max=80.0)
    exponent = 17.67 * dewpoint_c / (dewpoint_c + 243.5)
    return 611.2 * torch.exp(torch.clamp(exponent, min=-20.0, max=20.0))


def _all_aliases(standard_name: str) -> List[str]:
    """Return every registered alias for a standard feature name."""
    aliases: List[str] = []
    for dataset_key in DATASET_FEATURE_ALIASES:
        aliases.extend(_aliases_for(dataset_key, standard_name))
    return aliases


def resolve_pet(
    dynamic_data: Dict[str, Any],
    *,
    reference: Optional[Any] = None,
) -> Any:
    """Resolve PET with fallback to Hargreaves-style proxy from meteorology.

    Tries ``pet(mm/day)`` via :func:`resolve_feature`.  If not found,
    computes a simple proxy from tmax/tmin/srad/vp.
    """
    import os

    require_precomputed = os.environ.get("HAS_REQUIRE_PRECOMPUTED_PET") == "1"
    try:
        pet = resolve_feature(dynamic_data, "pet(mm/day)")
        if require_precomputed:
            import torch

            if not torch.isfinite(torch.as_tensor(pet)).all():
                raise ValueError("Precomputed PET contains non-finite values; substitution is forbidden")
        return pet
    except KeyError:
        if require_precomputed:
            raise ValueError("This study requires frozen precomputed PET; formula fallback is forbidden") from None

    import torch

    tmax = resolve_feature(dynamic_data, "tmax(C)", reference=None)
    tmin = resolve_feature(dynamic_data, "tmin(C)", reference=None)
    srad = resolve_feature(dynamic_data, "srad(W/m2)", reference=None)
    vp = resolve_feature(dynamic_data, "vp(Pa)", reference=torch.zeros_like(reference))

    temp_mean = 0.5 * (tmax + tmin)
    temp_range = torch.clamp(tmax - tmin, min=0.0)
    radiation = torch.clamp(srad, min=0.0) * 0.0864
    vapor_correction = 1.0 / (1.0 + torch.clamp(vp, min=0.0) * 1e-5)
    pet = 0.0023 * radiation * torch.clamp(temp_mean + 17.8, min=0.0) * torch.sqrt(
        temp_range + 1e-6
    )
    return torch.clamp(pet * vapor_correction, min=0.0)


def list_available_datasets() -> List[str]:
    """Return the keys of all registered dataset alias maps."""
    return list(DATASET_FEATURE_ALIASES.keys())


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _aliases_for(dataset_key: str, standard_name: str) -> List[str]:
    """Return the alias list for *standard_name* under *dataset_key*."""
    dataset_aliases = DATASET_FEATURE_ALIASES.get(dataset_key, {})
    return dataset_aliases.get(standard_name, [])
