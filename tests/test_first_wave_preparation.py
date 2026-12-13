"""Scientific boundaries of first-wave preparation, without training or APIs."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('first_wave_native_data', ROOT/'scripts/analysis/has_first_wave/prepare_data.py')
data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(data)


def forcing(dates):
    return pd.DataFrame({'prcp(mm/day)': 3., 'tmax(C)': 20., 'tmin(C)': 10.,
                         'srad(W/m2)': 200., 'vp(Pa)': 1200., 'dayl(s)': 43200.}, index=dates)


def test_pet_uses_daylength_and_rejects_missing_inputs():
    frame = forcing(pd.date_range('1991-06-01', periods=3))
    output = data.derive(frame, 40., 200.)
    assert np.allclose(output.srad, 100.)
    assert np.isfinite(output.pet).all() and (output.pet > 0).all()
    # Same daily shortwave energy represented by two valid daylight means.
    alternate = frame.copy(); alternate['srad(W/m2)'] = 400; alternate['dayl(s)'] = 21600
    assert np.allclose(output.pet, data.derive(alternate, 40., 200.).pet)
    frame.loc[frame.index[0], 'vp(Pa)'] = np.nan
    with pytest.raises(ValueError, match='no PET fallback'):
        data.derive(frame, 40., 200.)


def test_frozen_pet_guard_prevents_fallback_and_invalid_values(monkeypatch):
    from hydroautoscientist.experimentation.feature_aliases import resolve_pet
    monkeypatch.setenv('HAS_REQUIRE_PRECOMPUTED_PET','1')
    with pytest.raises(ValueError, match='fallback is forbidden'):
        resolve_pet({})
    with pytest.raises(ValueError, match='non-finite'):
        resolve_pet({'pet': torch.tensor([float('nan')])})
    supplied = torch.tensor([1.,2.])
    assert resolve_pet({'pet': supplied}) is supplied


def test_approved_raw_anomalies_preserved_without_dewpoint_conversion():
    frame=forcing(pd.date_range('1996-02-01', periods=2))
    frame['tmin(C)']=[8.,-43.14]; frame['tmax(C)']=[7.,-30.86]
    frame['vp(Pa)']=[1000.,0.]
    output=data.derive(frame,40.,200.)
    assert list(output.tmax)==[7.,-30.86] and list(output.tmin)==[8.,-43.14]
    assert output.vp.iloc[1]==0 and np.isfinite(output.pet).all()
    frame.loc[frame.index[0],'vp(Pa)']=-1
    with pytest.raises(ValueError,match='Invalid meteorological'):
        data.derive(frame,40.,200.)


def test_standardization_excludes_pretraining_and_validation():
    dates = pd.to_datetime(['1990-09-30','1990-10-01','1990-10-02','1997-10-01'])
    frame = pd.DataFrame({k: [10000., 1., 3., 20000.] for k in data.INPUTS+['streamflow']}, index=dates)
    stats = data.training_statistics(frame)
    assert all(v['mean'] == 2 and v['standard_deviation'] == 1 and v['valid_count'] == 2 for v in stats['variables'].values())


def test_native_view_units_masks_and_no_test_discharge(tmp_path):
    gauge = '01000000'
    raw = tmp_path/'raw'
    fp = raw/f'basin_mean_forcing/daymet/01/{gauge}_lump_cida_forcing_leap.txt'
    qp = raw/f'usgs_streamflow/01/{gauge}_streamflow_qc.txt'
    fp.parent.mkdir(parents=True); qp.parent.mkdir(parents=True)
    dates = pd.date_range('1989-10-01','1999-10-02')
    frame = forcing(dates)
    frame.insert(0, 'Hr', 12); frame.insert(0, 'Day', dates.day); frame.insert(0, 'Mnth', dates.month); frame.insert(0, 'Year', dates.year)
    with fp.open('w') as stream:
        stream.write('40\n200\n1000000\n')
        frame.to_csv(stream, sep=' ', index=False)
    with qp.open('w') as stream:
        for i, date in enumerate(dates):
            # Parsing independent-test Q would fail: verify the reader does not do it.
            q = 'TEST_VALUE_MUST_NOT_BE_PARSED' if date >= pd.Timestamp('1999-10-01') else str(1+i%7)
            if date == pd.Timestamp('1991-01-01'):
                q = '-999'
            stream.write(f'{gauge} {date.year} {date.month} {date.day} {q} A\n')
    output = tmp_path/'prepared'
    record = data.prepare_basin(raw, 'camels_'+gauge, output)
    with xr.open_dataset(output/record['file']) as ds:
        assert str(ds.date.values[-1])[:10] == '1999-09-30'
        assert ds.sel(date='1991-01-01').valid_observed_runoff.item() == 0
        assert ds.sel(date='1990-09-30').streamflow.isnull()
        assert ds.pet.attrs['units'] == 'mm/day' and ds.attrs['pet_alpha'] == 1.26
        assert np.isfinite(ds.pet).all()
        assert np.allclose(ds.srad, 100.)
    with pytest.raises(FileExistsError):
        data.prepare_basin(raw, 'camels_'+gauge, output)


def test_old_behavior_keeps_optional_pet_proxy(monkeypatch):
    from hydroautoscientist.experimentation.feature_aliases import resolve_pet
    monkeypatch.delenv('HAS_REQUIRE_PRECOMPUTED_PET', raising=False)
    inputs = {name: torch.ones(2)*value for name,value in [('tmax',20),('tmin',10),('srad',100),('vp',1200)]}
    assert torch.isfinite(resolve_pet(inputs, reference=inputs['tmax'])).all()


def test_netcdf_aliases_preserve_process_module_availability():
    from hydroautoscientist.experimentation.module_library import ModuleRegistry
    registry = ModuleRegistry()
    module = registry.get_module('cm.gr4j_production.reference')
    short = registry.module_data_support(module, dynamic_inputs=['prcp','pet'], static_attributes=[])
    canonical = registry.module_data_support(module, dynamic_inputs=['prcp(mm/day)','pet(mm/day)'], static_attributes=[])
    assert short == canonical and not short['issues']
    missing = registry.module_data_support(module, dynamic_inputs=['prcp'], static_attributes=[])
    assert any('pet' in issue for issue in missing['issues'])
