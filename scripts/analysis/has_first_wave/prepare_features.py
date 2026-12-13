"""Freeze native attributes and the existing three-block, source-only 14D projection."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/analysis/basin_clustering')]
import analyze_basin_clustering as features
from hydrologic_features import compute_hydrologic_signatures, detect_events, summarize_events
from hydroautoscientist.memory.hydrologic_vector import HYDROLOGIC_VECTOR_COLUMNS


def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def climate(frame):
    """CAMELS climate definitions, recomputed on training dates with frozen PT.

    Annual sine regression is solved in its equivalent linear sin/cos basis,
    keeping the mean fixed as in naddor/camels clim/clim_indices.R. Dot product
    of the precipitation and unit temperature coefficients gives delta_p_star.
    """
    p=frame.prcp.to_numpy(float); t=(frame.tmax+frame.tmin).to_numpy(float)/2
    angle=2*np.pi*(frame.index.dayofyear.to_numpy()-1)/365.25
    basis=np.column_stack([np.sin(angle),np.cos(angle)])
    pcoef=np.linalg.lstsq(basis,p/p.mean()-1,rcond=None)[0]
    tcoef=np.linalg.lstsq(basis,t-t.mean(),rcond=None)[0]
    season=float(pcoef@tcoef/np.linalg.norm(tcoef)) if np.linalg.norm(tcoef)>1e-12 else None
    return {'aridity':float(frame.pet.mean()/p.mean()),'p_mean_mm_day':float(p.mean()),
            'pet_mean_mm_day':float(frame.pet.mean()),'frac_snow':float(p[t<=0].sum()/p.sum()),
            'high_prec_freq':float((p>=5*p.mean()).mean()*365.25),
            'low_prec_freq':float((p<1).mean()*365.25),'precip_seasonality':season}


def profile(data_root, basin, attributes):
    with xr.open_dataset(data_root/'training_data/timeseries/netcdf/camels'/f'{basin}.nc') as ds:
        frame=ds[['prcp','tmax','tmin','pet','streamflow']].sel(date=slice('1990-10-01','1997-09-30')).load().to_dataframe()
    flow=frame.rename(columns={'prcp':'precip_mm'}).reset_index()
    events=detect_events(flow,event_quantile=.95,extreme_quantile=.99,min_separation_days=5)
    row={'basin_id':basin,**attributes,**climate(frame),**compute_hydrologic_signatures(flow),
         **summarize_events(events,flow),**features.extra_timeseries_signatures(flow),
         **features.extra_event_signatures(events)}
    row['event_count_q95_per_year']=features.safe_ratio(row['event_count_q95'],len(frame)/365.25)
    return {k:None if isinstance(v,float) and not np.isfinite(v) else v for k,v in features.sanitize_record(row).items()}


def prepare(inputs, data_root, output):
    if output.exists():raise FileExistsError('Use a new feature directory')
    panel=json.loads((ROOT/'experiments/paper/configs/panel.json').read_text())
    data=json.loads((data_root/'data_manifest.json').read_text())
    if data['failures']:raise ValueError('Resolve native data eligibility before fitting features')
    basins=[r['basin_id'] for r in data['records']]; sources=panel['source_basins']
    tables=[]; provenance={}
    for kind in ['topo','soil','geol','vege']:
        path=inputs/f'camels_{kind}.txt'
        table=pd.read_csv(path,sep=';',dtype={'gauge_id':str}).set_index('gauge_id')
        table.index='camels_'+table.index
        tables.append(table.loc[basins]);provenance[path.name]=digest(path)
    raw=pd.concat(tables,axis=1)
    categorical=['geol_1st_class','geol_2nd_class','dom_land_cover']
    encoded=raw.drop(columns=categorical).apply(pd.to_numeric,errors='raise')
    encoded=encoded.mask(encoded<=-900)
    medians={};missing_counts={}
    # Fitting only sources makes targets and all K levels use the same encoding.
    for col in list(encoded):
        med=float(encoded.loc[sources,col].median())
        if not np.isfinite(med):raise ValueError('No source median for '+col)
        missing=encoded[col].isna();missing_counts[col]=int(missing.sum());medians[col]=med
        if missing.any():encoded[col+'_missing']=missing.astype(float)
        encoded[col]=encoded[col].fillna(med)
    vocab={}
    for col in categorical:
        vocab[col]=sorted(raw.loc[sources,col].dropna().astype(str).unique().tolist())
        values=raw[col].fillna('__unknown__').astype(str)
        for category in vocab[col]:encoded[col+'__'+category]=values.eq(category).astype(float)
        encoded[col+'__unknown']=~values.isin(vocab[col])
    encoded=encoded.astype(float)
    # Native static categories replace unavailable HydroATLAS-only fields. Keep
    # the original 3/5/6 blocks and identical fit/transform machinery.
    physiography=[c for c in encoded if c not in {'gauge_lat','gauge_lon','area_geospa_fabric'}]
    profiles=[profile(data_root,b,encoded.loc[b].to_dict()) for b in basins]
    frame=features.add_derived_features(pd.DataFrame(profiles)).set_index('basin_id',drop=False)
    donors=frame.loc[sources].reset_index(drop=True)
    blocks=[features.fit_feature_block(donors,name,columns,fixed_components=count) for name,columns,count in [
        ('climate',features.CLIMATE_FEATURES,3),('physiography',physiography,5),('response',features.RESPONSE_FEATURES,6)]]
    transforms=[b.fitted_transform for b in blocks]
    values=np.concatenate([features.transform_feature_block(frame,t) for t in transforms],axis=1)
    columns=[c for b in blocks for c in b.component_names]
    assert columns==list(HYDROLOGIC_VECTOR_COLUMNS)
    source_roundtrip=np.concatenate([features.transform_feature_block(donors,t) for t in transforms],axis=1)
    if not np.allclose(source_roundtrip,np.concatenate([b.embedding for b in blocks],axis=1),atol=1e-10):
        raise ValueError('Frozen projection does not reproduce source coordinates')
    if not np.isfinite(values).all():raise ValueError('Non-finite 14D coordinates')
    save(output/'projection.json',{'schema':'has_native_source_only_projection_v1','source_basins':sources,
        'fixed_dimensions':[3,5,6],'blocks':transforms,'metadata':{b.name:b.metadata for b in blocks},
        'fit_period':['1990-10-01','1997-09-30'],'fit_population':'100_sources_only_all_K_share_one_transform',
        'physical_fields':physiography,'raw_attribute_files':provenance,
        'climate_definition':'CAMELS clim_indices.R; PT instead of calibrated PET; equivalent linear harmonic regression'})
    save(output/'profiles.json',{'rows':profiles,'training_period_only':True})
    save(output/'representations.json',{'rows':[{'basin_id':b,'continuous_embedding':dict(zip(columns,v.tolist())),
        'source':{'projection_sha256':digest(output/'projection.json'),'record_start':'1990-10-01','record_end':'1997-09-30'}} for b,v in zip(basins,values)]})
    attr_dir=data_root/'training_data/attributes/camels';attr_dir.mkdir(parents=True,exist_ok=True)
    target=attr_dir/'attributes_native_camels.csv'
    if target.exists():raise FileExistsError('Preserve frozen attributes')
    encoded.index.name='gauge_id';encoded.to_csv(target)
    save(output/'attribute_encoding.json',{'source_files':provenance,'fit_basins':sources,'source_medians':medians,
        'missing_counts':missing_counts,'categorical_vocabulary':vocab,'unknown_category':'separate_indicator',
        'negative_sentinel':'values <= -900 treated as missing; legitimate negative geologic permeability preserved',
        'columns':list(encoded),'file':str(target.relative_to(data_root)),'sha256':digest(target)})
    report={'status':'prepared','basins':len(basins),'source_fit_count':100,'dimensions':14,
            'source_roundtrip_passed':True,'independent_test_Q_read':False,'training_runs':0,
            'projection_sha256':digest(output/'projection.json'),'native_attribute_columns':len(encoded.columns)}
    save(output/'feature_manifest.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();print(json.dumps(prepare(args.inputs,args.data,args.output)))
