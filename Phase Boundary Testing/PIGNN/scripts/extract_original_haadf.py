"""Producer-environment extraction from local original HAADF simulations.

Noise is applied after the notebook's interpolation/probe filtering, before
atom fitting. Peak counts are a controlled intensity-noise diagnostic, not dose.
Output records failures; each run requires a new output directory.
"""
import argparse,json,time,hashlib,sys,os
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parents[1]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def run(a):
    sys.path.insert(0,str(a.producer))
    import abtem
    from numcodecs import get_codec
    from vpcffit.vpcffit import create_vpcfs_images
    import importlib.metadata as metadata
    library=HERE.parents[1]/'Unused Data/data/saved_vpcfs/HfO_vPCFs_from_simulation_maxIndex1.json'
    all_labels=sorted(json.loads(library.read_text()));labels=all_labels[a.shard_index::a.shards]
    if a.labels:labels=[s for s in labels if s in a.labels]
    if a.limit: labels=labels[:a.limit]
    a.output.mkdir(parents=True,exist_ok=False)
    manifest=dict(producer=str(a.producer),library_sha256=sha(library),labels=labels,
        counts=a.counts,seeds=a.seeds,producer_source_sha256=sha(a.producer/'vpcffit/vpcffit.py'),
        numpy=np.__version__,packages={p:metadata.version(p) for p in ['atomap','abtem','hyperspy','numba','SingleOrigin']},
        image_sampling_angstrom=.1,vpcf_sampling_angstrom=.02,image_gaussian_filter=.5,
        extraction=dict(fit_atom_gaussian=True,method='gauss',blur_vpcf=3,separation=8),
        loader='single-chunk Zarr v2 decode via numcodecs into abtem.Images; avoids Zarr v3 async socket initialization',
        noise_domain='post_interpolation_and_probe_filtered_HAADF_before_atom_detection',
        counts_definition='expected count at clean processed-image maximum; not calibrated dose')
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    for label in labels:
        idx=all_labels.index(label)
        print('Loading',label,flush=True)
        start=time.time();src=a.producer/'simulations'/f'{label}_HAADF.zarr'
        hashes={str(p.relative_to(src)):sha(p) for p in src.rglob('*') if p.is_file()}
        za=json.loads((src/'array0/.zarray').read_text());attrs=json.loads((src/'.zattrs').read_text())
        if za['shape']!=za['chunks'] or za.get('filters') or za['order']!='C':
            raise ValueError('Loader requires one unfiltered C-order chunk')
        raw=get_codec(za['compressor']).decode((src/'array0/0.0').read_bytes())
        array=np.frombuffer(raw,dtype=za['dtype']).reshape(za['shape']).copy()
        image=abtem.Images(array,**attrs['kwargs0']).interpolate(sampling=.1).gaussian_filter(.5).array
        if hasattr(image,'compute'):image=image.compute(scheduler='synchronous')
        print('Loaded',label,flush=True)
        image=np.asarray(image,dtype=float)
        if not np.isfinite(image).all() or image.min() < -1e-10:raise ValueError('Invalid clean intensity')
        image=np.maximum(image,0)
        np.save(a.output/f'{label}_clean_image.npy',image)
        conditions=[('clean',0,-1)]+[('poisson',d,s) for d in a.counts for s in a.seeds]
        for stage,d,seed in conditions:
            record=dict(label=label,stage=stage,counts=d,seed=seed,source_hashes=hashes)
            path=a.output/f'{label}_{stage}_{d}_{seed}.json'
            try:
                if stage=='clean':raster=image
                else:
                    rng=np.random.default_rng(np.random.SeedSequence([seed,d,idx]))
                    raster=rng.poisson(image/image.max()*d)*image.max()/d
                result=create_vpcfs_images((raster,.1),vpcf_pixel_size=.02,fit_atom_gaussian=True,method='gauss')
                peaks=np.asarray(result[1]);record.update(status='ok',peaks=peaks.tolist(),atoms=len(result[2].atom_positions),vpcf_origin=np.asarray(result[0][1]).tolist())
            except Exception as e:record.update(status='failed',error=repr(e))
            path.write_text(json.dumps(record,indent=2))
            print(label,stage,d,seed,record['status'],round(time.time()-start,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--producer',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--counts',type=int,nargs='*',default=[10,30,100,300,1000]);p.add_argument('--seeds',type=int,nargs='*',default=[101,202,303,404,505]);p.add_argument('--limit',type=int,default=0)
    p.add_argument('--shards',type=int,default=1);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--labels',nargs='*')
    run(p.parse_args())
