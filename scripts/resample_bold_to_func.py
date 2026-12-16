#!/usr/bin/env python3
"""
resample_bold_to_func.py — Post-hoc native-space (func) BOLD resampling

Produces HMC + SDC-corrected BOLD timeseries in each run's original
acquisition grid, without spatial normalization. Replicates what
fMRIPrep's ``--output-spaces func`` does, using the cached transforms
from an existing fMRIPrep run.

STC is intentionally skipped — per-voxel HRF fitting in GLMsingle
absorbs slice-timing delays, and the interpolation artifacts from STC
may reduce tSNR for single-trial estimation.

Must run inside the fMRIPrep Singularity container (needs sdcflows,
nitransforms, fmriprep.interfaces.resampling).

Usage (via container):
    singularity exec -B /gpfs:/gpfs fmriprep.simg python3 \\
        resample_bold_to_func.py \\
        --subject sub-03 --session ses-04 \\
        --bids-dir /path/to/mmmdata \\
        [--fmriprep-dir derivatives/fmriprep_nordic] \\
        [--nordic-dir derivatives/nordic/bids_input] \\
        [--dry-run]

Trees from fMRIPrep 26 on are fitted on gradient-unwarped images, so raw BOLD
resampled with their transforms must get the gradient-nonlinearity warp too.
For those, pass ``--gnc-map`` (the map duckbrain wrote for the fMRIPrep run) and
run in that fMRIPrep with duckbrain's patch bound over it, as the sbatch does;
without the map the script refuses the tree.
"""

import argparse
import json
import glob
import os
import sys
import tempfile
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / 'src' / 'python'
if str(_SRC) not in sys.path:  # idempotent: tests import this module
    sys.path.insert(0, str(_SRC))

from neuroimaging import fmriprep_names  # noqa: E402


def find_fmap_files(fmriprep_fmap_dir, fmap_id):
    """The fieldmap's coefficient file and EPI reference. Raises unless there is exactly one of each."""
    found = []
    for desc in ('coeff', 'epi'):
        pattern = f'*fmapid-{fmap_id}_desc-{desc}_fieldmap.nii.gz'
        hits = sorted(glob.glob(os.path.join(fmriprep_fmap_dir, pattern)))
        if len(hits) != 1:
            raise FileNotFoundError(f'expected one {pattern} in {fmriprep_fmap_dir}, found {len(hits)}')
        found.append(hits[0])
    return tuple(found)


def load_gnc_map(path, sub, ses, prefixes):
    """The gradient-warp entries of these runs, from the JSON that the patched fMRIPrep was given.

    Keyed on the BOLD path in fMRIPrep's input dataset, each entry names the
    series before unwarping (``source``) and the ``warp`` and ``jacobian`` that
    duckbrain (``core/gnc_job.py``) wrote. A run without an entry, or an entry
    without its files, is an error: no run may lose the warp silently.
    """
    with open(path) as f:
        entries = json.load(f)
    out = {}
    for prefix in prefixes:
        key = f'{sub}/{ses}/func/{prefix}_bold.nii.gz'
        if key not in entries:
            raise KeyError(f'{path} has no entry for {key}')
        out[prefix] = {k: entries[key][k] for k in ('source', 'warp', 'jacobian')}
        for p in out[prefix].values():
            if not os.path.isfile(p):
                raise FileNotFoundError(p)
    return out


def resample_with_gradient_warp(gnc, boldref, hmc, coeffs, fmap_xfm, meta, cwd):
    """Motion, distortion and gradient warp in one interpolation, as the patched fMRIPrep 26 does it.

    Needs the fMRIPrep container with duckbrain's ``patches/fmriprep/<version>``
    bound over it (scripts/gnc_patch_binds.sh).
    """
    from fmriprep.interfaces import resampling as fr

    if 'gnc_warp' not in fr.ResampleSeries().inputs.copyable_trait_names():
        raise RuntimeError('this fMRIPrep cannot apply the gradient warp: bind duckbrain\'s '
                           'patches/fmriprep/<version> over it (scripts/gnc_patch_binds.sh)')
    # run -> fieldmap is inverted to bring the fieldmap to the run (fMRIPrep: init_bold_native_wf)
    field = dict(in_coeffs=[coeffs], target_ref_file=boldref, transforms=[fmap_xfm], inverse=[True])
    fieldmap = fr.ReconstructFieldmap(**field).run(cwd=cwd).outputs.out_file
    gradient = fr.ReconstructGradient(epi2fmap_xfm=fmap_xfm, **field).run(cwd=cwd).outputs.out_file
    return fr.ResampleSeries(
        in_file=gnc['source'], ref_file=boldref, transforms=[hmc], fieldmap=fieldmap,
        fieldmap_gradient=gradient, pe_dir=meta['PhaseEncodingDirection'], ro_time=meta['TotalReadoutTime'],
        gnc_warp=gnc['warp'], gnc_jacobian=gnc['jacobian'],
        num_threads=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)),
    ).run(cwd=cwd).outputs.out_file


def resample_without_gradient_warp(bold_file, boldref_file, hmc_file, coeff_file, epi_ref_file,
                                   b0_xfm_file, meta, run_workdir):
    """Motion and distortion in one interpolation, with the interfaces of fMRIPrep 24.1 - 25.2."""
    from fmriprep.interfaces.resampling import ResampleSeries, ReconstructFieldmap

    # Reconstruct fieldmap in boldref space
    recon = ReconstructFieldmap()
    recon.inputs.in_coeffs = [coeff_file]
    recon.inputs.fmap_ref_file = epi_ref_file
    recon.inputs.target_ref_file = boldref_file
    recon.inputs.transforms = [b0_xfm_file]
    recon.inputs.inverse = [True]  # as fMRIPrep: the field is brought from the fieldmap to the run
    fmap_file = recon.run(cwd=run_workdir).outputs.out_file

    # Resample: HMC + SDC in one interpolation step, no STC
    rs = ResampleSeries()
    rs.inputs.in_file = bold_file
    rs.inputs.ref_file = boldref_file
    rs.inputs.transforms = [hmc_file]
    rs.inputs.fieldmap = fmap_file
    rs.inputs.pe_dir = meta['PhaseEncodingDirection']
    rs.inputs.ro_time = meta['TotalReadoutTime']
    rs.inputs.jacobian = True
    return rs.run(cwd=run_workdir).outputs.out_file


def resample_run(prefix, nordic_func_dir, fmriprep_func_dir, fmriprep_fmap_dir,
                 output_dir, workdir, gnc=None):
    """Resample a single BOLD run to native (func) space.

    ``gnc`` is the run's entry of :func:`load_gnc_map`, for trees that need it.
    """
    bold_file = os.path.join(nordic_func_dir, f'{prefix}_bold.nii.gz')
    bold_json = os.path.join(nordic_func_dir, f'{prefix}_bold.json')
    boldref_file = str(fmriprep_names.find(fmriprep_func_dir, prefix, 'hmc_boldref'))
    hmc_file = str(fmriprep_names.find(fmriprep_func_dir, prefix, 'hmc_xfm'))

    for f in [bold_file, bold_json]:
        if not os.path.exists(f):
            raise FileNotFoundError(f)

    with open(bold_json) as f:
        meta = json.load(f)

    b0_xfm_file, fmap_id = fmriprep_names.fieldmap_xfm(fmriprep_func_dir, prefix)
    b0_xfm_file = str(b0_xfm_file)
    coeff_file, epi_ref_file = find_fmap_files(fmriprep_fmap_dir, fmap_id)

    run_workdir = os.path.join(workdir, prefix)
    os.makedirs(run_workdir, exist_ok=True)

    if gnc:
        result_file = resample_with_gradient_warp(
            gnc, str(fmriprep_names.find(fmriprep_func_dir, prefix, 'boldref')), hmc_file,
            coeff_file, b0_xfm_file, meta, run_workdir)
    else:
        result_file = resample_without_gradient_warp(
            bold_file, boldref_file, hmc_file, coeff_file, epi_ref_file, b0_xfm_file, meta, run_workdir)

    import shutil
    out_bold = os.path.join(output_dir, f'{prefix}_desc-preproc_bold.nii.gz')
    shutil.move(result_file, out_bold)

    out_json = os.path.join(output_dir, f'{prefix}_desc-preproc_bold.json')
    sidecar = {
        'SkullStripped': False,
        'SliceTimingCorrected': False,
        'RepetitionTime': meta['RepetitionTime'],
        'TaskName': meta.get('TaskName', ''),
        'Sources': [f'bids:raw:{prefix}_bold.nii.gz'],
        'Description': 'HMC + SDC corrected BOLD in native acquisition grid (no STC, no spatial normalization). Post-hoc resampled using cached fMRIPrep transforms.',
    }
    if gnc:
        sidecar['Description'] += ' Gradient-nonlinearity warp applied in the same interpolation.'
    if 'StartTime' in meta:
        sidecar['StartTime'] = meta['StartTime']
    with open(out_json, 'w') as f:
        json.dump(sidecar, f, indent=2)
        f.write('\n')

    return out_bold


def main():
    parser = argparse.ArgumentParser(
        description='Post-hoc native-space BOLD resampling using cached fMRIPrep transforms',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--subject', required=True, help='Subject ID (e.g., sub-03)')
    parser.add_argument('--session', required=True, help='Session ID (e.g., ses-04)')
    parser.add_argument('--bids-dir', required=True, help='BIDS dataset root')
    parser.add_argument('--fmriprep-dir', default='derivatives/fmriprep_nordic',
                        help='fMRIPrep output dir relative to bids-dir (default: derivatives/fmriprep_nordic)')
    parser.add_argument('--nordic-dir', default='derivatives/nordic/bids_input',
                        help='NORDIC BIDS input dir relative to bids-dir (default: derivatives/nordic/bids_input)')
    parser.add_argument('--gnc-map', default=None,
                        help='gradient-warp map that duckbrain wrote for the fMRIPrep run (*_gncmap.json); required for '
                             'trees from fMRIPrep 26 on, refused for older ones')
    parser.add_argument('--work-dir', default=None,
                        help='Working directory for intermediates (default: tempdir, cleaned on exit)')
    parser.add_argument('--dry-run', action='store_true',
                        help='List runs that would be processed without running')
    parser.add_argument('--skip-existing', action='store_true', default=True,
                        help='Skip runs that already have func-space output (default: True)')
    parser.add_argument('--no-skip-existing', action='store_false', dest='skip_existing',
                        help='Reprocess runs even if output exists')
    args = parser.parse_args()

    bids_dir = Path(args.bids_dir)
    sub = args.subject if args.subject.startswith('sub-') else f'sub-{args.subject}'
    ses = args.session if args.session.startswith('ses-') else f'ses-{args.session}'

    fmriprep_base = bids_dir / args.fmriprep_dir / sub / ses
    fmriprep_func = fmriprep_base / 'func'
    fmriprep_fmap = fmriprep_base / 'fmap'
    nordic_func = bids_dir / args.nordic_dir / sub / ses / 'func'
    output_dir = fmriprep_func

    for d in [fmriprep_func, fmriprep_fmap, nordic_func]:
        if not d.exists():
            print(f'ERROR: directory not found: {d}')
            sys.exit(1)

    tree = bids_dir / args.fmriprep_dir
    try:
        if not args.gnc_map:
            fmriprep_names.refuse_raw_bold(tree, 'resample_bold_to_func.py without --gnc-map')
        elif not fmriprep_names.needs_gradient_warp(tree):
            raise ValueError(f'--gnc-map given, but {tree} was fitted on images that were not unwarped')
        runs = fmriprep_names.run_prefixes(fmriprep_func)
        gnc = load_gnc_map(args.gnc_map, sub, ses, runs) if args.gnc_map else {}
    except (RuntimeError, ValueError, KeyError, FileNotFoundError) as e:
        print(f'ERROR: {e}')
        sys.exit(1)

    if args.skip_existing:
        existing = set()
        for r in runs:
            out_file = output_dir / f'{r}_desc-preproc_bold.nii.gz'
            if out_file.exists():
                existing.add(r)
        runs_to_process = [r for r in runs if r not in existing]
    else:
        existing = set()
        runs_to_process = runs

    print('=' * 60)
    print(f'resample_bold_to_func.py')
    print('=' * 60)
    print(f'Subject:       {sub}')
    print(f'Session:       {ses}')
    print(f'fMRIPrep dir:  {fmriprep_base}')
    print(f'NORDIC input:  {nordic_func}')
    print(f'Output dir:    {output_dir}')
    print(f'Total runs:    {len(runs)}')
    print(f'Already done:  {len(existing)}')
    print(f'To process:    {len(runs_to_process)}')
    print(f'STC:           SKIPPED')
    print(f'Gradient warp: {args.gnc_map or "none (tree fitted without it)"}')
    print('=' * 60)

    if args.dry_run:
        for r in runs_to_process:
            print(f'  [DRY RUN] {r}')
        return

    if not runs_to_process:
        print('Nothing to do.')
        return

    use_tempdir = args.work_dir is None
    if use_tempdir:
        tmpdir = tempfile.mkdtemp(prefix='resample_func_')
        workdir = tmpdir
    else:
        workdir = args.work_dir
        os.makedirs(workdir, exist_ok=True)
        tmpdir = None

    failed = []
    try:
        for i, prefix in enumerate(runs_to_process, 1):
            print(f'\n[{i}/{len(runs_to_process)}] {prefix}')
            try:
                out = resample_run(
                    prefix,
                    str(nordic_func),
                    str(fmriprep_func),
                    str(fmriprep_fmap),
                    str(output_dir),
                    workdir,
                    gnc=gnc.get(prefix),
                )
                size_mb = os.path.getsize(out) / 1e6
                print(f'  -> {os.path.basename(out)} ({size_mb:.0f} MB)')
            except Exception as e:
                print(f'  ERROR: {e}')
                failed.append(prefix)
                continue
    finally:
        if tmpdir and os.path.exists(tmpdir):
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

    print('\n' + '=' * 60)
    print(f'FAILED: {", ".join(failed)}' if failed else 'Done.')
    print('=' * 60)
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
