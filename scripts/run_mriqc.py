#!/usr/bin/env python3
"""
run_mriqc.py - Run MRIQC on MMMData BIDS dataset

This script runs MRIQC quality control on all subjects and sessions
using Singularity/Apptainer containerization.

Usage:
    python run_mriqc.py [--analysis-level participant|group] [--subjects sub-01 sub-02]

Arguments:
    --analysis-level    : participant (default) or group
    --subjects          : Specific subjects to process (optional, default: all)
    --nprocs            : Number of parallel processes (default: 4)
    --mem-gb            : Memory limit in GB (default: 16)
    --fs-license        : Path to FreeSurfer license file (optional)
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src' / 'python'))

from core.config import load_config
from neuroimaging.qc import IQM_EXTENSIONS, format_of_version


def find_image(singularity_dir, mriqc_version):
    """The image for this version, .sif or .simg; the .sif path to pull to if neither exists."""
    stem = Path(singularity_dir) / f'mriqc-{mriqc_version}'
    for extension in ('.sif', '.simg'):
        image = Path(f'{stem}{extension}')
        if image.exists():
            return image
    return Path(f'{stem}.sif')


def format_conflict(output_dir, mriqc_version):
    """Why running this version into output_dir would mix two versions' metrics, or ''.

    MRIQC 24.x writes json and 26.x parquet, and neither removes the other's
    files. Their values are not comparable, so one tree holds one of them.
    """
    wanted = format_of_version(mriqc_version)
    if wanted is None:
        return ''
    for fmt, extension in IQM_EXTENSIONS.items():
        if fmt == wanted:
            continue
        for modality in ('bold', 'T1w', 'T2w', 'dwi'):
            for found in Path(output_dir).glob(f'sub-*/**/*_{modality}{extension}'):
                return (f'{output_dir} holds another MRIQC version\'s metrics (e.g. {found.name}), '
                        f'and {mriqc_version} writes *{IQM_EXTENSIONS[wanted]} beside them. '
                        'Move that tree aside or pass --output-dir.')
    return ''


def run_mriqc(
    bids_dir,
    output_dir,
    analysis_level='participant',
    subjects=None,
    session=None,
    nprocs=4,
    omp_nthreads=None,
    mem_gb=16,
    fs_license=None,
    mriqc_version='24.0.2',
    singularity_dir=None,
    work_dir=None,
    modalities=None,
):
    """
    Run MRIQC using Singularity

    Parameters
    ----------
    bids_dir : str or Path
        Path to BIDS dataset
    output_dir : str or Path
        Path to output directory (will be created if doesn't exist)
    analysis_level : str
        'participant' or 'group'
    subjects : list of str, optional
        List of subject IDs to process (e.g., ['sub-01', 'sub-02'])
        If None, processes all subjects
    nprocs : int
        Number of parallel processes
    omp_nthreads : int, optional
        Number of OpenMP threads per process (for ANTS/FSL internal parallelism)
    mem_gb : int
        Memory limit in GB
    fs_license : str or Path, optional
        Path to FreeSurfer license file
    mriqc_version : str
        MRIQC version to use
    singularity_dir : str or Path, optional
        Directory containing Singularity images. If None, uses config value
        Required; comes from [paths] singularity_dir in base.toml.
    """

    bids_dir = Path(bids_dir)
    output_dir = Path(output_dir)
    if work_dir is None:
        work_dir = output_dir / 'work'
    else:
        # Config may reference env vars (work_dir = "/tmp/$USER/...")
        work_dir = Path(os.path.expandvars(str(work_dir))) / 'mriqc'

    # Isolate work dir per subject (and session when given) so concurrent
    # jobs never collide — including jobs sharing a node-local /tmp
    if subjects and len(subjects) == 1:
        subj_id = subjects[0].replace('sub-', '')
        if session:
            ses_id = session.replace('ses-', '')
            work_dir = work_dir / f'sub-{subj_id}_ses-{ses_id}'
        else:
            work_dir = work_dir / f'sub-{subj_id}'

    if singularity_dir is None:
        raise ValueError(
            "singularity_dir is not set. Define it under [paths] in "
            "mmmdata/config/base.toml (or config/local.toml). The images live "
            "at /gpfs/projects/hulacon/shared/containers."
        )
    singularity_dir = Path(singularity_dir)
    mriqc_image = find_image(singularity_dir, mriqc_version)

    conflict = format_conflict(output_dir, mriqc_version)
    if conflict:
        raise SystemExit(f'ERROR: {conflict}')

    # Create directories
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    singularity_dir.mkdir(parents=True, exist_ok=True)

    # Download MRIQC image if needed
    if not mriqc_image.exists():
        print(f"MRIQC Singularity image not found. Downloading version {mriqc_version}...")
        print("This may take several minutes...")

        pull_cmd = [
            'singularity', 'pull',
            str(mriqc_image),
            f'docker://nipreps/mriqc:{mriqc_version}'
        ]

        try:
            subprocess.run(pull_cmd, check=True)
            print("Download complete!")
        except subprocess.CalledProcessError as e:
            print(f"ERROR: Failed to download MRIQC image")
            print(f"Command: {' '.join(pull_cmd)}")
            sys.exit(1)

    # Build singularity command
    cmd = [
        'singularity', 'run', '--cleanenv',
        '-B', f'{bids_dir}:{bids_dir}:ro',
        '-B', f'{output_dir}:{output_dir}',
        '-B', f'{work_dir}:{work_dir}',
    ]

    # TemplateFlow: when the caller exports SINGULARITYENV_TEMPLATEFLOW_HOME,
    # bind the resolved directory read-write. Resolution matters: the
    # conventional location under the BIDS root is a symlink into the shared
    # envs cache, and a symlink whose target is not bound dangles inside the
    # container (templateflow then dies with FileExistsError on mkdir).
    tf_home = os.environ.get('SINGULARITYENV_TEMPLATEFLOW_HOME')
    if tf_home:
        tf_real = Path(tf_home).resolve()
        if tf_real.is_dir():
            cmd.extend(['-B', f'{tf_real}:{tf_real}'])
            os.environ['SINGULARITYENV_TEMPLATEFLOW_HOME'] = str(tf_real)
        else:
            print(f"WARNING: TEMPLATEFLOW_HOME {tf_home} does not resolve to "
                  f"a directory; container will fall back to its default")

    cmd += [
        str(mriqc_image),
        str(bids_dir),
        str(output_dir),
        analysis_level,
        '--work-dir', str(work_dir),
        '--nprocs', str(nprocs),
        '--omp-nthreads', str(omp_nthreads or nprocs),
        '--mem', str(mem_gb),
        '--verbose-reports',
        '--no-sub'
    ]

    # Add subject filter if specified
    if subjects and analysis_level == 'participant':
        for subj in subjects:
            # Remove 'sub-' prefix if present for consistency
            subj_id = subj.replace('sub-', '')
            cmd.extend(['--participant-label', subj_id])

    # Add session filter if specified
    if session:
        ses_id = session.replace('ses-', '')
        cmd.extend(['--session-id', ses_id])

    # Restrict to modalities (e.g. T1w T2w for an anatomy-only pass)
    if modalities:
        cmd.append('--modalities')
        cmd.extend(modalities)

    # Add FreeSurfer license if provided
    if fs_license:
        fs_license = Path(fs_license)
        if fs_license.exists():
            cmd.extend(['--fs-license-file', str(fs_license)])
        else:
            print(f"WARNING: FreeSurfer license not found at {fs_license}")

    # Print summary
    print("=" * 60)
    print(f"Running MRIQC {mriqc_version}")
    print("=" * 60)
    print(f"BIDS Directory: {bids_dir}")
    print(f"Output Directory: {output_dir}")
    print(f"Analysis Level: {analysis_level}")
    if subjects:
        print(f"Subjects: {', '.join(subjects)}")
    else:
        print("Subjects: ALL")
    if session:
        ses_id = session.replace('ses-', '')
        print(f"Session: ses-{ses_id}")
    print(f"Processes: {nprocs}")
    print(f"OMP Threads: {omp_nthreads or nprocs}")
    print(f"Memory: {mem_gb} GB")
    print("=" * 60)
    print()

    # Run MRIQC
    try:
        subprocess.run(cmd, check=True)

        print()
        print("=" * 60)
        print("MRIQC completed successfully!")
        print("=" * 60)
        print(f"Results are in: {output_dir}")
        print()
        if analysis_level == 'participant':
            print("Next steps:")
            print(f"  - Review individual reports in: {output_dir}")
            print("  - Run group analysis: python run_mriqc.py --analysis-level group")
        else:
            print(f"Review group report: {output_dir}/group_*.html")
        print("=" * 60)

    except subprocess.CalledProcessError as e:
        print()
        print("=" * 60)
        print("ERROR: MRIQC failed")
        print("=" * 60)
        print("Check the logs above for error messages")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description='Run MRIQC on MMMData BIDS dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument(
        '--analysis-level',
        choices=['participant', 'group'],
        default='participant',
        help='Analysis level (default: participant)'
    )

    parser.add_argument(
        '--subjects',
        nargs='+',
        help='Specific subjects to process (e.g., sub-01 sub-02). Default: all subjects'
    )

    parser.add_argument(
        '--nprocs',
        type=int,
        default=4,
        help='Number of parallel processes (default: 4)'
    )

    parser.add_argument(
        '--mem-gb',
        type=int,
        default=16,
        help='Memory limit in GB (default: 16)'
    )

    parser.add_argument(
        '--omp-nthreads',
        type=int,
        default=None,
        help='Number of OpenMP threads per process (default: same as --nprocs)'
    )

    parser.add_argument(
        '--session',
        help='Process only this session (e.g., ses-01 or 01)'
    )

    parser.add_argument(
        '--fs-license',
        help='Path to FreeSurfer license file (optional)'
    )

    parser.add_argument(
        '--mriqc-version',
        default='24.0.2',
        help='MRIQC version to use (default: 24.0.2)'
    )

    parser.add_argument(
        '--modalities',
        nargs='+',
        help='Restrict MRIQC to these modalities (e.g. T1w T2w). Default: all'
    )

    parser.add_argument(
        '--bids-dir',
        help='Override BIDS directory from config'
    )

    parser.add_argument(
        '--output-dir',
        help='Override output directory (default: <bids_dir>/derivatives/mriqc)'
    )

    args = parser.parse_args()

    # Load config
    config = load_config()
    paths = config.get('paths', {})

    # Get BIDS directory
    bids_dir = args.bids_dir or paths.get('bids_project_dir')
    if not bids_dir:
        print("ERROR: BIDS directory not specified and not found in config")
        sys.exit(1)

    bids_dir = Path(bids_dir)

    # Get output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(paths.get('output_dir', str(bids_dir / 'derivatives'))) / 'mriqc'

    # Get singularity directory from config
    singularity_dir = paths.get('singularity_dir')

    # Get work directory from config (must be outside BIDS tree)
    work_dir = paths.get('work_dir')

    # Run MRIQC
    run_mriqc(
        bids_dir=bids_dir,
        output_dir=output_dir,
        analysis_level=args.analysis_level,
        subjects=args.subjects,
        session=args.session,
        nprocs=args.nprocs,
        omp_nthreads=args.omp_nthreads,
        mem_gb=args.mem_gb,
        fs_license=args.fs_license,
        mriqc_version=args.mriqc_version,
        singularity_dir=singularity_dir,
        modalities=args.modalities,
        work_dir=work_dir,
    )


if __name__ == '__main__':
    main()
