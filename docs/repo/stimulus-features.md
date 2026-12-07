# Running the stimulus feature extraction

`scripts/stimfeat_campaign.py` runs the viz2psy, aud2psy and word2psy models over
the stimulus sets. What it produces is described on the site, under
[Computational Stimulus Features](https://hulacon.github.io/mmmdata/doc/shared/stimuli_features).

It needs an environment with all three extractors and psytwill installed
(psytwill's `scripts/setup_env.sh` builds one), and a GPU for most models.

The work is a matrix of cells: stimulus set × source × model × unit. A cell's
`.meta.json` sidecar marks it done, so there is no state file, and an interrupted
run is resumed by running it again.

```bash
# what would run, before anything runs
python scripts/stimfeat_campaign.py plan
python scripts/stimfeat_campaign.py plan --set movies --todo

# extract; filters compose and apply to every verb
python scripts/stimfeat_campaign.py run --set shared1000 --source image --model resmem
python scripts/stimfeat_campaign.py run --set movies --source audio --dry-run

# as a SLURM job: the same filters
sbatch scripts/stimfeat_campaign.sbatch --set movies --source frames

# check what is already written, without extracting again
python scripts/stimfeat_campaign.py verify

# assemble the tables that consumers read
python scripts/stimfeat_campaign.py aggregate --dry-run
```

`verify` checks each cell in both directions: columns written that no model
declares, and columns declared but never written. It also reports feature tables
with no `stimulus_id`.

The script's docstring covers when a finished cell counts as out of date, and how
videos are framed.
