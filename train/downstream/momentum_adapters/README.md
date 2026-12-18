# Standalone momentum adapters

Run from the repository root in the project environment. The CPU example creates
a new directory with a tiny frozen Transformer, synthetic tracks, three selected
heads, a portable decoder bundle and predictions in GeV/c.

```bash
export OMP_NUM_THREADS=1
python -m train.downstream.momentum_adapters demo --output /tmp/momentum-demo
python -m train.downstream.momentum_adapters demo --recipe S0750 --adapter-only --output /tmp/momentum-shared
```

P0750 fits independent polar, azimuth and magnitude heads on one common frozen
feature bank. S0750 fits a single shared decoder. Both use isolated tracks.
See `python -m train.downstream.momentum_adapters train --help` for controls.
