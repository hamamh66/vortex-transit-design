# Vortex Transit Design

**Habib Hamam** · Version 1.0.0 · MIT

Which particles should be tracked to distinguish two opposite rotations behind an opaque mask? This software models transit times in a steady incompressible flow. It compares track choices when the entry and exit detectors introduce a shared duration bias.

## Reproduce the calculations

Use a fresh Python 3.11 or 3.12 environment in the repository root. No external dataset or GPU is needed.

```bash
python check_prefix.py
python -m pip install -r requirements.txt
python transit.py
python analysis.py
jupyter lab
```

The first command uses only the standard library. It enumerates all 1,969 pools of 2–8 distinct values from the integers −5 through 5, checks five calibration regimes and compares every reachable prefix with exhaustive optimization. The expected total is 53,185 pool–budget–calibration cases. It rewrites prefix_checks.csv.

Run each notebook from the first cell in a fresh kernel. In Colab the notebooks include Google Drive output handling. Local execution requires no Drive access.

| File | Purpose |
| --- | --- |
| Disputed_Vortices_Analysis.ipynb | Transit times, moment identities, weak-swirl inversion, timing noise and camera frame sampling |
| Vortex_Pair_Design.ipynb | Candidate pools, paired decisions, calibration sensitivity, selection budgets and sequential policies |
| transit.py and analysis.py | Reproduce the analytic figures and numerical checks in Figures/ and Supplementary/ |
| check_prefix.py | Independent integer-arithmetic verification of optimal prefixes, including ties |
| CSV and JSON files | Reference values for the numerical comparisons |

## Interpretation

For two selected tracks among eight candidates, with dimensionless core strength 0.25 and timing noise standard deviation 0.4, the mean sign error under unknown latency was 13.28% for signed-range selection and 28.47% for individual ranking. With known latency the corresponding errors were 12.21% and 10.70%. The sign test assumes two specified alternatives, equal costs and independent Gaussian residuals of common variance. These synthetic calculations do not establish detection performance in unsteady turbulence.

## Citation

Hamam, H. (2026). *Vortex Transit Design: Optimal particle tracking under partial visibility and shared timing bias* (v1.0.0) [Computer software]. See CITATION.cff for machine-readable citation metadata.
