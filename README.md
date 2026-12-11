# Wind-informed regularization for spatial prediction of LGM dust deposition

Code and derived results for a manuscript submitted to *Earth Science Informatics* (Springer).

The study evaluates what a wind-based physics penalty contributes to a physics-informed neural network trained on a sparse compilation of Last Glacial Maximum dust-deposition records, assessed under geographical holdouts against matched controls.

## Layout

```text
Code/         analysis and figure scripts
scripts/      record-identity audit
Data/         input tables and audit outputs
results/      derived result tables
```

Scripts resolve paths relative to the repository root, so this layout should be preserved.

## Usage

Dependencies are declared in `requirements.txt`. Training and figure generation use separate environments; both are noted in that file.

## Data

Third-party inputs remain under the terms of their original publications and should be cited from those sources. Some model output is not redistributed here.

## License

Code is released under the MIT License (`LICENSE`); derived tables and figures under CC BY 4.0. Citation metadata is in `CITATION.cff`.
