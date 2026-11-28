"""Train-only preprocessing for the corrected benchmark.

Import submodules directly:

- `preprocessing.train_only`: learned preprocessing fit on training rows only.
- `preprocessing.feature_engineering`: deterministic, row-wise derived features.
- `preprocessing.validation`: clinical range checks and temperature units.

The course-era all-rows pipeline (`src/data_preprocessing.py` and its helper
modules) was removed; it is preserved at git tag `legacy-pipeline`.
"""
