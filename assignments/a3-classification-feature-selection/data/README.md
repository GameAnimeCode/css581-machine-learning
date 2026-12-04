# Python data files

These are the active datasets for Assignment 3. Both are compressed NumPy archives
and load without a MATLAB parser.

| Python file | Arrays | Replaces |
| --- | --- | --- |
| `heart_python.npz` | `X`: `(270, 13)`, `y`: `(270,)` | `heart.mat` |
| `USPS_digits_python.npz` | `X`: `(9298, 256)`, `y`: `(9298,)` | `USPS_all.mat` |

Example:

```python
import numpy as np

with np.load("data/heart_python.npz") as data:
    X = data["X"]
    y = data["y"]
```

The conversion preserves every value and the original row order. The legacy files
remain in the project only as archival source artifacts and are not used by any
assignment program.
