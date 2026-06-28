# Gaussian Projections

Small Python renderer for multivariate Gaussian density functions and exact
lower-dimensional coordinate projections.

For a Gaussian `cal(N)(mu, Sigma)`, every rendered projection is the marginal
Gaussian formed by selecting matching entries of `mu` and the matching submatrix
of `Sigma`.

## Install

```bash
uv sync
```

## Render

Default 3D Gaussian plus all 2D and 1D marginals:

```bash
uv run gaussian-projections
```

Custom 4D Gaussian, selected projections:

```bash
uv run python main.py \
  --mean 0 0 0 0 \
  --covariance '[[1,0.4,0,0],[0.4,2,0.3,0],[0,0.3,1.5,0.2],[0,0,0.2,1]]' \
  --axes 1,2,3 1,2 3,4 4 \
  --output gaussian_4d.html
```

Useful options:

- `--mean`: mean vector; defaults to zero for custom covariance.
- `--covariance`: covariance matrix JSON; defaults to identity for custom mean.
- `--axes`: 1-based axis groups; max 3 axes per rendered projection.
- `--max-projection-dim`: default `3`; controls default generated projections.
- `--grid`: density grid resolution per axis.
- `--sigma-span`: plot range in standard deviations from each marginal mean.
- `--show`: open generated HTML after writing it.
