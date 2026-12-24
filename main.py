from __future__ import annotations

import argparse
import json
import math
import webbrowser
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


DEFAULT_MEAN = [0.0, 0.0, 0.0]
DEFAULT_COVARIANCE = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
]


@dataclass(frozen=True)
class Gaussian:
    mean: np.ndarray
    covariance: np.ndarray
    _cholesky: np.ndarray = field(init=False, repr=False)
    _normalizer: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=float).copy()
        covariance = np.asarray(self.covariance, dtype=float).copy()

        if mean.ndim != 1:
            raise ValueError("mean must be a 1D vector")
        if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
            raise ValueError("covariance must be a square matrix")
        if covariance.shape[0] != mean.size:
            raise ValueError("mean length must match covariance dimensions")
        if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12):
            raise ValueError("covariance matrix must be symmetric")

        try:
            cholesky = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError("covariance matrix must be positive definite") from exc

        log_det = 2.0 * np.log(np.diag(cholesky)).sum()
        normalizer = float(np.exp(-0.5 * (mean.size * np.log(2.0 * np.pi) + log_det)))

        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "covariance", covariance)
        object.__setattr__(self, "_cholesky", cholesky)
        object.__setattr__(self, "_normalizer", normalizer)

    @property
    def dim(self) -> int:
        return int(self.mean.size)

    def project(self, axes: tuple[int, ...]) -> Gaussian:
        if not axes:
            raise ValueError("projection axes cannot be empty")
        if len(set(axes)) != len(axes):
            raise ValueError(f"projection axes contain duplicates: {display_axes(axes)}")
        if any(axis < 0 or axis >= self.dim for axis in axes):
            raise ValueError(f"projection axes out of range for {self.dim}D Gaussian")

        index = np.ix_(axes, axes)
        return Gaussian(self.mean[list(axes)], self.covariance[index])

    def pdf(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        if points.shape[-1] != self.dim:
            raise ValueError(f"points last dimension must be {self.dim}")

        centered = points - self.mean
        flat = centered.reshape(-1, self.dim)
        whitened = np.linalg.solve(self._cholesky, flat.T).T
        quadratic = np.einsum("ij,ij->i", whitened, whitened)
        values = self._normalizer * np.exp(-0.5 * quadratic)
        return values.reshape(points.shape[:-1])


def display_axes(axes: tuple[int, ...]) -> str:
    return ",".join(f"x{axis + 1}" for axis in axes)


def projection_title(axes: tuple[int, ...], source_dim: int) -> str:
    label = display_axes(axes)
    return f"{label} density" if len(axes) == source_dim else f"{label} marginal"


def bounds_for(gaussian: Gaussian, sigma_span: float) -> list[tuple[float, float]]:
    deviations = sigma_span * np.sqrt(np.diag(gaussian.covariance))
    return [
        (float(center - deviation), float(center + deviation))
        for center, deviation in zip(gaussian.mean, deviations, strict=True)
    ]


def default_projections(dim: int, max_projection_dim: int) -> list[tuple[int, ...]]:
    max_dim = min(dim, max_projection_dim)
    return [
        axes
        for size in range(max_dim, 0, -1)
        for axes in combinations(range(dim), size)
    ]


def parse_projection_axes(raw_axes: list[str] | None, dim: int, max_projection_dim: int) -> list[tuple[int, ...]]:
    if not raw_axes:
        return default_projections(dim, max_projection_dim)

    projections: list[tuple[int, ...]] = []
    for raw in raw_axes:
        axes = tuple(int(part.strip()) - 1 for part in raw.split(",") if part.strip())
        if not axes:
            raise ValueError(f"empty projection axis group: {raw!r}")
        if len(axes) > 3:
            raise ValueError("cannot render projections above 3 dimensions")
        if len(set(axes)) != len(axes):
            raise ValueError(f"duplicate axis in projection: {raw!r}")
        if any(axis < 0 or axis >= dim for axis in axes):
            raise ValueError(f"projection {raw!r} out of range; valid axes are 1..{dim}")
        projections.append(axes)
    return projections


def parse_matrix(raw: str) -> np.ndarray:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"invalid covariance JSON: {exc}") from exc
    return np.asarray(value, dtype=float)


def add_1d_projection(
    fig: go.Figure,
    gaussian: Gaussian,
    axes: tuple[int, ...],
    row: int,
    col: int,
    grid: int,
    sigma_span: float,
) -> None:
    projection = gaussian.project(axes)
    (x_min, x_max), = bounds_for(projection, sigma_span)
    x = np.linspace(x_min, x_max, max(240, grid * 4))
    y = projection.pdf(x[:, None])

    fig.add_trace(
        go.Scatter(x=x, y=y, mode="lines", line={"width": 3}, name=display_axes(axes)),
        row=row,
        col=col,
    )
    fig.update_xaxes(title_text=display_axes(axes), range=[x_min, x_max], row=row, col=col)
    fig.update_yaxes(title_text="density", rangemode="tozero", row=row, col=col)


def add_2d_projection(
    fig: go.Figure,
    gaussian: Gaussian,
    axes: tuple[int, ...],
    row: int,
    col: int,
    grid: int,
    sigma_span: float,
) -> None:
    projection = gaussian.project(axes)
    (x_min, x_max), (y_min, y_max) = bounds_for(projection, sigma_span)
    x = np.linspace(x_min, x_max, grid)
    y = np.linspace(y_min, y_max, grid)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    z = projection.pdf(np.stack((xx, yy), axis=-1))

    fig.add_trace(
        go.Contour(
            x=x,
            y=y,
            z=z,
            colorscale="Viridis",
            contours={"coloring": "heatmap"},
            line={"width": 0.5},
            showscale=False,
            name=display_axes(axes),
        ),
        row=row,
        col=col,
    )
    fig.update_xaxes(title_text=f"x{axes[0] + 1}", range=[x_min, x_max], row=row, col=col)
    fig.update_yaxes(title_text=f"x{axes[1] + 1}", range=[y_min, y_max], row=row, col=col)


def add_3d_projection(
    fig: go.Figure,
    gaussian: Gaussian,
    axes: tuple[int, ...],
    row: int,
    col: int,
    grid: int,
    sigma_span: float,
    scene_key: str,
) -> None:
    projection = gaussian.project(axes)
    bounds = bounds_for(projection, sigma_span)
    resolution = min(grid, 34)
    x, y, z = (np.linspace(low, high, resolution) for low, high in bounds)
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    values = projection.pdf(np.stack((xx, yy, zz), axis=-1))
    peak = float(values.max())

    fig.add_trace(
        go.Isosurface(
            x=xx.ravel(),
            y=yy.ravel(),
            z=zz.ravel(),
            value=values.ravel(),
            isomin=peak * 0.08,
            isomax=peak * 0.7,
            surface_count=4,
            opacity=0.45,
            colorscale="Viridis",
            caps={"x_show": False, "y_show": False, "z_show": False},
            showscale=False,
            name=display_axes(axes),
        ),
        row=row,
        col=col,
    )
    fig.update_layout(
        **{
            scene_key: {
                "aspectmode": "data",
                "xaxis": {"title": f"x{axes[0] + 1}", "range": list(bounds[0])},
                "yaxis": {"title": f"x{axes[1] + 1}", "range": list(bounds[1])},
                "zaxis": {"title": f"x{axes[2] + 1}", "range": list(bounds[2])},
            }
        }
    )


def render_gaussian(
    gaussian: Gaussian,
    projections: list[tuple[int, ...]],
    output: Path,
    grid: int,
    sigma_span: float,
) -> Path:
    if not projections:
        raise ValueError("at least one projection is required")

    columns = min(3, len(projections))
    rows = math.ceil(len(projections) / columns)
    specs: list[list[dict[str, str] | None]] = []
    titles: list[str] = []
    for row in range(rows):
        spec_row: list[dict[str, str] | None] = []
        for col in range(columns):
            index = row * columns + col
            if index >= len(projections):
                spec_row.append(None)
                titles.append("")
                continue
            axes = projections[index]
            spec_row.append({"type": "scene" if len(axes) == 3 else "xy"})
            titles.append(projection_title(axes, gaussian.dim))
        specs.append(spec_row)

    fig = make_subplots(
        rows=rows,
        cols=columns,
        specs=specs,
        subplot_titles=titles,
        horizontal_spacing=0.06,
        vertical_spacing=min(0.1, 0.3 / rows),  # plotly allows at most 1 / (rows - 1)
    )

    scene_count = 0
    for index, axes in enumerate(projections):
        row = index // columns + 1
        col = index % columns + 1
        if len(axes) == 1:
            add_1d_projection(fig, gaussian, axes, row, col, grid, sigma_span)
        elif len(axes) == 2:
            add_2d_projection(fig, gaussian, axes, row, col, grid, sigma_span)
        elif len(axes) == 3:
            scene_count += 1
            scene_key = "scene" if scene_count == 1 else f"scene{scene_count}"
            add_3d_projection(fig, gaussian, axes, row, col, grid, sigma_span, scene_key)
        else:
            raise ValueError("cannot render projections above 3 dimensions")

    fig.update_layout(
        title=f"{gaussian.dim}D Gaussian density and lower-dimensional marginals",
        template="plotly_white",
        width=max(460 * columns, 900),
        height=max(360 * rows, 560),
        margin={"l": 50, "r": 30, "t": 80, "b": 45},
        showlegend=False,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output, include_plotlyjs="cdn")
    return output


def load_covariance(args: argparse.Namespace) -> np.ndarray | None:
    if args.covariance and args.covariance_file:
        raise ValueError("use either --covariance or --covariance-file, not both")
    if args.covariance_file:
        return parse_matrix(Path(args.covariance_file).read_text())
    if args.covariance:
        return parse_matrix(args.covariance)
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render multivariate Gaussian densities and exact coordinate marginals."
    )
    parser.add_argument("--mean", nargs="*", type=float, default=None, help="Mean vector. Default: built-in 3D demo.")
    parser.add_argument("--covariance", help="Covariance matrix as JSON, e.g. '[[1,0.2],[0.2,2]]'.")
    parser.add_argument("--covariance-file", help="Path to JSON covariance matrix.")
    parser.add_argument(
        "--axes",
        nargs="*",
        help="1-based projection axis groups, e.g. --axes 1 1,2 1,2,3. Default: all 1D/2D/3D groups.",
    )
    parser.add_argument("--max-projection-dim", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--grid", type=int, default=70, help="Grid resolution per axis.")
    parser.add_argument("--sigma-span", type=float, default=3.0, help="Plot range in standard deviations.")
    parser.add_argument("--output", type=Path, default=Path("gaussian.html"))
    parser.add_argument("--show", action="store_true", help="Open result with Plotly after writing HTML.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.grid < 8:
        raise ValueError("--grid must be at least 8")
    if args.sigma_span <= 0:
        raise ValueError("--sigma-span must be positive")

    covariance = load_covariance(args)
    mean = None if args.mean is None else np.asarray(args.mean, dtype=float)
    # With only one of the two given, the other takes its size.
    if covariance is None:
        covariance = np.asarray(DEFAULT_COVARIANCE, dtype=float) if mean is None else np.eye(mean.size)
    if mean is None:
        mean = np.zeros(covariance.shape[0]) if covariance.ndim else np.asarray(DEFAULT_MEAN)
    gaussian = Gaussian(mean, covariance)
    projections = parse_projection_axes(args.axes, gaussian.dim, args.max_projection_dim)
    output = render_gaussian(gaussian, projections, args.output, args.grid, args.sigma_span)

    print(f"Wrote {output.resolve()}")
    if args.show:
        webbrowser.open(output.resolve().as_uri())


if __name__ == "__main__":
    main()
