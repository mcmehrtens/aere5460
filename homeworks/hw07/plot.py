"""AERE 5460, Homework 7.

Plots the deliverables for Exercises 1, 2 and 3. Writes plots to the
`figures` directory relative to this source file, and prints the
metric-test errors of Exercise 3 to stdout.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

DATA = Path(__file__).parent / "data"
FIGURES = Path(__file__).parent / "figures"

# half-width of the zoomed view around the inner circle
ZOOM = 2.5

# categorical colors, assigned in this order
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")

MUTED = "#888888"

# boundary curves of a grid
INK = "#333333"

# diverging map for signed fields: blue (-) through gray (0) to red (+)
DIVERGING = LinearSegmentedColormap.from_list(
    "diverging", ["#2a78d6", "#f0efec", "#e34948"]
)

# filled contour levels in the Exercise 3 plots
N_LEVELS = 21

# percentile of |u|, |v| that spans the colors in the test 2 plots
EX3_CLIP = 99.0

# grid names, in the order Exercise 2 writes them
GRIDS = ("h", "o", "c")
GRID_TITLES = {"h": "H-grid", "o": "O-grid", "c": "C-grid"}

# zoomed view around the inner surface, (xmin, xmax, ymin, ymax)
EX2_ZOOM = {"o": (-1.5, 1.5, -1.5, 1.5), "c": (0.5, 2.5, -0.75, 0.75)}

Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Run:
    """Holds one CSV run."""

    meta: dict[str, float | str]
    cols: dict[str, Array]


def _convert(value: str) -> float | str:
    """Converts to float, if possible."""
    try:
        return float(value)
    except ValueError:
        return value


def load(path: Path) -> Run:
    """Loads a data CSV.

    Expects the following CSV format:
    ```
    # key1=value1 key2=value2 ...
    col_header1, col_header2, ...
    data1, data2, ...
    ...
    ```
    Returns the metadata and a dict of columns keyed by header.
    """
    with open(path) as f:
        pairs = (p.split("=", 1) for p in f.readline().lstrip("#").split())
        meta = {k: _convert(v) for k, v in pairs}
        names = f.readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=2, ndmin=2)
    return Run(meta=meta, cols=dict(zip(names, data.T, strict=True)))


def save(fig: Figure, name: str) -> None:
    """Writes `fig` to the figures directory and closes it."""
    FIGURES.mkdir(exist_ok=True)
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    fig.savefig(
        FIGURES / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def to_grid(run: Run, col: Array) -> Array:
    """Reshapes a flat node column to an (NT, NR) array.

    The driver writes nodes with i (theta) varying fastest, at row
    i + NT * j, so element [i, j] of the result is node (i, j), as in
    the assignment's x(i, j).
    """
    return col.reshape(int(run.meta["NT"]), int(run.meta["NR"]), order="F")


def to_ij(run: Run, col: Array) -> Array:
    """Reshapes a flat node column to an (Ni, Nj) array.

    The Exercise 2 and 3 drivers write nodes with i varying fastest, at
    row i + Ni * j, so element [i, j] of the result is node (i, j).
    """
    return col.reshape(int(run.meta["Ni"]), int(run.meta["Nj"]), order="F")


def draw_boundary(ax: Axes, X: Array, Y: Array) -> None:  # noqa: N803
    """Draws the j = 0 and j = Nj - 1 boundaries heavier and on top."""
    for j in (0, X.shape[1] - 1):
        ax.plot(X[:, j], Y[:, j], color=INK, linewidth=1.2, zorder=3)


def draw_grid(
    ax: Axes,
    X: Array,  # noqa: N803
    Y: Array,  # noqa: N803
    linewidth: float = 0.5,
) -> None:
    """Draws the lines of constant j and constant i.

    The inner and outer boundaries, j = 0 and j = Nj - 1, are drawn
    heavier and on top.
    """
    for i in range(X.shape[0]):
        ax.plot(X[i, :], Y[i, :], color=SERIES_COLORS[0], linewidth=linewidth)
    for j in range(1, X.shape[1] - 1):
        ax.plot(X[:, j], Y[:, j], color=SERIES_COLORS[0], linewidth=linewidth)
    draw_boundary(ax, X, Y)


def style_xy(ax: Axes, half_width: float, title: str) -> None:
    """Sets equal axes over [-half_width, half_width]², labels, title.

    Uses the same limits in x and y.
    """
    ax.set_aspect("equal")
    ax.set_xlim(-half_width, half_width)
    ax.set_ylim(-half_width, half_width)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_title(title)


def plot_ex1_grid() -> None:
    """Plots the r-theta grid, in full and zoomed onto the inner circle.

    Also prints the gap at the theta = 0 / 2 pi seam, which is 0 when
    the first and last rays coincide.
    """
    run = load(DATA / "ex1_grid.csv")
    X = to_grid(run, run.cols["x"])  # noqa: N806
    Y = to_grid(run, run.cols["y"])  # noqa: N806
    nt, nr = X.shape
    r_out = float(run.meta["r_out"])

    fig, (ax_full, ax_zoom) = plt.subplots(
        1, 2, figsize=(12, 6), layout="constrained"
    )
    draw_grid(ax_full, X, Y)
    style_xy(
        ax_full,
        1.05 * r_out,
        rf"$r$–$\theta$ grid, $N_\theta \times N_R = {nt} \times {nr}$",
    )
    ax_full.add_patch(
        Rectangle(
            (-ZOOM, -ZOOM),
            2.0 * ZOOM,
            2.0 * ZOOM,
            fill=False,
            edgecolor=MUTED,
            linestyle="--",
            linewidth=1.0,
            zorder=4,
        )
    )

    draw_grid(ax_zoom, X, Y)
    style_xy(ax_zoom, ZOOM, "Near the inner circle (dashed box)")
    save(fig, "ex1_grid")

    seam = np.hypot(X[-1, :] - X[0, :], Y[-1, :] - Y[0, :]).max()
    print(f"ex1: max |node(NT-1, j) - node(0, j)| = {seam:.1e} (seam)")


def plot_ex1_stretching() -> None:
    """Plots S(j) against a uniform distribution.

    Also prints the endpoints of S and the first and last radial
    spacing.
    """
    run = load(DATA / "ex1_stretching.csv")
    j = run.cols["j"]
    S = run.cols["S"]  # noqa: N806
    nr = int(run.meta["NR"])
    r_in = float(run.meta["r_in"])
    r_out = float(run.meta["r_out"])

    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    ax.plot(
        j,
        j / (nr - 1),
        color=MUTED,
        linestyle="--",
        linewidth=1.0,
        label=r"uniform, $j/(N_R - 1)$",
    )
    ax.plot(
        j,
        S,
        color=SERIES_COLORS[0],
        linewidth=2.0,
        marker="o",
        markersize=4,
        label=r"$S(j)$",
    )
    ax.set_xlim(0, nr - 1)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r"$j$")
    ax.set_ylabel(r"$S(j)$")
    ax.set_title(
        r"Stretching function "
        r"$S(j) = 1 - \tanh[2(1 - j/(N_R - 1))]/\tanh 2$"
    )
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left")
    save(fig, "ex1_stretching")

    dr = np.diff(r_in + (r_out - r_in) * S)
    print(
        f"ex1: S(0) = {S[0]:g}, S(NR-1) = {S[-1]:g}, "
        f"dr(first) = {dr[0]:.4f}, dr(last) = {dr[-1]:.4f}, "
        f"ratio = {dr[-1] / dr[0]:.1f}"
    )


def plot_ex1() -> None:
    """Plots the deliverables for Exercise 1."""
    plot_ex1_grid()
    plot_ex1_stretching()


def style_box(
    ax: Axes, bounds: tuple[float, float, float, float], title: str
) -> None:
    """Sets equal axes over (xmin, xmax, ymin, ymax), labels, title."""
    ax.set_aspect("equal")
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_title(title)


def padded_bounds(
    X: Array,  # noqa: N803
    Y: Array,  # noqa: N803
    pad: float = 0.05,
) -> tuple[float, float, float, float]:
    """Returns the grid's bounding box, padded by `pad` of its size."""
    dx = pad * (X.max() - X.min())
    dy = pad * (Y.max() - Y.min())
    return (X.min() - dx, X.max() + dx, Y.min() - dy, Y.max() + dy)


def plot_ex2() -> None:
    """Plots each two-surface grid, with a zoom onto the inner surface.

    The H-grid is shown in full only. The p and q used are in the
    titles.
    """
    for g in GRIDS:
        run = load(DATA / f"ex2_{g}_grid.csv")
        X = to_ij(run, run.cols["x"])  # noqa: N806
        Y = to_ij(run, run.cols["y"])  # noqa: N806
        ni, nj = X.shape
        title = (
            rf"{GRID_TITLES[g]}, ${ni} \times {nj}$, "
            rf"$p = {run.meta['p']:g}$, $q = {run.meta['q']:g}$"
        )

        if g not in EX2_ZOOM:
            fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
            draw_grid(ax, X, Y)
            # the H-grid's inflow and outflow are boundaries too
            for i in (0, ni - 1):
                ax.plot(X[i, :], Y[i, :], color=INK, linewidth=1.2, zorder=3)
            style_box(ax, padded_bounds(X, Y), title)
            save(fig, f"ex2_{g}_grid")
            continue

        zoom = EX2_ZOOM[g]
        fig, (ax_full, ax_zoom) = plt.subplots(
            1, 2, figsize=(14, 6), layout="constrained"
        )
        draw_grid(ax_full, X, Y, linewidth=0.4)
        style_box(ax_full, padded_bounds(X, Y), title)
        ax_full.add_patch(
            Rectangle(
                (zoom[0], zoom[2]),
                zoom[1] - zoom[0],
                zoom[3] - zoom[2],
                fill=False,
                edgecolor=MUTED,
                linestyle="--",
                linewidth=1.0,
                zorder=4,
            )
        )
        draw_grid(ax_zoom, X, Y)
        style_box(ax_zoom, zoom, "Near the inner surface (dashed box)")
        save(fig, f"ex2_{g}_grid")


def contour_field(
    fig: Figure,
    ax: Axes,
    X: Array,  # noqa: N803
    Y: Array,  # noqa: N803
    field: Array,
    title: str,
    exact: Array | None = None,
    clip: float = 100.0,
) -> None:
    """Fills contours of a signed field on the physical grid.

    Levels are symmetric about 0 so that 0 is the gray midpoint, and
    span the `clip` percentile of |field|; values beyond are drawn in
    the end colors. If `exact` is given, its contours at the same
    levels are drawn as dashed lines on top.
    """
    vmax = float(np.percentile(np.abs(field), clip))
    levels = np.linspace(-vmax, vmax, N_LEVELS)
    filled = ax.contourf(
        X,
        Y,
        field,
        levels=levels,
        cmap=DIVERGING,
        extend="neither" if clip >= 100.0 else "both",
    )
    if exact is not None:
        ax.contour(
            X,
            Y,
            exact,
            levels=levels,
            colors=INK,
            linestyles="--",
            linewidths=0.6,
        )
    draw_boundary(ax, X, Y)
    style_box(ax, padded_bounds(X, Y), title)
    fig.colorbar(filled, ax=ax, shrink=0.8)


def plot_ex3_test1(g: str) -> None:
    """Plots v and u for psi = sin(pi y) sin(pi x), and their errors.

    The top row is the metric result (filled) with the exact
    derivatives (dashed) at the same levels; the bottom row is the
    metric result minus the exact one.
    """
    run = load(DATA / f"ex3_{g}.csv")
    X = to_ij(run, run.cols["x"])  # noqa: N806
    Y = to_ij(run, run.cols["y"])  # noqa: N806
    grid = GRID_TITLES[g]

    fig, axs = plt.subplots(2, 2, figsize=(13, 11), layout="constrained")
    for col, name in enumerate(("v", "u")):
        num = to_ij(run, run.cols[f"{name}1"])
        exact = to_ij(run, run.cols[f"{name}1_exact"])
        sym = r"\partial_x\psi" if name == "v" else r"-\partial_y\psi"
        contour_field(
            fig,
            axs[0, col],
            X,
            Y,
            num,
            rf"${name} = {sym}$, {grid} (fill: metrics, dashed: exact)",
            exact=exact,
        )
        contour_field(
            fig,
            axs[1, col],
            X,
            Y,
            num - exact,
            rf"${name}_{{metrics}} - {name}_{{exact}}$, {grid}",
        )
    fig.suptitle(r"$\psi = \sin(\pi y)\,\sin(\pi x)$")
    save(fig, f"ex3_{g}_test1")


def plot_ex3_test2(g: str) -> None:
    """Plots v and u for psi = exp(-i²/(I-1)²) cos(2 pi j/(J-1)).

    psi is double-valued across the O- and C-cuts (psi(1, j) differs
    from psi(I, j)), so the centered differences there spike. The
    color range is clipped so the rest of the field stays visible.
    """
    run = load(DATA / f"ex3_{g}.csv")
    X = to_ij(run, run.cols["x"])  # noqa: N806
    Y = to_ij(run, run.cols["y"])  # noqa: N806
    grid = GRID_TITLES[g]

    fig, axs = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    for col, name in enumerate(("v", "u")):
        sym = r"\partial_x\psi" if name == "v" else r"-\partial_y\psi"
        contour_field(
            fig,
            axs[col],
            X,
            Y,
            to_ij(run, run.cols[f"{name}2"]),
            rf"${name} = {sym}$, {grid} (colors clipped at "
            rf"{EX3_CLIP:g}th pct.)",
            clip=EX3_CLIP,
        )
    fig.suptitle(r"$\psi(i, j) = e^{-(i-1)^2/(I-1)^2}\cos[2\pi(j-1)/(J-1)]$")
    save(fig, f"ex3_{g}_test2")


def print_ex3_errors() -> None:
    """Prints max |metrics - exact| for test 1, absolute and relative.

    Relative is to max |exact| on that grid. Also prints where the
    largest error is, and the error on the wall and the outer boundary.
    """
    print("ex3 test 1: max |metrics - exact|")
    print(
        f"{'grid':>6} {'field':>5} {'max err':>10} {'rel':>9} "
        f"{'at x':>7} {'at y':>7} {'j=0':>10} {'j=Nj-1':>10}"
    )
    for g in GRIDS:
        run = load(DATA / f"ex3_{g}.csv")
        X = to_ij(run, run.cols["x"])  # noqa: N806
        Y = to_ij(run, run.cols["y"])  # noqa: N806
        for name in ("v", "u"):
            exact = to_ij(run, run.cols[f"{name}1_exact"])
            err = np.abs(to_ij(run, run.cols[f"{name}1"]) - exact)
            i, j = np.unravel_index(err.argmax(), err.shape)
            print(
                f"{g:>6} {name:>5} {err.max():10.3e} "
                f"{err.max() / np.abs(exact).max():9.2e} "
                f"{X[i, j]:7.3f} {Y[i, j]:7.3f} "
                f"{err[:, 0].max():10.3e} {err[:, -1].max():10.3e}"
            )
        print(
            f"{g:>6}: J in [{run.meta['J_min']:.3e}, "
            f"{run.meta['J_max']:.3e}], "
            f"C-cut nodes = {int(run.meta['cut_nodes'])}"
        )


def plot_ex3() -> None:
    """Plots the deliverables for Exercise 3 and prints the errors."""
    for g in GRIDS:
        plot_ex3_test1(g)
        plot_ex3_test2(g)
    print_ex3_errors()


def main() -> None:
    plot_ex1()
    plot_ex2()
    plot_ex3()


if __name__ == "__main__":
    main()
