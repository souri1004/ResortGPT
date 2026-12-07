"""Static report charts (PNG). Colours follow a fixed categorical order, never cycled."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # blue, orange, aqua, yellow
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title: str, ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def fan_charts(live: pd.DataFrame, resorts: list[tuple[str, str]], out: Path) -> Path:
    """P10-P90 band + P50 vs actual occupancy for a few resorts (small multiples, shared y)."""
    fig, axes = plt.subplots(len(resorts), 1, figsize=(10, 2.6 * len(resorts)), sharey=True)
    for ax, (rid, name) in zip(list(axes) if len(resorts) > 1 else [axes], resorts, strict=True):
        d = live[live["resort_id"] == rid].sort_values("date")
        ax.fill_between(d["date"], d["occ_p10"], d["occ_p90"], color=SERIES[0], alpha=0.18,
                        linewidth=0, label="P10-P90")
        ax.plot(d["date"], d["occ_p50"], color=SERIES[0], linewidth=2, label="Forecast P50")
        if "actual_occ" in d:
            ax.plot(d["date"], d["actual_occ"], color=SERIES[1], linewidth=2, label="Actual")
        _style(ax, name, "occupancy")
        ax.set_ylim(0, 1.05)
    (axes[0] if len(resorts) > 1 else axes).legend(loc="lower left", fontsize=8, frameon=False,
                                                   ncol=3)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def horizon_wape(table: pd.DataFrame, out: Path) -> Path:
    """Backtest occupancy WAPE by horizon bucket, one line per model."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    models = list(dict.fromkeys(table["model"]))
    for i, m in enumerate(models):
        d = table[table["model"] == m]
        ax.plot(d["bucket"].astype(str), d["wape"] * 100, marker="o", markersize=6, linewidth=2,
                color=SERIES[i % len(SERIES)], label=m)
    _style(ax, "Backtest occupancy error by horizon (lower is better)", "WAPE, %")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def shap_bar(imp: pd.Series, out: Path) -> Path:
    """Mean |SHAP| per feature (top N), single series."""
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(imp) + 1))
    ax.barh(imp.index, imp.values, color=SERIES[0], height=0.6)
    _style(ax, "What drives the occupancy forecast (mean |SHAP|, occupancy points)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def pace_curves(curves: pd.DataFrame, region: str, out: Path) -> Path:
    """Share of eventual bookings already on the books L days out, per payment type."""
    fig, ax = plt.subplots(figsize=(8, 3.4))
    d = curves[curves["region"] == region]
    for i, p in enumerate(["exchange", "tokens", "cash"]):
        s = d[d["payment_type"] == p]
        ax.plot(s["lead_days"], s["share_booked"] * 100, color=SERIES[i], linewidth=2, label=p)
    _style(ax, f"Booking pace, {region}: share of stays booked at least L days ahead",
           "% of stays")
    ax.set_xlabel("days before check-in (L)", color=TEXT2, fontsize=9)
    ax.set_xlim(0, 365)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def unconstrained_vs_sold(d: pd.DataFrame, title: str, out: Path) -> Path:
    """Rooms sold vs estimated and true unconstrained demand for one resort."""
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(d["date"], d["sold"], color=SERIES[0], linewidth=2, label="Rooms sold (observed)")
    ax.plot(d["date"], d["unc_est"], color=SERIES[1], linewidth=2, label="Demand, pace estimate")
    ax.plot(d["date"], d["unc_true"], color=SERIES[2], linewidth=1.5, linestyle="--",
            label="Demand, hidden truth")
    ax.axhline(d["capacity"].iloc[0], color=TEXT2, linewidth=1, linestyle=":")
    ax.annotate("capacity", (d["date"].iloc[0], d["capacity"].iloc[0]), color=TEXT2, fontsize=8,
                xytext=(2, 3), textcoords="offset points")
    _style(ax, title, "room-nights")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out
