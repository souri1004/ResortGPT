"""Derive daily occupancy from bookings (single source of truth) + channel economics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from resortgpt.common.config import DataConfig


def add_net_revenue(bookings: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Value of each booking to GRI, by channel economics in ``configs/data.yaml``.

    cash: revenue minus OTA commission; tokens: revenue x token price ratio (liability burnt);
    exchange: flat fee; owner: 0 (contractual stay, paid through maintenance fees).
    """
    out = bookings.copy()
    share = out["channel"].map({k: c.revenue_share for k, c in cfg.channels.items()})
    fee = out["channel"].map({k: c.fee for k, c in cfg.channels.items()})
    out["net_revenue"] = np.where(fee > 0, fee, out["revenue"] * share).round(2)
    return out


def explode_nights(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (row positions repeated per night, stay-night dates) for a bookings frame."""
    nights = df["nights"].to_numpy(dtype=int)
    rep = np.repeat(np.arange(len(df)), nights)
    offset = np.arange(len(rep)) - np.repeat(np.cumsum(nights) - nights, nights)
    night = (df["checkin"].to_numpy().astype("datetime64[D]")[rep]
             + offset.astype("timedelta64[D]"))
    return rep, night


def room_nights(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
                by: list[str]) -> pd.DataFrame:
    """Count room-nights per ``by`` + date within [start, end]."""
    rep, night = explode_nights(df)
    rn = pd.DataFrame({c: df[c].to_numpy()[rep] for c in by})
    rn["date"] = pd.to_datetime(night)
    rn = rn[(rn["date"] >= start) & (rn["date"] <= end)]
    return rn.groupby([*by, "date"], observed=True).size().reset_index(name="room_nights")


def daily_occupancy(
    bookings: pd.DataFrame,
    resorts: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    payment_types: list[str] | None = None,
) -> pd.DataFrame:
    """Aggregate non-cancelled stays into one row per resort x date in ``[start, end]``.

    Columns: rooms_available, rooms_sold, rooms_<payment_type> for each payment type,
    occupancy, revenue (room value), net_revenue (value to GRI, if present), adr, cash_adr,
    revpar. Missing days are filled with 0 rooms sold.
    """
    stays = bookings[bookings["status"] == "confirmed"]
    rep, night = explode_nights(stays)
    rn = pd.DataFrame({
        "resort_id": stays["resort_id"].to_numpy()[rep],
        "date": pd.to_datetime(night),
        "payment_type": stays["payment_type"].to_numpy()[rep],
        "adr": stays["adr"].to_numpy()[rep],
    })
    has_net = "net_revenue" in stays
    if has_net:
        rn["net"] = (stays["net_revenue"] / stays["nights"]).to_numpy()[rep]
    rn = rn[(rn["date"] >= start) & (rn["date"] <= end)]
    keys = ["resort_id", "date"]
    agg = rn.groupby(keys).agg(rooms_sold=("adr", "size"), revenue=("adr", "sum"))
    if has_net:
        agg["net_revenue"] = rn.groupby(keys)["net"].sum()
    pts = payment_types or sorted(rn["payment_type"].unique())
    by_pt = rn.groupby([*keys, "payment_type"]).size().unstack("payment_type")
    by_pt = by_pt.reindex(columns=pts).add_prefix("rooms_")
    cash = rn[rn["payment_type"] == "cash"].groupby(keys)["adr"].mean().rename("cash_adr")
    agg = agg.join(by_pt).join(cash).reset_index()

    grid = pd.MultiIndex.from_product(
        [resorts["resort_id"], pd.date_range(start, end, freq="D")], names=keys
    ).to_frame(index=False)
    out = grid.merge(agg, on=keys, how="left")
    out = out.merge(resorts[["resort_id", "room_count"]], on="resort_id", how="left")
    out = out.rename(columns={"room_count": "rooms_available"})
    count_cols = ["rooms_sold", *[f"rooms_{p}" for p in pts]]
    out[count_cols] = out[count_cols].fillna(0).astype(int)
    out["revenue"] = out["revenue"].fillna(0.0).round(2)
    if has_net:
        out["net_revenue"] = out["net_revenue"].fillna(0.0).round(2)
    out["occupancy"] = (out["rooms_sold"] / out["rooms_available"]).round(4)
    out["adr"] = np.where(out["rooms_sold"] > 0,
                          out["revenue"] / out["rooms_sold"].clip(lower=1), np.nan).round(2)
    out["cash_adr"] = out["cash_adr"].round(2)
    out["revpar"] = (out["revenue"] / out["rooms_available"]).round(2)
    cols = ["resort_id", "date", "rooms_available", "rooms_sold", *count_cols[1:], "occupancy",
            "revenue", *(["net_revenue"] if has_net else []), "adr", "cash_adr", "revpar"]
    return out[cols]
