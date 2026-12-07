"""Pandera schemas for the curated layer.

The same schemas are run twice in the pipeline:
* on a *naively loaded* raw table (what you'd get by just reading the CSV), to count
  violations before cleaning, and
* on the curated table, where they must pass with zero violations.
"""

from __future__ import annotations

import pandas as pd

try:  # pandera >= 0.24 namespaces the pandas backend
    import pandera.pandas as pa
except ImportError:  # pragma: no cover
    import pandera as pa

REGIONS = ["Hawaii", "Caribbean", "Europe", "Asia", "US Mainland"]
CHANNEL_PAYMENT = {"owner": "owner", "exchange": "exchange", "points": "tokens",
                   "direct": "cash", "ota": "cash"}
CHANNELS = list(CHANNEL_PAYMENT)
PAYMENT_TYPES = ["owner", "exchange", "tokens", "cash"]
RATE_PLANS = ["flexible", "non_refundable"]
ROOM_TYPES = ["studio", "1br", "2br", "3br"]
TIERS = ["Silver", "Gold", "Platinum"]
TXN_TYPES = ["earn", "purchase", "transfer_in", "refund", "redeem", "partner", "transfer_out",
             "expire"]
TXN_SIGN = {"earn": 1, "purchase": 1, "transfer_in": 1, "refund": 1, "redeem": -1, "partner": -1,
            "transfer_out": -1, "expire": -1}
TXN_CHANNELS = ["app", "web", "call_center", "system"]
AGE_BANDS = ["25-34", "35-44", "45-54", "55-64", "65+", "unknown"]

DT = "datetime64[ns]"


def _str(nullable: bool = False, unique: bool = False, isin: list[str] | None = None,
         **kw) -> pa.Column:
    checks = [pa.Check.isin(isin)] if isin else []
    return pa.Column(None, checks=checks, nullable=nullable, unique=unique, **kw)


resorts_schema = pa.DataFrameSchema(
    {
        "resort_id": _str(unique=True),
        "name": _str(),
        "brand": _str(),
        "region": _str(isin=REGIONS),
        "country": _str(),
        "city": _str(),
        "lat": pa.Column(float, pa.Check.in_range(-90, 90)),
        "lon": pa.Column(float, pa.Check.in_range(-180, 180)),
        "room_count": pa.Column(int, pa.Check.gt(0)),
        "tier": _str(isin=["Luxury", "Upscale", "Standard"]),
        "amenities": _str(),
    },
    strict=True,
    name="resorts",
)

calendar_schema = pa.DataFrameSchema(
    {
        "date": pa.Column(DT),
        "region": _str(isin=REGIONS),
        "holiday_name": _str(nullable=True),
        "is_holiday": pa.Column(bool),
        "school_break": pa.Column(bool),
        "local_event": _str(nullable=True),
    },
    unique=["date", "region"],
    strict=True,
    name="calendar",
)

members_schema = pa.DataFrameSchema(
    {
        "member_id": _str(unique=True),
        "first_name": _str(),
        "last_name": _str(),
        "email": _str(),
        "join_date": pa.Column(DT),
        "tier": _str(isin=TIERS),
        "home_region": _str(isin=REGIONS),
        "home_country": _str(),
        "home_resort_id": _str(),
        "ownership_points": pa.Column(int, pa.Check.ge(0)),
        "ownership_week": pa.Column(int, pa.Check.in_range(1, 52)),
        "weeks_owned": pa.Column(int, pa.Check.in_range(1, 3)),
        "age_band": _str(isin=AGE_BANDS),
        "acquisition_channel": _str(),
    },
    strict=True,
    name="members",
)

bookings_schema = pa.DataFrameSchema(
    {
        "booking_id": _str(unique=True),
        "member_id": _str(nullable=True),
        "resort_id": _str(),
        "booking_date": pa.Column(DT),
        "checkin": pa.Column(DT),
        "checkout": pa.Column(DT),
        "nights": pa.Column(int, pa.Check.in_range(1, 30)),
        "room_type": _str(isin=ROOM_TYPES),
        "guests": pa.Column(int, pa.Check.in_range(1, 10)),
        "adr": pa.Column(float, [pa.Check.gt(0), pa.Check.lt(5000)]),
        "channel": _str(isin=CHANNELS),
        "payment_type": _str(isin=PAYMENT_TYPES),
        "rate_plan": _str(isin=RATE_PLANS),
        "status": _str(isin=["confirmed", "cancelled"]),
        "cancel_date": pa.Column(DT, nullable=True),
        "revenue": pa.Column(float, pa.Check.gt(0)),
        "tokens_redeemed": pa.Column(int, pa.Check.ge(0)),
        "net_revenue": pa.Column(float, pa.Check.ge(0), required=False),
    },
    checks=[
        pa.Check(lambda d: d["channel"].map(CHANNEL_PAYMENT) == d["payment_type"],
                 name="payment_type_matches_channel"),
        pa.Check(lambda d: (d["payment_type"] == "tokens") | (d["tokens_redeemed"] == 0),
                 name="tokens_only_on_token_bookings"),
        pa.Check(lambda d: (d["payment_type"] == "cash") | (d["rate_plan"] == "flexible"),
                 name="non_refundable_only_for_cash"),
        pa.Check(lambda d: (d["payment_type"] != "owner") | (d["nights"] == 7),
                 name="owner_stays_are_weekly"),
        pa.Check(lambda d: d["checkout"] > d["checkin"], name="checkout_after_checkin"),
        pa.Check(lambda d: (d["checkout"] - d["checkin"]).dt.days == d["nights"],
                 name="nights_match_dates"),
        pa.Check(lambda d: d["booking_date"] <= d["checkin"], name="booked_before_checkin"),
        pa.Check(lambda d: (d["status"] == "cancelled") == d["cancel_date"].notna(),
                 name="cancel_date_iff_cancelled"),
        pa.Check(lambda d: (d["revenue"] - d["adr"] * d["nights"]).abs() < 0.05,
                 name="revenue_equals_adr_x_nights"),
    ],
    strict=True,
    name="bookings",
)

daily_occupancy_schema = pa.DataFrameSchema(
    {
        "resort_id": _str(),
        "date": pa.Column(DT),
        "rooms_available": pa.Column(int, pa.Check.gt(0)),
        "rooms_sold": pa.Column(int, pa.Check.ge(0)),
        **{f"rooms_{p}": pa.Column(int, pa.Check.ge(0)) for p in PAYMENT_TYPES},
        "occupancy": pa.Column(float, pa.Check.in_range(0, 1)),
        "revenue": pa.Column(float, pa.Check.ge(0)),
        "net_revenue": pa.Column(float, pa.Check.ge(0)),
        "adr": pa.Column(float, pa.Check.gt(0), nullable=True),
        "cash_adr": pa.Column(float, pa.Check.gt(0), nullable=True),
        "revpar": pa.Column(float, pa.Check.ge(0)),
        "is_outage": pa.Column(bool),
        "is_outage_adjacent": pa.Column(bool),
    },
    checks=[
        pa.Check(lambda d: d["rooms_sold"] <= d["rooms_available"], name="sold_le_capacity"),
        pa.Check(lambda d: d[[f"rooms_{p}" for p in PAYMENT_TYPES]].sum(axis=1) == d["rooms_sold"],
                 name="channel_rooms_sum_to_sold"),
    ],
    unique=["resort_id", "date"],
    strict=True,
    name="daily_occupancy",
)

token_txn_schema = pa.DataFrameSchema(
    {
        "txn_id": _str(unique=True),
        "member_id": _str(),
        "ts": pa.Column(DT),
        "type": _str(isin=TXN_TYPES),
        "subtype": _str(),
        "amount_rt": pa.Column(int, pa.Check.gt(0)),
        "counterparty_id": _str(nullable=True),
        "partner_id": _str(nullable=True),
        "resort_id": _str(nullable=True),
        "booking_id": _str(nullable=True),
        "device_id": _str(nullable=True),
        "ip_country": _str(nullable=True),
        "channel": _str(isin=TXN_CHANNELS),
        "usd_value": pa.Column(float, pa.Check.gt(0)),
    },
    checks=[
        pa.Check(lambda d: (d["channel"] == "system") | d["ip_country"].notna(),
                 name="member_txn_has_ip_country"),
        pa.Check(lambda d: (d["type"] != "partner") | d["partner_id"].notna(),
                 name="partner_txn_has_partner_id"),
    ],
    strict=True,
    name="token_txn",
)

exchanges_schema = pa.DataFrameSchema(
    {
        "exchange_id": _str(unique=True),
        "member_id": _str(),
        "request_date": pa.Column(DT),
        "from_resort_id": _str(),
        "ownership_week": pa.Column(int, pa.Check.in_range(1, 52)),
        "to_resort_id": _str(nullable=True),
        "partner_brand": _str(nullable=True),
        "travel_week_start": pa.Column(DT),
        "status": _str(isin=["confirmed", "denied", "cancelled", "pending"]),
        "fee_rt": pa.Column(int, pa.Check.gt(0)),
    },
    checks=[pa.Check(lambda d: d["to_resort_id"].notna() ^ d["partner_brand"].notna(),
                     name="exactly_one_destination")],
    strict=True,
    name="exchanges",
)

loyalty_events_schema = pa.DataFrameSchema(
    {
        "event_id": _str(unique=True),
        "member_id": _str(),
        "ts": pa.Column(DT),
        "event": _str(isin=["enrollment", "tier_upgrade", "points_adjustment"]),
        "points": pa.Column(int),
        "from_tier": _str(nullable=True, isin=TIERS),
        "to_tier": _str(nullable=True, isin=TIERS),
    },
    strict=True,
    name="loyalty_events",
)

SCHEMAS: dict[str, pa.DataFrameSchema] = {
    "resorts": resorts_schema,
    "calendar": calendar_schema,
    "members": members_schema,
    "bookings": bookings_schema,
    "daily_occupancy": daily_occupancy_schema,
    "token_txn": token_txn_schema,
    "exchanges": exchanges_schema,
    "loyalty_events": loyalty_events_schema,
}


def count_violations(name: str, df: pd.DataFrame) -> tuple[int, pd.DataFrame]:
    """Validate lazily; return (distinct failing rows, failing rows per check).

    Row-level checks are reported by pandera once per column, so we count distinct row
    indices rather than raw failure cases.
    """
    try:
        SCHEMAS[name].validate(df, lazy=True)
        return 0, pd.DataFrame(columns=["check", "failing_rows"])
    except pa.errors.SchemaErrors as err:
        fc = err.failure_cases
        fc = fc.assign(check=fc["column"].fillna("<table>").astype(str) + " : "
                       + fc["check"].astype(str))
        row_level = fc["column"].isna() | fc["check"].str.contains(
            "|".join(c.name for c in SCHEMAS[name].checks) or "^$", regex=True)
        fc.loc[row_level, "check"] = "<row> : " + fc.loc[row_level, "check"].str.split(
            " : ").str[-1]
        summary = (fc.groupby("check")["index"].nunique().reset_index(name="failing_rows")
                   .sort_values("failing_rows", ascending=False))
        n_rows = int(fc["index"].nunique()) if fc["index"].notna().any() else int(len(fc))
        return n_rows, summary
