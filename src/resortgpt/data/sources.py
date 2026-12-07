"""Registry of external datasets (see docs/DATA_SOURCES.md).

`auto` sources are fetched by `python -m resortgpt.data.download`. `manual` sources need the
user's own account (e.g. Kaggle) and are listed with instructions instead of being fetched.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DataSource:
    key: str
    title: str
    filename: str
    url: str
    license: str
    citation: str
    used_for: str
    method: str = "auto"            # auto | manual | library
    instructions: str = ""
    domains: tuple[str, ...] = field(default_factory=tuple)


SOURCES: tuple[DataSource, ...] = (
    DataSource(
        key="hotel_bookings",
        title="Hotel Booking Demand (resort hotel + city hotel, Portugal, 2015-2017)",
        filename="hotel_bookings.csv",
        url="https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv",
        license="CC BY 4.0 (Data in Brief article); TidyTuesday mirror of the original files",
        citation="Antonio, N., de Almeida, A., Nunes, L. (2019). Hotel booking demand datasets. Data in Brief, 22, 41-49.",
        used_for="Seasonal demand curve behind the availability baseline (concierge) and the Domain 1 forecast",
        domains=("D1", "D2"),
    ),
    DataSource(
        key="us_holidays",
        title="Public holidays (python `holidays` package)",
        filename="",
        url="https://pypi.org/project/holidays/",
        license="MIT",
        citation="python-holidays contributors",
        used_for="Peak periods (Thanksgiving, Christmas) and date phrases in member questions",
        method="library",
        domains=("D1", "D2"),
    ),
    DataSource(
        key="paysim",
        title="PaySim synthetic mobile money transactions",
        filename="paysim.csv",
        url="https://www.kaggle.com/datasets/ealaxi/paysim1",
        license="CC BY-SA 4.0 (per Kaggle listing; check before use)",
        citation="Lopez-Rojas, Elmir, Axelsson (2016). PaySim. EMSS 2016.",
        used_for="Fraud pattern calibration (Domain 3)",
        method="manual",
        instructions="Needs your own Kaggle account: `kaggle datasets download -d ealaxi/paysim1 -p data/external --unzip`",
        domains=("D3",),
    ),
    DataSource(
        key="ibm_aml",
        title="IBM Transactions for Anti Money Laundering (HI-Small)",
        filename="HI-Small_Trans.csv",
        url="https://github.com/IBM/AML-Data",
        license="See repository / Kaggle listing",
        citation="Altman et al. (2023). Realistic Synthetic Financial Transactions for AML Models.",
        used_for="Transfer-ring shapes for token fraud (Domain 3)",
        method="manual",
        instructions="Needs your own Kaggle account: `kaggle datasets download -d ealtman2019/ibm-transactions-for-anti-money-laundering-aml -p data/external --unzip`",
        domains=("D3",),
    ),
)


def get_source(key: str) -> DataSource:
    for source in SOURCES:
        if source.key == key:
            return source
    raise KeyError(key)
