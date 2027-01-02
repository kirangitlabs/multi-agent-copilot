"""SEC EDGAR client for 10-K HTML filings and XBRL companyfacts."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Self

import httpx

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SEC_ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"

REVENUE_TAGS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
    "RevenuesNetOfInterestExpense",
    "InterestAndDividendIncomeOperating",
]


class RateLimiter:
    """Simple minimum-interval rate limiter."""

    def __init__(
        self,
        max_per_second: float = 5.0,
        time_func: Callable[[], float] = time.monotonic,
        sleep_func: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_per_second <= 0:
            raise ValueError("max_per_second must be positive.")
        self.min_interval = 1.0 / max_per_second
        self._time = time_func
        self._sleep = sleep_func
        self._last_call: float | None = None

    def wait(self) -> float:
        """Sleep if needed to respect the configured request rate.

        Returns the number of seconds slept.
        """
        now = self._time()
        slept = 0.0
        if self._last_call is not None:
            elapsed = now - self._last_call
            remaining = self.min_interval - elapsed
            if remaining > 0:
                self._sleep(remaining)
                slept = remaining
                now = self._time()
        self._last_call = now
        return slept


@dataclass(frozen=True)
class FilingMetadata:
    """Metadata for a single SEC 10-K filing."""

    ticker: str
    cik: str
    accession_number: str
    filing_date: str
    report_date: str
    fiscal_year: int
    primary_document: str
    document_url: str


@dataclass(frozen=True)
class AnnualFinancialRecord:
    """Annual financial metrics extracted from SEC XBRL companyfacts."""

    ticker: str
    cik: str
    fiscal_year: int
    period_end: str
    filed_date: str
    revenue: float | None
    net_income: float | None
    total_assets: float | None
    total_liabilities: float | None
    eps_diluted: float | None


class SecEdgarClient:
    """HTTP client for SEC EDGAR APIs with User-Agent and rate limiting."""

    def __init__(
        self,
        user_agent: str,
        rate_limit_per_sec: float = 5.0,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        if not user_agent or "@" not in user_agent:
            raise ValueError("A valid SEC User-Agent with contact email is required.")
        self.user_agent = user_agent
        self.rate_limiter = rate_limiter or RateLimiter(max_per_second=rate_limit_per_sec)
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=timeout,
            follow_redirects=True,
        )

    def close(self) -> None:
        """Close the underlying HTTP client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _get(self, url: str) -> httpx.Response:
        """Perform a rate-limited GET request with basic retry on 429/5xx."""
        last_exc: Exception | None = None
        for attempt in range(3):
            self.rate_limiter.wait()
            try:
                response = self._client.get(url)
                if response.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.0 * (attempt + 1))
                    continue
                response.raise_for_status()
                return response
            except httpx.HTTPError as exc:
                last_exc = exc
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"SEC request failed for {url}: {last_exc}") from last_exc

    def fetch_ticker_to_cik(self) -> dict[str, str]:
        """Return a mapping of uppercase ticker symbol to 10-digit CIK."""
        data = self._get(SEC_TICKERS_URL).json()
        mapping: dict[str, str] = {}
        for entry in data.values():
            ticker = str(entry["ticker"]).upper()
            cik = str(entry["cik_str"]).zfill(10)
            mapping[ticker] = cik
        return mapping

    def fetch_10k_filings(
        self,
        ticker: str,
        cik: str,
        count: int = 3,
    ) -> list[FilingMetadata]:
        """Fetch metadata for the most recent `count` 10-K filings."""
        cik_padded = cik.zfill(10)
        url = SEC_SUBMISSIONS_URL.format(cik=cik_padded)
        payload = self._get(url).json()

        filings: list[FilingMetadata] = []
        cik_int = str(int(cik_padded))

        def _collect_from_block(block: dict[str, Any]) -> None:
            forms = block.get("form", [])
            for idx, form in enumerate(forms):
                if form != "10-K":
                    continue
                accession = block["accessionNumber"][idx]
                accession_no_dash = accession.replace("-", "")
                filing_date = block["filingDate"][idx]
                report_date = block["reportDate"][idx] or filing_date
                primary_doc = block["primaryDocument"][idx]
                fiscal_year = int(report_date[:4])
                doc_url = f"{SEC_ARCHIVES_BASE}/{cik_int}/{accession_no_dash}/{primary_doc}"
                filings.append(
                    FilingMetadata(
                        ticker=ticker.upper(),
                        cik=cik_padded,
                        accession_number=accession,
                        filing_date=filing_date,
                        report_date=report_date,
                        fiscal_year=fiscal_year,
                        primary_document=primary_doc,
                        document_url=doc_url,
                    )
                )
                if len(filings) >= count:
                    return

        _collect_from_block(payload["filings"]["recent"])

        if len(filings) < count:
            for file_meta in payload["filings"].get("files", []):
                hist_name = file_meta.get("name")
                if not hist_name:
                    continue
                hist_url = f"https://data.sec.gov/submissions/{hist_name}"
                hist_block = self._get(hist_url).json()
                _collect_from_block(hist_block)
                if len(filings) >= count:
                    break

        return filings

    def download_filing_html(
        self,
        filing: FilingMetadata,
        output_dir: Path,
        overwrite: bool = False,
    ) -> Path:
        """Download the primary 10-K HTML document to `output_dir`."""
        ticker_dir = output_dir / filing.ticker
        ticker_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(filing.primary_document).suffix or ".htm"
        filename = f"{filing.ticker}_{filing.fiscal_year}_{filing.accession_number}{suffix}"
        dest = ticker_dir / filename
        if dest.exists() and not overwrite:
            return dest

        response = self._get(filing.document_url)
        dest.write_bytes(response.content)
        return dest

    def fetch_company_facts(self, cik: str) -> dict[str, Any]:
        """Fetch XBRL companyfacts JSON for a given 10-digit CIK."""
        url = SEC_COMPANY_FACTS_URL.format(cik=cik.zfill(10))
        payload = self._get(url).json()
        if not isinstance(payload, dict):
            raise TypeError(f"Expected JSON object from SEC companyfacts for CIK {cik}")
        return payload


def _is_full_year_entry(entry: dict[str, Any]) -> bool:
    """Return True if an XBRL fact entry covers a full fiscal year (~300-385 days)."""
    start_str = entry.get("start")
    end_str = entry.get("end")
    if not start_str or not end_str:
        return False
    try:
        days = (date.fromisoformat(end_str) - date.fromisoformat(start_str)).days
    except ValueError:
        return False
    return 300 <= days <= 385


def _select_annual_facts(
    us_gaap: dict[str, Any],
    tags: list[str],
    unit_candidates: list[str],
    require_duration: bool,
) -> dict[int, tuple[float, str, str]]:
    """Extract {fiscal_year: (val, period_end, filed_date)} from XBRL tags."""
    by_year: dict[int, tuple[float, str, str]] = {}
    for tag in tags:
        tag_data = us_gaap.get(tag)
        if not tag_data:
            continue
        units = tag_data.get("units", {})
        for unit in unit_candidates:
            entries = units.get(unit, [])
            for entry in entries:
                if entry.get("form") != "10-K":
                    continue
                if require_duration and not _is_full_year_entry(entry):
                    continue
                if not require_duration and entry.get("fp") != "FY":
                    continue
                end_str = entry.get("end")
                filed_str = entry.get("filed", "")
                val = entry.get("val")
                if not end_str or val is None:
                    continue
                fy = int(end_str[:4])
                existing = by_year.get(fy)
                if existing is None or filed_str > existing[2]:
                    by_year[fy] = (float(val), end_str, filed_str)
    return by_year


def _build_annual_record(
    ticker: str,
    cik: str,
    fy: int,
    facts_map: dict[str, dict[int, tuple[float, str, str]]],
) -> AnnualFinancialRecord:
    """Assemble one AnnualFinancialRecord from pre-selected XBRL fact series."""
    rev_item = facts_map["revenue"].get(fy)
    ni_item = facts_map["net_income"].get(fy)
    asset_item = facts_map["assets"].get(fy)
    liab_item = facts_map["liabilities"].get(fy)
    eq_item = facts_map["equity"].get(fy)
    eps_item = facts_map["eps"].get(fy)

    liab_val: float | None = liab_item[0] if liab_item else None
    if liab_val is None and asset_item is not None and eq_item is not None:
        liab_val = asset_item[0] - eq_item[0]

    anchor = rev_item or ni_item or asset_item or (0.0, "", "")
    return AnnualFinancialRecord(
        ticker=ticker.upper(),
        cik=cik.zfill(10),
        fiscal_year=fy,
        period_end=anchor[1],
        filed_date=anchor[2],
        revenue=rev_item[0] if rev_item else None,
        net_income=ni_item[0] if ni_item else None,
        total_assets=asset_item[0] if asset_item else None,
        total_liabilities=liab_val,
        eps_diluted=eps_item[0] if eps_item else None,
    )


def extract_annual_financials(
    ticker: str,
    cik: str,
    company_facts: dict[str, Any],
    years: int = 3,
) -> list[AnnualFinancialRecord]:
    """Parse annual 10-K metrics from SEC XBRL companyfacts JSON."""
    us_gaap = company_facts.get("facts", {}).get("us-gaap", {})
    facts_map = {
        "revenue": _select_annual_facts(us_gaap, REVENUE_TAGS, ["USD"], require_duration=True),
        "net_income": _select_annual_facts(
            us_gaap, ["NetIncomeLoss", "ProfitLoss"], ["USD"], require_duration=True
        ),
        "assets": _select_annual_facts(us_gaap, ["Assets"], ["USD"], require_duration=False),
        "liabilities": _select_annual_facts(
            us_gaap, ["Liabilities"], ["USD"], require_duration=False
        ),
        "equity": _select_annual_facts(
            us_gaap,
            [
                "StockholdersEquity",
                "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
            ],
            ["USD"],
            require_duration=False,
        ),
        "eps": _select_annual_facts(
            us_gaap,
            ["EarningsPerShareDiluted", "EarningsPerShareBasic"],
            ["USD/shares"],
            require_duration=True,
        ),
    }
    selected_years = sorted(
        set(facts_map["revenue"]) | set(facts_map["net_income"]) | set(facts_map["assets"]),
        reverse=True,
    )[:years]
    return [_build_annual_record(ticker, cik, fy, facts_map) for fy in sorted(selected_years)]
