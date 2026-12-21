"""Unit tests for 10-K HTML section parser and bank fallback."""

from copilot.ingest.html_parser import parse_10k_sections


def test_parse_standard_10k_skips_financial_tables() -> None:
    """Standard 10-K sections should be extracted while dense numeric tables are skipped."""
    biz_body = "We design and manufacture consumer electronics and software platforms. " * 20
    risk_body = "Global supply chain disruptions and component shortages may impact margins. " * 20
    mda_body = "Revenue increased year over year driven by services and cloud adoption. " * 20
    mkt_body = "We are exposed to foreign currency exchange and interest rate fluctuations. " * 20

    html = f"""
    <html>
      <ix:header><ix:hidden>Hidden XBRL metadata</ix:hidden></ix:header>
      <body>
        <p>Table of Contents</p>
        <p>Item 1. Business ... 3</p>
        <p>Item 1A. Risk Factors ... 10</p>
        <p>Item 1. Business</p>
        <p>{biz_body}</p>
        <p>Item 1A. Risk Factors</p>
        <p>{risk_body}</p>
        <p>Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations</p>
        <p>{mda_body}</p>
        <table>
          <tr><td>Year</td><td>2024</td><td>2023</td></tr>
          <tr><td>Revenue</td><td>100,000</td><td>90,000</td></tr>
          <tr><td>Net Income</td><td>25,000</td><td>20,000</td></tr>
          <tr><td>Assets</td><td>300,000</td><td>280,000</td></tr>
        </table>
        <p>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</p>
        <p>{mkt_body}</p>
        <p>Item 8. Financial Statements</p>
      </body>
    </html>
    """.encode("utf-8")

    res = parse_10k_sections(
        html_bytes=html,
        ticker="AAPL",
        fiscal_year=2024,
        report_date="2024-09-28",
        source_file="aapl_2024.htm",
        min_section_chars=200,
    )
    assert res.passed is True
    assert res.missing_or_short == []
    assert "consumer electronics" in res.sections["Item 1"]
    assert "supply chain disruptions" in res.sections["Item 1A"]
    assert "cloud adoption" in res.sections["Item 7"]
    assert "100,000" not in res.sections["Item 7"]
    assert "interest rate fluctuations" in res.sections["Item 7A"]


def test_parse_bank_10k_cross_reference_fallback() -> None:
    """Bank 10-Ks with cross-reference index should fall back to substantive headings."""
    biz_body = "Our banking segments include Consumer Banking and Commercial Banking. " * 20
    risk_body = "Credit risk, net interest income compression, and Basel III capital rules. " * 20
    mda_body = "Net interest income rose due to higher average loan balances and deposit mix. " * 20
    mkt_body = "Value-at-risk and interest rate sensitivity across trading and banking books. " * 20

    html = f"""
    <html><body>
      <p>Cross-Reference Index</p>
      <p>Item 1. Business (see pages 1-5)</p>
      <p>Item 1A. Risk Factors (see pages 6-20)</p>
      <p>Item 7. Incorporated by reference to Annual Report pages 21-60</p>
      <p>Item 7A. Market Risk (see pages 61-70)</p>
      <hr/>
      <p>Business</p>
      <p>{biz_body}</p>
      <p>Risk Factors</p>
      <p>{risk_body}</p>
      <p>Management’s Discussion and Analysis of Financial Condition and Results of Operations</p>
      <p>{mda_body}</p>
      <p>Market Risk Management</p>
      <p>{mkt_body}</p>
      <p>Consolidated Statements of Income</p>
    </body></html>
    """.encode("utf-8")

    res = parse_10k_sections(
        html_bytes=html,
        ticker="JPM",
        fiscal_year=2025,
        report_date="2025-12-31",
        source_file="jpm_2025.htm",
        min_section_chars=200,
    )
    assert res.passed is True
    assert "Net interest income rose" in res.sections["Item 7"]
    assert "Value-at-risk" in res.sections["Item 7A"]


def test_parse_10k_flags_missing_section() -> None:
    """Missing or short sections must mark passed=False and list missing_or_short."""
    html = b"<html><body><p>Item 1. Business</p><p>Too short.</p></body></html>"
    res = parse_10k_sections(
        html_bytes=html,
        ticker="GS",
        fiscal_year=2025,
        report_date="2025-12-31",
        source_file="gs_2025.htm",
        min_section_chars=500,
    )
    assert res.passed is False
    assert set(res.missing_or_short) == {"Item 1", "Item 1A", "Item 7", "Item 7A"}
