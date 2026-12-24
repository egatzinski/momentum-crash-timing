from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pandas as pd
import pytest

from momentum_timing.data import Universe
from momentum_timing.data.compustat import load_index_prices, returns_from_prices
from momentum_timing.data.download import cached_table
from momentum_timing.data.fred import parse_fred_csv
from momentum_timing.data.french import parse_french_csv

FRENCH = """This file was created using the CRSP database.

Missing data are indicated by -99.99 or -999.


  Average Value Weighted Returns -- Monthly
,Agric,Food ,Soda
192607,   2.36,   0.09, -99.99
192608,   2.23,   2.71,  -999

  Average Equal Weighted Returns -- Monthly
,Agric,Food,Soda
192607,   1.00,   2.00,   3.00
192608,   4.00,   5.00,   6.00

  Annual
,Agric,Food,Soda
1927,  10.0,  20.0,  30.0
"""


def test_parse_french_first_block():
    df = parse_french_csv(FRENCH)
    assert list(df.columns) == ["Agric", "Food", "Soda"]
    assert df.index[0] == pd.Timestamp("1926-07-31")
    assert df.loc["1926-07-31", "Agric"] == pytest.approx(0.0236)
    assert df["Soda"].isna().all()  # -99.99 and -999 are missing


def test_parse_french_second_block_and_bounds():
    ew = parse_french_csv(FRENCH, block=1)
    assert ew.loc["1926-08-31", "Soda"] == pytest.approx(0.06)
    assert len(ew) == 2  # stops at the blank line before the annual table
    with pytest.raises(ValueError):
        parse_french_csv(FRENCH, block=5)


def test_parse_french_daily_dates():
    text = ",Mom\n19260701,   0.56\n19260702,  -0.07\n"
    df = parse_french_csv(text)
    assert list(df.index) == [pd.Timestamp("1926-07-01"), pd.Timestamp("1926-07-02")]


def test_parse_fred_handles_missing_marker():
    s = parse_fred_csv(
        "observation_date,VIXCLS\n1990-01-02,17.24\n1990-01-03,.\n1990-01-04,18.19\n"
    )
    assert s.name == "VIXCLS"
    assert len(s) == 2 and s.iloc[-1] == pytest.approx(18.19)


@pytest.fixture
def compustat_file(tmp_path):
    rows = []
    for d in pd.bdate_range("2020-01-01", "2020-03-31"):
        for i in range(12):
            rows.append(
                {
                    "tic": f"I{i}",
                    "datadate": d.date(),
                    "prccd": 100 + i + d.day / 10,
                    "indextype": "COMPOSITE" if i < 11 else "SECTOR",
                }
            )
    rows.append(dict(rows[0]))  # duplicate (tic, date)
    path = tmp_path / "idx.parquet"
    pd.DataFrame(rows).to_parquet(path)
    return path


def test_compustat_loader_filters_and_pivots(compustat_file):
    prices = load_index_prices(compustat_file, {"indextype": "COMPOSITE"}, min_names=10)
    assert prices.shape[1] == 11
    assert prices.index.is_monotonic_increasing
    daily, monthly = returns_from_prices(prices)
    assert list(monthly.index) == [pd.Timestamp("2020-02-29"), pd.Timestamp("2020-03-31")]
    Universe("x", daily, monthly)


def test_compustat_min_names_drops_thin_dates(compustat_file):
    assert load_index_prices(compustat_file, {"indextype": "COMPOSITE"}, min_names=12).empty


def test_compustat_errors(tmp_path, compustat_file):
    with pytest.raises(FileNotFoundError, match="licensed"):
        load_index_prices(tmp_path / "nope.parquet")
    with pytest.raises(ValueError, match="missing columns"):
        load_index_prices(compustat_file, {"indexcat": "S&P"})


def test_universe_requires_matching_assets():
    a = pd.DataFrame(np.zeros((2, 2)), columns=["x", "y"])
    with pytest.raises(ValueError):
        Universe("bad", a, a[["x"]])


GOOD = "DATE,V\n2019-01-01,5\n"


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = {
                "/good": GOOD,
                "/agent": self.headers["User-Agent"],
                "/html": "<html>down for maintenance</html>",
            }.get(self.path, "")
            self.send_response(404 if self.path == "/missing" else 200)
            self.send_header("Content-Length", str(len(body) + (self.path == "/cut") * 99))
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def test_download_keeps_the_default_user_agent(server, tmp_path):
    # FRED does not answer the custom User-Agent this package used to send.
    assert cached_table(f"{server}/agent", tmp_path / "a", str).startswith("Python-urllib/")


def test_download_is_cached(server, tmp_path):
    path = tmp_path / "fred" / "a.csv"
    first = cached_table(f"{server}/good", path, parse_fred_csv)
    again = cached_table(f"{server}/missing", path, parse_fred_csv)  # served from the cache
    pd.testing.assert_series_equal(first, again)


@pytest.mark.parametrize(
    ("page", "error"),
    [("missing", OSError), ("cut", OSError), ("empty", ValueError), ("html", ValueError)],
)
def test_bad_download_names_the_url_and_keeps_the_cached_file(server, tmp_path, page, error):
    path = tmp_path / "a.csv"
    path.write_text(GOOD, encoding="utf-8")
    with pytest.raises(error, match=f"{server}/{page}"):
        cached_table(f"{server}/{page}", path, parse_fred_csv, refresh=True)
    assert path.read_text(encoding="utf-8") == GOOD


def test_bad_zip_is_reported(server, tmp_path):
    with pytest.raises(ValueError, match="unexpected content"):
        cached_table(f"{server}/html", tmp_path / "a.csv", parse_french_csv, unzip=True)
