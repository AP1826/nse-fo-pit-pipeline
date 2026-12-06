import os
import time
import random
import sqlite3
import zipfile
import logging
import argparse
from pathlib import Path
from datetime import date, datetime, timezone
import requests
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

UDIFF_CUTOVER = date(2024, 7, 8)
REQUEST_DELAY_SEC = (1.0, 2.0)
TIMEOUT_SEC = 25

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/all-reports-derivatives",
}

UDIFF_INST_MAP = {"STO": "OPTSTK", "STF": "FUTSTK", "IDO": "OPTIDX", "IDF": "FUTIDX"}

CANONICAL_COLS = [
    "trade_date", "symbol_pit", "instrument", "expiry_date", "strike_pit",
    "option_type", "open", "high", "low", "close", "settle_pr", "contracts",
    "volume_qty", "val_inr", "oi", "chg_in_oi", "lot_size_pit", "spot_close",
    "is_fo_ban", "source_format",
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("nse_fo_pit")


def init_state_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS daily_jobs (
            trade_date TEXT PRIMARY KEY,
            status TEXT,
            rows_written INTEGER,
            updated_at TEXT
        )
        """
    )
    conn.commit()
    return conn


def load_equity_pit_panel(zip_path: Path, start_date: date, end_date: date) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open("Close.parquet") as f:
            df = pd.read_parquet(f)

    lower_cols = {c.lower(): c for c in df.columns}
    if any(k in lower_cols for k in ("symbol", "ticker")) and any(
        k in lower_cols for k in ("date", "trade_date", "timestamp")
    ):
        d_col = next(lower_cols[k] for k in ("trade_date", "date", "timestamp") if k in lower_cols)
        s_col = next(lower_cols[k] for k in ("symbol", "ticker") if k in lower_cols)
        c_col = next(lower_cols[k] for k in ("close", "spot_close", "price") if k in lower_cols)
        panel = df[[d_col, s_col, c_col]].rename(
            columns={d_col: "trade_date", s_col: "symbol_pit", c_col: "spot_close"}
        )
    else:
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        panel = df.stack().rename("spot_close").reset_index()
        panel.columns = ["trade_date", "symbol_pit", "spot_close"]

    panel["trade_date"] = pd.to_datetime(panel["trade_date"]).dt.date
    panel["symbol_pit"] = panel["symbol_pit"].astype(str).str.strip().str.upper()
    panel = panel.dropna(subset=["spot_close"])
    panel = panel[(panel["trade_date"] >= start_date) & (panel["trade_date"] <= end_date)]
    log.info("Equity PIT panel: %d rows | %d days", len(panel), panel["trade_date"].nunique())
    return panel


def get_bhavcopy_url(d: date) -> tuple[str, str]:
    if d >= UDIFF_CUTOVER:
        return (
            f"https://nsearchives.nseindia.com/content/fo/"
            f"BhavCopy_NSE_FO_0_0_0_{d.strftime('%Y%m%d')}_F_0000.csv.zip",
            "UDIFF",
        )
    mon = d.strftime("%b").upper()
    ddmonyyyy = d.strftime("%d%b%Y").upper()
    return (
        f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/"
        f"{d.year}/{mon}/fo{ddmonyyyy}bhav.csv.zip",
        "LEGACY",
    )


def fetch_raw_zip(session: requests.Session, raw_dir: Path, d: date) -> tuple[Path | None, str, str]:
    url, fmt = get_bhavcopy_url(d)
    local_path = raw_dir / str(d.year) / f"{d.isoformat()}_{fmt}.csv.zip"
    local_path.parent.mkdir(parents=True, exist_ok=True)

    if local_path.exists() and local_path.stat().st_size > 200:
        return local_path, fmt, "OK"

    for attempt in range(3):
        time.sleep(random.uniform(*REQUEST_DELAY_SEC))
        try:
            resp = session.get(url, headers=HEADERS, timeout=TIMEOUT_SEC)
            if resp.status_code == 404:
                return None, fmt, "MISSING_404"
            if resp.status_code in (403, 429):
                log.warning("HTTP %s on %s (attempt %d/3)", resp.status_code, d, attempt + 1)
                time.sleep(5 * (attempt + 1))
                continue
            resp.raise_for_status()
            if resp.content[:2] != b"PK":
                return None, fmt, "NOT_ZIP"
            local_path.write_bytes(resp.content)
            return local_path, fmt, "OK"
        except requests.RequestException as e:
            log.warning("Request error on %s (attempt %d/3): %s", d, attempt + 1, e)
            time.sleep(4 * (attempt + 1))

    return None, fmt, "BLOCKED_OR_ERROR"


def fetch_fo_ban_set(session: requests.Session, d: date) -> set[str]:
    url = f"https://nsearchives.nseindia.com/archives/fo/sec_ban/fo_secban_{d.strftime('%d%m%Y')}.csv"
    try:
        resp = session.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200 or "Securities in Ban" not in resp.text:
            return set()
        banned = set()
        for line in resp.text.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit():
                banned.add(parts[1].upper())
        return banned
    except requests.RequestException:
        return set()


def parse_and_normalize(zip_path: Path, fmt: str, expected_date: date) -> pd.DataFrame | None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        with zf.open(csv_name) as f:
            raw = pd.read_csv(f, dtype=str, low_memory=False)

    raw.columns = [c.strip() for c in raw.columns]

    if fmt == "LEGACY":
        file_dates = pd.to_datetime(raw["TIMESTAMP"].str.strip(), format="mixed").dt.date
        if file_dates.iloc[0] != expected_date:
            return None
        df = pd.DataFrame({
            "trade_date": file_dates,
            "symbol_pit": raw["SYMBOL"].str.strip().str.upper(),
            "instrument": raw["INSTRUMENT"].str.strip().str.upper(),
            "expiry_date": pd.to_datetime(raw["EXPIRY_DT"].str.strip(), format="mixed").dt.date,
            "strike_pit": pd.to_numeric(raw["STRIKE_PR"], errors="coerce"),
            "option_type": raw["OPTION_TYP"].str.strip().str.upper().replace({"XX": None, "": None}),
            "open": pd.to_numeric(raw["OPEN"], errors="coerce"),
            "high": pd.to_numeric(raw["HIGH"], errors="coerce"),
            "low": pd.to_numeric(raw["LOW"], errors="coerce"),
            "close": pd.to_numeric(raw["CLOSE"], errors="coerce"),
            "settle_pr": pd.to_numeric(raw["SETTLE_PR"], errors="coerce"),
            "contracts": pd.to_numeric(raw["CONTRACTS"], errors="coerce"),
            "volume_qty": pd.NA,
            "val_inr": pd.to_numeric(raw["VAL_INLAKH"], errors="coerce") * 100_000.0,
            "oi": pd.to_numeric(raw["OPEN_INT"], errors="coerce"),
            "chg_in_oi": pd.to_numeric(raw["CHG_IN_OI"], errors="coerce"),
            "lot_size_pit": pd.NA,
            "source_format": "LEGACY",
        })
    else:
        file_dates = pd.to_datetime(raw["TradDt"].str.strip(), format="mixed").dt.date
        if file_dates.iloc[0] != expected_date:
            return None
        lot = pd.to_numeric(raw["NewBrdLotQty"], errors="coerce")
        qty = pd.to_numeric(raw["TtlTradgVol"], errors="coerce")
        df = pd.DataFrame({
            "trade_date": file_dates,
            "symbol_pit": raw["TckrSymb"].str.strip().str.upper(),
            "instrument": raw["FinInstrmTp"].str.strip().str.upper().map(UDIFF_INST_MAP).fillna(raw["FinInstrmTp"]),
            "expiry_date": pd.to_datetime(raw["XpryDt"].str.strip(), format="mixed").dt.date,
            "strike_pit": pd.to_numeric(raw["StrkPric"], errors="coerce"),
            "option_type": raw["OptnTp"].str.strip().str.upper().replace({"": None, "NAN": None}),
            "open": pd.to_numeric(raw["OpnPric"], errors="coerce"),
            "high": pd.to_numeric(raw["HghPric"], errors="coerce"),
            "low": pd.to_numeric(raw["LwPric"], errors="coerce"),
            "close": pd.to_numeric(raw["ClsPric"], errors="coerce"),
            "settle_pr": pd.to_numeric(raw["SttlmPric"], errors="coerce"),
            "volume_qty": qty,
            "lot_size_pit": lot,
            "contracts": (qty / lot).where(lot > 0),
            "val_inr": pd.to_numeric(raw["TtlTrfVal"], errors="coerce"),
            "oi": pd.to_numeric(raw["OpnIntrst"], errors="coerce"),
            "chg_in_oi": pd.to_numeric(raw["ChngInOpnIntrst"], errors="coerce"),
            "source_format": "UDIFF",
        })

    return df[df["instrument"].isin(["OPTSTK", "FUTSTK"])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--equity-zip", type=Path, default=Path("work/nifty200_audit_small.zip"))
    parser.add_argument("--out-dir", type=Path, default=Path("work/eod_fo_pit_parquet"))
    parser.add_argument("--raw-dir", type=Path, default=Path("work/raw_tmp"))
    parser.add_argument("--state-db", type=Path, default=Path("work/state/step1_state.sqlite"))
    parser.add_argument("--start-date", type=str, default="2021-12-01")
    parser.add_argument("--end-date", type=str, default=date.today().isoformat())
    parser.add_argument("--max-days", type=int, default=350)
    args = parser.parse_args()

    start_d = date.fromisoformat(args.start_date)
    end_d = date.fromisoformat(args.end_date)

    conn = init_state_db(args.state_db)
    pit_panel = load_equity_pit_panel(args.equity_zip, start_d, end_d)

    done_dates = {
        r[0] for r in conn.execute("SELECT trade_date FROM daily_jobs WHERE status = 'OK'").fetchall()
    }
    pending = [d for d in sorted(pit_panel["trade_date"].unique()) if d.isoformat() not in done_dates]
    batch = pending[: args.max_days]
    log.info("Pending: %d | Running batch of: %d days", len(pending), len(batch))

    if not batch:
        log.info("Nothing pending. Exiting cleanly.")
        return

    pit_by_date = {d: grp[["symbol_pit", "spot_close"]] for d, grp in pit_panel.groupby("trade_date")}

    session = requests.Session()
    proxy_url = os.getenv("PROXY_URL", "").strip()
    if proxy_url:
        session.proxies.update({"http": proxy_url, "https": proxy_url})

    consecutive_blocks = 0
    for idx, d in enumerate(batch, 1):
        now_utc = datetime.now(timezone.utc).isoformat()
        zip_path, fmt, status = fetch_raw_zip(session, args.raw_dir, d)

        if status != "OK" or zip_path is None:
            conn.execute("INSERT OR REPLACE INTO daily_jobs VALUES (?, ?, 0, ?)", (d.isoformat(), status, now_utc))
            conn.commit()
            if status == "BLOCKED_OR_ERROR":
                consecutive_blocks += 1
                if consecutive_blocks >= 5:
                    log.error("5 consecutive blocks/errors — stopping batch early so completed files sync to Drive.")
                    break
            continue

        consecutive_blocks = 0
        fo_df = parse_and_normalize(zip_path, fmt, d)
        if fo_df is None:
            conn.execute("INSERT OR REPLACE INTO daily_jobs VALUES (?, 'DATE_MISMATCH', 0, ?)", (d.isoformat(), now_utc))
            conn.commit()
            continue

        merged = fo_df.merge(pit_by_date[d], on="symbol_pit", how="inner")
        ban_set = fetch_fo_ban_set(session, d)
        merged["is_fo_ban"] = merged["symbol_pit"].isin(ban_set)
        merged = merged[CANONICAL_COLS]

        part_dir = args.out_dir / f"year={d.year}" / f"month={d.month:02d}"
        part_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.Table.from_pandas(merged, preserve_index=False),
            part_dir / f"fo_pit_{d.isoformat()}.parquet",
            compression="zstd",
        )
        zip_path.unlink(missing_ok=True)

        conn.execute("INSERT OR REPLACE INTO daily_jobs VALUES (?, 'OK', ?, ?)", (d.isoformat(), len(merged), now_utc))
        conn.commit()

        if idx % 25 == 0 or idx == len(batch):
            log.info("[%d/%d] %s (%s): wrote %d rows", idx, len(batch), d, fmt, len(merged))


if __name__ == "__main__":
    main()
