import os
import time
import sqlite3
import logging
import argparse
from pathlib import Path
from datetime import date, datetime, timezone
import requests
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DHAN_ROLLING_URL = "https://api.dhan.co/v2/charts/rollingoption"
SCRIP_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"

REQUIRED_FIELDS = ["open", "high", "low", "close", "iv", "volume", "strike", "oi", "spot"]

# Core NSE F&O Index underlying securityIds on DhanHQ
INDEX_SECURITY_IDS = {
    "NIFTY": "13",
    "BANKNIFTY": "25",
    "FINNIFTY": "27",
    "MIDCPNIFTY": "442",
}

STOCK_STRIKES = [f"ATM{i:+d}" if i != 0 else "ATM" for i in range(-3, 4)]    # ATM-3 .. ATM+3
INDEX_STRIKES = [f"ATM{i:+d}" if i != 0 else "ATM" for i in range(-10, 11)]  # ATM-10 .. ATM+10

MIN_CALL_INTERVAL = 0.22  # ~4.5 req/sec (safely under DhanHQ's 5 req/sec Data API cap)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("dhan_intraday")


def init_state_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS dhan_jobs (
            instrument TEXT,
            symbol TEXT,
            trade_date TEXT,
            status TEXT,
            rows_written INTEGER,
            updated_at TEXT,
            PRIMARY KEY (instrument, symbol, trade_date)
        )
        """
    )
    conn.commit()
    return conn


def load_stock_security_map(cache_path: Path) -> dict[str, str]:
    """Downloads DhanHQ compact scrip master and maps NSE equity symbols -> securityId."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not cache_path.exists():
        log.info("Downloading DhanHQ scrip master CSV...")
        r = requests.get(SCRIP_MASTER_URL, timeout=60)
        r.raise_for_status()
        cache_path.write_bytes(r.content)

    df = pd.read_csv(
        cache_path,
        usecols=lambda c: c in {
            "SEM_EXM_EXCH_ID", "SEM_SEGMENT", "SEM_SMST_SECURITY_ID",
            "SEM_INSTRUMENT_NAME", "SEM_TRADING_SYMBOL",
        },
        dtype=str,
        low_memory=False,
    )
    eq = df[
        (df["SEM_EXM_EXCH_ID"].str.strip() == "NSE")
        & (df["SEM_SEGMENT"].str.strip() == "E")
        & (df["SEM_INSTRUMENT_NAME"].str.strip() == "EQUITY")
    ].copy()

    eq["sym_clean"] = (
        eq["SEM_TRADING_SYMBOL"]
        .str.strip()
        .str.upper()
        .str.replace("-EQ$", "", regex=True)
    )
    eq = eq.drop_duplicates(subset=["sym_clean"], keep="first")
    sec_map = dict(zip(eq["sym_clean"], eq["SEM_SMST_SECURITY_ID"].str.strip()))
    log.info("Loaded %d NSE equity securityIds from Dhan scrip master", len(sec_map))
    return sec_map


def build_task_list(
    mode: str,
    eod_dir: Path,
    start_d: date,
    end_d: date,
    top_n_stocks: int,
    indices: list[str],
    sec_map: dict[str, str],
) -> list[tuple[str, str, str, date]]:
    """
    Returns ordered list of (instrument, symbol, security_id, trade_date).
    Uses Step 1 EOD Parquet files for exact trading calendar and active stock F&O universe.
    """
    pq_files = sorted(eod_dir.rglob("fo_pit_*.parquet"))
    if not pq_files:
        raise FileNotFoundError(f"No Step 1 Parquet files found in {eod_dir}")

    # Collect trading dates and stock turnover from Step 1 EOD data
    trading_dates: set[date] = set()
    stock_day_pairs: list[tuple[str, date]] = []
    stock_turnover: dict[str, float] = {}

    for fp in pq_files:
        try:
            d = date.fromisoformat(fp.stem.replace("fo_pit_", ""))
        except ValueError:
            continue
        if not (start_d <= d <= end_d):
            continue
        trading_dates.add(d)

        if mode == "stocks":
            df = pd.read_parquet(fp, columns=["symbol_pit", "instrument", "val_inr"])
            opt = df[df["instrument"] == "OPTSTK"]
            if opt.empty:
                continue
            grp = opt.groupby("symbol_pit", as_index=False)["val_inr"].sum()
            for sym, val in zip(grp["symbol_pit"], grp["val_inr"]):
                if sym in sec_map:
                    stock_day_pairs.append((sym, d))
                    stock_turnover[sym] = stock_turnover.get(sym, 0.0) + (float(val) if pd.notna(val) else 0.0)

    sorted_dates = sorted(trading_dates, reverse=True)  # Most recent dates first

    if mode == "indices":
        tasks = []
        for sym in indices:
            sid = INDEX_SECURITY_IDS.get(sym.upper())
            if not sid:
                log.warning("Unknown index %s, skipping", sym)
                continue
            for d in sorted_dates:
                tasks.append(("OPTIDX", sym.upper(), sid, d))
        return tasks

    # Stocks mode: rank by total EOD option turnover so most liquid names download first
    ranked_symbols = sorted(stock_turnover.keys(), key=lambda s: stock_turnover[s], reverse=True)
    if top_n_stocks > 0:
        ranked_symbols = ranked_symbols[:top_n_stocks]
    allowed = set(ranked_symbols)
    rank_idx = {s: i for i, s in enumerate(ranked_symbols)}

    filtered = [
        ("OPTSTK", sym, sec_map[sym], d)
        for (sym, d) in stock_day_pairs
        if sym in allowed
    ]
    # Sort by liquidity rank first, then newest date first
    filtered.sort(key=lambda x: (rank_idx[x[1]], -x[3].toordinal()))
    log.info("Prepared %d stock-day tasks across %d liquid stocks", len(filtered), len(allowed))
    return filtered


class TokenExpiredError(Exception):
    pass


def fetch_rolling_leg(
    session: requests.Session,
    headers: dict[str, str],
    security_id: str,
    instrument: str,
    expiry_flag: str,
    strike: str,
    opt_type: str,
    trade_date: date,
    interval: str,
    last_call_ts: list[float],
) -> tuple[list[dict], int]:
    """Fetches one (strike, option_type, trade_date) leg. Returns (rows, api_calls_used)."""
    payload = {
        "exchangeSegment": "NSE_FNO",
        "interval": interval,
        "securityId": str(security_id),
        "instrument": instrument,
        "expiryFlag": expiry_flag,
        "expiryCode": 1,
        "strike": strike,
        "drvOptionType": opt_type,
        "requiredData": REQUIRED_FIELDS,
        "fromDate": trade_date.isoformat(),
        "toDate": trade_date.isoformat(),
    }

    calls = 0
    for attempt in range(4):
        elapsed = time.monotonic() - last_call_ts[0]
        if elapsed < MIN_CALL_INTERVAL:
            time.sleep(MIN_CALL_INTERVAL - elapsed)
        last_call_ts[0] = time.monotonic()
        calls += 1

        try:
            resp = session.post(DHAN_ROLLING_URL, headers=headers, json=payload, timeout=25)
        except requests.RequestException as e:
            log.warning("Network error (%s %s %s): %s", security_id, strike, trade_date, e)
            time.sleep(2 * (attempt + 1))
            continue

        if resp.status_code == 401:
            raise TokenExpiredError("HTTP 401: DHAN_ACCESS_TOKEN is invalid or expired (24-hr limit).")
        if resp.status_code == 429 or "RL001" in resp.text:
            wait = 2 * (attempt + 1)
            log.warning("Rate limited (429/RL001), backing off %ds...", wait)
            time.sleep(wait)
            continue
        if resp.status_code != 200:
            log.warning("HTTP %s for %s %s %s: %s", resp.status_code, security_id, strike, trade_date, resp.text[:160])
            return [], calls

        body = resp.json()
        leg_key = "ce" if opt_type == "CALL" else "pe"
        leg = (body.get("data") or {}).get(leg_key)
        if not leg or not leg.get("timestamp"):
            return [], calls

        ts_list = leg["timestamp"]
        n = len(ts_list)
        rows = []
        for i in range(n):
            rows.append({
                "timestamp_epoch": ts_list[i],
                "rel_strike": strike,
                "option_type": "CE" if opt_type == "CALL" else "PE",
                "expiry_flag": expiry_flag,
                "strike_price": leg.get("strike", [None] * n)[i],
                "spot": leg.get("spot", [None] * n)[i],
                "open": leg.get("open", [None] * n)[i],
                "high": leg.get("high", [None] * n)[i],
                "low": leg.get("low", [None] * n)[i],
                "close": leg.get("close", [None] * n)[i],
                "volume": leg.get("volume", [None] * n)[i],
                "oi": leg.get("oi", [None] * n)[i],
                "iv": leg.get("iv", [None] * n)[i],
            })
        return rows, calls

    return [], calls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["indices", "stocks"], required=True)
    parser.add_argument("--interval", default="1")
    parser.add_argument("--start-date", default="2021-12-01")
    parser.add_argument("--end-date", default=date.today().isoformat())
    parser.add_argument("--top-n-stocks", type=int, default=50, help="0 = all NSE 200 F&O stocks")
    parser.add_argument("--indices", default="NIFTY,BANKNIFTY")
    parser.add_argument("--eod-dir", type=Path, default=Path("work/eod_fo_pit_parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("work/dhan_rolling_1m"))
    parser.add_argument("--state-db", type=Path, default=Path("work/state/step2_dhan_state.sqlite"))
    parser.add_argument("--max-calls", type=int, default=45000)
    parser.add_argument("--max-minutes", type=int, default=240)
    args = parser.parse_args()

    token = os.getenv("DHAN_ACCESS_TOKEN", "").strip()
    if not token:
        raise ValueError("DHAN_ACCESS_TOKEN environment variable is missing.")

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "access-token": token,
    }

    conn = init_state_db(args.state_db)
    sec_map = load_stock_security_map(Path("work/api-scrip-master.csv")) if args.mode == "stocks" else {}
    idx_list = [s.strip().upper() for s in args.indices.split(",") if s.strip()]

    all_tasks = build_task_list(
        mode=args.mode,
        eod_dir=args.eod_dir,
        start_d=date.fromisoformat(args.start_date),
        end_d=date.fromisoformat(args.end_date),
        top_n_stocks=args.top_n_stocks,
        indices=idx_list,
        sec_map=sec_map,
    )

    done = {
        (r[0], r[1], r[2])
        for r in conn.execute("SELECT instrument, symbol, trade_date FROM dhan_jobs WHERE status IN ('OK', 'EMPTY')").fetchall()
    }
    pending = [t for t in all_tasks if (t[0], t[1], t[3].isoformat()) not in done]
    log.info("Mode=%s | Total tasks=%d | Pending=%d", args.mode, len(all_tasks), len(pending))

    session = requests.Session()
    start_wall = time.monotonic()
    last_call_ts = [0.0]
    total_calls = 0

    for idx, (inst, sym, sid, d) in enumerate(pending, 1):
        elapsed_min = (time.monotonic() - start_wall) / 60.0
        if total_calls >= args.max_calls or elapsed_min >= args.max_minutes:
            log.info("Budget reached (calls=%d, mins=%.1f). Stopping cleanly for Drive sync.", total_calls, elapsed_min)
            break

        strikes = INDEX_STRIKES if inst == "OPTIDX" else STOCK_STRIKES
        day_rows = []

        try:
            # For indices, probe ATM CALL with WEEK first; fall back to MONTH if no weekly expiry exists
            expiry_flag = "MONTH"
            if inst == "OPTIDX":
                probe_rows, c = fetch_rolling_leg(
                    session, headers, sid, inst, "WEEK", "ATM", "CALL", d, args.interval, last_call_ts
                )
                total_calls += c
                if probe_rows:
                    expiry_flag = "WEEK"
                    day_rows.extend(probe_rows)
                else:
                    expiry_flag = "MONTH"

            for st in strikes:
                for opt_type in ("CALL", "PUT"):
                    if inst == "OPTIDX" and expiry_flag == "WEEK" and st == "ATM" and opt_type == "CALL":
                        continue  # Already fetched during probe
                    rows, c = fetch_rolling_leg(
                        session, headers, sid, inst, expiry_flag, st, opt_type, d, args.interval, last_call_ts
                    )
                    total_calls += c
                    if rows:
                        day_rows.extend(rows)

        except TokenExpiredError as e:
            log.error("%s — stopping cleanly so completed files upload to Drive.", e)
            break

        now_utc = datetime.now(timezone.utc).isoformat()
        if not day_rows:
            conn.execute(
                "INSERT OR REPLACE INTO dhan_jobs VALUES (?, ?, ?, 'EMPTY', 0, ?)",
                (inst, sym, d.isoformat(), now_utc),
            )
            conn.commit()
            continue

        out_df = pd.DataFrame(day_rows)
        out_df.insert(0, "trade_date", d)
        out_df.insert(1, "instrument", inst)
        out_df.insert(2, "symbol", sym)
        out_df["timestamp_ist"] = (
            pd.to_datetime(out_df["timestamp_epoch"], unit="s", utc=True)
            .dt.tz_convert("Asia/Kolkata")
            .dt.tz_localize(None)
        )

        pdir = args.out_dir / f"instrument={inst}" / f"symbol={sym}" / f"year={d.year}"
        pdir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.Table.from_pandas(out_df, preserve_index=False),
            pdir / f"{sym}_{d.isoformat()}.parquet",
            compression="zstd",
        )

        conn.execute(
            "INSERT OR REPLACE INTO dhan_jobs VALUES (?, ?, ?, 'OK', ?, ?)",
            (inst, sym, d.isoformat(), len(out_df), now_utc),
        )
        conn.commit()

        if idx % 10 == 0 or idx == len(pending):
            log.info("[%d/%d] %s %s (%s): %d rows | calls=%d", idx, len(pending), sym, d, expiry_flag, len(out_df), total_calls)


if __name__ == "__main__":
    main()
