import time, random, sqlite3, zipfile
from pathlib import Path
from datetime import date, datetime, timezone
import requests, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

BASE = Path("/content/drive/MyDrive/NSE200_PIT_Lake")
EQUITY_ZIP = BASE / "inputs/nifty200_audit_small.zip"
OUT_DIR = BASE / "eod_fo_pit_parquet"
STATE_DB = BASE / "state/step1_state.sqlite"
RAW_DIR = Path("/tmp/nse_raw")

START_DATE = date(2021, 12, 1)
END_DATE = date.today()
UDIFF_CUTOVER = date(2024, 7, 8)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/128.0.0.0 Safari/537.36",
    "Referer": "https://www.nseindia.com/all-reports-derivatives",
}
UDIFF_INST = {"STO": "OPTSTK", "STF": "FUTSTK", "IDO": "OPTIDX", "IDF": "FUTIDX"}
COLS = [
    "trade_date", "symbol_pit", "instrument", "expiry_date", "strike_pit", "option_type",
    "open", "high", "low", "close", "settle_pr", "contracts", "volume_qty", "val_inr",
    "oi", "chg_in_oi", "lot_size_pit", "spot_close", "is_fo_ban", "source_format",
]

STATE_DB.parent.mkdir(parents=True, exist_ok=True)
conn = sqlite3.connect(STATE_DB)
conn.execute("CREATE TABLE IF NOT EXISTS daily_jobs (trade_date TEXT PRIMARY KEY, status TEXT, rows_written INT, updated_at TEXT)")

# 1. Load equity PIT panel
with zipfile.ZipFile(EQUITY_ZIP) as zf, zf.open("Close.parquet") as f:
    df = pd.read_parquet(f)
if not isinstance(df.index, pd.DatetimeIndex):
    df.index = pd.to_datetime(df.index)
panel = df.stack().rename("spot_close").reset_index()
panel.columns = ["trade_date", "symbol_pit", "spot_close"]
panel["trade_date"] = pd.to_datetime(panel["trade_date"]).dt.date
panel["symbol_pit"] = panel["symbol_pit"].astype(str).str.strip().str.upper()
panel = panel.dropna(subset=["spot_close"])
panel = panel[(panel["trade_date"] >= START_DATE) & (panel["trade_date"] <= END_DATE)]

done = {r[0] for r in conn.execute("SELECT trade_date FROM daily_jobs WHERE status='OK'").fetchall()}
pending = [d for d in sorted(panel["trade_date"].unique()) if d.isoformat() not in done]
pit_by_date = {d: g[["symbol_pit", "spot_close"]] for d, g in panel.groupby("trade_date")}
print(f"Total pending days: {len(pending)}")

session = requests.Session()
blocks = 0

for i, d in enumerate(pending, 1):
    fmt = "UDIFF" if d >= UDIFF_CUTOVER else "LEGACY"
    url = (
        f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
        if fmt == "UDIFF"
        else f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{d.year}/{d:%b}".upper() + f"/fo{d:%d%b%Y}".upper() + "bhav.csv.zip"
    )
    time.sleep(random.uniform(1.0, 1.8))
    r = session.get(url, headers=HEADERS, timeout=25)
    now = datetime.now(timezone.utc).isoformat()

    if r.status_code == 404 or r.content[:2] != b"PK":
        status = "MISSING_404" if r.status_code == 404 else f"HTTP_{r.status_code}"
        conn.execute("INSERT OR REPLACE INTO daily_jobs VALUES (?, ?, 0, ?)", (d.isoformat(), status, now))
        conn.commit()
        if r.status_code in (403, 429):
            blocks += 1
            if blocks >= 5:
                print("Stopped early: NSE blocked this Colab IP (403/429). Restart runtime to get a fresh IP.")
                break
        continue

    blocks = 0
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zp = RAW_DIR / f"{d.isoformat()}.zip"
    zp.write_bytes(r.content)

    with zipfile.ZipFile(zp) as zf:
        csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        raw = pd.read_csv(zf.open(csv_name), dtype=str, low_memory=False)
    zp.unlink(missing_ok=True)
    raw.columns = [c.strip() for c in raw.columns]

    if fmt == "LEGACY":
        fdt = pd.to_datetime(raw["TIMESTAMP"].str.strip(), format="mixed").dt.date
        if fdt.iloc[0] != d:
            continue
        fo = pd.DataFrame({
            "trade_date": fdt, "symbol_pit": raw["SYMBOL"].str.strip().str.upper(),
            "instrument": raw["INSTRUMENT"].str.strip().str.upper(),
            "expiry_date": pd.to_datetime(raw["EXPIRY_DT"].str.strip(), format="mixed").dt.date,
            "strike_pit": pd.to_numeric(raw["STRIKE_PR"], errors="coerce"),
            "option_type": raw["OPTION_TYP"].str.strip().str.upper().replace({"XX": None, "": None}),
            "open": pd.to_numeric(raw["OPEN"], errors="coerce"), "high": pd.to_numeric(raw["HIGH"], errors="coerce"),
            "low": pd.to_numeric(raw["LOW"], errors="coerce"), "close": pd.to_numeric(raw["CLOSE"], errors="coerce"),
            "settle_pr": pd.to_numeric(raw["SETTLE_PR"], errors="coerce"),
            "contracts": pd.to_numeric(raw["CONTRACTS"], errors="coerce"), "volume_qty": pd.NA,
            "val_inr": pd.to_numeric(raw["VAL_INLAKH"], errors="coerce") * 1e5,
            "oi": pd.to_numeric(raw["OPEN_INT"], errors="coerce"),
            "chg_in_oi": pd.to_numeric(raw["CHG_IN_OI"], errors="coerce"),
            "lot_size_pit": pd.NA, "source_format": "LEGACY",
        })
    else:
        fdt = pd.to_datetime(raw["TradDt"].str.strip(), format="mixed").dt.date
        if fdt.iloc[0] != d:
            continue
        lot = pd.to_numeric(raw["NewBrdLotQty"], errors="coerce")
        qty = pd.to_numeric(raw["TtlTradgVol"], errors="coerce")
        fo = pd.DataFrame({
            "trade_date": fdt, "symbol_pit": raw["TckrSymb"].str.strip().str.upper(),
            "instrument": raw["FinInstrmTp"].str.strip().str.upper().map(UDIFF_INST).fillna(raw["FinInstrmTp"]),
            "expiry_date": pd.to_datetime(raw["XpryDt"].str.strip(), format="mixed").dt.date,
            "strike_pit": pd.to_numeric(raw["StrkPric"], errors="coerce"),
            "option_type": raw["OptnTp"].str.strip().str.upper().replace({"": None, "NAN": None}),
            "open": pd.to_numeric(raw["OpnPric"], errors="coerce"), "high": pd.to_numeric(raw["HghPric"], errors="coerce"),
            "low": pd.to_numeric(raw["LwPric"], errors="coerce"), "close": pd.to_numeric(raw["ClsPric"], errors="coerce"),
            "settle_pr": pd.to_numeric(raw["SttlmPric"], errors="coerce"),
            "volume_qty": qty, "lot_size_pit": lot, "contracts": (qty / lot).where(lot > 0),
            "val_inr": pd.to_numeric(raw["TtlTrfVal"], errors="coerce"),
            "oi": pd.to_numeric(raw["OpnIntrst"], errors="coerce"),
            "chg_in_oi": pd.to_numeric(raw["ChngInOpnIntrst"], errors="coerce"), "source_format": "UDIFF",
        })

    fo = fo[fo["instrument"].isin(["OPTSTK", "FUTSTK"])]
    merged = fo.merge(pit_by_date[d], on="symbol_pit", how="inner")

    # Best-effort F&O ban flag
    ban_set = set()
    try:
        br = session.get(f"https://nsearchives.nseindia.com/archives/fo/sec_ban/fo_secban_{d:%d%m%Y}.csv", headers=HEADERS, timeout=8)
        if br.status_code == 200 and "Securities in Ban" in br.text:
            for ln in br.text.splitlines():
                p = [x.strip() for x in ln.split(",")]
                if len(p) >= 2 and p[0].isdigit():
                    ban_set.add(p[1].upper())
    except Exception:
        pass
    merged["is_fo_ban"] = merged["symbol_pit"].isin(ban_set)

    pdir = OUT_DIR / f"year={d.year}" / f"month={d.month:02d}"
    pdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(merged[COLS], preserve_index=False), pdir / f"fo_pit_{d.isoformat()}.parquet", compression="zstd")
    conn.execute("INSERT OR REPLACE INTO daily_jobs VALUES (?, 'OK', ?, ?)", (d.isoformat(), len(merged), now))
    conn.commit()
    if i % 25 == 0 or i == len(pending):
        print(f"[{i}/{len(pending)}] {d} ({fmt}): {len(merged)} rows saved")
