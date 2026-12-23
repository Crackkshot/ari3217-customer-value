"""Read the pinned online retail export. Identifiers remain pseudonymous."""

import hashlib
import os
from pathlib import Path
import pandas as pd
import pyarrow as pa
from pyarrow import csv
from .config import load_config
from .validation import validate_lines

EXCLUDED = set("ADJUST ADJUST2 B C2 CRUK D DOT GIFT M PADS POST S TEST001 TEST002 m".split()) | {"BANK CHARGES"}


def get_raw(config):
    spec = config["data"]
    path = Path(spec["directory"], "raw", "online_retail_ii", spec["raw_file"])
    if path.is_file():
        return path
    raise FileNotFoundError("Run python scripts/acquire.py first")


def pseudonym(customer_id, key):
    mac = hashlib.blake2b(key=key, digest_size=4)
    mac.update(f"{int(customer_id)}".encode("ascii"))
    return f"c{mac.hexdigest()}"


def load_lines(config=None):
    config = config or load_config()
    limits = config["data"]
    key = os.environ["CUSTOMER_PSEUDONYM_KEY"].encode()
    if not key:
        raise ValueError("Empty pseudonym key")
    kinds = dict.fromkeys(["Invoice", "StockCode", "Description", "Country"], pa.string())
    kinds.update({"Price": pa.float64(), "Quantity": pa.int32(), "Customer ID": pa.float64()})
    frame = csv.read_csv(get_raw(config), convert_options=csv.ConvertOptions(column_types=kinds)).to_pandas()
    frame.columns = "invoice stock_code description quantity ts price customer_no country".split()
    frame = frame.loc[
        frame.ts.between(pd.Timestamp(limits["window_start"]), pd.Timestamp(limits["window_end"]), inclusive="left")
    ].reset_index(drop=True)
    breaks = frame.index[frame.ts.diff().lt(-pd.Timedelta(days=1))]
    if breaks.empty:
        raise ValueError("Missing sheet transition")
    boundary = breaks[0]
    frame["dup_sheet"] = frame.ts.le(frame.ts.iloc[:boundary].max()) & (frame.index >= boundary)
    ids = frame.pop("customer_no")
    frame["customer"] = ids.map({i: pseudonym(i, key) for i in ids.dropna().unique()})
    frame.description = frame.description.str.replace(r"(?i)\bby\s+[a-z]+\b", "by [staff]", regex=True)
    frame["is_product"] = ~frame.stock_code.isin(EXCLUDED) & ~frame.stock_code.str.startswith("gift_0001")
    frame["is_cancel"] = frame.invoice.str[0].eq("C")
    frame["value"] = frame.price.mul(frame.quantity)
    return frame.astype(dict.fromkeys(["customer", "country", "stock_code"], "category"))


def clean_lines(raw):
    return raw.loc[raw.dup_sheet.eq(False)].reset_index(drop=True)


def load_clean_lines(config=None):
    result = clean_lines(load_lines(config))
    validate_lines(result)
    return result
