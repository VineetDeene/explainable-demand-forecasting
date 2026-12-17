#!/usr/bin/env python
"""Optional Kaggle download helper. Needs YOUR Kaggle credentials (~/.kaggle/kaggle.json or the
KAGGLE_USERNAME / KAGGLE_KEY environment variables) AND acceptance of the competition rules on
kaggle.com. No credentials are stored or embedded here. Manual download works equally well."""
import shutil, subprocess, sys, zipfile
from pathlib import Path
raw = Path(__file__).resolve().parents[1] / "data" / "raw"
raw.mkdir(parents=True, exist_ok=True)
if shutil.which("kaggle") is None:
    sys.exit("kaggle CLI not found. `pip install kaggle`, or download manually from "
             "https://www.kaggle.com/competitions/m5-forecasting-accuracy/data into data/raw/")
r = subprocess.run(["kaggle", "competitions", "download", "-c", "m5-forecasting-accuracy", "-p", str(raw)])
if r.returncode:
    sys.exit("Download failed (credentials? competition rules not accepted?). Download manually instead.")
z = raw / "m5-forecasting-accuracy.zip"
if z.exists():
    with zipfile.ZipFile(z) as f:
        for n in ("sales_train_validation.csv", "calendar.csv", "sell_prices.csv"):
            f.extract(n, raw)
    z.unlink()
print("Done. Now run: python scripts/validate_data.py")
