import pandas as pd
import numpy as np
import json
from pathlib import Path

ROW = 0  # choose any validation row index

ROOT = Path(__file__).resolve().parent
TOP64_JSON = ROOT / "top64_waps.json"
VAL_CSV = ROOT / "datasets" / "validationData.csv"   # <-- match your project
OUT_H = ROOT / "uji_test_sample.h"

val = pd.read_csv(VAL_CSV)

with open(TOP64_JSON, "r", encoding="utf-8") as f:
    top64_cols = json.load(f)sda

# Raw RSSI values as stored in CSV (includes 100 for "not seen")
raw = val.loc[ROW, top64_cols].to_numpy(dtype=np.int16)

# Safely read numeric labels (kills the Pylance warning)
building = int(val.at[ROW, "BUILDINGID"])
floor    = int(val.at[ROW, "FLOOR"])

# Combined building+floor label (same scheme as your training: B*10 + F)
expected_combo = building * 10 + floor

with open(OUT_H, "w", encoding="utf-8") as f:
    f.write("#pragma once\n#include <stdint.h>\n\n")
    f.write("#define UJI_TEST_FEATURES 64\n")
    f.write("static const int16_t UJI_TEST_RAW[UJI_TEST_FEATURES] = {\n  ")
    f.write(", ".join(str(int(x)) for x in raw))
    f.write("\n};\n")
    f.write(f"static const int32_t UJI_TEST_EXPECTED_COMBO = {expected_combo};\n")

print("Wrote", OUT_H, "expected_combo=", expected_combo)