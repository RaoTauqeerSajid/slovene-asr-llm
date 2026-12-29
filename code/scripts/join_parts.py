"""Join the parts of a score file that several short jobs wrote (llm_score.py --start A --stop B): scores/<name>.npy, <name>.from<A>.npy, ...
Usage: join_parts.py <name> [<texts.parquet> [<number of texts>]]        writes scores/<name>.npy when the parts cover the whole text table, or its
first texts (5028986: those of the plain lists)"""
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parents[1]
name = sys.argv[1]
total = int(sys.argv[3]) if len(sys.argv) > 3 else pq.ParquetFile(HERE / (sys.argv[2] if len(sys.argv) > 2 else "work/texts.parquet")).metadata.num_rows
main = HERE / f"scores/{name}.npy"
values = np.load(main)
parts = {int(re.search(r"from(\d+)", f.name)[1]): f for f in (HERE / "scores").glob(f"{name}.from*.npy")}
while len(values) in parts:
    values = np.concatenate([values, np.load(parts[len(values)])])
print(name, len(values), "of", total, "texts; parts", sorted(parts))
if len(values) == total:
    assert np.isfinite(values).all()
    np.save(main, values)
