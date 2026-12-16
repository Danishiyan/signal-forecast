"""Export 12 held-out traces per receiver speed for the local web app."""
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
examples = {}
for speed in ("5", "15", "22.5", "30", "40"):
    data = np.load(root / "phase9" / f"200_{speed}.npz")["data"]
    examples[speed] = data[:12,:9].astype(float).round(4).tolist()
(root / 'web' / 'examples.json').write_text(json.dumps(examples))
