"""Only the trusted launcher reads the label file. Pi has no file tools."""
import json
from pathlib import Path

root = Path("/data/bird/train")
questions = {t["id"]: t for t in map(json.loads, (root / "tasks.jsonl").read_text().splitlines())}
labels = json.loads((root / "gold.json").read_text())
print(json.dumps([dict(questions[k], reference=labels[k])
                  for k in ("train-1", "train-6100", "train-3100", "train-500")]))
