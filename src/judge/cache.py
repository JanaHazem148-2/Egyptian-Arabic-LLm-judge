import json
from pathlib import Path


class JsonlCache:
    """Append-only cache keyed by a string. Lets a Colab run resume after a disconnect."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = {}
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        r = json.loads(line)
                        self.rows[r["key"]] = r

    def __contains__(self, key):
        return key in self.rows

    def get(self, key):
        return self.rows[key]

    def put(self, row):
        """row must contain a 'key' field."""
        self.rows[row["key"]] = row
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
