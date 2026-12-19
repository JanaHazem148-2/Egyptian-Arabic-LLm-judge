import hashlib
import json
from pathlib import Path
def prompt_key(judge_name: str, prompt_text: str, item_key: str = "") -> str:
    """Cache key for one judge output: hash of (judge name, exact prompt text, item identity).

    Keying on the rendered prompt (not just the item id) means a re-run skips an item only when the
    very same judge saw the very same prompt, so changing a prompt template or a judge model
    invalidates exactly the affected entries. The optional item key keeps two distinct items that
    render to identical prompt text (possible on toy data) from sharing one cache row.
    """
    h = hashlib.sha256()
    h.update(str(judge_name).encode("utf-8"))
    h.update(b"\x00")
    h.update(str(prompt_text).encode("utf-8"))
    h.update(b"\x00")
    h.update(str(item_key).encode("utf-8"))
    return h.hexdigest()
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
    def __len__(self):
        return len(self.rows)
    def get(self, key):
        return self.rows[key]
    def rows_for_item(self, item_id):
        """All cached rows for one item (there can be several if the prompt changed)."""
        return [r for r in self.rows.values() if r.get("item_id") == item_id]
    def put(self, row):
        """row must contain a 'key' field."""
        self.rows[row["key"]] = row
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
