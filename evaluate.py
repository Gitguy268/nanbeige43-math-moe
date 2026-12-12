"""Small paired generation check using the first 16 GSM8K test problems."""
import json
import re
import sys
from pathlib import Path

import mlx.core as mx
from mlx_lm import batch_generate, load

from features import prompt


def last_number(text):
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(numbers[-1]) if numbers else None


def main(root, name):
    assert name in ("q4", "release")
    assert last_number("3 + 997 = 1,000.") == 1000 and last_number("none") is None
    mx.set_cache_limit(512 << 20)
    model, tok = load(str(root / name), trust_remote_code=(name == "release"))
    rows = [json.loads(row) for row in (root / "test.jsonl").read_text().splitlines()[:16]]
    prompts = [prompt(tok, row["question"]) for row in rows]
    response = batch_generate(model, tok, prompts, max_tokens=192, verbose=True)
    expected = [last_number(row["answer"]) for row in rows]
    actual = [last_number(text) for text in response.texts]
    correct = sum(a == b for a, b in zip(actual, expected, strict=True))
    print(name, correct, "of", len(rows), actual, expected)
    (root / f"{name}-answers.json").write_text(json.dumps(response.texts, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
