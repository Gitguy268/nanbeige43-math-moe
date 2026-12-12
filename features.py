"""Cache answer-token states once so training fits in unified memory."""
import json
import random
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

TRAIN, VALID = 256, 32
INSTRUCTION = "Solve step by step. End with #### followed by the number."


def prompt(tokenizer, question):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question + "\n" + INSTRUCTION}],
        add_generation_prompt=True, enable_thinking=False, tokenize=True,
    )


def main(root):
    mx.set_cache_limit(512 << 20)
    model, tok = load(str(root / "q4"))
    rows = (root / "train.jsonl").read_text().splitlines()
    random.Random(43).shuffle(rows)
    examples = []
    for row in rows:
        item = json.loads(row)
        inputs = prompt(tok, item["question"])
        answer = re.sub(r"<<.*?>>", "", item["answer"])
        targets = tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id]
        if len(inputs) + len(targets) <= 192:
            examples.append((inputs, targets))
        if len(examples) == TRAIN + VALID:
            break
    print(tok.decode(examples[0][0]), len(examples))
    start = time.monotonic()
    for split, data in [("valid", examples[:VALID]), ("train", examples[VALID:])]:
        states, labels = [], []
        for i, (inputs, targets) in enumerate(data, 1):
            ids = mx.array([inputs + targets[:-1]])
            h = model.model(ids)[0, len(inputs) - 1:]
            mx.eval(h)
            assert h.shape == (len(targets), 3072)
            states.append(h)
            labels.extend(targets)
            if i % 16 == 0:
                print(split, i, len(labels), "targets", round(time.monotonic() - start, 1), "s")
        mx.save_safetensors(str(root / f"{split}.safetensors"),
                            {"x": mx.concatenate(states), "y": mx.array(labels)})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
