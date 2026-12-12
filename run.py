"""Generate from the MLX model using the training prompt format."""
import argparse
from pathlib import Path

from mlx_lm import generate, load

from features import prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--model", default="Lucasgitguy-co/Nanbeige4.3-3B-Math-MoE-4bit")
    parser.add_argument("--revision", help="Hugging Face commit to load")
    args = parser.parse_args()
    # Use the reviewed local implementation, even when weights come from the Hub.
    model, tok = load(args.model, revision=args.revision, trust_remote_code=True,
                      model_config={"model_file": str(Path(__file__).with_name("moe.py").resolve())})
    print(generate(model, tok, prompt=prompt(tok, args.question), max_tokens=256))


if __name__ == "__main__":
    main()
