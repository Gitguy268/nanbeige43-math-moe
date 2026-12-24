# Contributing

Thanks for helping with nanbeige43-math-moe.

By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately: see [SECURITY.md](SECURITY.md).

## Check your change

```sh
python test_moe.py
```

This needs a Mac with Apple Silicon and the packages in `requirements.txt`.

## Good to know

- Do not commit model weights, datasets, caches or `.env` files. The weights live on Hugging Face.
- Do not change the test set or a release limit to make a score go up.
- Keep a pull request to one change and say why you made it.
