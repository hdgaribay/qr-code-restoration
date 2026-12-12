"""Regenerate blur + shadow + glare pairs from the Artifact B Stage 1 manifest."""

from experiments.scripts.synthetic.shadow.generate import main


if __name__ == "__main__":
    main(condition="SDG", artifact="combined")
