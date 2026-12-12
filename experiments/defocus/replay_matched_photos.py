"""Run the blur-only and severe-blur rows of the matched-photo comparison."""

from experiments.combined.replay_matched_photos import main


if __name__ == "__main__":
    main(default_conditions=["B", "B_severe"])
