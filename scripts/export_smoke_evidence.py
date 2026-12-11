import argparse
from pathlib import Path
import shutil

from masrinlu.data import load_json, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=("camelbert", "xlmr"))
    args = parser.parse_args()
    output = Path("outputs")
    destination = output / "smoke-evidence" / args.model
    destination.mkdir(parents=True, exist_ok=True)
    for study in ("massive", "egyptian"):
        source = output / "quick" / study / args.model
        metrics = load_json(source / "metrics.json")
        safe_metrics = {
            key: metrics[key]
            for key in (
                "n",
                "intent",
                "slots",
                "slot_exact_match",
                "joint_exact_match",
                "configuration",
            )
        }
        save_json(destination / f"{study}.json", safe_metrics)
        for task in ("intent", "slots"):
            for artifact in ("log.json", "loss.png"):
                shutil.copyfile(
                    source / task / artifact, destination / f"{study}-{task}-{artifact}"
                )


if __name__ == "__main__":
    main()
