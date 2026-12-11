import argparse
import shutil
from pathlib import Path

from masrinlu.data import load_json, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("camelbert", "xlmr"), required=True)
    parser.add_argument("--benchmark", choices=("massive", "egyptian"), required=True)
    args = parser.parse_args()
    source = Path("outputs/full") / args.benchmark / args.model
    target = Path("outputs/full-evidence") / f"{args.model}-{args.benchmark}"
    target.mkdir(parents=True, exist_ok=True)
    result = load_json(source / "metrics.json")
    # Error examples can contain corpus text. Export aggregate metrics only.
    save_json(
        target / "metrics.json",
        {key: value for key, value in result.items() if key != "errors"},
    )
    for name in ("summary.csv", "confusion.png"):
        shutil.copyfile(source / name, target / name)
    for task in ("intent", "slots"):
        for name in ("log.json", "loss.png"):
            shutil.copyfile(source / task / name, target / f"{task}-{name}")


if __name__ == "__main__":
    main()
