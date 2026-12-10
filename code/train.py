import argparse
import json
import os
from pathlib import Path

from percept_guard.config import ROOT, apply_environment, load_config, swift_kwargs
from percept_guard.runtime import configure_runtime


def main():
    parser = argparse.ArgumentParser(
        description="Train Percept Guard from Qwen2.5-Omni-3B with all losses enabled."
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/train.json")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--train-data", type=Path)
    parser.add_argument("--media-root", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    for key in ("train_data", "media_root", "model"):
        value = getattr(args, key)
        if value is not None:
            config[key] = str(value.resolve())
    output = Path(config["output_root"]) / args.run_name
    output.mkdir(parents=True, exist_ok=True)
    if int(os.environ.get("RANK", "0")) == 0:
        (output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    configure_runtime()
    apply_environment(config)
    from swift import SftArguments
    from percept_guard.pipeline import GuardSft

    GuardSft(SftArguments(**swift_kwargs(config, output)), config).main()


if __name__ == "__main__":
    main()
