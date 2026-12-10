import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_FILES = {
    "all32": ["test_data/*.json", "mm_data/test/*.tar.gz"],
    "omni": ["meta_files/*", "mm_data/*"],
    "multi2av_safety": ["archives/Multi2AV-Safety-*.tar.gz"],
}


def resolve_path(value):
    path = Path(os.path.expandvars(value)).expanduser()
    return str((ROOT / path).resolve())


def load_config(path):
    config = json.loads(Path(path).read_text())
    for key in (
        "model",
        "train_data",
        "media_root",
        "output_root",
        "system_prompt_file",
    ):
        config[key] = resolve_path(config[key])
    config["system_prompt"] = Path(config["system_prompt_file"]).read_text().rstrip("\r\n")
    options = config["swift"]
    options["deepspeed"] = resolve_path(options["deepspeed"])
    return config


def load_inference_config(checkpoint):
    checkpoint = Path(checkpoint)
    config = json.loads((checkpoint / "inference_config.json").read_text())
    prompt = checkpoint / config["system_prompt_file"]
    config["system_prompt"] = prompt.read_text().rstrip("\r\n")
    return config


def load_evaluation_config(path, suite):
    from huggingface_hub import snapshot_download

    source = json.loads(Path(path).read_text())[suite]
    if not source:
        raise ValueError(f"Set {suite} to its Hugging Face dataset URL in {path.name}")
    repo = source.removeprefix("https://huggingface.co/datasets/").strip("/")
    root = Path(
        snapshot_download(repo_id=repo, repo_type="dataset", allow_patterns=DATA_FILES[suite])
    )
    archives = []
    if suite == "all32":
        archives = root.glob("mm_data/test/*.tar.gz")
    elif suite == "multi2av_safety":
        archives = root.glob("archives/Multi2AV-Safety-*.tar.gz")
    for archive in sorted(archives):
        marker = archive.with_name(archive.name + ".extracted")
        if not marker.exists():
            destination = root if archive.parent.name == "archives" else archive.parent
            print(f"Extracting {archive.name}", flush=True)
            subprocess.run(["tar", "-xzf", str(archive), "-C", str(destination)], check=True)
            marker.touch()
    config = dict(dataset_url=source)
    if suite == "all32":
        config.update(benchmark_root=str(root / "test_data"), benchmark_media_root=str(root))
    elif suite == "omni":
        config["omni_root"] = str(root)
    else:
        config["multi2av_manifests"] = [
            str(root / "Multi2AV-Safety" / order / "manifest.jsonl")
            for order in ("bimodal", "trimodal", "four_modal")
        ]
    return config


def apply_environment(config):
    values = {key: str(value) for key, value in config["media_environment"].items()}
    values["SPATIAL_MERGE_SIZE"] = "2"
    for pixels, tokens in [
        ("MAX_PIXELS", "IMAGE_MAX_TOKEN_NUM"),
        ("VIDEO_MAX_PIXELS", "VIDEO_MAX_TOKEN_NUM"),
        ("VIDEO_MIN_PIXELS", "VIDEO_MIN_TOKEN_NUM"),
    ]:
        values[tokens] = str(int(values[pixels]) // 784)
    values.update(
        TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1",
    )
    os.environ.update(values)


def swift_kwargs(config, output):
    return dict(
        config["swift"],
        model=config["model"],
        model_type="qwen2_5_omni",
        template="qwen2_5_omni",
        dataset=[config["train_data"]],
        val_dataset=[],
        split_dataset_ratio=0.0,
        output_dir=str(output),
        add_version=False,
        remove_unused_columns=False,
        check_model=False,
        push_to_hub=False,
        strict=True,
        truncation_strategy="raise",
        create_checkpoint_symlink=False,
    )
