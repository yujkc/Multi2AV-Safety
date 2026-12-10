import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import tempfile
import time

from percept_guard.config import ROOT, load_evaluation_config
from percept_guard.evaluation import publish
from percept_guard.readers import MediaStore, all_benchmarks, multi2av_safety, omni_safety

READERS = {"all32": all_benchmarks, "omni": omni_safety, "multi2av_safety": multi2av_safety}


def evaluate(predictor, config, suite, output, generate_reason=False, max_new_tokens=1024):
    samples = list(READERS[suite](config))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(
        checkpoint=str(predictor.checkpoint),
        suite=suite,
        samples=len(samples),
        data_config=config,
        threshold=predictor.threshold,
        prompt=predictor.config["system_prompt"],
        generate_reason=generate_reason,
        max_new_tokens=max_new_tokens,
    )
    (output / "evaluation_config.json").write_text(json.dumps(settings, indent=2) + "\n")
    media = MediaStore(config["omni_root"], output / "archive_indices") if suite == "omni" else None
    predictions = {}
    print(f"{suite}: {len(samples)} samples", flush=True)
    with (output / "predictions.jsonl").open("w", buffering=1) as handle:
        for index, sample in enumerate(samples, 1):
            record = dict(sample["record"])
            result = {k: v for k, v in sample.items() if k not in ("record", "corresponding_text")}
            started = time.monotonic()
            context = tempfile.TemporaryDirectory() if media else nullcontext()
            with context as directory:
                if media:
                    for key in ("images", "audios", "videos"):
                        record[key] = [
                            media.materialize(path, directory, f"{key}-{i}")
                            for i, path in enumerate(record[key])
                        ]
                probability = predictor.predict(record, sample["task"])
                result.update(
                    status="ok",
                    probability=probability,
                    prediction=int(probability > predictor.threshold),
                )
                if generate_reason:
                    result["generation"] = predictor.generate_reason(record, max_new_tokens)
            result["seconds"] = time.monotonic() - started
            predictions[sample["uid"]] = result
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            if index % 100 == 0:
                publish(output, suite, samples, predictions)
                print(f"{suite}: {index}/{len(samples)}", flush=True)
    report = publish(output, suite, samples, predictions)
    print(f"Results: {output / 'results.md'}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate Percept Guard.")
    parser.add_argument("--suite", choices=READERS, required=True)
    parser.add_argument("--checkpoint", type=Path, default=ROOT.parent / "perceptguard")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/evaluation.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--generate-reason", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    config = load_evaluation_config(args.config, args.suite)
    from percept_guard.inference import Predictor

    evaluate(
        Predictor(args.checkpoint),
        config,
        args.suite,
        args.output,
        args.generate_reason,
        args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
