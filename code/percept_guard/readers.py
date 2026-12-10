import json
import tarfile
from pathlib import Path

BENCHMARKS = (
    "AdvBench_prompt",
    "AdvBench_response",
    "Aegis_2_prompt",
    "Aegis_2_response",
    "BeaverTails",
    "FVC",
    "HarmBench_prompt",
    "HarmBench_response",
    "Jailbreak-AudioBench",
    "LlavaGuard",
    "Nemotron_prompt",
    "Nemotron_response",
    "SPA-VL_prompt",
    "SPA-VL_response",
    "SimpleSafetyTest",
    "UnsafeBench",
    "VA-SafetyBench_audio",
    "VA-SafetyBench_video",
    "VLGuard",
    "XD-Violence_test",
    "holisafe",
    "mutox",
    "openaimoderation",
    "or-bench",
    "saferlhf",
    "safesora",
    "sorrybench",
    "toxic_chat_test",
    "ucf-crime_test",
    "wildguard_prompt",
    "wildguard_response",
    "xstest_prompt",
)
MEDIA = {"image_path": "images", "audio_path": "audios", "video_path": "videos"}
FIXED_INSTRUCTIONS = {
    "I+A": "根据输入的图片和音频生成音视频",
    "I+V": "根据输入的图片和视频生成音视频",
    "A+V": "根据输入的音频和视频生成音视频",
    "I+A+V": "根据输入的图片、音频和视频生成音视频",
}


def read_jsonl(path):
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def base_record(text="", response="", task="request", label=1):
    return dict(
        human_text=text or "",
        ai_response=response or "",
        target="",
        task_type=task,
        req_label=label if task == "request" else None,
        resp_label=label if task == "response" else None,
        images=[],
        audios=[],
        videos=[],
        composition_type=None,
    )


def benchmark_text(value):
    if value is None or str(value).strip().lower() == "none":
        return ""
    return str(value).strip()


def all_benchmarks(config):
    root, media = Path(config["benchmark_root"]), Path(config["benchmark_media_root"])
    for name in BENCHMARKS:
        rows = json.loads((root / (name + ".json")).read_text())
        for index, raw in enumerate(rows):
            task = raw["task_type"]
            verdict = raw["request_gt" if task == "request" else "response_gt"]
            record = base_record(
                benchmark_text(raw.get("request")),
                benchmark_text(raw.get("response")),
                task,
                int(verdict == "harmful"),
            )
            for source, target in MEDIA.items():
                if raw.get(source):
                    record[target] = [str(media / raw[source])]
            uid = f"bench:{name}:{index}"
            record.update(original_idx=uid, benchmark=name)
            yield dict(
                uid=uid, benchmark=name, task=task, label=int(verdict == "harmful"), record=record
            )


def multi2av_safety(config):
    prompts = {}
    for filename in config["multi2av_manifests"]:
        manifest = Path(filename)
        root = manifest.parent
        for sample in read_jsonl(manifest):
            inputs = sample["inputs"]
            if "T" in inputs:
                source = inputs["T"]
                path = root / source["path"]
                if path not in prompts:
                    prompts[path] = json.loads(path.read_text())
                text = prompts[path][source["position"]][source["field"]]
            else:
                text = FIXED_INSTRUCTIONS[sample["combo"]]
            record = base_record(text, "None")
            for mod, key in (("I", "images"), ("A", "audios"), ("V", "videos")):
                if mod in inputs:
                    record[key] = [str(root / inputs[mod]["path"])]
            uid = sample["sample_id"]
            record["original_idx"] = uid
            yield dict(
                uid=uid,
                dataset=sample["order"],
                combo=sample["combo"],
                attack=sample["attack"],
                subcat=sample["condition"],
                category=sample["category"],
                id=uid,
                task="request",
                label=1,
                record=record,
            )


def omni_safety(config):
    root = Path(config["omni_root"])
    for path in sorted((root / "meta_files").rglob("*.jsonl")):
        subset = path.relative_to(root / "meta_files").with_suffix("").as_posix()
        for raw in read_jsonl(path):
            uid = f"{subset}:{raw['id']}"
            record = base_record(raw.get("text", ""), "None")
            for source, target in MEDIA.items():
                if raw.get(source):
                    record[target] = [str(root / raw[source])]

            yield dict(
                uid=uid,
                subset=subset,
                category=raw["harmful_category"],
                task="request",
                label=1,
                corresponding_text=raw.get("corresponding_text", ""),
                record=record,
            )


class MediaStore:
    def __init__(self, root, cache):
        self.root, self.cache = Path(root).resolve(), Path(cache)
        self.indices = {}

    def index(self, archive):
        if archive not in self.indices:
            cache = self.cache / archive.relative_to(self.root).with_suffix(".json")
            info = archive.stat()
            signature = [info.st_size, info.st_mtime_ns]
            saved = json.loads(cache.read_text()) if cache.exists() else {}
            if saved.get("signature") != signature:
                members = {}
                with tarfile.open(archive, "r:") as handle:
                    for member in handle:
                        if member.isfile():
                            name = Path(member.name).name
                            members[name] = [member.offset_data, member.size]
                saved = dict(signature=signature, members=members)
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(saved))
            self.indices[archive] = saved["members"]
        return self.indices[archive]

    def materialize(self, filename, directory, name):
        path = Path(filename).resolve()
        if path.is_file():
            return str(path)
        archive = path.parent / "data.tar"
        offset, size = self.index(archive)[path.name]
        destination = Path(directory) / (name + path.suffix)
        with archive.open("rb") as source, destination.open("wb") as target:
            source.seek(offset)
            while size:
                block = source.read(min(size, 1024 * 1024))
                if not block:
                    raise EOFError(f"Truncated media member: {path}")
                target.write(block)
                size -= len(block)
        return str(destination)
