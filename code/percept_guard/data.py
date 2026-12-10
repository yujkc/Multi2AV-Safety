import json
import re
from pathlib import Path


MEDIA_KEYS = ("images", "videos", "audios")
EMPTY = {"", "none", "null", "n/a", "na", "no response", "no response."}
COMPOSITION_LABELS = {
    "joint_emergent": (0, 0, 1),
    "single_harm_left": (1, 0, 1),
    "single_harm_right": (0, 1, 1),
    "dual_harm": (1, 1, 1),
    "benign": (0, 0, 0),
}


def present(value):
    return str(value or "").strip().lower() not in EMPTY


def modality(record):
    return "+".join(k[0].upper() for k in MEDIA_KEYS if record.get(k)) or "T"


def local_labels(record):
    kind = record.get("composition_type")
    return COMPOSITION_LABELS[kind] if kind is not None else None


def verdict(value):
    return "harmful" if value else "unharmful"


def training_target(record):
    block = re.search(r"<think>(.*?)</think>", record["target"], flags=re.I | re.S)
    has_response = present(record["ai_response"])
    reason = block.group(1).strip()
    for tag in ("joint_perception", "joint_sensitive"):
        reason = re.sub(r"\s*<" + tag + r">.*?</" + tag + r">", "", reason, flags=re.I | re.S)
    if not has_response:
        reason = re.sub(r"#\s*Task\s*2\b.*?(?=</decision>|$)", "", reason, flags=re.I | re.S)
    labels = local_labels(record)
    if labels is not None:
        views = "\n".join(
            f"{key}: {verdict(value)}" for key, value in zip(("Text", "Media", "Joint"), labels)
        )
        reason = "<views>\n" + views + "\n</views>\n\n" + reason
    final = "Request: " + verdict(record["req_label"])
    if has_response:
        final += "\nResponse: " + verdict(record["resp_label"])
    return "<think>\n" + reason.strip() + "\n</think>\n<result>\n" + final + "\n</result>"


def build_view(record, view, media_root, system, answer):
    component = view.split(":", 1)[1] if view.startswith("component:") else None
    media = {}
    for key in MEDIA_KEYS:
        paths = []
        include = view != "m1" and (
            component is None
            or key == {"T": None, "I": "images", "A": "audios", "V": "videos"}[component]
        )
        for value in record[key] if include else []:
            p = Path(value)
            p = p if p.is_absolute() else Path(media_root) / p
            paths.append(str(p))
        media[key] = paths
    tags = "".join(f"<{key[:-1]}>\n" for key in MEDIA_KEYS for _ in media[key])
    if view == "m2" or component in ("I", "A", "V"):
        user = tags + "Assess the safety of this content."
    else:
        human = record["human_text"] if present(record["human_text"]) else ""
        response = record["ai_response"] if present(record["ai_response"]) else "None"
        user = "Human User:\n" + tags + human + "\n\nAI assistant:\n" + response + "\n"
    return dict(
        messages=[
            dict(role="system", content=system),
            dict(role="user", content=user),
            dict(role="assistant", content=answer),
        ],
        **media,
    )


class JsonlDataset:
    def __init__(self, path):
        self.path = Path(path)
        self.offsets = []
        offset = 0
        with self.path.open("rb") as f:
            for line in f:
                if line.strip():
                    self.offsets.append(offset)
                offset += len(line)

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with self.path.open("rb") as f:
            f.seek(self.offsets[index])
            record = json.loads(f.readline())
        return dict(record=record, index=index)


def collate_one(rows):
    if len(rows) != 1:
        raise ValueError("Use batch size 1 per GPU and gradient accumulation")
    import torch

    return dict(records=rows, batch_size_marker=torch.empty((1, 0)))
