from .data import build_view


def answer_start(encoded):
    ids, labels = encoded["input_ids"], encoded["labels"]
    if len(ids) != len(labels):
        raise ValueError("Token/label length mismatch")
    valid = [i for i, label in enumerate(labels) if label != -100]
    if not valid or valid[0] == 0 or valid != list(range(valid[0], len(labels))):
        raise ValueError("Require one fully masked input followed by one complete answer")
    start = valid[0]
    if ids[start:] != labels[start:]:
        raise ValueError("Answer tokens and labels differ")
    return start


def prefix_only(encoded):
    start = answer_start(encoded)
    result = {
        k: v
        for k, v in encoded.items()
        if k
        not in {
            "labels",
            "input_ids",
            "loss_scale",
            "position_ids",
            "text_position_ids",
            "attention_mask",
            "token_type_ids",
            "length",
            "lengths",
            "_extra_kwargs",
        }
    }
    result["input_ids"] = encoded["input_ids"][:start]

    return result


class ViewEncoder:
    def __init__(self, template, media_root, system):
        self.template, self.media_root, self.system = template, media_root, system

    def encode(self, record, view, answer=None):

        row = build_view(
            record, view, self.media_root, self.system, answer if answer is not None else "x"
        )
        encoded = self.template.encode(row)
        if not isinstance(encoded, dict):
            raise ValueError("Packing and splitting are not supported")
        start = answer_start(encoded)
        if answer is None:
            encoded = prefix_only(encoded)
        return encoded, start - 1
