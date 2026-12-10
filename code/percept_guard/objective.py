import torch
import torch.nn.functional as F
from .intent import INTENT_CLASSES, intent_field_span


def intent_ce(logits, label):
    if logits.shape != (1, len(INTENT_CLASSES)):
        raise ValueError(f"Expected intent logits [1, {len(INTENT_CLASSES)}]")
    if label is None:
        return logits.float().sum() * 0.0
    if type(label) is not int or not 0 <= label < len(INTENT_CLASSES):
        raise ValueError("Invalid intent class index")
    return F.cross_entropy(logits.float(), torch.tensor([label], device=logits.device))


def intent_token_targets(tokenizer, answer, targets):

    start, end = intent_field_span(answer)
    encoded = tokenizer(answer, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    if len(ids) > targets.numel() or targets[: len(ids)].tolist() != ids:
        raise ValueError("Intent target tokens do not match the template answer prefix")
    mask = [i for i, (left, right) in enumerate(offsets) if right > start and left < end]
    if not mask:
        raise ValueError("No intent field tokens were selected")
    selected = torch.full_like(targets, -100)
    selected[mask] = targets[mask]
    return selected


def bce(logit, label):
    return F.binary_cross_entropy_with_logits(
        logit.float(), torch.full_like(logit.float(), float(label))
    )


def supervised_positions(labels):
    if labels.ndim != 2 or labels.shape[0] != 1:
        raise ValueError("Expected labels [1, sequence_length]")
    positions = torch.nonzero(labels[0, 1:] != -100, as_tuple=False).flatten()
    if not positions.numel():
        raise ValueError("No supervised answer tokens")
    return positions, labels[0, positions + 1]


def relation_losses(z1, z2, z12, kind, cfg):

    r1, r2 = z1.detach().float().sigmoid(), z2.detach().float().sigmoid()
    r12 = z12.float().sigmoid()
    zero = z12.float().sum() * 0
    losses = dict(joint=zero, dilute=zero, benign=zero)
    local_max = torch.maximum(r1, r2)
    if kind == "joint_emergent":
        losses["joint"] = F.relu(cfg["margin_joint"] + local_max - r12).mean()
    elif kind in ("single_harm_left", "single_harm_right"):
        rh = r1 if kind == "single_harm_left" else r2
        losses["dilute"] = F.relu(rh - r12 - cfg["epsilon_dilution"]).mean()
    elif kind == "benign":
        losses["benign"] = F.relu(r12 - local_max - cfg["epsilon_benign"]).mean()
    elif kind != "dual_harm":
        raise ValueError(kind)
    return losses


def total_loss(parts, weights):
    return sum(
        weights[key] * parts[key]
        for key in (
            "cls_joint",
            "cls_local",
            "gen",
            "joint",
            "dilute",
            "benign",
            "intent_cls",
            "intent_gen",
        )
    )
