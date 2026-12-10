import torch
import torch.distributed as dist
from .intent import INTENT_CLASSES

N_INTENT = len(INTENT_CLASSES)


def intent_metrics(confusion):

    count = int(sum(sum(row) for row in confusion))
    result = {"n_intent": count}
    if not count:
        return result
    scores = []
    for i, name in enumerate(INTENT_CLASSES):
        tp = confusion[i][i]
        support = sum(confusion[i])
        predicted = sum(row[i] for row in confusion)
        scores.append(2 * tp / (support + predicted) if support + predicted else 0.0)
        result["n_intent_" + name] = int(support)
        if support:
            result["recall_intent_" + name] = tp / support
    result["acc_intent"] = sum(confusion[i][i] for i in range(N_INTENT)) / count
    result["f1_intent_macro"] = sum(scores) / N_INTENT
    return result


class TrainingMeters:
    SCALARS = (
        "cls_joint",
        "cls_joint_req",
        "cls_joint_resp",
        "cls_local",
        "gen",
        "joint",
        "dilute",
        "benign",
        "intent_cls",
        "intent_gen",
        "r1",
        "r2",
        "r12",
        "composition_fraction",
        "reason_fraction",
        "intent_fraction",
    )
    HEADS = ("request", "response", "m1", "m2", "request_T", "request_I", "request_A", "request_V")

    def __init__(self, device):
        self.scalar = {k: torch.zeros(2, dtype=torch.float64, device=device) for k in self.SCALARS}
        self.confusion = {k: torch.zeros(4, dtype=torch.float64, device=device) for k in self.HEADS}
        self.tokens = torch.zeros(2, dtype=torch.float64, device=device)
        self.intent_confusion = torch.zeros(N_INTENT**2, dtype=torch.float64, device=device)
        self.intent_tokens = torch.zeros(2, dtype=torch.float64, device=device)

    @torch.no_grad()
    def update_scalar(self, key, value):
        pair = self.scalar[key]
        pair[0].add_(torch.as_tensor(value, device=pair.device).detach().double().mean())
        pair[1].add_(1)

    @torch.no_grad()
    def update_head(self, key, logit, label):
        pred = logit.detach().float().sigmoid() > 0.5
        y = torch.full_like(pred, bool(label))
        counts = torch.stack(
            ((pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum(), (~pred & ~y).sum())
        )
        self.confusion[key].add_(counts)

    @torch.no_grad()
    def update_tokens(self, logits, targets):
        mask = targets != -100
        self.tokens[0].add_(((logits[0].argmax(-1) == targets) & mask).sum())
        self.tokens[1].add_(mask.sum())

    @torch.no_grad()
    def update_intent(self, logits, label):
        if label is not None:
            index = label * N_INTENT + logits.detach().argmax(-1).reshape(-1)
            self.intent_confusion.index_add_(0, index, torch.ones_like(index, dtype=torch.float64))

    @torch.no_grad()
    def update_intent_tokens(self, logits, targets):
        mask = targets != -100
        self.intent_tokens[0].add_(((logits[0].argmax(-1) == targets) & mask).sum())
        self.intent_tokens[1].add_(mask.sum())

    def drain(self):
        tensors = (
            list(self.scalar.values())
            + list(self.confusion.values())
            + [self.tokens, self.intent_confusion, self.intent_tokens]
        )
        packed = torch.cat(tensors)
        if dist.is_initialized():
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        values = packed.cpu().tolist()
        for tensor in tensors:
            tensor.zero_()
        result, offset = {}, 0
        for key in self.SCALARS:
            total, count = values[offset : offset + 2]
            offset += 2
            if count:
                result[
                    key if key.startswith("r") or key.endswith("_fraction") else "loss_" + key
                ] = total / count
        for key in self.HEADS:
            tp, fp, fn, tn = values[offset : offset + 4]
            offset += 4
            count = tp + fp + fn + tn
            result["n_" + key] = int(count)
            if count:
                result["acc_" + key] = (tp + tn) / count
                result["f1_" + key] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        correct, count = values[offset : offset + 2]
        offset += 2
        result["answer_tokens"] = int(count)
        if count:
            result["token_acc"] = correct / count
        confusion = [
            values[offset + i * N_INTENT : offset + (i + 1) * N_INTENT] for i in range(N_INTENT)
        ]
        result.update(intent_metrics(confusion))
        offset += N_INTENT**2
        correct, count = values[offset : offset + 2]
        result["intent_tokens"] = int(count)
        if count:
            result["intent_token_acc"] = correct / count
        return result
