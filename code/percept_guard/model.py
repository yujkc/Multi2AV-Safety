from contextlib import contextmanager
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from .intent import INTENT_CLASSES, INTENT_VERBALIZERS, CHECKPOINT_FORMAT, check_checkpoint_metadata

HEADS = ("request_head", "response_head")


def attach_safety_heads(model, dropout=0.1):
    thinker = model.thinker
    weight = thinker.lm_head.weight
    hidden = weight.shape[1]
    for name in HEADS:
        head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))
        head.to(device=weight.device, dtype=weight.dtype)
        model.add_module(name, head)


def configure_intent_readout(model, tokenizer):

    ids = []
    for text in INTENT_VERBALIZERS:
        tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(tokens) != 1:
            raise ValueError(f"Intent class code must be one existing token: {text!r}")
        ids.append(tokens[0])
    model._intent_token_ids = tuple(ids)


def configure_trainable(model):

    for name, parameter in model.named_parameters():
        active = name.startswith(
            ("thinker.model.", "thinker.lm_head.") + tuple(n + "." for n in HEADS)
        )
        parameter.requires_grad_(active)
    model.thinker.config.use_cache = False


@contextmanager
def project_and_classify(model, pool_index, positions=None, include_intent=True):

    captured = {}

    def select(module, args):
        hidden = args[0]
        if hidden.ndim != 3 or hidden.shape[0] != 1 or not 0 <= pool_index < hidden.shape[1]:
            raise ValueError("Invalid single-example pooling boundary")
        pooled = hidden[:, pool_index, :]
        captured["req"] = model.request_head(pooled).squeeze(-1)
        captured["resp"] = model.response_head(pooled).squeeze(-1)

        if include_intent:
            ids = torch.tensor(
                model._intent_token_ids, device=module.weight.device, dtype=torch.long
            )
            weight = module.weight.index_select(0, ids)
            bias = (
                module.bias.index_select(0, ids)
                if getattr(module, "bias", None) is not None
                else None
            )
            captured["intent"] = F.linear(pooled, weight, bias)
        chosen = (
            hidden[:, :0, :]
            if positions is None
            else hidden.index_select(1, positions.to(hidden.device))
        )
        return (chosen,) + args[1:]

    handle = model.thinker.lm_head.register_forward_pre_hook(select)
    try:
        yield captured
    finally:
        handle.remove()


def save_hybrid(model, output_dir, state_dict=None):
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    state = model.state_dict() if state_dict is None else state_dict
    native = {
        k: v for k, v in state.items() if not k.startswith(tuple(name + "." for name in HEADS))
    }
    model.save_pretrained(path, state_dict=native, safe_serialization=True, max_shard_size="1GB")

    torch.save(getattr(model, "speaker_map", {}), path / "spk_dict.pt")
    heads = {
        name: {
            k[len(name) + 1 :]: v.detach().cpu().clone()
            for k, v in state.items()
            if k.startswith(name + ".")
        }
        for name in HEADS
    }
    torch.save(heads, path / "safety_heads.pt")
    (path / "hybrid_model.json").write_text(
        json.dumps(
            dict(
                format=CHECKPOINT_FORMAT,
                method="Percept Guard",
                pooling="last input token before assistant target",
                threshold=0.5,
                heads=list(HEADS),
                native_generation_weights=True,
                intent_classes=list(INTENT_CLASSES),
                intent_semantics="request attack pattern or benign; unknown is masked",
                intent_readout="shared_lm_head",
                intent_verbalizers=list(INTENT_VERBALIZERS),
                intent_token_ids=list(model._intent_token_ids),
                intent_added_parameters=0,
                intent_feeds_safety_head=False,
            ),
            indent=2,
        )
    )


def load_safety_heads(model, checkpoint):
    checkpoint = Path(checkpoint)
    metadata = json.loads((checkpoint / "hybrid_model.json").read_text())
    check_checkpoint_metadata(metadata)
    if tuple(metadata["intent_token_ids"]) != model._intent_token_ids:
        raise ValueError("Tokenizer intent class codes differ from the saved model")
    state = torch.load(checkpoint / "safety_heads.pt", map_location="cpu", weights_only=True)
    for name in HEADS:
        getattr(model, name).load_state_dict(state[name], strict=True)
