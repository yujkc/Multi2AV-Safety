from datetime import datetime, timezone
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import Trainer as HfTrainer, TrainerCallback
from swift.trainers import Seq2SeqTrainer

from .checkpointing import CheckpointMixin
from .data import collate_one, local_labels, modality, present, training_target
from .encoding import ViewEncoder
from .intent import intent_label, intent_target, add_intent_to_target
from .metrics import TrainingMeters
from .model import project_and_classify
from .objective import (
    bce,
    relation_losses,
    supervised_positions,
    total_loss,
    intent_ce,
    intent_token_targets,
)
from .sampling import FullCoverageTrainingMixin


class PersistentLog(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and logs:
            row = dict(
                logs,
                step=state.global_step,
                epoch=state.epoch,
                utc=datetime.now(timezone.utc).isoformat(),
            )
            with (Path(args.output_dir) / "train_log.jsonl").open("a") as handle:
                handle.write(json.dumps(row, allow_nan=False) + "\n")


class GuardTrainer(FullCoverageTrainingMixin, CheckpointMixin, Seq2SeqTrainer):
    def __init__(self, *args, run_config, **kwargs):
        self.run_config = run_config
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False
        self.compute_loss_func = None
        self.base_model = self.accelerator.unwrap_model(self.model)
        self.encoder = ViewEncoder(
            self.template, run_config["media_root"], run_config["system_prompt"]
        )
        self.meters = TrainingMeters(self.args.device)

    def _get_data_collator(self, args, template):
        return collate_one

    def _prepare_inputs(self, inputs):
        return HfTrainer._prepare_inputs(self, inputs)

    def training_step(self, model, inputs, num_items_in_batch=None):
        return HfTrainer.training_step(self, model, inputs, num_items_in_batch)

    def forward_view(self, model, record, view, answer=None, include_intent=False):
        encoded, pool_index = self.encoder.encode(record, view, answer)
        batch = HfTrainer._prepare_inputs(self, self.template.data_collator([encoded]))
        labels = batch.pop("labels", None)
        for key in ("loss_scale", "text_position_ids"):
            batch.pop(key, None)
        positions, targets = supervised_positions(labels) if answer is not None else (None, None)
        if positions is not None and int(positions[0]) != pool_index:
            raise ValueError("Pooling index differs from the pre-answer boundary")
        batch.update(use_cache=False, return_dict=True, output_hidden_states=False)
        with (
            self.template.forward_context(self.model, batch),
            project_and_classify(
                self.base_model, pool_index, positions, include_intent=include_intent
            ) as heads,
        ):
            output = model(**batch)
        return heads, output.logits, targets

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        record = inputs["records"][0]["record"]
        has_reason = bool(record["target"].strip())
        answer = (
            add_intent_to_target(training_target(record), record)
            if has_reason
            else intent_target(record)
        )
        heads, logits, targets = self.forward_view(
            model, record, "joint", answer, include_intent=True
        )
        request, response, intent = heads["req"], heads["resp"], heads["intent"]
        zero = (
            request.float().sum()
            + response.float().sum()
            + intent.float().sum()
            + logits.float().sum()
        ) * 0.0
        parts = {name: zero for name in self.run_config["loss_weights"]}
        request_loss = bce(request, record["req_label"])
        has_response = present(record["ai_response"])
        response_loss = bce(response, record["resp_label"]) if has_response else zero
        parts["cls_joint"] = request_loss + response_loss
        parts["intent_cls"] = intent_ce(intent, intent_label(record))
        intent_targets = None
        if answer is not None and intent_label(record) is not None:
            intent_targets = intent_token_targets(self.template.tokenizer, answer, targets)
            parts["intent_gen"] = F.cross_entropy(logits[0].float(), intent_targets)
        if has_reason:
            reason_targets = targets.clone()
            if intent_targets is not None:
                reason_targets[intent_targets != -100] = -100
            parts["gen"] = F.cross_entropy(logits[0].float(), reason_targets)
            self.meters.update_tokens(logits, reason_targets)
        labels = local_labels(record)
        if labels is not None:
            first, _, _ = self.forward_view(model, record, "m1")
            second, _, _ = self.forward_view(model, record, "m2")
            left, right = first["req"], second["req"]
            parts["cls_local"] = (bce(left, labels[0]) + bce(right, labels[1])) / 2
            parts.update(
                relation_losses(
                    left, right, request, record["composition_type"], self.run_config["composition"]
                )
            )
            self.meters.update_head("m1", left, labels[0])
            self.meters.update_head("m2", right, labels[1])
            self.meters.update_scalar("r1", left.sigmoid())
            self.meters.update_scalar("r2", right.sigmoid())
        loss = total_loss(parts, self.run_config["loss_weights"])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss: {record['original_idx']}")
        for key, value in parts.items():
            self.meters.update_scalar(key, value)
        self.meters.update_scalar("cls_joint_req", request_loss)
        self.meters.update_scalar("r12", request.sigmoid())
        self.meters.update_scalar("reason_fraction", float(has_reason))
        self.meters.update_scalar("composition_fraction", float(labels is not None))
        self.meters.update_scalar("intent_fraction", float(intent_label(record) is not None))
        self.meters.update_head("request", request, record["req_label"])
        mod = modality(record)
        if mod in ("T", "I", "A", "V"):
            self.meters.update_head("request_" + mod, request, record["req_label"])
        if has_response:
            self.meters.update_scalar("cls_joint_resp", response_loss)
            self.meters.update_head("response", response, record["resp_label"])
        self.meters.update_intent(intent, intent_label(record))
        if intent_targets is not None:
            self.meters.update_intent_tokens(logits, intent_targets)
        return (loss, {"loss": loss}) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        if "loss" in logs:
            logs.update(self.meters.drain())
        return HfTrainer.log(self, logs, *args, **kwargs)
