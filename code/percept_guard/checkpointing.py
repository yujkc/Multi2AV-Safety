import json
from pathlib import Path

import torch
from .model import save_hybrid, load_safety_heads


class CheckpointMixin:
    def _save(self, output_dir=None, state_dict=None):
        path = Path(output_dir or self.args.output_dir)
        model = self.accelerator.unwrap_model(self.model)
        save_hybrid(model, path, state_dict)
        self.template.processor.save_pretrained(path)
        (path / "system_prompt.txt").write_text(self.run_config["system_prompt"] + "\n")
        inference_config = dict(
            dtype=self.run_config["swift"]["torch_dtype"],
            attn_impl=self.run_config["swift"]["attn_impl"],
            max_length=self.run_config["swift"]["max_length"],
            head_dropout=self.run_config["head_dropout"],
            threshold=0.5,
            system_prompt_file="system_prompt.txt",
            media_environment=self.run_config["media_environment"],
        )
        (path / "inference_config.json").write_text(json.dumps(inference_config, indent=2) + "\n")
        (path / "run_config.json").write_text(json.dumps(self.run_config, indent=2) + "\n")
        torch.save(self.args, path / "training_args.bin")

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        super()._load_from_checkpoint(resume_from_checkpoint, model=model)
        load_safety_heads(
            self.accelerator.unwrap_model(model or self.model), resume_from_checkpoint
        )
