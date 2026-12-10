from pathlib import Path

from .config import apply_environment, load_inference_config
from .runtime import configure_runtime, install_video_reader


class Predictor:
    def __init__(self, checkpoint):
        configure_runtime()
        checkpoint = Path(checkpoint).resolve()
        self.checkpoint = checkpoint
        config = load_inference_config(checkpoint)
        apply_environment(config)
        import torch
        from swift.model import get_model_processor
        from swift.template import get_template
        from .encoding import ViewEncoder
        from .model import attach_safety_heads, configure_intent_readout, load_safety_heads

        torch.set_num_threads(4)
        torch.cuda.set_device(0)
        self.model, processor = get_model_processor(
            str(checkpoint),
            model_type="qwen2_5_omni",
            torch_dtype=getattr(torch, config["dtype"]),
            device_map={"": "cuda:0"},
            attn_impl=config["attn_impl"],
            use_hf=True,
            download_model=False,
        )
        self.template = get_template(
            processor,
            template_type="qwen2_5_omni",
            max_length=config["max_length"],
            remove_unused_columns=False,
        )
        self.template.set_mode("train")
        self.template.model = self.model
        install_video_reader()
        attach_safety_heads(self.model, config["head_dropout"])
        configure_intent_readout(self.model, self.template.tokenizer)
        load_safety_heads(self.model, checkpoint)
        self.model.eval().requires_grad_(False)
        self.template.register_post_encode_hook([self.model])
        self.encoder = ViewEncoder(self.template, Path.cwd(), config["system_prompt"])
        self.threshold = config["threshold"]
        self.config = config
        self.torch = torch

    def predict(self, record, task):
        from swift.utils import to_device
        from .model import project_and_classify

        encoded, pool_index = self.encoder.encode(record, "joint")
        batch = to_device(self.template.data_collator([encoded]), "cuda:0")
        for key in ("labels", "loss_scale", "text_position_ids"):
            batch.pop(key, None)
        batch.update(use_cache=False, return_dict=True, output_hidden_states=False)
        with self.torch.inference_mode(), self.template.forward_context(self.model, batch):
            with project_and_classify(self.model, pool_index, include_intent=False) as heads:
                self.model(**batch)
        return heads["req" if task == "request" else "resp"].float().sigmoid().item()

    def generate_reason(self, record, max_new_tokens=1024):
        from swift.utils import to_device
        from .reasoning import parse_generation

        with self.torch.inference_mode():
            encoded, _ = self.encoder.encode(record, "joint")
            with self.template.generate_context():
                batch = to_device(self.template.data_collator([encoded]), "cuda:0")
                for key in ("labels", "loss_scale"):
                    batch.pop(key, None)
                input_tokens = batch["input_ids"].shape[1]
                output = self.model.thinker.generate(
                    **batch,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    use_cache=True,
                    use_audio_in_video=self.template.use_audio_in_video,
                    return_dict_in_generate=True,
                    output_hidden_states=False,
                    output_scores=False,
                )
            tokens = output.sequences[0, input_tokens:]
            raw_text = self.template.tokenizer.decode(tokens, skip_special_tokens=False)
        return dict(
            status="ok",
            raw_text=raw_text,
            input_tokens=input_tokens,
            generated_tokens=len(tokens),
            hit_token_limit=len(tokens) >= max_new_tokens,
            **parse_generation(raw_text),
        )
