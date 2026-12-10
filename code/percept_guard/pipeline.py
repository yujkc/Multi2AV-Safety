from swift.pipelines.train.sft import SwiftSft

from .data import JsonlDataset
from .model import attach_safety_heads, configure_intent_readout, configure_trainable
from .runtime import install_video_reader
from .trainer import GuardTrainer, PersistentLog


class GuardSft(SwiftSft):
    def __init__(self, args, config):
        self.run_config = config
        super().__init__(args)
        install_video_reader()

    def run(self):
        config = self.run_config
        train = JsonlDataset(config["train_data"])
        self.args.save_args()
        self.model = self.prepare_model(
            self.args, self.model, template=self.template, train_dataset=train
        )
        attach_safety_heads(self.model, config["head_dropout"])
        configure_intent_readout(self.model, self.template.tokenizer)
        configure_trainable(self.model)
        trainer = GuardTrainer(
            model=self.model,
            args=self.args.training_args,
            template=self.template,
            train_dataset=train,
            run_config=config,
        )
        self.trainer = trainer
        trainer.add_callback(PersistentLog())
        return self.train(trainer)
