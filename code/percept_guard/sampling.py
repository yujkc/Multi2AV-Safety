from functools import partial
from itertools import islice
from torch.utils.data import BatchSampler, DistributedSampler


class EpochBatchSampler(BatchSampler):
    def __init__(self, sampler, batch_size, skip_batches=0):
        super().__init__(sampler, batch_size, drop_last=False)
        self.skip_batches = skip_batches

    def set_epoch(self, epoch):
        self.sampler.set_epoch(epoch)

    def __iter__(self):
        return islice(super().__iter__(), self.skip_batches, None)

    def __len__(self):
        return max(0, super().__len__() - self.skip_batches)


class FullCoverageTrainingMixin:
    def get_train_dataloader(self, skip_batches=0):

        from swift.dataloader import DataLoaderShard
        from swift.utils import seed_worker

        args = self.args
        sampler = DistributedSampler(
            self.train_dataset,
            num_replicas=args.world_size,
            rank=args.process_index,
            shuffle=args.train_dataloader_shuffle,
            drop_last=False,
            seed=args.data_seed,
        )
        batch_sampler = EpochBatchSampler(sampler, self._train_batch_size, skip_batches)
        return DataLoaderShard(
            self.train_dataset,
            device=self.accelerator.device,
            batch_sampler=batch_sampler,
            collate_fn=self.data_collator,
            num_workers=args.dataloader_num_workers,
            pin_memory=args.dataloader_pin_memory,
            persistent_workers=args.dataloader_persistent_workers,
            prefetch_factor=args.dataloader_prefetch_factor,
            worker_init_fn=partial(
                seed_worker, num_workers=args.dataloader_num_workers, rank=args.process_index
            ),
        )
