import os

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.strategies import DDPStrategy

from arguments import create_argparser, make_experiment_id
from datamodule.complex_query_dataset import ComplexQueryDataModule
from model.encoder import LitEncoder



class ColabTrainingSetup(pl.Callback):
    def on_train_start(self, trainer, pl_module):
        pl_module.train()
        if pl_module.params.gradient_checkpointing:
            pl_module.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            assert pl_module.encoder.is_gradient_checkpointing
            print("Gradient checkpointing active at training start.")

def main(args):
    
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.multiprocessing.set_sharing_strategy('file_system')

    pl.seed_everything(args.random_seed, workers=True)

    experiment_id = make_experiment_id(args)

    experiment_dir = os.path.join(args.output_dir, experiment_id)
    if not os.path.exists(experiment_dir):
        os.makedirs(experiment_dir)

    if not os.path.exists(args.cache_dir):
        os.makedirs(args.cache_dir)

    model = LitEncoder(args)
    
    dm = ComplexQueryDataModule(
        train_queries_path=args.train_queries,
        val_queries_path=args.val_queries,
        test_queries_path=args.test_queries,
        doc_path=args.documents,
        model_name_or_path=args.model_name,
        cache_dir=args.cache_dir,
        batch_strategy=args.batch_strategy,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.val_batch_size,
        max_seq_length=args.max_seq_length,
        num_workers=args.num_workers,
        alpha=args.alpha,
        sanity=args.sanity,
        query_key=args.query_key,
        doc_key=args.doc_key,
        num_pos=args.num_pos,
        loose_exclusion_loss=args.loose_exclusion_loss,
    )

     # Wandb logger
    logger = CSVLogger(
        name=args.project_name,
        version=f"{experiment_id}",
        save_dir=experiment_dir,
    )

    # Metrics are recorded through CSVLogger.

    lr_monitor = LearningRateMonitor(logging_interval="step")

    # COLAB_CHECKPOINT_RESUME_V2
    checkpoint_callback = ModelCheckpoint(
        dirpath=experiment_dir,
        monitor=None,
        save_top_k=0,
        save_last=True,
        save_weights_only=False,
        every_n_train_steps=100,
        every_n_epochs=0,
        save_on_train_epoch_end=False,
        enable_version_counter=False,
    )

    precision = {"fp16": "16-mixed", "bf16": "bf16-mixed"}.get(args.precision, args.precision)

    if 'bert' in args.model_name or 'e5' in args.model_name or 'contriever' in args.model_name or 'gte' in args.model_name:
        strategy = DDPStrategy(find_unused_parameters=True)
    else:
        strategy = DDPStrategy(find_unused_parameters=False) # if args.gpus > 1 else None

    trainer = pl.Trainer(
        default_root_dir=experiment_dir,
        max_epochs=args.num_epoch,
        logger=logger,
        enable_checkpointing=True,
        strategy=strategy if args.gpus > 1 else "auto",
        precision=precision,
        check_val_every_n_epoch=args.validate_every if args.validate else 1,
        callbacks=[lr_monitor, checkpoint_callback, ColabTrainingSetup()],
        accelerator='gpu',
        devices=args.gpus,
        accumulate_grad_batches=args.accumulate_grad_batches,
        limit_val_batches=args.limit_val_batches if args.validate else 0,
        num_sanity_val_steps=2 if args.validate else 0,
        log_every_n_steps=10,
    )

    if args.train:
        resume_path = os.environ.get("LOGICOL_RESUME") or None
        if resume_path and not os.path.isfile(resume_path):
            raise FileNotFoundError(resume_path)
        trainer.fit(model, datamodule=dm, ckpt_path=resume_path)
        trainer.save_checkpoint(os.path.join(experiment_dir, "final.ckpt"))

    if args.evaluate:
        trainer.test(model, datamodule=dm)


if __name__ == '__main__':
    args = create_argparser()
    main(args)
