"""
ISDA training entry-point.

Usage:
  python train_isda.py data_root=/path/to/DeMo_processed gpus=8 batch_size=16
"""
import os
import sys
import hydra
import pytorch_lightning as pl
from pathlib import Path
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from pytorch_lightning.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    RichModelSummary,
    RichProgressBar,
)
from pytorch_lightning.loggers import TensorBoardLogger


def _cleanup_empty_training_logs(output_dir: str) -> None:
    run_dir = Path(output_dir)
    patterns = ("train_isda.log", "train_ddp_process_*.log")
    for pattern in patterns:
        for log_file in run_dir.glob(pattern):
            if log_file.is_file() and log_file.stat().st_size == 0:
                log_file.unlink()

@hydra.main(version_base=None, config_path="conf", config_name="config_isda")
def main(conf):
    pl.seed_everything(conf.seed, workers=True)
    output_dir = HydraConfig.get().runtime.output_dir

    logger = TensorBoardLogger(save_dir=output_dir, name="logs")

    callbacks = [
        ModelCheckpoint(
            dirpath=os.path.join(output_dir, "checkpoints"),
            filename="{epoch}",
            monitor=f"{conf.monitor}",
            mode="min",
            save_top_k=conf.save_top_k,
            save_last=True,
        ),
        RichModelSummary(max_depth=1),
        RichProgressBar(),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    trainer = pl.Trainer(
        logger=logger,
        gradient_clip_val=conf.gradient_clip_val,
        gradient_clip_algorithm=conf.gradient_clip_algorithm,
        max_epochs=conf.epochs,
        accelerator="gpu",
        devices=conf.gpus,
        strategy="ddp_find_unused_parameters_false",
        callbacks=callbacks,
        limit_train_batches=conf.limit_train_batches,
        limit_val_batches=conf.limit_val_batches,
        sync_batchnorm=conf.sync_bn,
    )

    model = instantiate(conf.model.target)

    # Save config + source snapshot
    os.system(f"cp -a conf {output_dir}")
    # os.system(f"cp -a src  {output_dir}")

    with open(f'{output_dir}/model.txt', 'w') as f:
        original_stdout = sys.stdout  
        sys.stdout = f  
        print(model)  
        sys.stdout = original_stdout  
    datamodule = instantiate(conf.datamodule.target)
    trainer.fit(model, datamodule, ckpt_path=conf.checkpoint)
    results = trainer.validate(model, datamodule.val_dataloader())
    if trainer.is_global_zero:
        summary_path = os.path.join(output_dir, "summary_metrics_val_last_epoch.txt")
        with open(summary_path, "w") as f:
            f.write("--- Final Metrics (Last Epoch Validation) ---\n")
            if results:
                metrics = results[0]
                for key, value in sorted(metrics.items()):
                    f.write(f"{key}: {value}\n")
            else:
                f.write("No validation metrics returned.\n")
        print(f"Metrics saved to: {summary_path}")
        _cleanup_empty_training_logs(output_dir)


if __name__ == "__main__":
    main()
