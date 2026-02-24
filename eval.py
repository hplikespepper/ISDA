import os
import hydra
from hydra.core.hydra_config import HydraConfig
import pytorch_lightning as pl
from hydra.utils import instantiate, to_absolute_path


def _save_eval_summary(output_dir: str, stage: str, results) -> None:
    summary_path = os.path.join(output_dir, f"summary_metrics_{stage}.txt")
    with open(summary_path, "w") as f:
        f.write(f"--- {stage.upper()} Metrics ---\n")
        if results:
            metrics = results[0]
            for key, value in sorted(metrics.items()):
                f.write(f"{key}: {value}\n")
        else:
            f.write("No metrics returned.\n")
    print(f"Metrics saved to: {summary_path}")


@hydra.main(version_base=None, config_path="conf", config_name="config_isda")
def main(conf):
    pl.seed_everything(conf.seed)
    output_dir = HydraConfig.get().runtime.output_dir
    if not conf.checkpoint:
        raise ValueError("Please provide checkpoint path, e.g. checkpoint=outputs/.../checkpoints/epoch=15.ckpt")
    checkpoint = to_absolute_path(conf.checkpoint)
    assert os.path.exists(checkpoint), f"Checkpoint {checkpoint} does not exist"

    trainer = pl.Trainer(
        logger=False,
        accelerator="gpu",
        devices=conf.gpus,
        max_epochs=1,
        limit_val_batches=conf.limit_val_batches,
        limit_test_batches=conf.limit_test_batches,
    )

    datamodule: pl.LightningDataModule = instantiate(conf.datamodule.target, test=conf.test)
    model = instantiate(conf.model.target)
    os.system('cp -a %s %s' % ('conf', output_dir))
    os.system('cp -a %s %s' % ('src', output_dir))
    if trainer.local_rank == 0:
        with open(os.path.join(HydraConfig.get().runtime.output_dir, "model.log"), "x") as f:
            print(model.net, file=f)
    if not conf.test:
        results = trainer.validate(model, datamodule, ckpt_path=checkpoint)
        if trainer.is_global_zero:
            _save_eval_summary(output_dir, "val", results)
    else:
        results = trainer.test(model, datamodule, ckpt_path=checkpoint)
        if trainer.is_global_zero:
            _save_eval_summary(output_dir, "test", results)


if __name__ == "__main__":
    main()
