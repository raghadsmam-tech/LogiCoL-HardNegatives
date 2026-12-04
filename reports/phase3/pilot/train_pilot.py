
import os
import sys
import json
import time
import math
import hashlib
import argparse
import tempfile

from pathlib import Path
from datetime import datetime, timezone

# --------------------------------------------------
# 1. Read the shared configuration
# --------------------------------------------------

parser = argparse.ArgumentParser()

parser.add_argument(
    "--config", required=True
)

parser.add_argument(
    "--arm", choices=["A", "B", "C"], required=True
)

parser.add_argument(
    "--preflight", action="store_true"
)

options = parser.parse_args()

config_path = Path(options.config).resolve()
pilot_dir = config_path.parent

config = json.loads(config_path.read_text())
arm = options.arm
arm_config = config["arms"][arm]
settings = config["training"]

source = Path(config["source_directory"])

def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


assert config["status"] == "TRAINING_SETTINGS_VERIFIED"
assert config["test_evaluation"] is False

# Verify the shared validation configuration.

validation_path = (
    pilot_dir / "validation" /
    "pilot_validation_manifest.json"
)

validation = json.loads(validation_path.read_text())

assert validation["status"] == "DATASET_PREPARED"
assert validation["split"] == "validation"

assert (
    validation["pilot_config_sha256"]
    == sha256_file(config_path)
)

evaluator_report = json.loads(
    (pilot_dir / "pilot_evaluator_report.json").read_text()
)

assert evaluator_report["status"] == "EVALUATOR_PREPARED"

assert (
    evaluator_report["validation_manifest_sha256"]
    == sha256_file(validation_path)
)

assert (
    evaluator_report["pilot_config_sha256"]
    == sha256_file(config_path)
)

for key, hash_key in [
    ("queries_file", "queries_sha256"),
    ("corpus_file", "corpus_sha256")
]:

    assert (
        sha256_file(validation[key])
        == validation[hash_key]
    )

assert (
    sha256_file(evaluator_report["evaluator_file"])
    == evaluator_report["evaluator_sha256"]
)

# Verify the approved training source.

for relative, expected in config["source_hashes"].items():

    assert sha256_file(source / relative) == expected

print("Shared artifacts and source: VERIFIED", flush=True)


# --------------------------------------------------
# 2. Configure the experimental arm
# --------------------------------------------------

os.environ["LOGICOL_HARD_NEGATIVE_MODE"] = (
    arm_config["mode"]
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

os.environ.pop("LOGICOL_HARD_NEGATIVE_ROWS", None)
os.environ.pop("LOGICOL_RESUME", None)

if arm in {"B", "C"}:

    selection_path = Path(arm_config["selection_file"])

    assert (
        sha256_file(selection_path)
        == arm_config["selection_sha256"]
    )

    os.environ["LOGICOL_HARD_NEGATIVE_ROWS"] = str(
        selection_path
    )

os.chdir(source)
sys.path.insert(0, str(source))

import torch
import pytorch_lightning as pl

from arguments import create_argparser
from model.encoder import LitEncoder

from datamodule.complex_query_dataset import (
    ComplexQueryDataModule
)

from main import ColabTrainingSetup
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.plugins.precision import MixedPrecision

assert torch.__version__ == "2.3.0+cu121"
assert pl.__version__ == "2.4.0"

print("Arm:", arm)
print("Mode:", arm_config["mode"])
print("Environment versions: VERIFIED")

sys.argv = ["train_pilot.py"] + config["common_cli"]

args = create_argparser()

assert args.train
assert not args.validate
assert not args.evaluate
assert not args.load_checkpoint

pl.seed_everything(args.random_seed, workers=True)


# --------------------------------------------------
# 3. Restore the actual training DataModule
# --------------------------------------------------

project_dir = source.parent.parent
data_dir = project_dir / "data"

dm = ComplexQueryDataModule(
    train_queries_path=str(
        data_dir / Path(args.train_queries).name
    ),
    val_queries_path=str(
        data_dir / Path(args.val_queries).name
    ),
    test_queries_path=str(
        data_dir / Path(args.test_queries).name
    ),
    doc_path=str(
        data_dir / Path(args.documents).name
    ),
    model_name_or_path=args.model_name,
    cache_dir=args.cache_dir,
    batch_strategy=args.batch_strategy,
    train_batch_size=args.train_batch_size,
    eval_batch_size=args.val_batch_size,
    max_seq_length=args.max_seq_length,
    num_workers=args.num_workers,
    alpha=args.alpha,
    seed=args.random_seed,
    query_key=args.query_key,
    doc_key=args.doc_key,
    num_pos=args.num_pos,
    loose_exclusion_loss=args.loose_exclusion_loss,
)

for name in [
    "train_cache_file",
    "val_cache_file",
    "test_cache_file",
    "doc_cache_file"
]:

    path = Path(getattr(dm, name))

    assert (path / "dataset_info.json").is_file(), (
        f"Missing prepared cache: {path}"
    )

    print(f"{name}: FOUND")

print("DataModule constructor: VERIFIED")

if options.preflight:

    with tempfile.TemporaryDirectory(
        prefix=f"logicol_preflight_{arm}_"
    ) as probe_dir:

        # Cache paths are already resolved.
        # Keep diagnostic writes outside shared caches.
        dm.cache_dir = probe_dir

        dm.setup("fit")

        assert (
            getattr(dm, "hard_negative_mode", "none")
            == arm_config["mode"]
        )

        print("DataModule setup: PASSED")
        print("Hard-negative mode: VERIFIED")

        queries = dm.train_dataset.queries

        assert len(queries) == 6162

        assert "hard_negative_ids" not in (
            dm.validation_dataset.queries.column_names
        )

        if arm in {"B", "C"}:

            selection = json.loads(
                selection_path.read_text()
            )

            expected = {
                row["query_id"]: row["hard_negative_ids"]
                for row in selection["rows"]
            }

            assert len(expected) == 6162

            seen = set()
            targeted = 0
            total = 0

            for row in queries.select_columns(
                ["query_id", "hard_negative_ids"]
            ):

                qid = row["query_id"]
                ids = row["hard_negative_ids"]

                assert qid not in seen
                assert ids == expected[qid]

                seen.add(qid)
                targeted += bool(ids)
                total += len(ids)

            assert len(seen) == 6162
            assert targeted == 1554
            assert total == 7770

            print("Targeted queries:", targeted)
            print("Attached hard negatives:", total)
            print("Exact selection attachment: VERIFIED")

        # Inspect an actual training batch.
        batch = next(iter(dm.train_dataloader()))

        print(
            "Base input shape:",
            tuple(batch.input_ids.shape)
        )

        if arm == "A":

            assert getattr(
                batch, "hard_input_ids", None
            ) is None

        else:

            n_queries = len(batch.query_indices)
            n_hard = batch.hard_input_ids.shape[0]

            assert batch.hard_keep.dtype == torch.bool

            assert batch.hard_keep.shape == (
                n_queries, n_hard
            )

            assert batch.hard_input_ids.shape == (
                n_hard, 512
            )

            assert (
                batch.hard_input_ids.shape
                == batch.hard_attention_mask.shape
            )

            if n_hard:

                assert (
                    batch.hard_keep.sum(dim=0) == 1
                ).all().item()

            print(
                "Hard-negative shape:",
                tuple(batch.hard_input_ids.shape)
            )

        print("Training batch structure: VERIFIED")
        print("Validation isolation: VERIFIED")

    print("PILOT PREFLIGHT: PASSED")
    print("Training steps: 0")

    sys.exit(0)


# --------------------------------------------------
# 4. Create an isolated run directory
# --------------------------------------------------

assert torch.cuda.is_available()

stamp = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S_%f_UTC"
)

run_dir = pilot_dir / "runs" / arm / stamp
run_dir.mkdir(parents=True, exist_ok=False)

args.output_dir = str(run_dir)

# Keep diagnostic writes out of the prepared cache.

scratch = tempfile.TemporaryDirectory(
    prefix=f"logicol_pilot_{arm}_"
)

dm.cache_dir = scratch.name

print("GPU:", torch.cuda.get_device_name(0))
print("Run directory:", run_dir, flush=True)

# --------------------------------------------------
# 5. Initialize fresh pretrained weights
# --------------------------------------------------

model = LitEncoder(args)

digest = hashlib.sha256()

for name, tensor in sorted(model.state_dict().items()):

    digest.update(name.encode("utf-8"))

    digest.update(
        tensor.detach().cpu()
        .contiguous().numpy().tobytes()
    )

initial_hash = digest.hexdigest()

assert initial_hash == (
    config["initialization"][
        "expected_initial_weight_sha256"
    ]
)

print("Identical initial weights: VERIFIED")


# --------------------------------------------------
# 6. Monitor training and batch parity
# --------------------------------------------------

class PilotMonitor(pl.Callback):

    def __init__(self):

        self.records = []

    def on_train_start(self, trainer, pl_module):

        assert (
            getattr(dm, "hard_negative_mode", "none")
            == arm_config["mode"]
        )

        print("Training DataModule mode: VERIFIED")

        queries = dm.train_dataset.queries

        assert len(queries) == 6162

        assert pl_module.encoder.is_gradient_checkpointing

        assert "hard_negative_ids" not in (
            dm.validation_dataset.queries.column_names
        )

        if arm in {"B", "C"}:

            selected = json.loads(
                selection_path.read_text()
            )

            expected = {
                row["query_id"]: row["hard_negative_ids"]
                for row in selected["rows"]
            }

            seen = set()
            total = 0

            for row in queries.select_columns(
                ["query_id", "hard_negative_ids"]
            ):

                qid = row["query_id"]
                ids = row["hard_negative_ids"]

                assert qid not in seen
                assert ids == expected[qid]

                seen.add(qid)
                total += len(ids)

            assert len(seen) == 6162
            assert total == 7770

        print("Training data attachment: VERIFIED")

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    def on_train_batch_start(
        self, trainer, pl_module, batch, batch_idx
    ):

        digest = hashlib.sha256()

        fields = [
            "input_ids",
            "attention_mask",
            "query_indices",
            "document_indices",
            "pos_mask",
            "unallowed_neg_mask",
            "subset_relation",
            "exclusion_relation"
        ]

        for field in fields:

            tensor = getattr(batch, field)

            digest.update(field.encode("utf-8"))

            digest.update(
                str(tuple(tensor.shape)).encode("utf-8")
            )

            digest.update(
                tensor.detach().cpu()
                .contiguous().numpy().tobytes()
            )

        self.batch_hash = digest.hexdigest()

        hard_ids = getattr(batch, "hard_input_ids", None)

        self.n_hard = (
            hard_ids.shape[0]
            if hard_ids is not None else 0
        )

        if arm == "A":
            assert self.n_hard == 0

        else:

            keep = batch.hard_keep

            assert keep.shape == (
                len(batch.query_indices),
                self.n_hard
            )

            if self.n_hard:
                assert (keep.sum(dim=0) == 1).all().item()

        self.scale_before = (
            trainer.precision_plugin.scaler.get_scale()
        )

        self.lr_before = (
            trainer.optimizers[0].param_groups[0]["lr"]
        )

        torch.cuda.synchronize()

        self.started = time.perf_counter()

    def on_train_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx
    ):

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - self.started

        loss = (
            outputs["loss"]
            if isinstance(outputs, dict)
            else outputs
        )

        value = float(loss.detach().item())

        assert math.isfinite(value)

        scale_after = (
            trainer.precision_plugin.scaler.get_scale()
        )

        assert scale_after >= self.scale_before, (
            "FP16 overflow: pilot run stopped."
        )

        step = int(trainer.global_step)

        assert step == len(self.records) + 1

        record = {
            "step": step,
            "loss": value,
            "learning_rate": self.lr_before,
            "base_batch_sha256": self.batch_hash,
            "queries": len(batch.query_indices),
            "base_sequences": batch.input_ids.shape[0],
            "hard_sequences": self.n_hard,
            "step_seconds": elapsed,
            "gradient_scale": scale_after,
            "peak_allocated_gib":
                torch.cuda.max_memory_allocated() / 1024**3
        }

        self.records.append(record)

        with (run_dir / "training_steps.jsonl").open("a") as f:

            f.write(
                json.dumps(record, allow_nan=False) + "\n"
            )

        if step == 1 or step % 10 == 0:

            print(
                f"{arm} | Step {step:03d} "
                f"| Loss={value:.6f} "
                f"| LR={self.lr_before:.8f} "
                f"| Hard={self.n_hard} "
                f"| Time={elapsed:.3f}s",
                flush=True
            )


# --------------------------------------------------
# 7. Run the original optimization pipeline
# --------------------------------------------------

monitor = PilotMonitor()

logger = CSVLogger(
    save_dir=str(run_dir),
    name="logs"
)

precision_plugin = MixedPrecision(
    precision="16-mixed",
    device="cuda",
    scaler=torch.cuda.amp.GradScaler(
        init_scale=128.0
    )
)

trainer = pl.Trainer(
    accelerator="gpu",
    devices=1,
    strategy="auto",
    plugins=[precision_plugin],
    max_epochs=settings["max_epochs"],
    max_steps=settings["max_steps"],
    accumulate_grad_batches=1,
    limit_val_batches=0,
    num_sanity_val_steps=0,
    logger=logger,
    log_every_n_steps=10,
    enable_checkpointing=False,
    enable_model_summary=False,
    enable_progress_bar=False,
    callbacks=[
        ColabTrainingSetup(),
        monitor
    ]
)

training_started = time.perf_counter()

trainer.fit(
    model,
    datamodule=dm,
    ckpt_path=None
)

torch.cuda.synchronize()

training_seconds = (
    time.perf_counter() - training_started
)

assert trainer.global_step == settings["max_steps"]
assert len(monitor.records) == settings["max_steps"]

# --------------------------------------------------
# 8. Save an evaluation-only Lightning checkpoint
# --------------------------------------------------

checkpoint_path = run_dir / "pilot_final.ckpt"

checkpoint_started = time.perf_counter()

trainer.save_checkpoint(
    str(checkpoint_path),
    weights_only=True
)

checkpoint_seconds = (
    time.perf_counter() - checkpoint_started
)

assert checkpoint_path.is_file()

# --------------------------------------------------
# 9. Save training metrics and provenance
# --------------------------------------------------

report = {
    "status": "TRAINING_COMPLETED",
    "arm": arm,
    "mode": arm_config["mode"],
    "seed": args.random_seed,
    "gpu": torch.cuda.get_device_name(0),
    "initial_weight_sha256": initial_hash,
    "config_sha256": sha256_file(config_path),
    "selection_sha256": arm_config["selection_sha256"],
    "validation_manifest_sha256": sha256_file(
        validation_path
    ),
    "optimizer_steps": trainer.global_step,
    "fp16_overflow_count": 0,
    "training_seconds": training_seconds,
    "checkpoint_seconds": checkpoint_seconds,
    "mean_step_seconds": sum(
        row["step_seconds"]
        for row in monitor.records[2:]
    ) / len(monitor.records[2:]),
    "peak_allocated_gib":
        torch.cuda.max_memory_allocated() / 1024**3,
    "peak_reserved_gib":
        torch.cuda.max_memory_reserved() / 1024**3,
    "checkpoint_file": str(checkpoint_path),
    "checkpoint_sha256": sha256_file(checkpoint_path),
    "checkpoint_size_mib":
        checkpoint_path.stat().st_size / 1024**2,
    "checkpoint_weights_only": True,
    "training_log": str(
        run_dir / "training_steps.jsonl"
    ),
    "evaluation_performed": False,
    "test_evaluation_performed": False
}

report_path = run_dir / "pilot_training_report.json"

report_path.write_text(
    json.dumps(report, indent=2, allow_nan=False),
    encoding="utf-8"
)

print("\n" + json.dumps(report, indent=2))

print("\nSaved checkpoint:", checkpoint_path)
print("Saved training report:", report_path)
print(f"ARM {arm} PILOT TRAINING: COMPLETED")

scratch.cleanup()
