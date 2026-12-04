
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


# Independent diagnostic; no training.

import random

from final_batch_schedule import (
    DeterministicBatchSchedule,
    group_layout_fingerprint
)

probe_dir = pilot_dir.parent / "final" / "batch_schedule_probe"

probe_dir.mkdir(parents=True, exist_ok=True)

with tempfile.TemporaryDirectory(
    prefix=f"logicol_final_schedule_{arm}_"
) as scratch:

    dm.cache_dir = scratch

    # Fix the original query-group construction.
    pl.seed_everything(args.random_seed, workers=True)

    dm.setup("fit")

    assert len(dm.train_dataset.queries) == 6162

    assert getattr(
        dm, "hard_negative_mode", "none"
    ) == arm_config["mode"]

    assert "hard_negative_ids" not in (
        dm.validation_dataset.queries.column_names
    )

    schedule = DeterministicBatchSchedule(
        dm,
        seed=args.random_seed
    )

    epoch_steps = schedule.steps_per_epoch

    assert epoch_steps * settings["max_epochs"] >= 2000

    group_hash = group_layout_fingerprint(
        dm.train_dataset
    )

    print("Groups:", schedule.group_count)
    print("Steps per epoch:", epoch_steps)
    print("Group layout SHA-256:", group_hash)

    # Verify complete group coverage within epochs.

    required_epochs = (
        2000 + epoch_steps - 1
    ) // epoch_steps

    for epoch in range(required_epochs):

        permutation = schedule.epoch_permutation(epoch)

        assert sorted(permutation) == list(
            range(schedule.group_count)
        )

    print("Epoch permutations: VERIFIED")

    # Probe checkpoint and epoch boundaries.

    probe_steps = sorted({
        0,
        1,
        2,
        249,
        250,
        epoch_steps - 1,
        epoch_steps,
        epoch_steps + 1,
        999,
        1999
    })

    assert all(
        0 <= step < 2000
        for step in probe_steps
    )

    records = []

    for step in probe_steps:

        python_rng = random.getstate()

        torch_rng = torch.get_rng_state().clone()

        record = schedule.describe_step(step)

        assert random.getstate() == python_rng

        assert torch.equal(
            torch.get_rng_state(), torch_rng
        )

        records.append(record)

        print(
            f"{arm} | Step {record['step']:04d}"
            f" | Epoch={record['epoch']}"
            f" | Groups={record['group_indices']}"
            f" | Hard={record['hard_sequences']}"
        )

    # Reconstruct a fresh schedule and replay
    # selected steps in reverse order.

    rebuilt_schedule = DeterministicBatchSchedule(
        dm,
        seed=args.random_seed
    )

    for expected in reversed(records):

        actual = rebuilt_schedule.describe_step(
            expected["step"] - 1
        )

        assert actual == expected

    print("Out-of-order replay: PASSED")

    # Rebuild the grouped dataset itself.

    pl.seed_everything(args.random_seed, workers=True)

    dm.setup("fit")

    assert group_layout_fingerprint(
        dm.train_dataset
    ) == group_hash

    rebuilt_schedule = DeterministicBatchSchedule(
        dm,
        seed=args.random_seed
    )

    for expected in records:

        assert rebuilt_schedule.describe_step(
            expected["step"] - 1
        ) == expected

    print("Rebuilt dataset replay: PASSED")

    report = {
        "status": "SCHEDULE_PROBE_PASSED",
        "arm": arm,
        "mode": arm_config["mode"],
        "seed": args.random_seed,
        "group_count": schedule.group_count,
        "steps_per_epoch": epoch_steps,
        "required_epochs": required_epochs,
        "group_layout_sha256": group_hash,
        "epoch_permutations_verified": True,
        "out_of_order_replay_verified": True,
        "rebuilt_dataset_replay_verified": True,
        "records": records,
        "training_steps": 0,
        "test_evaluation_performed": False
    }

    report_path = probe_dir / f"schedule_probe_{arm}.json"

    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )

    print("Saved:", report_path)

print(f"ARM {arm} SCHEDULE PROBE: PASSED")
