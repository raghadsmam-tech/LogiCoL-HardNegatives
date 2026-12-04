
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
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

parser.add_argument("--kind", choices=["diagnostic", "final"], required=True)
parser.add_argument("--run-id", required=True)
parser.add_argument("--resume", action="store_true")
parser.add_argument("--stop-at", type=int)
options = parser.parse_args()
assert not options.preflight, "Use the separately verified schedule probe."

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


# Full-state runner; no changes to the approved source files.
import random
import re
import shutil
import numpy as np

from final_batch_schedule import (
    DeterministicBatchSchedule, group_layout_fingerprint,
    tensor_fingerprint, BASE_FIELDS
)

FINAL = pilot_dir.parent / "final"
BUDGET_SHA = "05b69ddfcef4899a105a041296258ffb86de8b647da91dfeb45f24d1a6f1c9c1"
SCHEDULE_REPORT_SHA = "6774a712c60e6eef7de1776f23428376a51bafb6dc54a2c50caaefb09a2bdc66"
PILOT_CONFIG_SHA = "39260bac6f8674c0f544c005e1197e354966381f824bffe18606495e049cf0d7"

def read_json(path):
    return json.loads(Path(path).read_text())

def atomic_text(path, text):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)

def write_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False))

def publish_torch(path, payload):
    # Stage locally, then copy to Drive and verify before publication.
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with tempfile.TemporaryDirectory(dir="/content") as td:
        local = Path(td) / "checkpoint.pt"
        torch.save(payload, local)
        expected = sha256_file(local)
        shutil.copyfile(local, temp)
        assert sha256_file(temp) == expected
        os.replace(temp, path)
        assert sha256_file(path) == expected
    return expected

def fingerprint(value):
    """Hash tensor values and nested state, not serialization-container bytes."""
    h = hashlib.sha256()
    def add(x):
        if torch.is_tensor(x):
            t = x.detach().cpu().contiguous()
            h.update(f"tensor:{t.dtype}:{tuple(t.shape)}:".encode())
            h.update(t.numpy().tobytes())
        elif isinstance(x, np.ndarray):
            h.update(f"ndarray:{x.dtype}:{x.shape}:".encode())
            h.update(x.tobytes())
        elif isinstance(x, dict):
            h.update(b"dict{")
            for k in sorted(x, key=lambda k: (type(k).__name__, repr(k))):
                add(k)
                add(x[k])
            h.update(b"}")
        elif isinstance(x, (tuple, list)):
            h.update(f"{type(x).__name__}:{len(x)}[".encode())
            for item in x:
                add(item)
            h.update(b"]")
        else:
            h.update(f"{type(x).__name__}:{repr(x)};".encode())
    add(value)
    return h.hexdigest()

def capture_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all()
    }

def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state_all(state["torch_cuda"])

assert sha256_file(config_path) == PILOT_CONFIG_SHA
assert sha256_file(FINAL / "final_budget_decision.json") == BUDGET_SHA
assert sha256_file(FINAL / "final_batch_schedule_report.json") == SCHEDULE_REPORT_SHA
budget = read_json(FINAL / "final_budget_decision.json")
schedule_report = read_json(FINAL / "final_batch_schedule_report.json")
assert budget["optimizer_steps_per_arm"] == 2000
assert budget["seed"] == args.random_seed == 42
assert schedule_report["status"] == "DETERMINISTIC_SCHEDULE_PROBE_PASSED"
assert sha256_file(FINAL / "final_batch_schedule.py") == schedule_report["schedule_sha256"]
assert Path(sys.modules["final_batch_schedule"].__file__).resolve() == (FINAL / "final_batch_schedule.py").resolve()
assert os.environ.get("PYTHONHASHSEED") == "42"
assert args.num_workers == 0 and args.train_batch_size == 4
assert args.lr_scheduler == "constant" and args.accumulate_grad_batches == 1
assert args.gradient_checkpointing and args.warmup_steps == 25
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
assert re.fullmatch(r"[A-Za-z0-9_-]{1,80}", options.run_id)
runner_sha = sha256_file(Path(__file__).resolve())
if options.kind == "final":
    # Fail closed until P3-11 creates a separately verified authorization.
    authorization = read_json(FINAL / "final_run_authorization.json")
    assert authorization["status"] == "FINAL_CONFIGURATION_FROZEN"
    assert authorization["runner_sha256"] == runner_sha
    assert authorization["budget_decision_sha256"] == BUDGET_SHA
    assert authorization["schedule_report_sha256"] == SCHEDULE_REPORT_SHA
    assert authorization["optimizer_steps_per_arm"] == 2000
    assert authorization["recovery_verified"] is True
    assert options.stop_at is None
    target = 2000
    interval = 250
    root = FINAL / "runs"
else:
    target = 32
    interval = 16
    assert options.stop_at in (None, 16)
    root = FINAL / "recovery_tests"

stop_at = options.stop_at or target
run_dir = root / arm / options.run_id
meta_path = run_dir / "run_metadata.json"
ckpt_dir = run_dir / "checkpoints"
if options.resume:
    assert meta_path.is_file(), "No existing run metadata."
else:
    run_dir.mkdir(parents=True, exist_ok=False)
    ckpt_dir.mkdir()
assert ckpt_dir.is_dir()

# Explicit deterministic policy for both uninterrupted and resumed runs.
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
device = torch.device("cuda:0")
args.output_dir = str(run_dir)

with tempfile.TemporaryDirectory(prefix=f"logicol_final_{arm}_", dir="/content") as scratch:
    dm.cache_dir = scratch
    # This is the exact seed placement used by the successful schedule probe.
    pl.seed_everything(args.random_seed, workers=True)
    dm.setup("fit")
    assert len(dm.train_dataset.queries) == 6162
    assert getattr(dm, "hard_negative_mode", "none") == arm_config["mode"]
    assert "hard_negative_ids" not in dm.validation_dataset.queries.column_names
    if arm in {"B", "C"}:
        selected = read_json(selection_path)["rows"]
        expected = {r["query_id"]: r["hard_negative_ids"] for r in selected}
        assert len(expected) == 6162
        seen = set()
        total = targeted = 0
        for row in dm.train_dataset.queries.select_columns(["query_id", "hard_negative_ids"]):
            qid = row["query_id"]
            assert qid not in seen and row["hard_negative_ids"] == expected[qid]
            seen.add(qid)
            total += len(row["hard_negative_ids"])
            targeted += bool(row["hard_negative_ids"])
        assert len(seen) == 6162 and total == 7770 and targeted == 1554

    schedule = DeterministicBatchSchedule(dm, seed=args.random_seed)
    group_hash = group_layout_fingerprint(dm.train_dataset)
    assert group_hash == schedule_report["group_layout_sha256"]
    assert schedule.steps_per_epoch == schedule_report["steps_per_epoch"] == 393
    probe_info = schedule_report["arm_reports"][arm]
    assert sha256_file(probe_info["path"]) == probe_info["sha256"]
    probe = read_json(probe_info["path"])
    probes = {r["step"]: r for r in probe["records"]}

    # Use the original LitEncoder, objective and configure_optimizers.
    # This explicit step loop avoids Lightning mid-epoch loader restoration.
    pl.seed_everything(args.random_seed, workers=True)
    model = LitEncoder(args)
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    initial_hash = digest.hexdigest()
    assert initial_hash == config["initialization"]["expected_initial_weight_sha256"]

    model.to(device)
    model.train()
    model.encoder.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    assert model.encoder.is_gradient_checkpointing

    # The original training_step uses Lightning self.log only for telemetry.
    # Capture its scalar values instead of requiring a Lightning Trainer.
    logged = {}
    def capture_log(name, value, *args_, **kwargs_):
        logged[name] = value.detach() if torch.is_tensor(value) else value
    model.log = capture_log
    configured = model.configure_optimizers()
    optimizer = configured["optimizer"]
    scheduler = configured["lr_scheduler"]["scheduler"]
    assert configured["lr_scheduler"]["interval"] == "step"
    assert isinstance(optimizer, torch.optim.AdamW)
    assert all(g["weight_decay"] == 0.01 for g in optimizer.param_groups)
    scaler = torch.cuda.amp.GradScaler(init_scale=128.0)

    metadata = {
        "arm": arm, "mode": arm_config["mode"], "kind": options.kind,
        "run_id": options.run_id, "target_steps": target, "checkpoint_interval": interval,
        "seed": args.random_seed, "initial_weight_sha256": initial_hash,
        "runner_sha256": runner_sha, "config_sha256": PILOT_CONFIG_SHA,
        "budget_decision_sha256": BUDGET_SHA, "schedule_report_sha256": SCHEDULE_REPORT_SHA,
        "selection_sha256": arm_config["selection_sha256"],
        "group_layout_sha256": group_hash, "steps_per_epoch": schedule.steps_per_epoch,
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "lightning": pl.__version__, "deterministic_algorithms": True,
        "test_evaluation_performed": False
    }
    records = []
    completed = 0
    if options.resume:
        assert read_json(meta_path) == metadata, "Run identity or environment changed."
        manifests = sorted(ckpt_dir.glob("step_*.json"))
        assert manifests, "No committed checkpoint; use a fresh run ID."
        manifest = read_json(manifests[-1])
        path = ckpt_dir / manifest["checkpoint_file"]
        assert sha256_file(path) == manifest["checkpoint_sha256"]
        state = torch.load(path, map_location="cpu")
        assert state["metadata"] == metadata
        completed = state["completed_steps"]
        assert completed == manifest["completed_steps"]
        assert path.name == f"step_{completed:05d}.pt"
        assert 0 < completed <= target
        records = state["records"]
        assert [r["step"] for r in records] == list(range(1, completed + 1))
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        assert scheduler.last_epoch == completed
        restored_rng = state["rng"]
        restore_rng(restored_rng)
        assert fingerprint(capture_rng()) == fingerprint(restored_rng)
        del state, restored_rng
        print(f"RESUME VERIFIED: step {completed}", flush=True)
    else:
        write_json(meta_path, metadata)
        assert scheduler.last_epoch == 0

    assert completed <= stop_at
    torch.cuda.reset_peak_memory_stats()
    session_started = time.perf_counter()
    print(f"RUN {options.kind} | ARM {arm} | {completed} -> {stop_at} / {target}", flush=True)

    def commit(step):
        # Capture state only after successful optimizer + scheduler update.
        rng = capture_rng()
        payload = {
            "metadata": metadata, "completed_steps": step, "records": records,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "rng": rng
        }
        name = f"step_{step:05d}"
        path = ckpt_dir / (name + ".pt")
        marker = ckpt_dir / (name + ".json")
        assert not marker.exists(), "Do not overwrite a committed checkpoint."
        checkpoint_sha = publish_torch(path, payload)
        write_json(marker, {
            "completed_steps": step, "checkpoint_file": path.name,
            "checkpoint_sha256": checkpoint_sha,
            "run_metadata_sha256": sha256_file(meta_path)
        })
        assert read_json(marker)["checkpoint_sha256"] == sha256_file(path)
        atomic_text(run_dir / "training_steps.jsonl",
                    "".join(json.dumps(r, allow_nan=False) + "\n" for r in records))
        # Keep two most recent committed checkpoints for final runs only.
        if options.kind == "final":
            for old in sorted(ckpt_dir.glob("step_*.json"))[:-2]:
                old_path = ckpt_dir / read_json(old)["checkpoint_file"]
                old.unlink()
                old_path.unlink(missing_ok=True)
        restore_rng(rng)
        print(f"COMMITTED CHECKPOINT: {step} | {checkpoint_sha}", flush=True)

    for index in range(completed, stop_at):
        step_started = time.perf_counter()
        epoch, batch_index, groups = schedule.indices_for_step(index)
        batch = schedule.batch_for_step(index)
        hard_ids = getattr(batch, "hard_input_ids", None)
        count = 0 if hard_ids is None else hard_ids.shape[0]
        hard_hash = owner_hash = None
        if arm == "A":
            assert hard_ids is None
        else:
            assert batch.hard_keep.dtype == torch.bool
            assert batch.hard_keep.shape == (len(batch.query_indices), count)
            assert count % 5 == 0
            if count:
                assert (batch.hard_keep.sum(dim=0) == 1).all().item()
            hard_hash = tensor_fingerprint(batch, ["hard_input_ids", "hard_attention_mask", "hard_keep"])
            owner_hash = tensor_fingerprint(batch, ["hard_keep"])
        record = {
            "step": index + 1, "epoch": epoch, "batch_index": batch_index,
            "group_indices": groups, "queries": len(batch.query_indices),
            "base_sequences": batch.input_ids.shape[0], "hard_sequences": count,
            "base_batch_sha256": tensor_fingerprint(batch, BASE_FIELDS),
            "hard_batch_sha256": hard_hash, "hard_ownership_sha256": owner_hash
        }
        if index + 1 in probes:
            assert record == probes[index + 1], "Verified schedule probe mismatch."
        lr = optimizer.param_groups[0]["lr"]
        expected_lr = args.learning_rate * min(index / args.warmup_steps, 1.0)
        assert math.isclose(lr, expected_lr, rel_tol=1e-6, abs_tol=1e-12)
        optimizer.zero_grad(set_to_none=True)
        logged.clear()
        batch = batch.to(device)
        scale_before = scaler.get_scale()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            loss = model.training_step(batch, batch_index)
        value = float(loss.detach().item())
        assert math.isfinite(value), "Nonfinite loss."
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        assert scaler.get_scale() >= scale_before, "FP16 overflow; no successful update committed."
        scheduler.step()
        assert scheduler.last_epoch == index + 1
        torch.cuda.synchronize()
        components = {k: float(v.item() if torch.is_tensor(v) else v) for k, v in logged.items()}
        assert all(math.isfinite(v) for v in components.values())
        record.update({
            "loss": value, "learning_rate": lr, "gradient_scale": scaler.get_scale(),
            "components": components,
            "step_seconds": time.perf_counter() - step_started,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3
        })
        records.append(record)
        step = index + 1
        if step == 1 or step % 10 == 0 or step == stop_at:
            print(f"{arm} | Step {step:04d} | loss={value:.6f} | LR={lr:.8f} | hard={count}", flush=True)
        if step % interval == 0 or step == stop_at:
            commit(step)

    assert len(records) == stop_at
    if stop_at < target:
        print(f"PLANNED INTERRUPTION: {stop_at}; resume same run-id.", flush=True)
        sys.exit(0)

    # Export an evaluation-only Lightning-compatible checkpoint separately.
    # Actual load_from_checkpoint compatibility is tested in section 12.4.
    final_ckpt = run_dir / "final_model.ckpt"
    export_rng = capture_rng()
    final_sha = publish_torch(final_ckpt, {
        "state_dict": model.state_dict(),
        "hyper_parameters": dict(model.hparams),
        "pytorch-lightning_version": pl.__version__,
        "global_step": target,
        "epoch": (target - 1) // schedule.steps_per_epoch
    })
    restore_rng(export_rng)
    atomic_text(run_dir / "training_steps.jsonl",
                "".join(json.dumps(r, allow_nan=False) + "\n" for r in records))
    report = {
        "status": "TRAINING_COMPLETED", **metadata,
        "optimizer_steps": target, "fp16_overflows": 0,
        "model_state_sha256": fingerprint(model.state_dict()),
        "optimizer_state_sha256": fingerprint(optimizer.state_dict()),
        "scheduler_state_sha256": fingerprint(scheduler.state_dict()),
        "scaler_state_sha256": fingerprint(scaler.state_dict()),
        "rng_state_sha256": fingerprint(capture_rng()),
        "checkpoint_file": str(final_ckpt), "checkpoint_sha256": final_sha,
        "training_log": str(run_dir / "training_steps.jsonl"),
        "training_log_sha256": sha256_file(run_dir / "training_steps.jsonl"),
        "sum_step_seconds": sum(r["step_seconds"] for r in records),
        "peak_allocated_gib": max(r["peak_allocated_gib"] for r in records),
        "peak_reserved_gib": max(r["peak_reserved_gib"] for r in records),
        "last_session_seconds": time.perf_counter() - session_started
    }
    write_json(run_dir / "final_training_report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    print(f"ARM {arm} {options.kind.upper()}: COMPLETED", flush=True)
