
import random
import hashlib
import json
import math
import torch


BASE_FIELDS = [
    "input_ids",
    "attention_mask",
    "query_indices",
    "document_indices",
    "pos_mask",
    "unallowed_neg_mask",
    "subset_relation",
    "exclusion_relation"
]


def derive_seed(seed, namespace, index):

    payload = f"{seed}:{namespace}:{index}".encode()

    digest = hashlib.sha256(payload).digest()

    return int.from_bytes(
        digest[:8], "big"
    ) % (2**63 - 1)


def tensor_fingerprint(batch, fields):

    digest = hashlib.sha256()

    for field in fields:

        tensor = getattr(batch, field)

        digest.update(field.encode())

        digest.update(
            str(tuple(tensor.shape)).encode()
        )

        digest.update(
            tensor.detach().cpu()
            .contiguous().numpy().tobytes()
        )

    return digest.hexdigest()


def group_layout_fingerprint(dataset):

    digest = hashlib.sha256()

    for key in dataset.query_group_keys:

        group = dataset.query_group[key]

        record = {
            "key": list(key),
            "queries": [
                {
                    "nl_query": q["nl_query"],
                    "queries": list(q["queries"]),
                    "operators": list(q["operators"]),
                    "documents": list(q["documents"])
                }
                for q in group["queries"]
            ],
            "subset_relation": group["subset_relation"],
            "exclusion_relation": group["exclusion_relation"]
        }

        digest.update(
            json.dumps(
                record,
                sort_keys=True,
                ensure_ascii=False
            ).encode("utf-8")
        )

        digest.update(b"\n")

    return digest.hexdigest()


class DeterministicBatchSchedule:

    def __init__(self, dm, seed=42):

        self.dm = dm
        self.dataset = dm.train_dataset

        self.seed = seed

        self.batch_size = dm.train_batch_size

        self.group_count = len(self.dataset)

        self.steps_per_epoch = math.ceil(
            self.group_count / self.batch_size
        )

        self.permutations = {}

        assert dm.num_workers == 0
        assert self.batch_size == 4
        assert self.group_count > 0


    def epoch_permutation(self, epoch):

        if epoch not in self.permutations:

            generator = torch.Generator()

            generator.manual_seed(
                derive_seed(
                    self.seed,
                    "epoch-permutation",
                    epoch
                )
            )

            self.permutations[epoch] = (
                torch.randperm(
                    self.group_count,
                    generator=generator
                ).tolist()
            )

        return self.permutations[epoch]


    def indices_for_step(self, step):

        assert isinstance(step, int)
        assert step >= 0

        epoch, batch_index = divmod(
            step,
            self.steps_per_epoch
        )

        permutation = self.epoch_permutation(epoch)

        start = batch_index * self.batch_size

        indices = permutation[
            start:start + self.batch_size
        ]

        assert len(indices) > 0

        return epoch, batch_index, indices


    def batch_for_step(self, step):

        epoch, batch_index, indices = (
            self.indices_for_step(step)
        )

        # Preserve the training process's Python RNG.
        previous_state = random.getstate()

        try:

            random.seed(
                derive_seed(
                    self.seed,
                    "positive-document-sampling",
                    step
                )
            )

            examples = [
                self.dataset[index]
                for index in indices
            ]

            batch = self.dm.convert_train_to_features(
                examples
            )

        finally:

            random.setstate(previous_state)

        return batch


    def describe_step(self, step):

        epoch, batch_index, indices = (
            self.indices_for_step(step)
        )

        batch = self.batch_for_step(step)

        hard_ids = getattr(
            batch, "hard_input_ids", None
        )

        n_hard = (
            hard_ids.shape[0]
            if hard_ids is not None
            else 0
        )

        hard_hash = None
        ownership_hash = None

        if hard_ids is not None:

            keep = batch.hard_keep

            assert keep.dtype == torch.bool

            assert keep.shape == (
                len(batch.query_indices),
                n_hard
            )

            if n_hard:

                assert (
                    keep.sum(dim=0) == 1
                ).all().item()

            hard_hash = tensor_fingerprint(
                batch,
                [
                    "hard_input_ids",
                    "hard_attention_mask",
                    "hard_keep"
                ]
            )

            ownership_hash = tensor_fingerprint(
                batch, ["hard_keep"]
            )

        return {
            "step": step + 1,
            "epoch": epoch,
            "batch_index": batch_index,
            "group_indices": indices,
            "queries": len(batch.query_indices),
            "base_sequences": batch.input_ids.shape[0],
            "hard_sequences": n_hard,
            "base_batch_sha256": tensor_fingerprint(
                batch, BASE_FIELDS
            ),
            "hard_batch_sha256": hard_hash,
            "hard_ownership_sha256": ownership_hash
        }
