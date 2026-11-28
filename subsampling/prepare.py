"""Fetch the pinned official archive and export MMLU scores and metadata."""

import argparse
import hashlib
import json
import pickle
import shutil
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd


COMMIT = "e9a8b1031b0340571beb6c9ca3a27891be09a8fd"
SOURCE = f"https://raw.githubusercontent.com/felipemaiapolo/tinyBenchmarks/{COMMIT}/"
ARCHIVE = "tutorials/data/lb.pickle"
SHA256 = "34f44d6a819512ef74d00a95288d252fa679288a10ca167cd97fdbc3aae66437"
PREFIX = "harness_hendrycksTest_"
N_MODELS, N_ITEMS, N_SUBJECTS, N_TARGETS = 395, 14042, 57, 100


def verify(path):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"Unexpected SHA-256 for {path}: {digest}")


def fetch(path, local_archive):
    if path.exists():
        verify(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    try:
        if local_archive:
            shutil.copyfile(local_archive, temp)
        else:
            with urlopen(SOURCE + ARCHIVE, timeout=120) as source, temp.open("wb") as output:
                shutil.copyfileobj(source, output)
        verify(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def prepare(root, local_archive=None):
    path = root / "raw" / "lb.pickle"
    fetch(path, local_archive)
    # The fingerprint is checked before unpickling the pinned official file.
    with path.open("rb") as handle:
        archive = pickle.load(handle)
    models = [str(name) for name in archive["models"]]
    if len(models) != N_MODELS or len(set(models)) != N_MODELS:
        raise ValueError("Unexpected model count or duplicate model IDs")

    tasks = sorted(key for key in archive["data"] if key.startswith(PREFIX) and key.endswith("_5"))
    item_tables, blocks = [], []
    for task in tasks:
        block = np.asarray(archive["data"][task]["correctness"])
        if block.ndim != 2 or block.shape[1] != N_MODELS or block.shape[0] < 2:
            raise ValueError(f"Invalid item-by-model shape for {task}: {block.shape}")
        if not np.isin(block, (0, 1)).all():
            raise ValueError(f"Missing or non-binary MMLU response in {task}")
        subject = task.removeprefix(PREFIX).removesuffix("_5")
        within_subject = np.arange(len(block))
        item_tables.append(pd.DataFrame({
            "item_id": [f"{subject}:{index}" for index in within_subject],
            "task": task, "subject": subject, "source_position": within_subject,
            "subject_macro_weight": 1 / (N_SUBJECTS * len(block)),
        }))
        blocks.append(block.T.astype(np.uint8))
    scores = np.concatenate(blocks, axis=1)
    items = pd.concat(item_tables, ignore_index=True).rename_axis("matrix_column").reset_index()
    if len(tasks) != N_SUBJECTS or scores.shape != (N_MODELS, N_ITEMS) or not items.item_id.is_unique:
        raise ValueError(f"Unexpected MMLU population: {len(tasks)} tasks and matrix {scores.shape}")

    model_table = pd.DataFrame({"model": models}).rename_axis("matrix_row").reset_index()
    model_table["publisher"] = model_table.model.map(publisher)
    model_table["split"] = np.where(model_table.matrix_row < N_TARGETS, "target", "historical")
    row_hashes = [hashlib.sha256(row).hexdigest() for row in scores]
    overlap = set(row_hashes[:N_TARGETS]) & set(row_hashes[N_TARGETS:])
    audit = {
        "source_url": SOURCE + ARCHIVE, "sha256": SHA256, "upstream_commit": COMMIT,
        "archive_keys": sorted(archive), "matrix_shape": list(scores.shape),
        "subjects": len(tasks), "min_subject_size": min(map(len, item_tables)),
        "max_subject_size": max(map(len, item_tables)), "missing_scores": 0,
        "non_binary_scores": 0, "target_models": N_TARGETS,
        "historical_models": N_MODELS - N_TARGETS, "cross_split_identical_response_vectors": len(overlap),
        "within_target_identical_response_vectors": N_TARGETS - len(set(row_hashes[:N_TARGETS])),
        "split_rule": "Official training_irt.ipynb row order: first 100 newer, remaining 295 historical",
        "estimand": "Equal-weight mean of the 57 within-subject accuracies",
    }
    if overlap:
        raise ValueError("Identical score vectors detected across the historical and target split")
    destination = root / "processed"
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination / "mmlu.npz", scores=scores)
    items.to_csv(destination / "items.csv", index=False)
    model_table.to_csv(destination / "models.csv", index=False)
    (destination / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


def publisher(name):
    model = name.removeprefix("open-llm-leaderboard/").removeprefix("details_")
    if "__" in model:
        return model.split("__", 1)[0].casefold()
    return model.split("/", 1)[0].casefold()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--archive", type=Path, help="Reuse a local copy of the same pinned archive")
    args = parser.parse_args()
    prepare(args.data_dir, args.archive)
