"""Prepare the entity-aligned SMD arrays used by the ISTAD revision."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

MACHINES = sorted(
    f"machine-{group}-{number}"
    for group, count in ((1, 8), (2, 9), (3, 11))
    for number in range(1, count + 1)
)
SPLITS = ("train", "test", "test_label")
SHA256 = {
    "train": "9275357224471ce35a4edd9821c9c8010d6da68aefcccfe1c13d69d9b8dcd8ba",
    "test": "d9a5a475448f737770ce55be20a0386e71520503def8b0b13b1f4459aade0047",
    "test_label": "1652c36d019f0f9f9cc2eb2d2aff7f57a037da8c6ecb0a5225ba2b1dcf6ac2cb",
}


def prepare(source: Path, data_root: Path) -> Path:
    destination = data_root / "SMD"
    if destination.exists():
        raise ValueError(f"Output already exists: {destination}. Use a separate data root.")

    for split in SPLITS:
        observed = {p.stem for p in (source / split).glob("machine-*.txt")}
        if observed != set(MACHINES):
            raise ValueError(
                f"{split}: missing {sorted(set(MACHINES) - observed)}; "
                f"unexpected {sorted(observed - set(MACHINES))}"
            )

    test_lengths = []
    data_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".smd-r1-", dir=data_root) as tmp:
        staged = Path(tmp) / "SMD"
        staged.mkdir()
        for split in SPLITS:
            blocks = []
            for machine in MACHINES:
                file = source / split / f"{machine}.txt"
                labels = split == "test_label"
                block = np.loadtxt(file, delimiter=",", dtype="<f4", ndmin=1 if labels else 2)
                if labels:
                    if not np.isin(block, (0, 1)).all() or block.ndim != 1:
                        raise ValueError(f"{file}: expected one binary label per row")
                elif block.shape[1] != 38 or not np.isfinite(block).all():
                    raise ValueError(f"{file}: expected 38 finite variables per row")
                blocks.append(block)

            lengths = [len(block) for block in blocks]
            if split == "test":
                test_lengths = lengths
            if split == "test_label" and lengths != test_lengths:
                raise ValueError("The test labels do not match the per-machine test lengths.")
            output = staged / f"SMD_{split}.npy"
            np.save(output, np.concatenate(blocks).astype("<f4", copy=False), allow_pickle=False)
            with output.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if digest != SHA256[split]:
                raise ValueError(
                    f"{split}: expected the pinned SMD release; got SHA-256 {digest}"
                )

        staged.rename(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Official ServerMachineDataset directory")
    parser.add_argument("data_root", type=Path, help="Output root; creates a new SMD/ directory")
    args = parser.parse_args()
    try:
        destination = prepare(args.source, args.data_root)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Prepared and verified {destination}")


if __name__ == "__main__":
    main()
