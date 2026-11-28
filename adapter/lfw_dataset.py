from __future__ import annotations

import json
import random
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset


@dataclass(frozen=True)
class LfwPairSample:
    path1: str
    path2: str
    label: int  # 1=match, 0=non-match
    name1: str
    idx1: int
    name2: str
    idx2: int


def _lfw_img_relpath(name: str, idx: int) -> Path:
    # LFW funneled file naming: Name/Name_0001.jpg
    return Path(name) / f"{name}_{idx:04d}.jpg"


def ensure_lfw_images_available(
    data_root: str | Path,
    *,
    auto_extract: bool = False,
    tgz_name: str = "lfw-funneled.tgz",
    folder_name: str = "lfw_funneled",
) -> Path:
    """Return the directory containing LFW identity folders.

    Expected layout (after extract):
      data_root/lfw_funneled/<Person_Name>/<Person_Name>_0001.jpg

    If not present and auto_extract=True, extracts tgz into data_root.
    """

    root = Path(data_root)
    img_root = root / folder_name
    if img_root.exists():
        return img_root

    tgz_path = root / tgz_name
    if auto_extract and tgz_path.exists():
        root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tgz_path, "r:gz") as tf:
            tf.extractall(path=root)
        if img_root.exists():
            return img_root

    raise FileNotFoundError(
        f"LFW images not found. Expected '{img_root}'. "
        f"If you have '{tgz_path.name}', pass auto_extract=True to extract it."
    )


def load_lfw_pairs(
    data_root: str | Path,
    pairs_file: str | Path,
    *,
    auto_extract: bool = False,
) -> List[LfwPairSample]:
    """Load LFW pairs file.

    Supported formats:
    - DevTrain/DevTest: first line is number of pairs; then lines are either:
      - same person: name idx1 idx2
      - different persons: name1 idx1 name2 idx2
    - pairs.txt: header 'folds pairs_per_fold' then same line formats.

    Labels:
    - same person -> 1
    - different person -> 0
    """

    root = Path(data_root)
    pairs_path = Path(pairs_file)
    if not pairs_path.is_absolute():
        pairs_path = root / pairs_path

    img_root = ensure_lfw_images_available(root, auto_extract=auto_extract)

    lines = [ln.strip() for ln in pairs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty pairs file: {pairs_path}")

    # Skip header lines
    start_idx = 1
    header_parts = lines[0].split()
    if len(header_parts) == 2 and header_parts[0].isdigit() and header_parts[1].isdigit():
        # pairs.txt: '10 300'
        start_idx = 1
    elif len(header_parts) == 1 and header_parts[0].isdigit():
        # dev files: '1100'
        start_idx = 1
    else:
        # no header
        start_idx = 0

    samples: List[LfwPairSample] = []

    for ln in lines[start_idx:]:
        parts = ln.split()
        if len(parts) == 3:
            name = parts[0]
            idx1 = int(parts[1])
            idx2 = int(parts[2])
            rel1 = _lfw_img_relpath(name, idx1)
            rel2 = _lfw_img_relpath(name, idx2)
            p1 = img_root / rel1
            p2 = img_root / rel2
            samples.append(
                LfwPairSample(
                    path1=str(p1),
                    path2=str(p2),
                    label=1,
                    name1=name,
                    idx1=idx1,
                    name2=name,
                    idx2=idx2,
                )
            )
        elif len(parts) == 4:
            name1 = parts[0]
            idx1 = int(parts[1])
            name2 = parts[2]
            idx2 = int(parts[3])
            p1 = img_root / _lfw_img_relpath(name1, idx1)
            p2 = img_root / _lfw_img_relpath(name2, idx2)
            samples.append(
                LfwPairSample(
                    path1=str(p1),
                    path2=str(p2),
                    label=0,
                    name1=name1,
                    idx1=idx1,
                    name2=name2,
                    idx2=idx2,
                )
            )
        else:
            raise ValueError(f"Unrecognized pairs line: '{ln}' (fields={len(parts)})")

    return samples


def balanced_subsample(
    samples: Sequence[LfwPairSample],
    ratio: float,
    *,
    seed: int,
) -> List[LfwPairSample]:
    if ratio >= 1.0:
        return list(samples)
    if ratio <= 0.0:
        raise ValueError(f"ratio must be in (0,1], got {ratio}")

    rng = random.Random(seed)
    pos = [s for s in samples if int(s.label) == 1]
    neg = [s for s in samples if int(s.label) == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    def _take(lst: List[LfwPairSample]) -> List[LfwPairSample]:
        if not lst:
            return []
        n = max(1, int(len(lst) * ratio))
        return lst[:n]

    out = _take(pos) + _take(neg)
    rng.shuffle(out)
    return out


def save_pairs_split_json(
    path: str | Path,
    *,
    train: Sequence[LfwPairSample],
    test: Sequence[LfwPairSample],
    meta: Optional[Dict[str, object]] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": meta or {},
        "class_names": ["non-match", "match"],
        "train": [asdict(s) for s in train],
        "test": [asdict(s) for s in test],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class LfwPairsDataset(Dataset[Tuple[torch.Tensor, torch.Tensor, int]]):
    def __init__(
        self,
        samples: Sequence[LfwPairSample],
        *,
        transform: Optional[Callable] = None,
    ):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        s = self.samples[idx]
        img1 = Image.open(s.path1).convert("RGB")
        img2 = Image.open(s.path2).convert("RGB")
        if self.transform is not None:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        return img1, img2, int(s.label)
