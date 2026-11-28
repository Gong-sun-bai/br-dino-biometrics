from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset


@dataclass(frozen=True)
class SocofingSample:
    path: str
    label: int
    subject_id: int
    difficulty: str  # "real" | "altered_easy" | "altered_medium" | "altered_hard"
    alteration_type: Optional[str] = None  # e.g. "CR" | "Obl" | "Zcut"


def parse_subject_id_from_name(filename: str) -> int:
    # Examples:
    # - 41__M_Left_middle_finger.BMP
    # - 57__M_Left_middle_finger_Obl.BMP
    stem = Path(filename).name
    prefix = stem.split("__", 1)[0]
    if not prefix.isdigit():
        raise ValueError(f"Cannot parse subject id from filename: {filename}")
    return int(prefix)


def parse_alteration_type_from_name(filename: str) -> Optional[str]:
    # Altered samples often end with _CR/_Obl/_Zcut before extension.
    stem = Path(filename).stem
    last = stem.rsplit("_", 1)[-1]
    if last in {"CR", "Obl", "Zcut"}:
        return last
    return None


def _iter_bmps(folder: Path) -> Iterable[Path]:
    if not folder.exists():
        return
    # Case-insensitive match for .BMP
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() == ".bmp":
            yield p


def scan_socofing(
    root: str | Path,
    *,
    task: str = "binary",
) -> Tuple[List[SocofingSample], List[str]]:
    """Scan SOCOFing folder and return samples.

    Expected structure:
    - root/Real/*.BMP
    - root/Altered/Altered-Easy|Altered-Medium|Altered-Hard/*.BMP

    task:
    - "binary": labels {0: real, 1: altered}
    - "difficulty4": labels {0: real, 1: altered_easy, 2: altered_medium, 3: altered_hard}
    """

    root = Path(root)
    task = task.lower().strip()
    if task not in {"binary", "difficulty4"}:
        raise ValueError(f"Unsupported task: {task}")

    class_names = ["real", "altered"] if task == "binary" else [
        "real",
        "altered_easy",
        "altered_medium",
        "altered_hard",
    ]

    try:
        from tqdm import tqdm  # type: ignore

        _tqdm = tqdm
    except Exception:  # pragma: no cover
        _tqdm = None

    samples: List[SocofingSample] = []

    real_dir = root / "Real"
    real_iter = list(_iter_bmps(real_dir))
    it = real_iter
    if _tqdm is not None:
        it = _tqdm(real_iter, desc="scan Real", unit="img")
    for p in it:
        sid = parse_subject_id_from_name(p.name)
        label = 0
        samples.append(
            SocofingSample(
                path=str(p),
                label=label,
                subject_id=sid,
                difficulty="real",
                alteration_type=None,
            )
        )

    altered_root = root / "Altered"
    altered_map: Dict[str, Tuple[str, int]] = {
        "Altered-Easy": ("altered_easy", 1 if task == "difficulty4" else 1),
        "Altered-Medium": ("altered_medium", 2 if task == "difficulty4" else 1),
        "Altered-Hard": ("altered_hard", 3 if task == "difficulty4" else 1),
    }

    for folder_name, (difficulty, label) in altered_map.items():
        folder = altered_root / folder_name
        altered_iter = list(_iter_bmps(folder))
        it2 = altered_iter
        if _tqdm is not None:
            it2 = _tqdm(altered_iter, desc=f"scan {folder_name}", unit="img")
        for p in it2:
            sid = parse_subject_id_from_name(p.name)
            alteration = parse_alteration_type_from_name(p.name)
            samples.append(
                SocofingSample(
                    path=str(p),
                    label=label,
                    subject_id=sid,
                    difficulty=difficulty,
                    alteration_type=alteration,
                )
            )

    if not samples:
        raise FileNotFoundError(
            f"No .BMP files found under {root}. Expected SOCOFing structure: Real/ and Altered/"
        )

    return samples, class_names


def group_split_by_subject(
    samples: Sequence[SocofingSample],
    *,
    test_ratio: float,
    seed: int,
) -> Tuple[List[SocofingSample], List[SocofingSample]]:
    if not (0.0 < test_ratio < 1.0):
        raise ValueError(f"test_ratio must be in (0,1), got {test_ratio}")

    subjects = sorted({s.subject_id for s in samples})
    rng = random.Random(seed)
    rng.shuffle(subjects)

    n_test = max(1, int(round(len(subjects) * test_ratio)))
    test_subjects = set(subjects[:n_test])

    train: List[SocofingSample] = []
    test: List[SocofingSample] = []
    for s in samples:
        (test if s.subject_id in test_subjects else train).append(s)

    return train, test


def split_within_subject(
    samples: Sequence[SocofingSample],
    *,
    test_ratio: float,
    seed: int,
) -> Tuple[List[SocofingSample], List[SocofingSample]]:
    """Split by *images* within each subject.

    Use this for identity classification where all classes must exist in train.
    """

    if not (0.0 < test_ratio < 1.0):
        raise ValueError(f"test_ratio must be in (0,1), got {test_ratio}")

    rng = random.Random(seed)
    by_subject: Dict[int, List[SocofingSample]] = {}
    for s in samples:
        by_subject.setdefault(s.subject_id, []).append(s)

    train: List[SocofingSample] = []
    test: List[SocofingSample] = []

    for subject_id, items in by_subject.items():
        items = list(items)
        rng.shuffle(items)

        if len(items) <= 1:
            # Can't put this subject in both splits.
            train.extend(items)
            continue

        n_test = int(round(len(items) * test_ratio))
        n_test = max(1, min(len(items) - 1, n_test))
        test.extend(items[:n_test])
        train.extend(items[n_test:])

    return train, test


def save_split_json(
    path: str | Path,
    *,
    train: Sequence[SocofingSample],
    test: Sequence[SocofingSample],
    class_names: Sequence[str],
    meta: Optional[Dict[str, object]] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "meta": meta or {},
        "class_names": list(class_names),
        "train": [asdict(s) for s in train],
        "test": [asdict(s) for s in test],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class SocofingDataset(Dataset[Tuple[torch.Tensor, int]]):
    def __init__(
        self,
        samples: Sequence[SocofingSample],
        *,
        transform: Optional[Callable] = None,
    ):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        s = self.samples[idx]
        img = Image.open(s.path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(s.label)
