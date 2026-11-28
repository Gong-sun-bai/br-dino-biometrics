from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset


@dataclass
class CasiaProperty:
    num_classes: int
    height: int
    width: int


def parse_casia_property(path: str) -> CasiaProperty:
    # file content example: "10572,112,112"
    with open(path, "r", encoding="utf-8") as f:
        line = f.read().strip()
    parts = [p.strip() for p in line.split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"Unexpected CASIA property format: {line!r}")
    num_classes, h, w = map(int, parts)
    return CasiaProperty(num_classes=num_classes, height=h, width=w)


class CasiaWebFaceRecordIO(Dataset):
    def __init__(
        self,
        rec_path: str,
        idx_path: str,
        transform: Optional[Callable] = None,
        max_items: Optional[int] = None,
        skip_invalid: bool = True,
        show_progress: bool = True,
    ):
        super().__init__()
        # Compatibility shim: mxnet<=1.x may reference removed NumPy aliases (np.bool, np.int, ...)
        # This does NOT change your environment versions.
        import numpy as _np
        import warnings

        _alias_map = {
            "bool": bool,
            "int": int,
            "float": float,
            "object": object,
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            for _name, _val in _alias_map.items():
                if not hasattr(_np, _name):
                    setattr(_np, _name, _val)

        self.rec_path = rec_path
        self.idx_path = idx_path
        self.transform = transform
        self.skip_invalid = skip_invalid
        self.show_progress = show_progress

        # Lazily opened per-process (important for Windows DataLoader spawn/pickling).
        self._rec = None
        self._recordio = None
        self._mx = None

        # Build index list once (in main process). Workers will reuse keys and reopen readers.
        recordio = self._import_mxnet_recordio()
        rec = recordio.MXIndexedRecordIO(self.idx_path, self.rec_path, "r")
        self.keys = list(rec.keys)
        rec.close()
        if max_items is not None:
            self.keys = self.keys[: int(max_items)]

        if skip_invalid:
            # Filter out non-image or invalid headers lazily would be slow; do a light pass.
            valid = []
            sample_keys = self.keys[: min(len(self.keys), 2000)]
            it = sample_keys
            if self.show_progress:
                try:
                    from tqdm import tqdm

                    it = tqdm(sample_keys, desc="recordio scan", leave=False)
                except Exception:
                    it = sample_keys

            rec = recordio.MXIndexedRecordIO(self.idx_path, self.rec_path, "r")
            for k in it:
                s = rec.read_idx(k)
                if s is None:
                    continue
                header, _ = recordio.unpack(s)
                # flag>0 can indicate special records (e.g. labels); images usually flag==0
                if getattr(header, "flag", 0) != 0:
                    continue
                valid.append(k)
            rec.close()
            # If it looks like most are valid, keep full list; else fallback to sampled valid list.
            if len(valid) < max(10, int(0.2 * min(len(self.keys), 2000))):
                self.keys = valid

    @staticmethod
    def _import_mxnet_recordio():
        # Compatibility shim: mxnet<=1.x may reference removed NumPy aliases (np.bool, np.int, ...)
        # This does NOT change your environment versions.
        import numpy as _np
        import warnings

        _alias_map = {
            "bool": bool,
            "int": int,
            "float": float,
            "object": object,
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            for _name, _val in _alias_map.items():
                if not hasattr(_np, _name):
                    setattr(_np, _name, _val)

        try:
            from mxnet import recordio
        except Exception as e:
            raise RuntimeError(
                "mxnet is required to read .rec/.idx. Your environment already has mxnet; if import fails, check installation."
            ) from e
        return recordio

    def _ensure_open(self):
        if self._rec is not None:
            return
        recordio = self._import_mxnet_recordio()
        import mxnet as mx

        self._recordio = recordio
        self._mx = mx
        self._rec = recordio.MXIndexedRecordIO(self.idx_path, self.rec_path, "r")

    def __getstate__(self):
        # Drop unpickleable objects so Windows multiprocessing can spawn workers.
        state = self.__dict__.copy()
        state["_rec"] = None
        state["_recordio"] = None
        state["_mx"] = None
        return state

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        self._ensure_open()
        k = self.keys[index]
        s = self._rec.read_idx(k)
        if s is None:
            raise IndexError(f"Record index {k} not found")

        header, img_buf = self._recordio.unpack(s)
        label = header.label
        if isinstance(label, (list, tuple, np.ndarray)):
            label = label[0]
        label = int(label)

        img = self._mx.image.imdecode(img_buf)
        img = img.asnumpy()  # HWC, uint8
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        img = Image.fromarray(img.astype(np.uint8))

        if self.transform is not None:
            img = self.transform(img)
        else:
            # default: ToTensor-like
            img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0

        return img, label
