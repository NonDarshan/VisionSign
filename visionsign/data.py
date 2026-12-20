from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class LabelMap:
    sign_to_index: Dict[str, int]

    @staticmethod
    def from_sign_names(sign_names: Iterable[str]) -> "LabelMap":
        sign_names_sorted = sorted([str(s).strip() for s in sign_names if str(s).strip()])
        sign_to_index = {name: i for i, name in enumerate(sign_names_sorted)}
        if not sign_to_index:
            raise ValueError("No valid sign names provided.")
        return LabelMap(sign_to_index=sign_to_index)

    def index_to_sign(self) -> Dict[int, str]:
        return {idx: sign for sign, idx in self.sign_to_index.items()}

    def save_json(self, path: Path) -> None:
        payload = {
            "version": 1,
            "sign_to_index": self.sign_to_index,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @staticmethod
    def load_json(path: Path) -> "LabelMap":
        payload = json.loads(path.read_text(encoding="utf-8"))
        sign_to_index = payload["sign_to_index"]
        # Ensure values are ints (json may already be int, but be explicit).
        sign_to_index = {str(k): int(v) for k, v in sign_to_index.items()}
        return LabelMap(sign_to_index=sign_to_index)


class SequenceDatasetSaver:
    def __init__(self, output_dir: Path, feature_dim: int) -> None:
        self.output_dir = output_dir
        self.feature_dim = int(feature_dim)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_sequence(self, sign_name: str, sequence_features: np.ndarray, sequence_idx: int) -> Path:
        sign_name = str(sign_name).strip()
        if not sign_name:
            raise ValueError("sign_name must be non-empty.")

        seq = np.asarray(sequence_features, dtype=np.float32)
        if seq.ndim != 2:
            raise ValueError(f"sequence_features must be 2D (T, feature_dim). Got shape={seq.shape}")
        if seq.shape[1] != self.feature_dim:
            raise ValueError(
                f"sequence_features feature_dim mismatch. Expected {self.feature_dim}, got {seq.shape[1]}"
            )

        sign_dir = self.output_dir / sign_name
        sign_dir.mkdir(parents=True, exist_ok=True)

        out_path = sign_dir / f"seq_{sequence_idx:06d}.npy"
        np.save(out_path, seq)
        return out_path


class DatasetLoader:
    """Loads saved landmark sequences from disk into X/y arrays."""

    def __init__(
        self,
        data_dir: Path,
        label_map: Optional[LabelMap] = None,
        expected_sequence_length: Optional[int] = None,
        expected_feature_dim: Optional[int] = None,
    ) -> None:
        self.data_dir = data_dir
        self.label_map = label_map
        self.expected_sequence_length = expected_sequence_length
        self.expected_feature_dim = expected_feature_dim

    def _iter_sequence_files(self) -> Iterable[Tuple[str, Path]]:
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory does not exist: {self.data_dir}")

        for sign_dir in sorted(self.data_dir.iterdir()):
            if not sign_dir.is_dir():
                continue
            sign_name = sign_dir.name
            for file in sorted(sign_dir.glob("seq_*.npy")):
                yield sign_name, file

    def load(self) -> Tuple[np.ndarray, np.ndarray, LabelMap]:
        sign_names = [s for s, _ in self._iter_sequence_files()]
        if self.label_map is None:
            # Use folder names only (more reliable than file iteration).
            folder_signs = [p.name for p in self.data_dir.iterdir() if p.is_dir()]
            self.label_map = LabelMap.from_sign_names(folder_signs)

        assert self.label_map is not None
        sign_to_index = self.label_map.sign_to_index

        sequences: List[np.ndarray] = []
        labels: List[int] = []

        for sign_name, path in self._iter_sequence_files():
            if sign_name not in sign_to_index:
                continue
            arr = np.load(path)
            if arr.ndim != 2:
                continue
            if self.expected_feature_dim is not None and arr.shape[1] != self.expected_feature_dim:
                continue
            if self.expected_sequence_length is not None and arr.shape[0] != self.expected_sequence_length:
                continue

            sequences.append(arr.astype(np.float32))
            labels.append(sign_to_index[sign_name])

        if not sequences:
            raise RuntimeError(
                f"No valid sequences found under {self.data_dir}. "
                f"Expected folder structure like: data/<sign_name>/seq_000001.npy"
            )

        # Infer expected shapes from first valid sequence.
        seq_len = sequences[0].shape[0]
        feature_dim = sequences[0].shape[1]
        for s in sequences:
            if s.shape != (seq_len, feature_dim):
                raise RuntimeError("Inconsistent sequence shapes found in dataset.")

        X = np.stack(sequences, axis=0)  # (N, T, F)
        y = np.array(labels, dtype=np.int32)  # (N,)
        return X, y, self.label_map

