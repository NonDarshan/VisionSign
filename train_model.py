from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from visionsign.data import DatasetLoader, LabelMap
from visionsign.model import LSTMClassifier, TrainerConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VisionSign ISL LSTM model.")
    parser.add_argument("--data-dir", type=str, default="data", help="Dataset directory.")
    parser.add_argument("--model-out", type=str, default="visionsign_model.h5", help="Output .h5 model path.")
    parser.add_argument(
        "--preprocess-out",
        type=str,
        default="visionsign_preprocess.npz",
        help="Output .npz with mean/std for feature normalization.",
    )
    parser.add_argument(
        "--label-map-out",
        type=str,
        default="visionsign_label_map.json",
        help="Output label map JSON path.",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--no-normalize", action="store_true", help="Disable feature normalization.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    model_out_path = Path(args.model_out)
    preprocess_out_path = Path(args.preprocess_out)
    label_map_out_path = Path(args.label_map_out)

    label_map_path = data_dir / "label_map.json"
    label_map = None
    if label_map_path.exists():
        label_map = LabelMap.load_json(label_map_path)
        print(f"Loaded label map from: {label_map_path}")

    loader = DatasetLoader(data_dir=data_dir, label_map=label_map)
    X, y, label_map_used = loader.load()

    print(f"Loaded dataset: X={X.shape}, y={y.shape}, classes={len(label_map_used.sign_to_index)}")

    cfg = TrainerConfig(
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        learning_rate=float(args.learning_rate),
        validation_split=float(args.validation_split),
        normalize_features=not bool(args.no_normalize),
    )
    trainer = LSTMClassifier(config=cfg)
    trainer.train(X, y, model_out_path=model_out_path, preprocess_out_path=preprocess_out_path)

    label_map_out_path.parent.mkdir(parents=True, exist_ok=True)
    label_map_used.save_json(label_map_out_path)
    print(f"Saved label map to: {label_map_out_path}")
    print(f"Saved preprocessing params to: {preprocess_out_path}")
    print(f"Saved model to: {model_out_path}")


if __name__ == "__main__":
    main()

