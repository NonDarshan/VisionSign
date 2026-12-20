from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
import customtkinter as ctk

from visionsign.data import LabelMap
from visionsign.landmarks import LandmarkExtractor
from visionsign.ui import (
    DecoderConfig,
    ModelPredictor,
    TranslationDecoder,
    VisionSignApp,
    VisionSignUIConfig,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VisionSign live ISL interpreter.")
    parser.add_argument("--model-path", type=str, default="visionsign_model.h5")
    parser.add_argument("--preprocess-path", type=str, default="visionsign_preprocess.npz")
    parser.add_argument("--label-map-path", type=str, default="visionsign_label_map.json")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--confidence-threshold", type=float, default=0.15)
    parser.add_argument("--stable-frames", type=int, default=10)
    parser.add_argument("--cooldown-frames", type=int, default=25)
    parser.add_argument("--no-hands-clear-frames", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=12)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    model_path = (root / args.model_path).resolve()
    preprocess_path = (root / args.preprocess_path).resolve()
    label_map_path = (root / args.label_map_path).resolve()

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not preprocess_path.exists():
        raise FileNotFoundError(f"Preprocess file not found: {preprocess_path}")
    if not label_map_path.exists():
        raise FileNotFoundError(f"Label map not found: {label_map_path}")

    print("Loading model...")
    model = tf.keras.models.load_model(str(model_path))

    print("Loading preprocessing params...")
    prep = np.load(str(preprocess_path))
    mean = prep["mean"].astype(np.float32)
    std = prep["std"].astype(np.float32)

    print("Loading label map...")
    label_map = LabelMap.load_json(label_map_path)
    label_index_to_sign = label_map.index_to_sign()

    # Extract sequence_length from the model input shape.
    # model.input_shape is (None, T, F)
    input_shape = model.input_shape
    if input_shape is None or len(input_shape) != 3:
        raise RuntimeError(f"Unexpected model input_shape: {input_shape}")
    sequence_length = int(input_shape[1])

    extractor = LandmarkExtractor()
    predictor = ModelPredictor(
        model=model,
        label_index_to_sign=label_index_to_sign,
        mean=mean,
        std=std,
    )

    decoder_cfg = DecoderConfig(
        stable_frames=int(args.stable_frames),
        confidence_threshold=float(args.confidence_threshold),
        cooldown_frames=int(args.cooldown_frames),
        max_tokens=int(args.max_tokens),
    )
    decoder = TranslationDecoder(config=decoder_cfg)

    ui_cfg = VisionSignUIConfig(
        camera_index=int(args.camera_index),
        no_hands_clear_frames=int(args.no_hands_clear_frames),
    )

    # UI theme (handled by customtkinter); logic/prediction stays in visionsign/ui.py.
    ctk.set_appearance_mode("dark")
    app = VisionSignApp(
        extractor=extractor,
        predictor=predictor,
        sequence_length=sequence_length,
        decoder=decoder,
        ui_config=ui_cfg,
    )

    try:
        app.start()
    finally:
        extractor.close()


if __name__ == "__main__":
    main()

