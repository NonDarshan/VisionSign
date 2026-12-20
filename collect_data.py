from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np

from visionsign.data import LabelMap, SequenceDatasetSaver
from visionsign.landmarks import LandmarkExtractor


def _parse_signs(signs_value: str) -> List[str]:
    # Accept: "hello,thanks" or "hello thanks"
    parts = []
    for token in signs_value.replace(",", " ").split():
        t = token.strip()
        if t:
            parts.append(t)
    if not parts:
        raise ValueError("No valid signs found in --signs.")
    return parts


def collect_for_sign(
    *,
    sign_name: str,
    cap: cv2.VideoCapture,
    extractor: LandmarkExtractor,
    saver: SequenceDatasetSaver,
    sequence_length: int,
    samples_per_sign: int,
) -> None:
    window_name = "VisionSign Data Collection"
    feature_dim = extractor.feature_dim

    for sample_idx in range(samples_per_sign):
        print(f"[{sign_name}] Recording sample {sample_idx + 1}/{samples_per_sign}")
        started = False

        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            features, annotated = extractor.process(frame)
            del features  # unused in preview

            cv2.putText(
                annotated,
                f"Sign: {sign_name}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                "Press 's' to start recording sequence",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                "Press 'q' to quit",
                (10, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, annotated)
            key = cv2.waitKey(10) & 0xFF

            if key == ord("q"):
                raise KeyboardInterrupt("User quit.")
            if key == ord("s"):
                started = True
                break

        if not started:
            continue

        # ---- Countdown ----
        for t in range(3, 0, -1):
            ret, frame = cap.read()
            if not ret:
                continue
            _, annotated = extractor.process(frame)
            cv2.putText(
                annotated,
                f"Recording in {t}...",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, annotated)
            cv2.waitKey(700)

        # ---- Capture sequence ----
        seq_features: List[np.ndarray] = []
        for frame_idx in range(sequence_length):
            ret, frame = cap.read()
            if not ret:
                continue

            features, annotated = extractor.process(frame)
            seq_features.append(features)

            cv2.putText(
                annotated,
                f"Recording {frame_idx + 1}/{sequence_length}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                f"feature_dim={feature_dim}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, annotated)
            cv2.waitKey(1)

        seq = np.stack(seq_features, axis=0).astype(np.float32)
        if seq.shape != (sequence_length, feature_dim):
            print(f"Warning: unexpected seq shape {seq.shape}, skipping.")
            continue

        out_path = saver.save_sequence(sign_name, seq, sequence_idx=sample_idx)
        print(f"Saved: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect VisionSign ISL training data (landmark sequences).")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Output data directory. Will create data/<sign_name>/seq_XXXXXX.npy",
    )
    parser.add_argument(
        "--signs",
        type=str,
        required=True,
        help="Comma/space-separated list of sign names, e.g. --signs \"hello,thanks,namaste\"",
    )
    parser.add_argument("--samples-per-sign", type=int, default=30)
    parser.add_argument("--sequence-length", type=int, default=30)
    parser.add_argument("--camera-index", type=int, default=0)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    sequence_length = int(args.sequence_length)
    samples_per_sign = int(args.samples_per_sign)

    sign_names = _parse_signs(args.signs)
    label_map = LabelMap.from_sign_names(sign_names)

    extractor = LandmarkExtractor()
    saver = SequenceDatasetSaver(output_dir=data_dir, feature_dim=extractor.feature_dim)

    # Save label map for convenience (trainer can also infer from folder names).
    label_map.save_json(data_dir / "label_map.json")
    print(f"Label map saved to: {data_dir / 'label_map.json'}")

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera index {args.camera_index}")

    try:
        for sign in sign_names:
            collect_for_sign(
                sign_name=sign,
                cap=cap,
                extractor=extractor,
                saver=saver,
                sequence_length=sequence_length,
                samples_per_sign=samples_per_sign,
            )
    except KeyboardInterrupt:
        print("Data collection stopped.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        extractor.close()


if __name__ == "__main__":
    main()

