from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk
from tensorflow.keras import Model

import customtkinter as ctk


@dataclass(frozen=True)
class DecoderConfig:
    stable_frames: int = 10
    confidence_threshold: float = 0.6
    cooldown_frames: int = 25
    max_tokens: int = 12


class TranslationDecoder:
    """
    Converts a stream of per-frame predictions into tokens, trying to reduce jitter.

    This is a simple "stable prediction" decoder (not full language translation).
    """

    def __init__(self, config: DecoderConfig) -> None:
        self.config = config
        self.tokens: List[str] = []

        self._candidate_label: Optional[str] = None
        self._candidate_count: int = 0
        self._cooldown_remaining: int = 0
        self._last_added_label: Optional[str] = None

    def update(self, label: Optional[str], confidence: float) -> Optional[str]:
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

        if label is None or confidence < self.config.confidence_threshold:
            self._candidate_label = None
            self._candidate_count = 0
            return None

        if self._candidate_label != label:
            self._candidate_label = label
            self._candidate_count = 1
        else:
            self._candidate_count += 1

        if self._candidate_count >= self.config.stable_frames:
            if self._cooldown_remaining <= 0 and label != self._last_added_label:
                self.tokens.append(label)
                if len(self.tokens) > self.config.max_tokens:
                    self.tokens = self.tokens[-self.config.max_tokens :]
                self._last_added_label = label
                self._cooldown_remaining = self.config.cooldown_frames
                return label
        return None

    def reset(self) -> None:
        """Reset translation tokens and internal jitter-reduction state."""
        self.tokens = []
        self._candidate_label = None
        self._candidate_count = 0
        self._cooldown_remaining = 0
        self._last_added_label = None


class ModelPredictor:
    def __init__(
        self,
        model: Model,
        label_index_to_sign: Dict[int, str],
        mean: np.ndarray,
        std: np.ndarray,
    ) -> None:
        self.model = model
        self.label_index_to_sign = label_index_to_sign
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)

    def predict_sequence(self, seq_features: np.ndarray) -> Tuple[Optional[str], float]:
        """
        seq_features: (T, F)
        Returns: (predicted_sign_label, confidence_of_prediction)
        """
        seq = np.asarray(seq_features, dtype=np.float32)
        if seq.ndim != 2:
            raise ValueError(f"Expected seq_features shape (T,F), got {seq.shape}")
        if seq.shape[1] != self.mean.shape[0]:
            raise ValueError(
                f"Feature dim mismatch. seq_features has {seq.shape[1]}, mean has {self.mean.shape[0]}"
            )

        seq_std = (seq - self.mean) / self.std
        batch = np.expand_dims(seq_std, axis=0)  # (1, T, F)

        probs = self.model.predict(batch, verbose=0)[0]  # (C,)
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        label = self.label_index_to_sign.get(idx)
        return label, conf


@dataclass(frozen=True)
class VisionSignUIConfig:
    camera_index: int = 0
    window_title: str = "VisionSign ISL Interpreter"
    left_width: int = 640
    left_height: int = 480
    right_width: int = 420
    refresh_ms: int = 15
    frame_sleep_s: float = 0.0  # optional throttle
    blank_label: str = "blank"
    no_hands_clear_frames: int = 5


class VisionSignApp:
    def __init__(
        self,
        *,
        extractor,
        predictor: ModelPredictor,
        sequence_length: int,
        decoder: TranslationDecoder,
        ui_config: VisionSignUIConfig = VisionSignUIConfig(),
    ) -> None:
        ctk.set_appearance_mode("dark")

        self.extractor = extractor
        self.predictor = predictor
        self.sequence_length = int(sequence_length)
        self.decoder = decoder
        self.ui_config = ui_config

        self._stop_event = threading.Event()
        self._results_queue: "Queue[Tuple[np.ndarray, Optional[str], float, str]]" = Queue(maxsize=1)

        self._video_thread = threading.Thread(target=self._video_loop, daemon=True)

        self.root = ctk.CTk()
        self.root.title(self.ui_config.window_title)
        self.root.protocol("WM_DELETE_WINDOW", self.stop)

        # --- Modern 2-column layout ---
        pad = 20
        self.root.grid_columnconfigure(0, weight=0)
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_rowconfigure(0, weight=1)

        self.left_col = ctk.CTkFrame(
            self.root,
            width=self.ui_config.left_width,
            corner_radius=18,
        )
        self.left_col.grid(row=0, column=0, padx=(pad, 10), pady=pad, sticky="nsew")
        self.left_col.grid_propagate(False)

        self.right_col = ctk.CTkFrame(
            self.root,
            corner_radius=18,
        )
        self.right_col.grid(row=0, column=1, padx=(10, pad), pady=pad, sticky="nsew")
        self.right_col.grid_propagate(False)

        # Use a grid inside the dashboard panel for consistent spacing/alignment.
        self.right_col.grid_rowconfigure(1, weight=1)
        self.right_col.grid_columnconfigure(0, weight=1)

        # Camera panel (rounded container)
        self.camera_panel = ctk.CTkFrame(self.left_col, corner_radius=16)
        self.camera_panel.pack(fill="both", expand=True, padx=12, pady=12)

        self.video_label = ctk.CTkLabel(self.camera_panel, text="")
        self.video_label.pack(fill="both", expand=True, padx=10, pady=10)

        # Translation panel (dashboard)
        self.translation_header = ctk.CTkLabel(
            self.right_col,
            text="VisionSign",
            font=ctk.CTkFont(size=22, weight="bold"),
        )
        self.translation_header.grid(row=0, column=0, sticky="n", padx=24, pady=(18, 10))

        self.translation_label = ctk.CTkLabel(
            self.right_col,
            text="",
            font=ctk.CTkFont(size=26, weight="bold"),
            justify="center",
            wraplength=self.ui_config.right_width - 60,
        )
        self.translation_label.grid(row=1, column=0, sticky="nsew", padx=24, pady=(0, 10))

        # Confidence bar
        self.confidence_title = ctk.CTkLabel(
            self.right_col,
            text="Prediction Confidence",
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        self.confidence_title.grid(row=2, column=0, sticky="w", padx=24, pady=(0, 6))

        self.confidence_bar = ctk.CTkProgressBar(self.right_col)
        self.confidence_bar.set(0.0)
        self.confidence_bar.grid(row=3, column=0, sticky="ew", padx=24, pady=(0, 18))

        # Bottom status indicator
        self.status_label = ctk.CTkLabel(
            self.right_col,
            text="Status: Waiting for gesture...",
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self.status_label.grid(row=4, column=0, sticky="s", padx=24, pady=(0, 18))

        # Use after-loop to keep UI responsive
        self.root.after(self.ui_config.refresh_ms, self._ui_loop)

    def start(self) -> None:
        self._video_thread.start()
        self.root.mainloop()

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self.root.quit()
        except Exception:
            pass

    def _video_loop(self) -> None:
        cap = cv2.VideoCapture(self.ui_config.camera_index)
        buffer: Deque[np.ndarray] = deque(maxlen=self.sequence_length)

        last_label: Optional[str] = None
        last_conf: float = 0.0
        no_hands_frames: int = 0
        no_hands_clear_active: bool = False

        # LandmarkExtractor fills missing hands with zeros, so we can treat "all-zero hand features"
        # as "no hands detected" without modifying the extractor API.
        hand_feature_dim: int = int(getattr(self.extractor, "_hand_feature_dim", 2 * 21 * 3))
        blank_label_norm = self.ui_config.blank_label.strip().lower()

        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                features, annotated = self.extractor.process(frame)
                buffer.append(features)

                hands_present = bool(np.any(np.abs(features[:hand_feature_dim]) > 1e-6))
                if hands_present:
                    no_hands_frames = 0
                    no_hands_clear_active = False
                else:
                    no_hands_frames += 1

                no_hands_clear_frames = int(self.ui_config.no_hands_clear_frames)
                should_clear_translation = no_hands_frames >= no_hands_clear_frames

                predicted_label: Optional[str] = None
                predicted_conf: float = 0.0
                if len(buffer) == self.sequence_length and not should_clear_translation:
                    seq = np.stack(buffer, axis=0)  # (T,F)
                    predicted_label, predicted_conf = self.predictor.predict_sequence(seq)

                    # Update translation tokens
                    is_blank_top = (
                        predicted_label is not None
                        and predicted_label.strip().lower() == blank_label_norm
                    )
                    decoder_label = None if is_blank_top else predicted_label
                    stable = self.decoder.update(decoder_label, predicted_conf)

                    # Keep last displayed (hide blank prediction)
                    if is_blank_top:
                        last_label = ""
                        last_conf = 0.0
                    elif stable is not None or predicted_label is not None:
                        last_label = predicted_label
                        last_conf = predicted_conf

                    # Overlay prediction on the left frame
                    if predicted_label is not None and not is_blank_top:
                        cv2.putText(
                            annotated,
                            f"{predicted_label} ({predicted_conf:.2f})",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 0),
                            2,
                            cv2.LINE_AA,
                        )
                else:
                    # Still buffering initial frames
                    cv2.putText(
                        annotated,
                        "Collecting frames...",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )

                # Clear translation text after prolonged "no hands" state (prevents freezing).
                if should_clear_translation:
                    if not no_hands_clear_active:
                        self.decoder.reset()
                        no_hands_clear_active = True
                    last_label = ""
                    last_conf = 0.0
                    translation_text = ""
                else:
                    display_tokens = [
                        t for t in self.decoder.tokens if t.strip().lower() != blank_label_norm
                    ]
                    translation_text = (
                        "Translation: " + " ".join(display_tokens)
                        if display_tokens
                        else "Translation: ..."
                    )
                self._push_result(annotated, last_label, last_conf, translation_text)

                if self.ui_config.frame_sleep_s > 0:
                    time.sleep(self.ui_config.frame_sleep_s)
        finally:
            cap.release()

    def _push_result(
        self,
        annotated: np.ndarray,
        last_label: Optional[str],
        last_conf: float,
        translation_text: str,
    ) -> None:
        try:
            if self._results_queue.full():
                _ = self._results_queue.get_nowait()
            self._results_queue.put_nowait((annotated, last_label, last_conf, translation_text))
        except Exception:
            # Queue push is best-effort; if UI lags, it's okay to drop frames.
            pass

    def _ui_loop(self) -> None:
        if self._stop_event.is_set():
            return

        try:
            annotated, last_label, last_conf, translation_text = self._results_queue.get_nowait()
        except Empty:
            pass
        else:
            # Format translation for the dashboard (UI-only change).
            if translation_text == "":
                translation = ""
            elif translation_text == "Translation: ...":
                translation = ""
            elif translation_text.startswith("Translation: "):
                translation = translation_text[len("Translation: ") :]
                if translation.strip() == "...":
                    translation = ""
            else:
                translation = translation_text

            # Clamp confidence to progress bar range.
            conf = float(last_conf)
            conf = 0.0 if not np.isfinite(conf) else conf
            conf = max(0.0, min(1.0, conf))

            # Resize annotated frame to fit left panel.
            annotated_resized = cv2.resize(
                annotated,
                (self.ui_config.left_width, self.ui_config.left_height),
                interpolation=cv2.INTER_LINEAR,
            )
            annotated_rgb = cv2.cvtColor(annotated_resized, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(annotated_rgb)
            photo = ImageTk.PhotoImage(image=img)
            self.video_label.configure(image=photo)
            self.video_label.image = photo  # keep reference

            # Translation is the most important element: centered & bold.
            self.translation_label.configure(text=translation)
            self.confidence_bar.set(conf)

            # Status indicator
            if last_label is None or translation_text == "" or last_label == "":
                self.status_label.configure(text="Status: Waiting for gesture...")
            else:
                self.status_label.configure(text="Status: Tracking Hands...")

        self.root.after(self.ui_config.refresh_ms, self._ui_loop)

