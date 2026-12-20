from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


@dataclass(frozen=True)
class ExtractorConfig:
    max_num_hands: int = 2
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    model_complexity: int = 1


class LandmarkExtractor:
    """Extracts MediaPipe hand + pose landmarks into a fixed feature vector."""

    def __init__(self, config: Optional[ExtractorConfig] = None) -> None:
        self.config = config or ExtractorConfig()

        self._mp_hands = mp.solutions.hands
        self._mp_pose = mp.solutions.pose
        self._mp_drawing = mp.solutions.drawing_utils

        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=self.config.max_num_hands,
            model_complexity=self.config.model_complexity,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        self._pose = self._mp_pose.Pose(
            static_image_mode=False,
            model_complexity=self.config.model_complexity,
            enable_segmentation=False,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )

        # 2 hands * 21 landmarks * (x, y, z)
        self._hand_feature_dim = 2 * 21 * 3
        # pose 33 landmarks * (x, y, z, visibility)
        self._pose_feature_dim = 33 * 4
        self.feature_dim = self._hand_feature_dim + self._pose_feature_dim

    def close(self) -> None:
        """Release MediaPipe resources."""
        try:
            self._hands.close()
        except Exception:
            pass
        try:
            self._pose.close()
        except Exception:
            pass

    def _flatten_hand(self, landmarks) -> np.ndarray:
        # landmarks is an iterable of 21 points with x, y, z
        out = np.zeros((21, 3), dtype=np.float32)
        for i, lm in enumerate(landmarks.landmark):
            if i >= 21:
                break
            out[i, 0] = float(lm.x)
            out[i, 1] = float(lm.y)
            out[i, 2] = float(lm.z)
        return out.reshape(-1)

    def _flatten_pose(self, landmarks) -> np.ndarray:
        # landmarks is an iterable of 33 points with x, y, z, visibility
        out = np.zeros((33, 4), dtype=np.float32)
        for i, lm in enumerate(landmarks):
            if i >= 33:
                break
            out[i, 0] = float(lm.x)
            out[i, 1] = float(lm.y)
            out[i, 2] = float(lm.z)
            out[i, 3] = float(getattr(lm, "visibility", 0.0))
        return out.reshape(-1)

    def _features_from_results(self, hands_result, pose_result) -> np.ndarray:
        # Pre-fill both hands with zeros. Order: left then right.
        left_hand = np.zeros((21, 3), dtype=np.float32)
        right_hand = np.zeros((21, 3), dtype=np.float32)

        if hands_result.multi_hand_landmarks and hands_result.multi_handedness:
            for i, hand_landmarks in enumerate(hands_result.multi_hand_landmarks):
                handedness_label = hands_result.multi_handedness[i].classification[0].label
                if handedness_label.lower() == "left":
                    left_hand = self._flatten_hand(hand_landmarks).reshape(21, 3)
                elif handedness_label.lower() == "right":
                    right_hand = self._flatten_hand(hand_landmarks).reshape(21, 3)

        left_flat = left_hand.reshape(-1)
        right_flat = right_hand.reshape(-1)

        pose_flat = np.zeros((33, 4), dtype=np.float32).reshape(-1)
        if pose_result.pose_landmarks:
            pose_flat = self._flatten_pose(pose_result.pose_landmarks.landmark)

        features = np.concatenate([left_flat, right_flat, pose_flat]).astype(np.float32)
        if features.shape[0] != self.feature_dim:
            raise RuntimeError(
                f"Unexpected feature_dim={features.shape[0]} (expected {self.feature_dim})."
            )
        return features

    def extract_features(self, frame_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        hands_result = self._hands.process(rgb)
        pose_result = self._pose.process(rgb)
        return self._features_from_results(hands_result, pose_result)

    def process(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (features, annotated_frame_bgr)."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        hands_result = self._hands.process(rgb)
        pose_result = self._pose.process(rgb)

        # Start with a copy so callers can display without side effects.
        annotated = frame_bgr.copy()

        # ---- Hands drawing ----
        if hands_result.multi_hand_landmarks:
            for hand_landmarks in hands_result.multi_hand_landmarks:
                self._mp_drawing.draw_landmarks(
                    annotated,
                    hand_landmarks,
                    self._mp_hands.HAND_CONNECTIONS,
                )

        # ---- Pose drawing ----
        if pose_result.pose_landmarks:
            self._mp_drawing.draw_landmarks(
                annotated,
                pose_result.pose_landmarks,
                self._mp_pose.POSE_CONNECTIONS,
            )

        # ---- Features extraction using the same results ----
        features = self._features_from_results(hands_result, pose_result)
        return features, annotated

