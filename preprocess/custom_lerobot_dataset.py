#!/usr/bin/env python3
"""
Lightweight wrapper around LeRobotDataset that exposes video frames (RGB/depth/seg)
when indexing, while still allowing access to the underlying HuggingFace dataset
for metadata/statistics.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from lerobot.datasets.lerobot_dataset import LeRobotDataset


class CustomLeRobotDataset:
    """
    Provides __len__/__getitem__ that return the full LeRobot sample (including
    decoded video frames). Also exposes the underlying hf_dataset for tasks that
    only need metadata (e.g., action statistics).
    """

    def __init__(
        self,
        dataset_path: str,
        episodes: Optional[List[int]] = None,
        tolerance_s: float = 0.2,
    ):
        repo_id = dataset_path
        root: Optional[str] = None
        if os.path.isdir(dataset_path):
            resolved = os.path.abspath(dataset_path)
            repo_id = os.path.basename(resolved.rstrip(os.sep))
            root = resolved.rstrip(os.sep)
            print(f"[CustomLeRobotDataset] Using local dataset: root={root}, repo_id={repo_id}")

        kwargs = dict(
            repo_id=repo_id,
            episodes=episodes,
            tolerance_s=tolerance_s,
        )
        if root is not None:
            kwargs["root"] = root

        self._lerobot = LeRobotDataset(**kwargs)

    def __len__(self) -> int:
        return len(self._lerobot)

    def __getitem__(self, idx: int):
        # Delegates to LeRobotDataset.__getitem__, which adds video frames if available.
        return self._lerobot[idx]

    @property
    def hf_dataset(self):
        """Return the underlying HuggingFace dataset (no video frames)."""
        return self._lerobot.hf_dataset

    @property
    def features(self):
        return self._lerobot.features

    @property
    def meta(self):
        return self._lerobot.meta

    @property
    def camera_keys(self):
        return getattr(self._lerobot.meta, "camera_keys", [])

    @property
    def lerobot(self):
        """Expose the original LeRobotDataset if direct access is needed."""
        return self._lerobot


