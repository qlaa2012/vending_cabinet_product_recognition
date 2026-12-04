"""Keep every source video and every known transaction in one data split."""
from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict


def source_key(row: dict) -> str:
    source = (row.get("source_mp4") or "").replace("\\", "/").strip().casefold()
    return f"{row['cabinet_id']}::{source}" if source else ""


def split_rows(rows: list[dict], test_fraction: float, val_fraction: float,
               seed: int, split_group: str,
               fixed_test_videos: set[str] | None = None) -> tuple[dict[str, str], dict[str, str]]:
    """Return video_id -> split and video_id -> group_id.

    Transaction grouping also joins main/deputy views. Source-file grouping is
    always enforced: a concatenated file cannot be split safely by frame name.
    """
    if split_group not in {"video", "transaction"}:
        raise ValueError(f"Invalid split group: {split_group}")
    if not 0 <= test_fraction < 1 or not 0 <= val_fraction < 1 or test_fraction + val_fraction >= 1:
        raise ValueError("test_fraction and val_fraction must be nonnegative and sum to less than 1")
    if not rows:
        raise ValueError("No reviewed rows to split")
    parent: dict[str, str] = {}
    by_key: dict[tuple[str, str], str] = {}
    video_rows: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        video = row["video_id"]
        parent.setdefault(video, video)
        video_rows[video].append(row)

    def root(video: str) -> str:
        while parent[video] != video:
            parent[video] = parent[parent[video]]
            video = parent[video]
        return video

    for row in rows:
        video = row["video_id"]
        keys = [("source", source_key(row))] if source_key(row) else []
        order = (row.get("external_order_id") or "").strip()
        if split_group == "transaction" and order:
            keys.append(("transaction", f"{row['cabinet_id']}::{order}"))
        for key in keys:
            previous = by_key.setdefault(key, video)
            parent[root(video)] = root(previous)

    members: dict[str, list[str]] = defaultdict(list)
    for video in sorted(video_rows):
        members[root(video)].append(video)
    group_rows: dict[str, list[dict]] = {}
    video_group: dict[str, str] = {}
    for videos in members.values():
        group_id = videos[0]  # Stable identifier, with full membership in export manifest.
        group_rows[group_id] = [row for video in videos for row in video_rows[video]]
        for video in videos:
            video_group[video] = group_id
    if fixed_test_videos is not None:
        missing = fixed_test_videos - video_group.keys()
        if missing:
            raise ValueError(f"Frozen test videos absent from reviewed export: {sorted(missing)[:5]}")

    cabinet_groups: dict[str, list[str]] = defaultdict(list)
    for group_id, items in group_rows.items():
        cabinets = {row["cabinet_id"] for row in items}
        if len(cabinets) != 1:
            raise ValueError(f"A source group crosses cabinets: {group_id}")
        cabinet_groups[next(iter(cabinets))].append(group_id)

    group_split = {group_id: "train" for group_id in group_rows}
    if fixed_test_videos is not None:
        for video in fixed_test_videos:
            group_split[video_group[video]] = "test"

    def choose(cabinet: str, candidates: list[str], fraction: float, name: str,
               total_frames: int) -> None:
        if not fraction:
            return
        if len(candidates) < 2:
            raise ValueError(f"Cabinet {cabinet} needs at least two independent groups for {name}")
        salt = int(hashlib.sha256(f"{seed}:{cabinet}:{name}".encode()).hexdigest()[:16], 16)
        shuffled = sorted(candidates)
        random.Random(salt).shuffle(shuffled)
        target = max(1, round(total_frames * fraction))
        selected = 0
        for group_id in shuffled[:-1]:  # Retain at least one group for training.
            group_split[group_id] = name
            selected += len(group_rows[group_id])
            if selected >= target:
                break

    for cabinet, groups in sorted(cabinet_groups.items()):
        all_frames = sum(len(group_rows[group_id]) for group_id in groups)
        if fixed_test_videos is None:
            choose(cabinet, groups, test_fraction, "test", all_frames)
        remaining = [group_id for group_id in groups if group_split[group_id] == "train"]
        if not remaining:
            raise ValueError(f"Cabinet {cabinet} has no training group after test reservation")
        choose(cabinet, remaining, val_fraction, "val", all_frames)
    splits = {video: group_split[group_id] for video, group_id in video_group.items()}
    counts = Counter(splits.values())
    if not counts["train"] or ((test_fraction or fixed_test_videos) and not counts["test"]) or (val_fraction and not counts["val"]):
        raise ValueError("The requested split has an empty partition")
    return splits, video_group
