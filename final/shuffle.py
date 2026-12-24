"""Repeatable train/validation split, keeping duplicate images together."""
import random


def shuffled_split(items, key, seed=42):
    groups = {}
    for item in items:
        groups.setdefault(key(item), []).append(item)
    if len(groups) < 2:
        raise ValueError("自動切分至少需要兩張內容不同的照片")
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    val_count = max(1, round(len(keys) * .2))
    def collect(selected):
        return [item for digest in selected for item in groups[digest]]
    return collect(keys[val_count:]), collect(keys[:val_count])
