"""Pinned PushT demonstration frames and episode-local action windows."""

import json
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset


def decode(video, destination, count, size, fps):
    import cv2

    expected = (count, size, size, 3)
    if destination.exists():
        result = np.load(destination, mmap_mode="r")
        if result.shape != expected or result.dtype != np.uint8:
            raise ValueError(f"Incorrect cached demonstration video at {destination}")
        return result

    temporary = destination.with_suffix(".partial.npy")
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened() or not np.isclose(cap.get(cv2.CAP_PROP_FPS), fps):
            raise ValueError("PushT video could not be opened at the dataset frame rate")
        frames = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=expected)
        for index in range(count):
            ok, frame = cap.read()
            if not ok or frame.shape != expected[1:]:
                raise ValueError(f"Missing or malformed PushT video frame {index}")
            frames[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if cap.read()[0]:
            raise ValueError("PushT video has more frames than the demonstration table")
        frames.flush()
        del frames
        temporary.replace(destination)
    finally:
        cap.release()
        temporary.unlink(missing_ok=True)
    return np.load(destination, mmap_mode="r")


class Demonstrations(Dataset):
    def __init__(self, pixels, agent, actions, starts, ends, horizon):
        self.pixels, self.agent, self.actions = pixels, agent, actions
        self.starts, self.ends, self.offsets = starts, ends, np.arange(horizon)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        indices = np.minimum(start + self.offsets, self.ends[start])
        return self.pixels[start].copy(), self.agent[start], self.actions[indices].ravel()


def load_demonstrations(config, cache, horizon):
    from huggingface_hub import hf_hub_download
    from pyarrow import parquet

    def download(name):
        return Path(
            hf_hub_download(
                repo_id=config["repo"],
                revision=config["revision"],
                repo_type="dataset",
                filename=name,
                cache_dir=cache,
            )
        )

    metadata = json.loads(download("meta/info.json").read_text())
    columns = ["index", "episode_index", "frame_index", "timestamp", "observation.state", "action"]
    file = download("data/chunk-000/file-000.parquet")
    table = parquet.read_table(file, columns=columns).to_pydict()
    count = metadata["total_frames"]
    episodes = np.array(table["episode_index"])
    boundaries = np.r_[0, np.flatnonzero(np.diff(episodes)) + 1, count]
    lengths = np.diff(boundaries)
    ids = episodes[boundaries[:-1]]
    frame_index = np.arange(count) - np.repeat(boundaries[:-1], lengths)
    if (
        len(np.unique(ids)) != metadata["total_episodes"]
        or not np.array_equal(table["index"], np.arange(count))
        or not np.array_equal(table["frame_index"], frame_index)
        or not np.allclose(table["timestamp"], frame_index / metadata["fps"], atol=1e-4)
    ):
        raise ValueError("PushT data rows disagree with the episode/video metadata")

    size = config["image_size"]
    pixels = decode(
        download("videos/observation.image/chunk-000/file-000.mp4"),
        cache / f"{config['revision']}-{size}.npy",
        count,
        size,
        metadata["fps"],
    )
    agent, actions = [
        np.asarray(table[key], dtype=np.float32) / 256 - 1
        for key in ("observation.state", "action")
    ]
    if any(array.shape != (count, 2) or not np.isfinite(array).all() for array in (agent, actions)):
        raise ValueError("PushT requires finite 2D positions and actions")
    # Keep the reward differentiable in the bridge endpoint and bound simulator actions.
    actions = np.arctanh(np.clip(actions, -0.999, 0.999))
    held_out = np.random.default_rng(config["split_seed"]).permutation(ids)
    validation_ids = held_out[: max(1, round(config["validation_fraction"] * len(ids)))]
    validation = np.isin(episodes, validation_ids)
    ends = np.repeat(boundaries[1:] - 1, lengths)
    return (
        Demonstrations(pixels, agent, actions, np.flatnonzero(~validation), ends, horizon),
        Demonstrations(pixels, agent, actions, np.flatnonzero(validation), ends, horizon),
        sorted(map(int, validation_ids)),
    )
