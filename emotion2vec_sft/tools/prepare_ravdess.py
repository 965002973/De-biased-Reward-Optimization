"""Create the V2 trainer's seven-class JSON files from RAVDESS speech audio."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path


EMOTION_BY_ID = {
    "01": "neutral",
    "02": "neutral",  # RAVDESS calm is merged into the V2 neutral class.
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgusted",
    "08": "surprised",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="Extracted RAVDESS directory containing Actor_* folders")
    parser.add_argument("--output-dir", default="data", help="Directory for train.json and val.json")
    parser.add_argument("--val-actors", default="21,22,23,24", help="Comma-separated validation actor IDs")
    return parser.parse_args()


def main():
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    val_actors = {int(value) for value in args.val_actors.split(",") if value.strip()}
    if not data_root.is_dir():
        raise FileNotFoundError(f"RAVDESS directory not found: {data_root}")

    splits = {"train": [], "val": []}
    for wav_path in sorted(data_root.rglob("*.wav")):
        fields = wav_path.stem.split("-")
        if len(fields) != 7:
            continue
        modality, vocal_channel, emotion_id, _, _, _, actor_id = fields
        if modality != "03" or vocal_channel != "01" or emotion_id not in EMOTION_BY_ID:
            continue
        split = "val" if int(actor_id) in val_actors else "train"
        splits[split].append(
            {
                "wav_path": os.path.relpath(wav_path, output_dir),
                "emotion": EMOTION_BY_ID[emotion_id],
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, samples in splits.items():
        if not samples:
            raise RuntimeError(f"No {split} samples found under {data_root}")
        output_path = output_dir / f"{split}.json"
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(samples, handle, ensure_ascii=False, indent=2)
        counts = Counter(sample["emotion"] for sample in samples)
        print(f"{split}: {len(samples)} samples -> {output_path}")
        print("  " + ", ".join(f"{label}={counts[label]}" for label in sorted(counts)))


if __name__ == "__main__":
    main()
