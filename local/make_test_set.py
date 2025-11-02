import argparse
import io
import json
import random
from pathlib import Path

import torchaudio


def _load_desc(entry):
    path, offset, size = entry.split(":")
    offset, size = int(offset), int(size)

    with open(path, "rb") as f:
        f.seek(offset)
        item_bytes = f.read(size)
        item = item_bytes.decode("utf-8")
    item = json.loads(item)["text"]
    if isinstance(item, list):
        item = random.choice(item)

    return item


def _load_audio_from_tar(entry):
    tar_path, offset, size = entry.split(":")
    offset, size = int(offset), int(size)

    with open(tar_path, "rb") as f:
        f.seek(offset)
        audio_bytes = f.read(size)
    try:
        audio, sr = torchaudio.load(io.BytesIO(audio_bytes))
    except:
        audio, sr = torchaudio.load(io.BytesIO(audio_bytes), format="mp3")

    return audio, sr


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample Speaker Audios")
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="path to train.jsonl",
    )
    parser.add_argument(
        "-n",
        "--num_audios",
        type=int,
        default=1,
        help="number of audio samples per speaker",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="path to output test.meta",
    )

    args = parser.parse_args()
    data = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines()]
    spks = set()

    meta = args.output / "meta.lst"

    desc_dir = args.output / "desc"
    desc_dir.mkdir(parents=True, exist_ok=True)

    wavdir = args.output / "wavs"
    wavdir.mkdir(parents=True, exist_ok=True)

    num_items = 0
    with meta.open("w", encoding="utf-8") as fout, args.data.open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            item = json.loads(line)
            speaker = item["speaker"]
            if speaker in spks:
                continue
            spks.add(speaker)
            if num_items == args.num_audios:
                break

            num_items += 1
            uid = item["id"]
            desc_path = desc_dir / f"{uid}.txt"
            with desc_path.open("w", encoding="utf-8") as fdesc:
                desc_text = _load_desc(item["desc"])
                fdesc.write(desc_text)

            text = item["text"].strip()
            desc = item["desc"].strip()

            audio, sr = _load_audio_from_tar(item["audio"])
            wav_path = wavdir / f"{uid}.wav"
            torchaudio.save(wav_path, audio, sr)

            fout.write(f"{uid}|{item['desc']}|{text}|{wav_path}\n")
