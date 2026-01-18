import json
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

id2item = {}
with open("data/manifest/v3/emilia_en/data.jsonl") as f:
    for line in tqdm(f):
        if not line.strip():
            continue
        item = json.loads(line)
        id2item[item["id"]] = {"audio": item["audio"], "duration": item["duration"]}

output = Path("data/manifest/paraspeechcaps/train_scaled/data.jsonl")
output.parent.mkdir(parents=True, exist_ok=True)

with open(output, "w") as f:
    for item in tqdm(load_dataset("/mnt/bn/wangwei-nas-lq-03/datasets/paraspeechcaps", split="train_scaled")):
        uid = Path(item["relative_audio_path"]).stem
        if uid not in id2item:
            continue
        audio_info = id2item[uid]
        new_item = {
            "id": uid,
            "audio": audio_info["audio"],
            "duration": audio_info["duration"],
            "text": item["transcription"].strip(),
            "desc": item["text_description"][0].strip(),
        }
        f.write(json.dumps(new_item) + "\n")
