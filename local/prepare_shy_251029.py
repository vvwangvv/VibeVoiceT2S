import json
from pathlib import Path

from tqdm import tqdm


def load_scp(scp_path):
    utt2value = {}
    with scp_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            key, path = line.strip().split(maxsplit=1)
            utt2value[key] = path
    return utt2value


desc_index = Path(
    "/mnt/bn/wangwei-nas-lq-01/mlx/users/wangwei.0/workspace/text2speaker/caption_refine/captions/shy_251029/index"
)
source = Path("/mnt/bn/wangwei-nas-lq-03/datasets/shy/251029/251029.jsonl")


if __name__ == "__main__":
    utt2desc = {}
    with desc_index.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Loading descriptions"):
            if not line.strip():
                continue
            utt, idx = line.strip().split(maxsplit=1)
            utt2desc[utt] = idx

    output = Path("data/manifest/shy_251029/data.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f, source.open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            item = json.loads(line)
            if item["uid"] not in utt2desc:
                print(item["uid"], "not in descriptions")
                breakpoint()
                continue
            item = {
                "id": item["uid"],
                "audio": item["audio_path"],
                "text": f"{item['transcription']}",
                "duration": float(item["duration"]),
                "desc": utt2desc[item["uid"]],
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
