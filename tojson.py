import os
import json

def load_synset_mapping(mapping_file):
    synset_to_name = {}
    with open(mapping_file, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 2:
                synset_id, name = parts
                # 只取第一个逗号前的名称作为 prompt
                name = name.split(',')[0].strip()
                synset_to_name[synset_id] = name
    return synset_to_name

def create_json(data_dir, synset_to_name, output_file):
    samples = []
    for synset_id in sorted(os.listdir(data_dir)):
        class_dir = os.path.join(data_dir, synset_id)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            if fname.lower().endswith(".jpeg") or fname.lower().endswith(".jpg"):
                samples.append({
                    "image": f"{synset_id}/{fname}",
                    "text": f"a photo of a {synset_to_name.get(synset_id, 'object')}"
                })
    with open(output_file, "w") as f:
        json.dump(samples, f, indent=2)

if __name__ == "__main__":
    mapping_path = "labels.txt"
    train_dir = "/desay2PB/ct/dev/tandy/imagenet/train"
    val_dir = "/desay2PB/ct/dev/tandy/imagenet/val"

    synset_to_name = load_synset_mapping(mapping_path)

    create_json(train_dir, synset_to_name, "train.json")
    create_json(val_dir, synset_to_name, "val.json")
