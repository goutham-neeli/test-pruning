import json
import glob
import os
import random
import pandas as pd
import warnings
warnings.filterwarnings("ignore", message=".*promote_options.*")
warnings.filterwarnings("ignore", message=".*precompiled_charsmap.*")

JOURNEYDB_SPLITS_DIR = "/home/sr5/n.goutham/S27/mmdit_pruning/test-pruning/JourneyDB/splits"
GCC3M_TSV_PATH = "./data/Train_GCC-training_with_header.tsv"


def get_journeydb(num_samples, seed=0):
    """Read prompts from JourneyDB split JSON files.

    Each file is a list of {"prompt": "..."} objects (100k items each).
    We stream files in sorted order, collecting prompts until we have enough.
    """
    split_files = sorted(glob.glob(os.path.join(JOURNEYDB_SPLITS_DIR, "split_prompts_*.json")))
    if not split_files:
        raise FileNotFoundError(
            f"No split_prompts_*.json files found in {JOURNEYDB_SPLITS_DIR}"
        )

    prompts = []
    for fpath in split_files:
        if len(prompts) >= num_samples:
            break
        with open(fpath, "r", encoding="utf-8") as f:
            items = json.load(f)
        for item in items:
            prompts.append(item["prompt"])
            if len(prompts) >= num_samples:
                break

    # Deterministic shuffle so calibration set is not just the first N prompts
    rng = random.Random(seed)
    rng.shuffle(prompts)

    print(f"Loaded {len(prompts)} prompts from JourneyDB splits")
    return prompts[:num_samples]


def get_gcc3m(num_samples):
    try:
        df = pd.read_csv(GCC3M_TSV_PATH, sep='\t', encoding='utf-8')
        print(f"Successfully read TSV file: {GCC3M_TSV_PATH}")
        prompts = df['caption'].head(num_samples).tolist()
        print(f"Extracted {len(prompts)} prompts from GCC3M")
        return prompts
    except FileNotFoundError:
        print(f"Error: File {GCC3M_TSV_PATH} does not exist.")
        return []
    except Exception as e:
        print(f"Error reading GCC3M: {str(e)}")
        return []


def get_loaders(name, num_samples=50):
    if name == 'journeydb':
        return get_journeydb(num_samples)
    if name == 'gcc3m':
        return get_gcc3m(num_samples)
    raise ValueError(f"Unknown dataset: {name}")

