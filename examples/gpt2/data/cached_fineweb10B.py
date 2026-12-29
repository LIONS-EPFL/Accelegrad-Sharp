import argparse
from pathlib import Path
from huggingface_hub import hf_hub_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("num_chunks", nargs="?", type=int, default=None,
                        help="Training shards to download (default: 24)")
    parser.add_argument("--num-shards", type=int, default=None,
                        help="Alias for the positional shard count")
    args = parser.parse_args()
    if args.num_chunks is not None and args.num_shards is not None:
        parser.error("Specify either num_chunks or --num-shards")
    count = args.num_shards if args.num_shards is not None else args.num_chunks
    count = 24 if count is None else count
    if not 1 <= count <= 103:
        parser.error("Shard count must be between 1 and 103")
    destination = Path(__file__).resolve().parent / "fineweb10B"
    for name in ["fineweb_val_000000.bin"] + [
        f"fineweb_train_{i:06d}.bin" for i in range(1, count + 1)
    ]:
        if (destination / name).exists():
            print(f"Already exists: {name}")
            continue
        hf_hub_download(repo_id="kjj0/fineweb10B-gpt2", repo_type="dataset",
                        filename=name, local_dir=destination)


if __name__ == "__main__":
    main()
