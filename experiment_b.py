"""Joint NextLat continued training on one H100 (80 GB).

From the repository root with CUDA PyTorch installed:
    python -m pip install transformers==5.27.1 pyarrow numpy
    python experiment_b.py
    python qwen_nextlat.py --out output/b-h100 --prompt "The ocean is"

First run samples FineWeb-Edu and caches token windows under output/.
For a shorter benchmark use --tokens 81920 --eval-blocks 1 --out output/bench.
"""

import sys
from pathlib import Path

import qwen_nextlat
from scripts import sample_qwen_fineweb as fineweb


def main():
    data = Path("output/fineweb-10m")
    if (
        "--help" not in sys.argv
        and "-h" not in sys.argv
        and not (data / "manifest.json").is_file()
    ):
        fineweb.main(["--out", str(data)])
    qwen_nextlat.main(
        [
            "--model",
            fineweb.MODEL,
            "--revision",
            fineweb.TOKENIZER_REV,
            "--joint",
            "--device",
            "cuda",
            "--train",
            str(data / "train.npy"),
            "--validation",
            str(data / "valid.npy"),
            "--eval-blocks",
            "64",
            "--eval-every",
            "200",
            "--save-every",
            "400",
            "--tokens",
            str(fineweb.TRAIN),
            "--seq-len",
            str(fineweb.LENGTH),
            "--batch-size",
            "4",
            "--accum",
            "4",
            "--chunk",
            "512",
            "--horizon",
            "2",
            "--lr",
            "3e-4",
            "--base-lr",
            "1e-5",
            "--wsd",
            "--out",
            "output/b-h100",
            *sys.argv[1:],
        ]
    )


if __name__ == "__main__":
    main()
