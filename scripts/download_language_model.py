"""Download the optional compressed fastText language-ID model (CC-BY-SA 3.0)."""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlopen

MODEL_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="models/lid.176.ftz")
    args = parser.parse_args()
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        print(f"Language model already exists: {target}")
        return
    temporary = target.with_suffix(target.suffix + ".download")
    try:
        with urlopen(MODEL_URL, timeout=30) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        if temporary.stat().st_size < 500_000:
            raise RuntimeError("Downloaded file is unexpectedly small; refusing to keep it.")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Downloaded {target}. The model is licensed CC-BY-SA 3.0.")


if __name__ == "__main__":
    main()
