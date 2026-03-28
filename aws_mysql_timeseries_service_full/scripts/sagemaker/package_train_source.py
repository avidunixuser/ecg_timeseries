from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

INCLUDE_PATHS = ['pyproject.toml', 'requirements-train.txt', 'src', 'scripts/train.py', 'scripts/test.py']


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Package local training source for SageMaker upload')
    p.add_argument('--output', required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_path, 'w:gz') as tar:
        for rel in INCLUDE_PATHS:
            tar.add(repo_root / rel, arcname=rel)
    print({'archive': str(out_path)})


if __name__ == '__main__':
    main()
