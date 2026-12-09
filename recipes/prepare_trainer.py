"""Install the unchanged runtime files from the exact LTX-Video-Trainer revision."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

REVISION = "e055182fa36dba6f48eb0919aef09d277da30fbd"
SOURCE = "https://github.com/Lightricks/LTX-Video-Trainer.git"
HERE = Path(__file__).resolve().parent
TRAINER = HERE.parent / "LTX-Video-Trainer"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE, help="Git URL or an offline clone of the upstream repository")
    args = parser.parse_args()
    paths = (HERE / "trainer-upstream-files.txt").read_text().splitlines()
    with TemporaryDirectory() as tmp:
        git = ["git", "-C", tmp]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "fetch", "-q", "--depth=1", args.source, REVISION], check=True)
        for name in paths:
            content = subprocess.check_output([*git, "show", f"{REVISION}:{name}"])
            dest = TRAINER / name
            if dest.exists():
                if dest.read_bytes() != content:
                    raise SystemExit(f"Upstream file differs locally: {dest}")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
    print(f"Verified {len(paths)} upstream trainer files at {REVISION}")


if __name__ == "__main__":
    main()
