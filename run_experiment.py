import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, help="复用已准备的实验工作区")
    parser.add_argument("entry", nargs="?", help="仓库中的 src/... Python 脚本")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    layout = json.loads((root / "LAYOUT.json").read_text(encoding="utf-8"))
    entry = Path(args.entry).as_posix() if args.entry else None
    if entry and (entry not in layout or not entry.startswith("src/") or not entry.endswith(".py")):
        parser.error("entry 必须是已归档的 src/... Python 脚本")
    if args.workspace is None:
        workspace = Path(tempfile.mkdtemp(prefix="jse-replay-"))
        for current, previous in layout.items():
            if current.startswith("results/paper-appendix/"):
                continue
            target = workspace / previous
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / current, target)
    else:
        workspace = args.workspace.resolve()
        if not workspace.is_dir() or workspace == root or root in workspace.parents:
            parser.error("工作区须为仓库外已准备好的目录")
    print(f"Workspace: {workspace}", flush=True)
    if entry:
        script = workspace / layout[entry]
        if not script.is_file():
            parser.error(f"工作区缺少脚本：{script}")
        return subprocess.run([sys.executable, str(script), *args.args], cwd=workspace / "materials").returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
