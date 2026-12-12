"""Check or merge the three InkPlane branches in order, then optionally build."""
import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BRANCHES = ("main", "lossless", "neural-intra-codec-ipl17")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf8").strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "merge"))
    parser.add_argument("branch", nargs="?", choices=BRANCHES)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    if args.build and args.action == "check":
        parser.error("--build requires merge")
    if args.action == "merge" and (git("branch", "--show-current") != "integration" or git("status", "--porcelain")):
        parser.error("merge requires a clean integration branch")
    git("fetch", "origin")
    head = git("rev-parse", "HEAD")
    pending = []
    for name in (args.branch,) if args.branch else BRANCHES:
        tip = git("rev-parse", "--verify", "refs/remotes/origin/" + name)
        if git("merge-base", head, tip) == tip:
            print(name, tip[:12], "already merged")
            continue
        print(name, tip[:12], "checking")
        # Check the cumulative result without changing HEAD, index or working files.
        test = subprocess.run(["git", "merge-tree", "--write-tree", head, tip], cwd=ROOT,
                              stdout=subprocess.PIPE, text=True, encoding="utf8")
        if test.returncode:
            raise SystemExit(test.stdout or "git merge-tree failed")
        tree = test.stdout.splitlines()[0]
        head = git("commit-tree", tree, "-p", head, "-p", tip, "-m", "Check " + name)
        pending.append((name, tip))
    if args.action == "merge":
        for name, tip in pending:
            print(git("merge", "--no-ff", "-m", "Merge origin/" + name, tip))
        if args.build:
            subprocess.run([ROOT / "build-all.cmd"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
