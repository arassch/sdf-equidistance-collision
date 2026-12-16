"""Push run outputs from a Kaggle notebook to the ``kaggle-results`` branch on GitHub.

Needs a Kaggle secret ``GITHUB_TOKEN`` (fine-grained, this repository only,
Contents: read and write) attached to the notebook. The token is passed to git
as an HTTP header through the environment: it is never printed, nor written to
any file or git config.

    python bench/kaggle_push.py /kaggle/working/*.gif /kaggle/working/*.json -m "bricks run"

GIFs/MP4s go to ``docs/videos/``, everything else to ``results/``.
"""
from __future__ import annotations

import argparse
import base64
import os
import shutil
import subprocess
import tempfile

REPO = "https://github.com/arassch/sdf-equidistance-collision.git"
BRANCH = "kaggle-results"


def token():
    t = os.environ.get("GITHUB_TOKEN")
    if t:
        return t
    from kaggle_secrets import UserSecretsClient  # noqa: PLC0415

    return UserSecretsClient().get_secret("GITHUB_TOKEN")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("-m", "--message", default="Kaggle run outputs")
    a = ap.parse_args(argv)

    auth = base64.b64encode(f"x-access-token:{token()}".encode()).decode()
    env = dict(os.environ, GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="http.https://github.com/.extraheader",
               GIT_CONFIG_VALUE_0=f"AUTHORIZATION: basic {auth}", GIT_TERMINAL_PROMPT="0")

    def git(*args, cwd):
        r = subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"git {args[0]} failed: {r.stderr.strip()[-400:]}")
        return r.stdout

    with tempfile.TemporaryDirectory() as td:
        git("clone", "-q", "--depth", "1", REPO, td, cwd=None)
        has_branch = git("ls-remote", "--heads", "origin", BRANCH, cwd=td).strip()
        if has_branch:
            git("fetch", "-q", "--depth", "1", "origin", BRANCH, cwd=td)
            git("checkout", "-q", "-B", BRANCH, "FETCH_HEAD", cwd=td)
        else:
            git("checkout", "-q", "-b", BRANCH, cwd=td)
        added = []
        for f in a.files:
            sub = "docs/videos" if f.lower().endswith((".gif", ".mp4")) else "results"
            os.makedirs(os.path.join(td, sub), exist_ok=True)
            dst = os.path.join(sub, os.path.basename(f))
            shutil.copy(f, os.path.join(td, dst))
            added.append(dst)
        git("add", *added, cwd=td)
        if not git("status", "--porcelain", cwd=td).strip():
            print("nothing new to push")
            return
        git("-c", "user.name=Kaggle run", "-c", "user.email=noreply@users.noreply.github.com", "commit", "-q",
            "-m", a.message, cwd=td)
        git("push", "-q", "origin", BRANCH, cwd=td)
        print(f"pushed {len(added)} files to {BRANCH}:", ", ".join(added))


if __name__ == "__main__":
    main()
