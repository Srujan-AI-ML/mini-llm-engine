import os
import subprocess
import sys
from kaggle_secrets import UserSecretsClient

REPO_DIR = "/kaggle/working/mini-llm-engine"


def run(cmd: list[str], token: str = "", timeout: int = 30) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    result = subprocess.run(
        cmd,
        cwd=REPO_DIR,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        err = (result.stderr or result.stdout).strip()
        if token:
            err = err.replace(token, "***")
        raise RuntimeError(f"Git failed (code {result.returncode}):\n{err}")
    return result.stdout.strip()


def push(github_user: str, repo_name: str, commit_message: str) -> None:
    token = UserSecretsClient().get_secret("GITHUB_TOKEN").strip()
    if not token:
        raise RuntimeError("GITHUB_TOKEN secret is empty.")

    auth_url = f"https://{github_user}:{token}@github.com/{github_user}/{repo_name}.git"

    run(["git", "branch", "-M", "main"])
    run(["git", "add", "-A"])

    status = run(["git", "status", "--porcelain"])
    if status:
        run(["git", "commit", "-m", commit_message])
        print(f"Committed: {commit_message}")
    else:
        print("No new file changes to commit.")

    print("Pushing to GitHub...")
    run(["git", "push", "-u", auth_url, "main"], token=token, timeout=30)
    print(f"Pushed cleanly to https://github.com/{github_user}/{repo_name} (branch: main)")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python scripts/push_github.py <github_user> <repo_name> <commit_message>")
        sys.exit(1)
    push(sys.argv[1], sys.argv[2], sys.argv[3])
