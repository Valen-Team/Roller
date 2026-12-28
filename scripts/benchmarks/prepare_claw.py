"""Pin the upstream checkout and build each image from a minimal Docker context."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROJECTS = {
    "clawbench": ("TIGER-AI-Lab/ClawBench", "4b202abbcc055f6d72fe70daf45a5297c295245b"),
    "clawprobench": (
        "suyoumo/ClawProBench",
        "c4b8395854fe0752eef435b44f140366efd44d8e",
    ),
    "claw-eval": ("claw-eval/claw-eval", "5680b8b11ff2ee5dd2b07b89086a29a5c5c984d7"),
}


def checkout(name, root):
    project, revision = PROJECTS[name]
    git = ["git", "-C", str(root)]
    if not root.exists():
        root.mkdir(parents=True)
        subprocess.run([*git, "init"], check=True)
        subprocess.run(
            [*git, "remote", "add", "origin", f"https://github.com/{project}.git"],
            check=True,
        )
        subprocess.run([*git, "fetch", "--depth", "1", "origin", revision], check=True)
        subprocess.run([*git, "checkout", "--detach", "FETCH_HEAD"], check=True)
    actual = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if actual != revision:
        sys.exit(f"{root}: expected {name} at {revision}, found {actual}")


def build_context(name, root, context):
    dest = context / name
    if name == "clawbench":
        dest.mkdir()
        upstream = root / "src/clawbench"
        shutil.copy(REPO / "scripts/benchmarks/clawbench/launch.py", dest)
        shutil.copy(upstream / "runtime/runtime-server/server.py", dest)
        (dest / "shared").mkdir()
        shutil.copy(
            upstream / "runtime/shared/alex_green_personal_info.json", dest / "shared"
        )
        support = Path("clawbench/runner/run_support")
        (dest / support).mkdir(parents=True)
        for filename in ("resume.py", "resume_template.json", "task.py"):
            shutil.copy(root / "src" / support / filename, dest / support)
    elif name == "claw-eval":
        dest.mkdir()
        # Classic Docker builders also evaluate COPY in the preceding stage.
        (context / "clawbench").mkdir()
        shutil.copy(REPO / "scripts/benchmarks/claw-eval/services.py", dest)
        for directory in ("mock_services", "src/claw_eval"):
            base = root / directory
            for path in base.rglob("*.py"):
                if "graders" in path.relative_to(base).parts:
                    continue
                target = dest / base.name / path.relative_to(base)
                target.parent.mkdir(parents=True, exist_ok=True)
                if directory == "mock_services" and path.name == "server.py":
                    # Other sample containers can reach the bridge IP. Only this
                    # sample and its sidecar should see the mock service ports.
                    code = path.read_text(encoding="utf-8")
                    target.write_text(
                        code.replace('host="0.0.0.0"', 'host="127.0.0.1"'),
                        encoding="utf-8",
                    )
                else:
                    shutil.copy(path, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=PROJECTS)
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument(
        "--assets-only", action="store_true", help="skip the Docker build"
    )
    args = parser.parse_args()
    name = args.benchmark
    root = (args.root or REPO / ".benchmarks" / name).resolve()
    checkout(name, root)
    if name == "claw-eval":
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent / name / "fixtures.py"),
                str(root),
            ],
            check=True,
        )
    print(f"{name} root: {root}", flush=True)
    if not args.assets_only:
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            build_context(name, root, Path(tmp))
            docker = os.environ.get("DOCKER_BINARY", "docker")
            subprocess.run(
                [
                    docker,
                    "build",
                    "--target",
                    name,
                    "-t",
                    f"roller-{name}:2026.11.10",
                    "-f",
                    str(REPO / "docker/claw/Dockerfile"),
                    tmp,
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
