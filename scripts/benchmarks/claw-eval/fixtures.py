"""Install missing Claw-Eval inputs from the official, checksummed HF archive."""

import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath

SHA256 = "01c349b8eb3ae8bcd741578d6a7f94ba3f76e0aad74bd98233e02e629e65ff5b"


def verify(archive):
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError(
            f"{archive}: expected sha256 {SHA256}, got {digest.hexdigest()}"
        )


def install(root, archive):
    tasks = root.resolve() / "tasks"
    if not tasks.is_dir() or tasks.is_symlink():
        raise ValueError(f"invalid tasks directory: {tasks}")
    count = 0
    with tarfile.open(archive, "r|gz") as tar:
        for entry in tar:
            if entry.isdir():
                continue
            parts = PurePosixPath(entry.name).parts
            dest = tasks / entry.name
            if (
                not entry.isfile()
                or len(parts) < 3
                or parts[1] != "fixtures"
                or not dest.resolve().is_relative_to(tasks)
                or ".." in parts
                or not (tasks / parts[0] / "task.yaml").is_file()
            ):
                raise ValueError(f"unexpected archive member: {entry.name}")
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent) as output:
                shutil.copyfileobj(tar.extractfile(entry), output)
                output.flush()
                os.link(output.name, dest)
            count += 1
    print(f"Claw-Eval: installed {count} missing fixture files")


def missing_files(root):
    import yaml

    for definition in (root / "tasks").glob("*/task.yaml"):
        data = yaml.safe_load(definition.read_text(encoding="utf-8"))
        inputs = data.get("sandbox_files") or data.get("environment", {}).get(
            "fixtures", []
        )
        for name in [
            *inputs,
            *data.get("prompt", {}).get("attachments", []),
            *data.get("local_grader_files", []),
            *data.get("sandbox_grader_files", []),
        ]:
            if not (definition.parent / name).exists() and not (root / name).exists():
                yield definition.parent / name


def main(root):
    if not next(missing_files(root), None):
        print("Claw-Eval fixtures already present")
        return
    existing = os.environ.get("CLAW_EVAL_FIXTURES")
    if existing:
        archive = Path(existing)
        verify(archive)
        install(root, archive)
    else:
        endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        url = (
            f"{endpoint}/datasets/claw-eval/Claw-Eval/resolve/main/data/fixtures.tar.gz"
        )
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            archive = Path(tmp) / "fixtures.tar.gz"
            print("Downloading Claw-Eval fixtures (2.88 GB)...", flush=True)
            with (
                urllib.request.urlopen(url, timeout=180) as response,
                archive.open("wb") as output,
            ):
                shutil.copyfileobj(response, output)
            verify(archive)
            install(root, archive)
    if missing := next(missing_files(root), None):
        sys.exit(f"Claw-Eval fixture still missing: {missing}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
