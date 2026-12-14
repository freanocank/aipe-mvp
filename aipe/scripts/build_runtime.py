"""Build an internal wheel from the runtime only, without any local project state."""

import hashlib
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = {
    "app/_vendor/term_extraction/SOURCE.json",
    "app/_vendor/term_extraction/profiles/game_zh.yaml",
}


def build(root: Path, output: Path) -> Path:
    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    sources = {
        path.relative_to(root).as_posix() for path in (root / "app").rglob("*.py")
    }
    sources.update(RESOURCES)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for rel in sorted(sources | {"pyproject.toml", "NOTICE.md"}):
            source = root / rel
            if source.resolve() != source or not source.is_file():
                raise ValueError(f"Invalid runtime input: {rel}")
            (stage / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, stage / rel)
        subprocess.run(["uv", "build", "--offline", "--wheel"], check=True, cwd=stage)
        wheel = stage / "dist" / f"langlobal_aipe_runtime-{version}-py3-none-any.whl"
        with ZipFile(wheel) as archive:
            files = {item.filename for item in archive.infolist() if not item.is_dir()}
            if {name for name in files if name.startswith("app/")} != sources:
                raise ValueError("Wheel contents differ from the runtime file list")
            if (
                f'__version__ = "{version}"'
                not in archive.read("app/__init__.py").decode()
            ):
                raise ValueError("Release version does not match app.__version__")
        output.mkdir(parents=True, exist_ok=True)
        destination = output / wheel.name
        if destination.exists() and destination.read_bytes() != wheel.read_bytes():
            raise ValueError(
                "This version already exists with different content. Bump the version."
            )
        shutil.copyfile(wheel, destination)
        return destination


if __name__ == "__main__":
    artifact = build(ROOT, ROOT / "dist")
    print(hashlib.sha256(artifact.read_bytes()).hexdigest(), artifact)
