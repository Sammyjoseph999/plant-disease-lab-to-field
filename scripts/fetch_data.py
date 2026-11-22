"""Download the two datasets into data/ (gitignored). Run once, after checking the licences.

PlantVillage (CC BY-SA 3.0, Hughes & Salathé / Mohanty et al. 2016): colour images and the
authors' leaf-grouping map, by sparse checkout of github.com/spMohanty/PlantVillage-Dataset.
PlantDoc (CC BY 4.0, Singh et al. 2020): github.com/pratikkayal/PlantDoc-Dataset.
Both repositories are pinned to the commit recorded in data/sources.txt after the first run.
"""

import subprocess
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def run(*cmd: str, cwd: Path | None = None) -> str:
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def sparse_clone(url: str, dest: Path, paths: list[str]) -> str:
    if not dest.exists():
        run("git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", url, str(dest))
        run("git", "sparse-checkout", "set", "--no-cone", *paths, cwd=dest)
    return run("git", "rev-parse", "HEAD", cwd=dest)


def main() -> None:
    DATA.mkdir(exist_ok=True)
    pv = sparse_clone("https://github.com/spMohanty/PlantVillage-Dataset", DATA / "plantvillage",
                      ["/raw/color/", "/leaf_grouping/leaf-map.json"])
    pd = sparse_clone("https://github.com/pratikkayal/PlantDoc-Dataset", DATA / "plantdoc", ["/train/", "/test/", "/LICENSE.txt"])
    (DATA / "sources.txt").write_text(
        f"PlantVillage-Dataset {pv} CC BY-SA 3.0\nPlantDoc-Dataset {pd} CC BY 4.0\n")
    print((DATA / "sources.txt").read_text())


if __name__ == "__main__":
    main()
