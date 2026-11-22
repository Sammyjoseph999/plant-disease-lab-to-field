"""Write data/plantvillage.csv and data/plantdoc.csv: path, class, leaf id and perceptual hash."""

from pathlib import Path

from plantlab.data import add_hashes, plantdoc_index, plantvillage_index

DATA = Path(__file__).resolve().parents[1] / "data"

if __name__ == "__main__":
    for name, build in (("plantvillage", plantvillage_index), ("plantdoc", plantdoc_index)):
        df = add_hashes(build(DATA / name), DATA)
        df.to_csv(DATA / f"{name}.csv", index=False)
        print(name, len(df), "images,", df["phash"].isna().sum(), "unreadable")
