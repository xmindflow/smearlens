"""Command line: smearlens SLIDE [--k 4] [--cells] [--out results]"""
from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="smearlens", description="Select the K regions of a bone marrow smear to read.")
    ap.add_argument("slide", help="whole-slide image (or DICOM series folder)")
    ap.add_argument("--k", type=int, default=4, help="number of regions to select (default 4)")
    ap.add_argument("--gamma", type=int, default=2, help="the atlas checks the gamma*K best regions (default 2)")
    ap.add_argument("--heads", default="weights/smearlens_heads.npz")
    ap.add_argument("--atlas", default="weights/smearlens_atlas.pt")
    ap.add_argument("--step-um", type=float, default=193.2, help="lattice step in um (default: one region width)")
    ap.add_argument("--mpp", type=float, default=None, help="pixel size in um, if the file does not store it")
    ap.add_argument("--cells", action="store_true", help="also write the nucleated cells of the selected regions")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)

    from .heads import SmearLensHeads
    from .pipeline import score_slide
    result = score_slide(a.slide, SmearLensHeads.load(a.heads), a.atlas, k=a.k, gamma=a.gamma, step_um=a.step_um,
                         mpp=a.mpp, device=a.device, cells=a.cells)
    table, cells = result if a.cells else (result, None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    csv = out / f"{Path(a.slide).stem}_regions.csv"
    table.to_csv(csv, index=False)
    print(f"{len(table)} candidate regions -> {csv}")
    if cells is not None:
        cells.to_csv(out / f"{Path(a.slide).stem}_cells.csv", index=False)
        print(f"{len(cells)} nucleated cells in the selected regions -> {out / f'{Path(a.slide).stem}_cells.csv'}")
    print(table[table.selected][["x_um", "y_um", "smearlens", "n intact", "damaged share"]].to_string(index=False))


if __name__ == "__main__":
    main()
