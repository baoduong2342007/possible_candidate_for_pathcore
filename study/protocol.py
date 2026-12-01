"""Frozen experiment matrix and protocol constants."""

from dataclasses import dataclass

CATEGORIES = {
    "dev": ("bottle", "cable", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill"),
    "holdout": ("capsule", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"),
    "external": ("can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"),
}
SEEDS = (13, 37, 73)
BUDGETS = (32768, 131072, 524288, 2097152)
REPRESENTATIONS = ("cnn", "vit", "fusion")
ENCODINGS = ("fp32", "fp16", "int8", "int4")
INPUT_SIDE = 392
GRID = INPUT_SIDE // 14
DINO_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
TARGET_FPR = 0.01
SMALL_AREA = 0.001
AUPRO_CUTOFF = 0.05
FIXED_ROWS = 128
MIN_GROUPS = 5
MIN_BASELINE = 0.20
NONINFERIORITY_MARGIN = 0.03
MAX_TEST_FPR = 0.02
MAX_FPR_INCREASE = 0.01
VERSION = 1


@dataclass(frozen=True)
class Variant:
    backbone: str
    selector: str
    encoding: str
    budget: int | None = None
    rows: int | None = None

    @property
    def name(self):
        base = "__".join((self.backbone, self.selector, self.encoding))
        if self.budget is not None:
            return f"{base}__{self.budget}"
        if self.rows is not None:
            return f"{base}__rows{self.rows}"
        return base


def candidates():
    for budget in BUDGETS:
        for encoding in ENCODINGS:
            yield Variant("cnn", "greedy", encoding, budget)
        for selector in ("random", "centroid", "supported_tail"):
            yield Variant("cnn", selector, "fp16", budget)


def variants(phase, suite, choices=None):
    base = Variant("cnn", "full", "fp32")
    if phase == "external" or suite == "locked":
        locked = set(choices.values())
        return [base, *(v for v in candidates() if v.name in locked)]
    core = [base, *candidates()]
    if suite == "core":
        return core
    return core + [
        *(Variant(backbone, "full", "fp32") for backbone in REPRESENTATIONS[1:]),
        *(Variant("cnn", "full", e) for e in ENCODINGS[1:]),
        *(Variant("cnn", "greedy", e, rows=FIXED_ROWS) for e in ENCODINGS),
        *(Variant("cnn", selector, "fp16", 524288)
          for selector in ("anchor_greedy", "supported", "supported_tail_raw")),
        *(Variant(backbone, "greedy", "fp16", b)
          for backbone in REPRESENTATIONS[1:] for b in BUDGETS),
    ]
