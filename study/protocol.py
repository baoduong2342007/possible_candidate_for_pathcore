"""Frozen experiment matrix and protocol constants."""

from dataclasses import dataclass

CATEGORIES = {
    "dev": ("bottle", "cable", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill"),
    "holdout": ("capsule", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"),
    "external": ("can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"),
    "visa": (
        "candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
        "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
    ),
    "ksdd2": ("surface",),
}
EVALUATION_PHASES = ("external", "visa", "ksdd2")
SEEDS = (13, 37, 73)
BUDGETS = (32768, 131072, 524288, 2097152)
PROTOTYPE_BUDGETS = (65536, 131072, 262144, 524288)
PROTOTYPE_ABLATION_BUDGET = 262144
PROTOTYPE_MAIN = "emeans_soft"
PROTOTYPE_SEARCH = "prototype-search"
SEGMENT_MAIN = "segment_hybrid"
SEGMENT_UNMASKED = "segment_unmasked"
SEGMENT_SUITE = "segment"
SEGMENT_PCA_DIM = 32
SEGMENT_SELECTORS = {SEGMENT_MAIN, SEGMENT_UNMASKED}
PCA_FULL = "pca_full"
POOL_FULL = "pool_full"
LADDER_SELECTORS = {PCA_FULL, POOL_FULL}
EMBEDDING_DIM = 384
DEFAULT_PCA_DIM = 64
DEFAULT_EXPANSION = 4
PROJECTED_SELECTORS = {
    "pca_greedy", "emeans_only", "emeans_greedy", "emeans_hard", "emeans_soft_count",
    PROTOTYPE_MAIN, "lloyd_greedy", "emeans_late", *SEGMENT_SELECTORS, *LADDER_SELECTORS,
}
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
VERSION = 3


@dataclass(frozen=True)
class Variant:
    backbone: str
    selector: str
    encoding: str
    budget: int | None = None
    rows: int | None = None
    pca_dim: int | None = None
    expansion: int = DEFAULT_EXPANSION

    @property
    def projection_dim(self):
        if self.selector not in PROJECTED_SELECTORS:
            return None
        return DEFAULT_PCA_DIM if self.pca_dim is None else self.pca_dim

    @property
    def name(self):
        base = "__".join((self.backbone, self.selector, self.encoding))
        if self.budget is not None:
            base = f"{base}__{self.budget}"
            if self.pca_dim is not None:
                base += f"__pca{self.pca_dim}" if self.pca_dim else "__raw"
            if self.expansion != DEFAULT_EXPANSION:
                base += f"__rho{self.expansion}"
            return base
        if self.rows is not None:
            return f"{base}__rows{self.rows}"
        if self.pca_dim is not None:
            base += f"__pca{self.pca_dim}" if self.pca_dim else "__raw"
        return base


def candidates():
    for budget in BUDGETS:
        for encoding in ENCODINGS:
            yield Variant("cnn", "greedy", encoding, budget)
        for selector in ("random", "centroid", "supported_tail"):
            yield Variant("cnn", selector, "fp16", budget)


def prototype_choices():
    return {str(budget): Variant("fusion", PROTOTYPE_MAIN, "int8", budget).name
            for budget in PROTOTYPE_BUDGETS}


def segment_choices():
    return {str(budget): Variant("fusion", SEGMENT_MAIN, "int8", budget, pca_dim=SEGMENT_PCA_DIM).name
            for budget in PROTOTYPE_BUDGETS}


def segment_variants(phase):
    del phase
    ablation = PROTOTYPE_ABLATION_BUDGET
    return [
        Variant("cnn", "full", "fp32"),
        Variant("fusion", "full", "fp32"),
        *(
            Variant("fusion", selector, "int8", budget, pca_dim=SEGMENT_PCA_DIM)
            for budget in PROTOTYPE_BUDGETS
            for selector in ("pca_greedy", PROTOTYPE_MAIN, SEGMENT_MAIN)
        ),
        Variant("fusion", SEGMENT_UNMASKED, "int8", ablation, pca_dim=SEGMENT_PCA_DIM),
        Variant("fusion", PROTOTYPE_MAIN, "int8", ablation),
    ]


def prototype_variants(phase):
    primary = [
        Variant("cnn", "full", "fp32"),
        Variant("fusion", "full", "fp32"),
        *(Variant(backbone, selector, "int8", budget)
          for budget in PROTOTYPE_BUDGETS
          for backbone, selector in (("cnn", "greedy"), ("fusion", "pca_greedy"),
                                     ("fusion", PROTOTYPE_MAIN))),
    ]
    if phase in EVALUATION_PHASES:
        return primary
    budget = PROTOTYPE_ABLATION_BUDGET
    return primary + [
        Variant("vit", "full", "fp32"),
        Variant("cnn", "supported_tail", "fp16", budget),
        *(Variant(backbone, "greedy", "int8", b)
          for b in PROTOTYPE_BUDGETS for backbone in ("vit", "fusion")
          if not (b != budget and backbone == "fusion")),
        *(Variant(backbone, selector, "int8", b)
          for b in PROTOTYPE_BUDGETS
          for backbone in ("cnn", "vit") for selector in ("pca_greedy", PROTOTYPE_MAIN)),
        *(Variant("fusion", selector, "int8", budget) for selector in (
            "emeans_only", "emeans_greedy", "emeans_hard", "emeans_soft_count",
            "lloyd_greedy", "emeans_late",
        )),
        Variant("fusion", PROTOTYPE_MAIN, "fp16", budget),
        Variant("fusion", PROTOTYPE_MAIN, "int4", budget),
    ]


def search_trials():
    """Finite dev grid shared by planning, fitting, and the lock."""
    from .bank import row_capacity
    from .prototype import projection_bytes

    trials = []
    for budget in PROTOTYPE_BUDGETS:
        anchor = budget == PROTOTYPE_ABLATION_BUDGET
        for dim in (0, 16, 32, 64, 128):
            encodings = ENCODINGS if anchor else (
                ("fp16", "int8", "int4") if dim in (0, 32, 64) else ("int8",)
            )
            for encoding in encodings:
                available = budget - projection_bytes(EMBEDDING_DIM, dim)
                if row_capacity(encoding, dim or EMBEDDING_DIM, available) < 1:
                    continue
                for selector in ("pca_greedy", PROTOTYPE_MAIN):
                    trials.append(Variant("fusion", selector, encoding, budget, pca_dim=dim))
    b = PROTOTYPE_ABLATION_BUDGET
    trials.extend(
        Variant(branch, selector, "int8", budget, pca_dim=dim)
        for budget in PROTOTYPE_BUDGETS
        for branch in ("cnn", "vit") for dim in (32, 64)
        for selector in ("pca_greedy", PROTOTYPE_MAIN)
    )
    trials.extend(
        Variant("fusion", selector, "int8", b, pca_dim=64)
        for selector in ("emeans_only", "emeans_greedy", "emeans_hard",
                         "emeans_soft_count", "lloyd_greedy", "emeans_late")
    )
    trials.extend(
        Variant("fusion", PROTOTYPE_MAIN, "int8", 131072, pca_dim=dim, expansion=ratio)
        for dim in (32, 64) for ratio in (2, 8)
    )
    return sorted(trials, key=lambda v: (v.backbone, v.pca_dim, v.budget, v.encoding, v.name))


def ladder_refs(matrix):
    """Unbudgeted FP32 references that split compression loss into PCA, pool, and selection parts.

    For every projected backbone and PCA width in the matrix: all build patches projected
    (``pca_full``) and the seeded 32,768-patch pool projected (``pool_full``). Each projected
    backbone also gets the raw pool (``pool_full`` with ``pca_dim=0``).
    """
    refs = {}
    for v in matrix:
        if v.selector not in PROJECTED_SELECTORS or v.selector in LADDER_SELECTORS or v.budget is None:
            continue
        if v.projection_dim:
            for selector in (PCA_FULL, POOL_FULL):
                ref = Variant(v.backbone, selector, "fp32", pca_dim=v.projection_dim)
                refs[ref.name] = ref
        raw = Variant(v.backbone, POOL_FULL, "fp32", pca_dim=0)
        refs[raw.name] = raw
    return sorted(refs.values(), key=lambda v: (v.backbone, v.pca_dim, v.selector))


def with_ladder(matrix):
    """Order full references, then ladder references, then candidates."""
    fulls = [v for v in matrix if v.selector == "full"]
    rest = [v for v in matrix if v.selector != "full"]
    return fulls + ladder_refs(matrix) + rest


def variants(phase, suite, choices=None):
    if suite == PROTOTYPE_SEARCH:
        refs = [Variant(backbone, "full", "fp32") for backbone in REPRESENTATIONS]
        trials = search_trials()
        if phase != "dev":
            trials = [v for v in trials if v.name in choices]
            active = {v.backbone for v in trials} | {"cnn"}
            refs = [v for v in refs if v.backbone in active]
        return with_ladder(refs + trials)
    if suite == "prototype":
        return with_ladder(prototype_variants(phase))
    if suite == SEGMENT_SUITE:
        return with_ladder(segment_variants(phase))
    base = Variant("cnn", "full", "fp32")
    if phase in EVALUATION_PHASES or suite == "locked":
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
