import numpy as np

from telltale.io import save_run
from telltale.sim.scenarios import FAULT_KINDS, SPLITS, build_run, named_run, plan_faults, split_of


def test_same_seed_is_byte_identical(cfg, tmp_path):
    for seed in (3, 150):
        for i in range(2):
            df, meta, faults = build_run(seed, cfg)
            save_run(df, meta, faults, tmp_path / f"{seed}_{i}.parquet")
        a, b = (tmp_path / f"{seed}_{i}.parquet" for i in range(2))
        assert a.read_bytes() == b.read_bytes()
        assert (
            a.with_suffix(".labels.json").read_bytes() == b.with_suffix(".labels.json").read_bytes()
        )


def test_different_seeds_differ(cfg):
    assert not build_run(1, cfg)[0].equals(build_run(2, cfg)[0])


def test_splits_are_disjoint_and_by_seed():
    seen = set()
    for r in SPLITS.values():
        assert not (seen & set(r))
        seen |= set(r)
    assert split_of(0) == "train" and split_of(100) == "cal" and split_of(199) == "test"


def test_plans_cover_every_kind_in_train_and_have_clean_runs(cfg):
    kinds, clean = set(), 0
    for seed in SPLITS["train"]:
        ss = np.random.SeedSequence(seed).spawn(4)[1]
        plan = plan_faults(np.random.default_rng(ss), cfg)
        clean += not plan
        kinds |= {r["kind"] for r in plan}
        windows = sorted((r["t_start"], r["t_end"]) for r in plan)
        assert all(
            a1 <= b0 for (_, a1), (b0, _) in zip(windows, windows[1:], strict=False)
        )  # no overlap
    assert kinds == set(FAULT_KINDS)
    assert clean >= 5


def test_labels_match_plan_and_stay_inside_run(cfg):
    for seed in range(20):
        df, meta, labels = build_run(seed, cfg)
        for lab in labels:
            assert 0 <= lab.t_start < lab.t_end <= df.t.max() + 0.02
        assert meta.source == "synthetic" and meta.seed == seed


def test_named_runs(cfg):
    _, m4, l4 = named_run("run04", cfg)
    _, m9, l9 = named_run("run09", cfg)
    assert m4.id == "run04" and [(f.kind, f.family) for f in l4] == [("dropout", "sensor")]
    assert m9.id == "run09" and [(f.kind, f.family) for f in l9] == [("brake_fade", "physical")]
