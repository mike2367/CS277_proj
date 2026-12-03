"""Export coarse A/T summaries without changing any fitted graph artifact."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "output" / "graph_experiment"
BINS = np.array([[1, 2], [3, 5], [6, 10]])


def collapse(beta):
    signed = beta.sum(axis=-1)
    absolute = np.abs(beta)
    total = absolute.sum(axis=-1)
    delay = np.divide((absolute * BINS.mean(axis=1)).sum(axis=-1), total,
                      out=np.full(total.shape, np.nan), where=total > 0)
    return np.abs(signed), delay, signed


def self_check():
    beta = np.zeros((2, 2, 3))
    beta[0, 1] = [.2, -.1, 0]
    beta[1, 0] = [.1, -.1, 0]
    strength, delay, signed = collapse(beta)
    np.testing.assert_allclose(strength[0, 1], .1)
    np.testing.assert_allclose(delay[0, 1], 7 / 3)
    np.testing.assert_allclose(strength[1, 0], 0)
    np.testing.assert_allclose(delay[1, 0], 2.75)
    assert np.isnan(delay.diagonal()).all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    self_check()
    if args.self_check:
        print("A/T summary checks passed.")
        return
    source = OUT / "typing_quality" / "graph_pairs.csv"
    rows = pd.read_csv(source)
    with np.load(OUT / "train_graph.npz", allow_pickle=False) as graph:
        codes, families = graph["codes"], graph["families"]
        inherited_beta = graph["beta"]
    lookup = {code: i for i, code in enumerate(codes)}
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {
        "class_namespace": "CS277_demo_rule21",
        "ontology_source_sha256": digest(ROOT / "demo/src/events/event_types.py"),
        "input_graph_sha256": digest(OUT / "train_graph.npz"),
        "input_pair_table_sha256": digest(source),
        "selection": "Primary20-day BH candidate mask; these are exploratory associations.",
        "A": "abs(sum of three signed bin coefficients); cumulative conditional rate-effect summary",
        "A_signed": "sum of the three signed bin coefficients",
        "T": "sum(abs(beta_bin)*bin_midpoint)/sum(abs(beta_bin)), in trading days; undefined for zero profiles",
        "limits": "A/T omit bin sign changes and exact daily lags. Candidate selection tests a whole pair, not its cumulative effect or a specific lag. Sibling CausalLagstock uses a different20-code ontology and requires an explicit mapping.",
        "variants": {},
    }
    for arm in ("inherited", "tight", "tight_owner"):
        data = rows[rows.arm.eq(arm)]
        assert len(data) == len(codes) * (len(codes) - 1)
        beta = np.zeros((len(codes), len(codes), 3))
        mask = np.zeros(beta.shape[:2], dtype=bool)
        eligible = mask.copy()
        for row in data.itertuples(index=False):
            u, v = lookup[row.source], lookup[row.target]
            beta[u, v] = row.beta_1_2, row.beta_3_5, row.beta_6_10
            mask[u, v], eligible[u, v] = row.mask_20, row.eligible_20
        if arm == "inherited":
            np.testing.assert_allclose(beta, inherited_beta, rtol=1e-12, atol=1e-12)
        strength, delay, signed = collapse(beta)
        assert not np.diag(mask).any() and not (mask & ~eligible).any()
        assert np.isfinite(delay[mask]).all()
        payload = dict(nodes=codes, families=families, A=strength, T=delay, A_signed=signed,
                       A_candidate=np.where(mask, strength, 0),
                       T_candidate=np.where(mask, delay, np.nan),
                       candidate_mask=mask, eligible=eligible, lag_bins=BINS,
                       extractor_variant=np.array(arm), quality_status=np.array("exploratory"),
                       class_namespace=np.array("CS277_demo_rule21"))
        path = OUT / f"graph_prior_{arm}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as old:
                assert set(old.files) == set(payload)
                for key, value in payload.items():
                    if value.dtype.kind in "fc":
                        np.testing.assert_allclose(old[key], value, rtol=0, atol=0, equal_nan=True)
                    else:
                        np.testing.assert_array_equal(old[key], value)
        else:
            np.savez_compressed(path, **payload)
        manifest["variants"][arm] = {
            "path": path.name, "sha256": digest(path), "nodes": len(codes),
            "eligible_pairs": int(eligible.sum()), "candidate_pairs": int(mask.sum()),
            "mixed_sign_candidate_profiles": int((mask & (beta.min(axis=-1) < 0) & (beta.max(axis=-1) > 0)).sum()),
            "zero_cumulative_candidate_pairs": int((mask & np.isclose(strength, 0, atol=1e-12)).sum()),
        }
    target = OUT / "graph_prior_manifest.json"
    if target.exists():
        assert json.loads(target.read_text(encoding="utf-8")) == manifest
    else:
        target.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["variants"]))


if __name__ == "__main__":
    main()
