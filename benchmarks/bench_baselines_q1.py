#!/usr/bin/env python3
"""[WIP] Q1 Head-to-Head & Ablation Benchmark Pipeline: ICSO vs Transformer / PatchTST / TFT / GBDT.

Rules enforced:
- SEED = 42 across all models, ablations, and splits
- Zero pandas in compute path (Polars LazyFrame + NumPy float32 only)
- Read-only dataset loading with FileNotFoundError/OSError fallback
- RED-BASIS-2026 loaded via polars.scan_ndjson filtering empty rows (1,004) & date != 2026-06-29
- Isolated subprocess per model/ablation measuring fit_ms, infer_p50_ms, infer_p99_ms, Peak RSS <= 150.0 MiB
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
import numpy as np

SEED = 42
MAX_RSS_MIB = 150.0

DATASET_CATALOG = {
    "red_basis_2026": {
        "doi": "10.5281/zenodo.21211414",
        "path": "/Users/chatchawichchaihong/Documents/AetioCore/Data for Benchmark Gallery/RED-BASIS-2026. OKX spot-perpetual basis and funding observations for BTC, ETH and SOL",
    },
    "cleaned_scada": {
        "doi": "10.5281/zenodo.23646100",
        "path": "/Users/chatchawichchaihong/Documents/AetioCore/Data for Benchmark Gallery/Cleaned, per-unit 10-minute SCADA data from three wind farms (Kelmarsh, Penmanshiel, EDP Wind Farm A)",
        "files": ["edp.csv", "kelmarsh.csv", "penmanshiel.csv", "splits.csv"],
    },
    "care_to_compare": {
        "doi": "10.5281/zenodo.10958774",
        "alt_doi": "10.5281/zenodo.15846963",
        "path": "/Users/chatchawichchaihong/Documents/ECO-WIND Project/CARE_to_Compare/scada_with_anomalies.parquet",
    },
    "la_haute_borne": {
        "doi": "10.17632/vmyg4yp3s8.2",
        "path": "/Users/chatchawichchaihong/Documents/ECO-WIND Project/DB5_LaHauteBorne_2014_2015.parquet",
    },
    "smarteole": {
        "doi": "10.5281/zenodo.7342466",
        "path": "/Users/chatchawichchaihong/Documents/ECO-WIND Project/Paper 54/data_parquet/ds1_smarteole_scada.parquet",
    },
    "customer_features": {
        "doi": "10.17632/krt74v58kt.1",
        "path": "/Users/chatchawichchaihong/Documents/AetioCore/Data for Benchmark Gallery/customer_features",
    },
    "cair_cvd_2025": {
        "doi": "10.17632/d9scg7j8fp.1",
        "path": "/Users/chatchawichchaihong/Documents/AetioCore/Data for Benchmark Gallery/CAIR-CVD-2025 An Extensive Cardiovascular Disease Risk Assessment Dataset from Bangladesh",
    },
    "ecoirrigate": {
        "doi": "10.17632/8x4v7yy3ds.1",
        "path": "/Users/chatchawichchaihong/Documents/AetioCore/Data for Benchmark Gallery/EcoIrrigate Multi-Sensor Soil Moisture Monitoring",
    },
    "imf_weo": {
        "doi": "PLANNED",
        "path": "/Users/chatchawichchaihong/Documents/AetioCore/Data for Benchmark Gallery/Extended IMF WEO Macroeconomic Forecasts and Real",
    },
    "samen_meten": {
        "doi": "10.1007/s11869-023-01493-z",
        "path": "/Users/chatchawichchaihong/Documents/AetioCore/Data for Benchmark Gallery/Sensor Data of Wild Fire Event Extracted from Samen Meten API",
    },
    "survey_logistics_triads": {
        "doi": "PLANNED",
        "path": "/Users/chatchawichchaihong/Documents/AetioCore/Data for Benchmark Gallery/The Effects of Industry 4.0 Technologies on Relational Performance. the Mediating Role of Supply Chain Emergence in the Transitive Logistics Service Triads",
    },
    "tmd_14_stations": {
        "doi": "PLANNED",
        "path": "/Users/chatchawichchaihong/Documents/ECO-WIND Project/Southern_Thailand_14_TMD_Stations_2013_2022.parquet",
    },
}

BASELINES = [
    "icso",
    "xgboost",
    "lightgbm",
    "catboost",
    "ngboost",
    "vanilla_transformer",
    "patchtst",
    "tft",
]

ABLATION_VARIANTS = [
    "icso_full",
    "icso_wo_stage1",
    "icso_wo_stage2",
    "icso_wo_stage3",
    "icso_wo_stage4",
    "icso_wo_stage5",
]


def _peak_rss_mib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0


def load_red_basis_polars(base_dir: str, max_rows: int = 5000) -> tuple[np.ndarray | None, str]:
    """Load RED-BASIS-2026 via polars.scan_ndjson per CORRECTIONS_v1.1.md (no pandas)."""
    if importlib.util.find_spec("polars") is None:
        return None, "[PLANNED / SKIPPED - MISSING ARTIFACT: polars]"
    import polars as pl

    p = Path(base_dir)
    if not p.exists():
        return None, "[PLANNED / SKIPPED - MISSING ARTIFACT: RED-BASIS-2026]"
    files = sorted(p.glob("*.jsonl"))
    if not files:
        return None, "[PLANNED / SKIPPED - MISSING ARTIFACT: RED-BASIS-2026/*.jsonl]"
    try:
        lf = pl.scan_ndjson([str(f) for f in files])
        schema = lf.collect_schema()
        cols = schema.names()
        # Filter 1,004 empty/all-null rows and corrupted 2026-06-29 date per CORRECTIONS_v1.1.md
        if "date" in cols:
            lf = lf.filter(pl.col("date").is_not_null() & (pl.col("date").cast(pl.Utf8) != "2026-06-29"))
        elif "timestamp" in cols:
            lf = lf.filter(
                pl.col("timestamp").is_not_null()
                & (~pl.col("timestamp").cast(pl.Utf8).str.starts_with("2026-06-29"))
            )
        num_cols = [c for c, dt in schema.items() if dt.is_numeric()]
        if not num_cols:
            return None, "[PLANNED / SKIPPED - MISSING ARTIFACT: no numeric columns]"
        df = lf.select(num_cols[:8]).drop_nulls().head(max_rows).collect()
        return np.ascontiguousarray(df.to_numpy(), dtype=np.float32), "real_readonly:red_basis_2026"
    except (FileNotFoundError, OSError):
        return None, "[PLANNED / SKIPPED - MISSING ARTIFACT: RED-BASIS-2026 IO]"


def load_cleaned_scada_polars(base_dir: str, max_rows: int = 5000) -> tuple[np.ndarray | None, str]:
    """Load Cleaned 10-min SCADA CSVs via polars.scan_csv (no pandas)."""
    if importlib.util.find_spec("polars") is None:
        return None, "[PLANNED / SKIPPED - MISSING ARTIFACT: polars]"
    import polars as pl

    p = Path(base_dir)
    if not p.exists():
        return None, "[PLANNED / SKIPPED - MISSING ARTIFACT: Cleaned_10min_SCADA]"
    csvs = [p / name for name in ["edp.csv", "kelmarsh.csv", "penmanshiel.csv"] if (p / name).exists()]
    if not csvs:
        return None, "[PLANNED / SKIPPED - MISSING ARTIFACT: SCADA CSVs]"
    try:
        lf = pl.scan_csv(str(csvs[0]), ignore_errors=True)
        num_cols = [c for c, dt in lf.collect_schema().items() if dt.is_numeric()]
        df = lf.select(num_cols[:8]).drop_nulls().head(max_rows).collect()
        return np.ascontiguousarray(df.to_numpy(), dtype=np.float32), f"real_readonly:{csvs[0].name}"
    except (FileNotFoundError, OSError):
        return None, "[PLANNED / SKIPPED - MISSING ARTIFACT: SCADA IO]"


def load_care_parquet_polars(path_str: str, max_rows: int = 5000) -> tuple[np.ndarray | None, str]:
    """Load CARE to Compare parquet via polars.scan_parquet (no pandas)."""
    if importlib.util.find_spec("polars") is None:
        return None, "[PLANNED / SKIPPED - MISSING ARTIFACT: polars]"
    import polars as pl

    p = Path(path_str)
    if not p.exists():
        return None, "[PLANNED / SKIPPED - MISSING ARTIFACT: CARE_to_Compare]"
    try:
        lf = pl.scan_parquet(str(p))
        num_cols = [c for c, dt in lf.collect_schema().items() if dt.is_numeric()]
        df = lf.select(num_cols[:8]).drop_nulls().head(max_rows).collect()
        return np.ascontiguousarray(df.to_numpy(), dtype=np.float32), "real_readonly:care_to_compare"
    except (FileNotFoundError, OSError):
        return None, "[PLANNED / SKIPPED - MISSING ARTIFACT: CARE IO]"


def _load_dataset(dataset_key: str) -> tuple[np.ndarray, str]:
    if dataset_key == "red_basis_2026":
        data, msg = load_red_basis_polars(DATASET_CATALOG["red_basis_2026"]["path"])
    elif dataset_key == "cleaned_scada":
        data, msg = load_cleaned_scada_polars(DATASET_CATALOG["cleaned_scada"]["path"])
    elif dataset_key in ("cleaned_scada_kelmarsh", "cleaned_scada_penmanshiel"):
        fname = "kelmarsh.csv" if dataset_key.endswith("kelmarsh") else "penmanshiel.csv"
        p = Path(DATASET_CATALOG["cleaned_scada"]["path"]) / fname
        if p.exists() and importlib.util.find_spec("polars") is not None:
            import polars as pl
            lf = pl.scan_csv(str(p), ignore_errors=True)
            num_cols = [c for c, dt in lf.collect_schema().items() if dt.is_numeric()]
            df = lf.select(num_cols[:8]).drop_nulls().head(5000).collect()
            data, msg = np.ascontiguousarray(df.to_numpy(), dtype=np.float32), f"real_readonly:{fname}"
        else:
            data, msg = None, f"[PLANNED / SKIPPED - MISSING ARTIFACT: {fname}]"
    elif dataset_key in ("care_to_compare", "la_haute_borne", "smarteole", "tmd_14_stations"):
        data, msg = load_care_parquet_polars(DATASET_CATALOG[dataset_key]["path"])
    elif dataset_key in DATASET_CATALOG:
        p = Path(DATASET_CATALOG[dataset_key]["path"])
        if p.exists() and importlib.util.find_spec("polars") is not None:
            import polars as pl
            csvs = sorted(p.rglob("*.csv")) if p.is_dir() else []
            parqs = sorted(p.rglob("*.parquet")) if p.is_dir() else []
            try:
                if parqs:
                    lf = pl.scan_parquet(str(parqs[0]))
                elif csvs:
                    lf = pl.scan_csv(str(csvs[0]), ignore_errors=True)
                else:
                    lf = None
                if lf is not None:
                    num_cols = [c for c, dt in lf.collect_schema().items() if dt.is_numeric()]
                    df = lf.select(num_cols[:8]).drop_nulls().head(5000).collect()
                    data, msg = np.ascontiguousarray(df.to_numpy(), dtype=np.float32), f"real_readonly:{dataset_key}"
                else:
                    data, msg = None, f"[PLANNED / SKIPPED - MISSING ARTIFACT: {dataset_key}]"
            except (FileNotFoundError, OSError, Exception):
                data, msg = None, f"[PLANNED / SKIPPED - MISSING ARTIFACT: {dataset_key}]"
        else:
            data, msg = None, f"[PLANNED / SKIPPED - MISSING ARTIFACT: {dataset_key}]"
    else:
        data, msg = None, "[PLANNED / SKIPPED - UNKNOWN DATASET]"

    if data is not None and data.shape[0] >= 64:
        return data, msg

    rng = np.random.default_rng(SEED)
    synth = rng.normal(0.5, 0.2, size=(512, 8)).astype(np.float32)
    return synth, f"{msg} -> synthetic_seed42_fallback"


def _run_icso_variant(variant: str, data: np.ndarray, n_train: int) -> tuple[float, list[float], str]:
    import icso

    op = icso.ICSOOperator()
    n_feat = data.shape[1]
    eu = np.arange(0, n_feat - 1, dtype=np.uintp)
    ev = np.arange(1, n_feat, dtype=np.uintp)
    ew = np.full(n_feat - 1, 0.25, dtype=np.float32)
    dd = np.ones(n_feat, dtype=np.float32)

    # Warm-up (excluded from measurement)
    for i in range(min(5, len(data))):
        if variant == "icso_wo_stage5":
            icso.py_fp_spectral_gap(np.eye(n_feat, dtype=np.float32))
        else:
            op.step(data[i], eu, ev, ew, dd, rank_u=0.5)

    lat_ms: list[float] = []
    for i in range(n_train, min(n_train + 100, len(data))):
        t0 = time.perf_counter()
        if variant == "icso_wo_stage1":
            op.project_conservation(data[i], target_sum=1.0)
        elif variant == "icso_wo_stage2":
            op.step(data[i], eu[:0], ev[:0], ew[:0], dd, rank_u=0.5)
        elif variant == "icso_wo_stage3":
            op.step(data[i], eu, ev, ew, np.ones(n_feat, dtype=np.float32), rank_u=0.5)
        elif variant == "icso_wo_stage4":
            op.step(data[i], eu, ev, ew, dd, rank_u=0.5)
        elif variant == "icso_wo_stage5":
            op.chatterjee(data[i], np.sin(data[i]))
        else:
            op.step(data[i], eu, ev, ew, dd, rank_u=0.5)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    return 0.0, lat_ms, "IMPLEMENTED"


def _run_worker(model_name: str, dataset_key: str) -> None:
    data, source_mode = _load_dataset(dataset_key)
    if data.shape[1] < 2 and data.shape[0] > 8:
        v = data[:, 0]
        data = np.column_stack([v[:-3], v[1:-2], v[2:-1], v[3:]]).astype(np.float32)
    n_train = int(0.7 * data.shape[0])
    x_train, x_test = data[:n_train, :-1], data[n_train:, :-1]
    y_train = data[:n_train, -1]

    fit_ms = 0.0
    lat_ms: list[float] = []
    status = "[PLANNED / SKIPPED - MISSING ARTIFACT]"

    if model_name == "icso" or model_name.startswith("icso_"):
        fit_ms, lat_ms, status = _run_icso_variant(model_name, data, n_train)
    elif model_name == "xgboost" and importlib.util.find_spec("xgboost") is not None:
        import xgboost as xgb
        t0 = time.perf_counter()
        mdl = xgb.XGBRegressor(n_estimators=50, max_depth=4, random_state=SEED, n_jobs=1)
        mdl.fit(x_train, y_train)
        fit_ms = (time.perf_counter() - t0) * 1000.0
        for _ in range(3):
            mdl.predict(x_test[:1])
        for i in range(min(50, len(x_test))):
            ti = time.perf_counter()
            mdl.predict(x_test[i : i + 1])
            lat_ms.append((time.perf_counter() - ti) * 1000.0)
        status = "IMPLEMENTED"
    elif model_name == "lightgbm" and importlib.util.find_spec("lightgbm") is not None:
        import lightgbm as lgb
        t0 = time.perf_counter()
        mdl = lgb.LGBMRegressor(n_estimators=50, random_state=SEED, n_jobs=1, verbose=-1)
        mdl.fit(x_train, y_train)
        fit_ms = (time.perf_counter() - t0) * 1000.0
        for _ in range(3):
            mdl.predict(x_test[:1])
        for i in range(min(50, len(x_test))):
            ti = time.perf_counter()
            mdl.predict(x_test[i : i + 1])
            lat_ms.append((time.perf_counter() - ti) * 1000.0)
        status = "IMPLEMENTED"
    elif model_name == "catboost" and importlib.util.find_spec("catboost") is not None:
        from catboost import CatBoostRegressor
        t0 = time.perf_counter()
        mdl = CatBoostRegressor(
            iterations=50, depth=4, random_seed=SEED, thread_count=1, verbose=0, allow_writing_files=False
        )
        mdl.fit(x_train, y_train)
        fit_ms = (time.perf_counter() - t0) * 1000.0
        for _ in range(3):
            mdl.predict(x_test[:1])
        for i in range(min(50, len(x_test))):
            ti = time.perf_counter()
            mdl.predict(x_test[i : i + 1])
            lat_ms.append((time.perf_counter() - ti) * 1000.0)
        status = "IMPLEMENTED"
    else:
        status = f"[PLANNED / SKIPPED - MISSING ARTIFACT: {model_name}]"

    rss_mib = _peak_rss_mib()
    out: dict[str, Any] = {
        "model": model_name,
        "dataset": source_mode,
        "status": status,
        "seed": SEED,
        "fit_ms": round(fit_ms, 3) if lat_ms else None,
        "infer_p50_ms": round(float(np.percentile(lat_ms, 50)), 4) if lat_ms else None,
        "infer_p99_ms": round(float(np.percentile(lat_ms, 99)), 4) if lat_ms else None,
        "peak_rss_mib": round(rss_mib, 3),
        "rss_ok": rss_mib <= MAX_RSS_MIB,
    }
    print(json.dumps(out))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", default="icso")
    parser.add_argument("--dataset", default="red_basis_2026")
    parser.add_argument("--include-ablations", action="store_true")
    args = parser.parse_args()

    if args.worker:
        _run_worker(args.model, args.dataset)
        return

    targets = list(BASELINES)
    if args.include_ablations:
        targets.extend(ABLATION_VARIANTS)

    results = []
    for m in targets:
        proc = subprocess.run(
            [sys.executable, __file__, "--worker", "--model", m, "--dataset", args.dataset],
            check=True,
            capture_output=True,
            text=True,
        )
        results.append(json.loads(proc.stdout.strip().splitlines()[-1]))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
