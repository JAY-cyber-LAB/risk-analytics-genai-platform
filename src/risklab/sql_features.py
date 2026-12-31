"""SQL-layered analytical feature mart (ODS -> DWD -> ADS) with automated data quality gates."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd


class DataQualityError(RuntimeError):
    """Raised when automated SQL warehouse data-quality tests fail."""


def build_sql_feature_mart(
    apps_df: pd.DataFrame,
    behavior_df: pd.DataFrame,
    sql_dir: str | Path,
    db_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load ODS tables into SQLite, execute ODS->DWD->ADS SQL, and run dbt-style quality checks."""
    sql_root = Path(sql_dir)
    ods_to_dwd = (sql_root / "ods_to_dwd.sql").read_text(encoding="utf-8")
    dwd_to_ads = (sql_root / "dwd_to_ads_features.sql").read_text(encoding="utf-8")

    conn_target = str(db_path) if db_path is not None else ":memory:"
    if db_path is not None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(conn_target)
    try:
        apps_df.to_sql("ods_applications", conn, if_exists="replace", index=False)
        behavior_df.to_sql("ods_monthly_behavior", conn, if_exists="replace", index=False)

        conn.executescript(ods_to_dwd)
        conn.executescript(dwd_to_ads)

        ads_df = pd.read_sql_query("SELECT * FROM ads_credit_features ORDER BY applicant_id", conn)

        # Automated dbt-style warehouse integrity tests
        n_rows = int(len(ads_df))
        n_unique_ids = int(ads_df["applicant_id"].nunique())
        null_counts = {col: int(cnt) for col, cnt in ads_df.isna().sum().items() if cnt > 0}
        invalid_labels = int((~ads_df["is_default"].isin([0, 1])).sum())

        dq_report = {
            "rows_ods_applications": int(len(apps_df)),
            "rows_ods_behavior": int(len(behavior_df)),
            "rows_ads_features": n_rows,
            "unique_applicant_ids": n_unique_ids,
            "null_columns": null_counts,
            "invalid_labels": invalid_labels,
            "passed": (n_rows == len(apps_df)) and (n_unique_ids == n_rows) and (not null_counts) and (invalid_labels == 0),
        }
        if not dq_report["passed"]:
            raise DataQualityError(f"SQL feature mart quality gate failed: {dq_report}")

        return ads_df, dq_report
    finally:
        conn.close()
