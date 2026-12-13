"""Load the supplied SQLite tables, briefs and request CSVs into memory.

The dataset is small (a few thousand rows per table), so everything is loaded
once into plain dicts and indexed by the keys the engine joins on.
"""
from __future__ import annotations

import csv
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

TABLES = {
    "case_scopes": "case_scopes",
    "ads": "ads",
    "delivery_report": "delivery_report",
    "outcome_reports": "outcome_reports",
    "secondary_reports": "secondary_reports",
    "ad_limits": "ad_limits",
    "ab_tests": "ab_tests",
    "video_segment_metrics": "video_segment_metrics",
}


def _rows(db: Path, table: str) -> list[dict]:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(f"SELECT * FROM {table}")]
    finally:
        con.close()


def read_requests(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@dataclass
class Dataset:
    root: Path
    scopes: dict = field(default_factory=dict)            # scope_id -> row
    scopes_by_case: dict = field(default_factory=lambda: defaultdict(list))
    ads: dict = field(default_factory=dict)               # ad_id -> row
    deliveries: dict = field(default_factory=dict)        # delivery_id -> row
    deliveries_by_scope: dict = field(default_factory=lambda: defaultdict(list))
    outcomes_by_delivery: dict = field(default_factory=lambda: defaultdict(list))
    secondary_by_delivery: dict = field(default_factory=lambda: defaultdict(list))
    limits_by_scope: dict = field(default_factory=lambda: defaultdict(list))
    ab_rows: list = field(default_factory=list)
    ab_by_delivery: dict = field(default_factory=lambda: defaultdict(list))
    segments_by_delivery: dict = field(default_factory=lambda: defaultdict(list))
    briefs: dict = field(default_factory=dict)            # campaign_id -> markdown text
    brief_files: dict = field(default_factory=dict)       # campaign_id -> filename

    @classmethod
    def load(cls, root: Path) -> "Dataset":
        ds = cls(root=root)
        for s in _rows(root / "case_scopes.sqlite", "case_scopes"):
            ds.scopes[s["scope_id"]] = s
            if s["case_id"]:
                ds.scopes_by_case[s["case_id"]].append(s)
        for a in _rows(root / "ads.sqlite", "ads"):
            ds.ads[a["ad_id"]] = a
        for d in _rows(root / "delivery_report.sqlite", "delivery_report"):
            ds.deliveries[d["delivery_id"]] = d
            ds.deliveries_by_scope[d["scope_id"]].append(d)
        for o in _rows(root / "outcome_reports.sqlite", "outcome_reports"):
            ds.outcomes_by_delivery[o["delivery_id"]].append(o)
        for o in _rows(root / "secondary_reports.sqlite", "secondary_reports"):
            ds.secondary_by_delivery[o["delivery_id"]].append(o)
        for l in _rows(root / "ad_limits.sqlite", "ad_limits"):
            ds.limits_by_scope[l["scope_id"]].append(l)
        for t in _rows(root / "ab_tests.sqlite", "ab_tests"):
            ds.ab_rows.append(t)
            ds.ab_by_delivery[t["delivery_id"]].append(t)
        for v in _rows(root / "video_segment_metrics.sqlite", "video_segment_metrics"):
            ds.segments_by_delivery[v["delivery_id"]].append(v)
        import re
        for p in sorted((root / "campaign_briefs").glob("*.md")):
            text = p.read_text(encoding="utf-8")
            m = re.search(r"`(campaign_\d+)`", text)
            if m:
                ds.briefs[m.group(1)] = text
                ds.brief_files[m.group(1)] = p.name
        return ds
