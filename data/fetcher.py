"""
Snapshot fetchers that save raw JSON under data/storage/raw/<YYYY-MM-DD>/...
Adds: logging, manifest.json, idempotence with --force.
"""

from __future__ import annotations
import os
import json
import time
import datetime as dt
import logging
from typing import List, Optional, Dict, Any

from .client import FPLClient

log = logging.getLogger(__name__)
if not log.handlers:
    logging.basicConfig(level=os.getenv("FPL_LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

DATA_DIR = os.path.join(os.path.dirname(__file__), "storage")
RAW_DIR = os.path.join(DATA_DIR, "raw")

def _today() -> str:
    return dt.date.today().isoformat()

def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def _atomic_write_json(obj: Any, path: str) -> str:
    _ensure_dir(os.path.dirname(path))
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)
    log.info("Wrote %s", path)
    return path

def _save(obj: Any, *parts: str) -> str:
    return _atomic_write_json(obj, os.path.join(RAW_DIR, *parts))

def _manifest_path(date: str) -> str:
    return os.path.join(RAW_DIR, date, "manifest.json")

def snapshot_exists(date: Optional[str] = None) -> bool:
    date = date or _today()
    return os.path.exists(_manifest_path(date))

def _write_manifest(date: str, files: Dict[str, str]) -> None:
    meta = {
        "date": date,
        "files": files,
        "created_utc": dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    _save(meta, date, "manifest.json")

def update_bootstrap(client: Optional[FPLClient] = None, date: Optional[str] = None, force: bool = False) -> Dict[str, Any]:
    c = client or FPLClient()
    date = date or _today()
    if snapshot_exists(date) and not force:
        log.info("Snapshot for %s exists; skipping bootstrap (use --force to override).", date)
        return {"date": date, "skipped": True, "reason": "snapshot exists"}

    log.info("Fetching bootstrap-static...")
    bs = c.bootstrap()
    paths = {
        "bootstrap": _save(bs, date, "bootstrap.json"),
        "players": _save(bs.get("elements", []), date, "players.json"),
        "teams": _save(bs.get("teams", []), date, "teams.json"),
        "events": _save(bs.get("events", []), date, "events.json"),
    }
    _write_manifest(date, paths)
    return {"date": date, "paths": paths}

def update_fixtures(client: Optional[FPLClient] = None, date: Optional[str] = None, event: Optional[int] = None) -> Dict[str, Any]:
    c = client or FPLClient()
    date = date or _today()
    log.info("Fetching fixtures (event=%s)...", event)
    fixtures = c.fixtures(event=event)
    name = f"fixtures{'_'+str(event) if event is not None else ''}.json"
    path = _save(fixtures, date, name)
    return {"date": date, "count": len(fixtures), "path": path}

def update_element_summaries(
    element_ids: Optional[List[int]] = None,
    client: Optional[FPLClient] = None,
    date: Optional[str] = None,
    limit: Optional[int] = None,
    pause: float = 0.2,
) -> Dict[str, Any]:
    c = client or FPLClient()
    date = date or _today()

    if element_ids is None:
        log.info("Fetching bootstrap to derive element IDs...")
        bs = c.bootstrap()
        element_ids = [e["id"] for e in bs["elements"]]

    if limit:
        element_ids = element_ids[:limit]

    saved = []
    for eid in element_ids:
        try:
            summary = c.element_summary(eid)
            p = _save(summary, date, "elements", f"{eid}.json")
            saved.append(p)
            time.sleep(pause)
        except Exception as e:
            log.warning("Failed to fetch element %s: %s", eid, e)

    return {"date": date, "saved_files": len(saved)}

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fetch and snapshot FPL data.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bootstrap", help="Fetch bootstrap-static and split JSONs.")
    b.add_argument("--force", action="store_true", help="Overwrite today's snapshot if it already exists.")

    fx = sub.add_parser("fixtures", help="Fetch fixtures (optionally for a given event).")
    fx.add_argument("--event", type=int, default=None, help="Gameweek number (event)")

    es = sub.add_parser("elements", help="Fetch per-player element summaries.")
    es.add_argument("--limit", type=int, default=None, help="Limit how many players to fetch.")
    es.add_argument("--pause", type=float, default=0.2, help="Pause between requests (seconds)")

    a = sub.add_parser("all", help="Fetch bootstrap (+manifest), fixtures, and a limited set of element summaries.")
    a.add_argument("--force", action="store_true", help="Overwrite today's snapshot if it already exists.")
    a.add_argument("--limit", type=int, default=50, help="Limit elements for quick run.")
    a.add_argument("--pause", type=float, default=0.2, help="Pause between element requests (seconds)")

    args = parser.parse_args()

    if args.cmd == "bootstrap":
        out = update_bootstrap(force=args.force)
        print("Saved:", out)
    elif args.cmd == "fixtures":
        out = update_fixtures(event=args.event)
        print("Saved:", out)
    elif args.cmd == "elements":
        out = update_element_summaries(limit=args.limit, pause=args.pause)
        print("Saved:", out)
    elif args.cmd == "all":
        b = update_bootstrap(force=args.force)
        f = update_fixtures()
        e = update_element_summaries(limit=args.limit, pause=args.pause)
        # if bootstrap was skipped, ensure manifest still exists
        if not snapshot_exists():
            files = {}
            if isinstance(b, dict) and "paths" in b:
                files.update(b["paths"])
            _write_manifest(_today(), files)
        print("Saved:", {"bootstrap": b, "fixtures": f, "elements": e})
