"""Collects gameplay PGNs from NyRook tablet (ADB) and NyRook Web inbox,
deduplicates games, appends them to the Kaggle dataset staging folder,
and publishes a new dataset version to Kaggle.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"E:\Projects\NychieChess")
PIPE = ROOT / "dataset_pipeline"
STAGING = PIPE / "staging"
INBOX = PIPE / "inbox"
MASTER_PGN = STAGING / "nychiechess_games.pgn"
INDEX_FILE = PIPE / "seen_hashes.json"
SEED_PGN = ROOT / "kaggle_pull" / "output" / "nychiechess_outputs" / "self_play_games.pgn"


def split_pgns(text: str) -> list[str]:
    games, cur = [], []
    for line in text.splitlines():
        if line.startswith("[Event ") and cur:
            games.append("\n".join(cur).strip())
            cur = [line]
        else:
            cur.append(line)
    if cur and any(l.strip() for l in cur):
        games.append("\n".join(cur).strip())
    return [g for g in games if g]


def pull_from_tablet_adb():
    adb = Path(r"D:\AndroidCoding\platform-tools\adb.exe")
    if not adb.exists():
        return
    try:
        out = subprocess.check_output([str(adb), "devices"], text=True, timeout=5)
        if "\tdevice" not in out:
            return
        tmp_dir = INBOX / "tablet_pending"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [str(adb), "pull", "/storage/6328-1917/nychie/games/pending", str(tmp_dir)],
            check=False,
            timeout=20,
        )
    except Exception:
        pass


def main():
    STAGING.mkdir(parents=True, exist_ok=True)
    INBOX.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PIPE / "dataset-metadata.json", STAGING / "dataset-metadata.json")

    pull_from_tablet_adb()

    seen = set(json.loads(INDEX_FILE.read_text(encoding="utf-8"))) if INDEX_FILE.exists() else set()
    sources = []
    if SEED_PGN.exists():
        sources.append(SEED_PGN)
    sources.extend(INBOX.rglob("*.pgn"))

    existing_text = MASTER_PGN.read_text(encoding="utf-8") if MASTER_PGN.exists() else ""
    new_games = []
    for src in sources:
        try:
            txt = src.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for g in split_pgns(txt):
            h = hashlib.sha256(g.encode("utf-8")).hexdigest()[:16]
            if h not in seen:
                seen.add(h)
                new_games.append(g)

    if new_games:
        with open(MASTER_PGN, "a", encoding="utf-8") as f:
            if existing_text and not existing_text.endswith("\n\n"):
                f.write("\n\n")
            f.write("\n\n".join(new_games) + "\n")

    INDEX_FILE.write_text(json.dumps(sorted(seen), indent=2), encoding="utf-8")
    stats = {
        "total_unique_games": len(seen),
        "newly_appended": len(new_games),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    (STAGING / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Staging updated: {stats}")

    if "--publish" in sys.argv:
        # Try version update first; if dataset doesn't exist yet, create it
        ver = subprocess.run(
            ["kaggle", "datasets", "version", "-p", str(STAGING), "-m", f"Append {len(new_games)} NyRook/NychieChess games", "--dir-mode", "zip"],
            capture_output=True, text=True,
        )
        if ver.returncode != 0:
            crt = subprocess.run(
                ["kaggle", "datasets", "create", "-p", str(STAGING), "--dir-mode", "zip"],
                capture_output=True, text=True,
            )
            print(crt.stdout, crt.stderr)
            sys.exit(crt.returncode)
        print(ver.stdout, ver.stderr)


if __name__ == "__main__":
    main()
