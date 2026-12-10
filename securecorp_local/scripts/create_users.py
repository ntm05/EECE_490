"""Create the local secrets and user accounts.

    python scripts/create_users.py --defaults            # admin + employee demo accounts
    python scripts/create_users.py add jdoe --role employee --clearance internal --department Sales
    python scripts/create_users.py list
Passwords are stored only as PBKDF2-SHA256 hashes (310,000 iterations).
"""
from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from securecorp.auth import create_secret_file, hash_password  # noqa: E402
from securecorp.settings import CLEARANCE_LEVELS, CONFIG_DIR, SECRETS_DIR  # noqa: E402

USERS = CONFIG_DIR / "users.json"
DEFAULTS = [
    # username, display name, role, clearance, department, password
    ("admin", "Demo Admin", "knowledge_admin", "restricted", "Executive", "123456789012"),
    ("employee", "Demo Employee", "employee", "internal", "Engineering", "123456789021"),
]


def ensure_secrets() -> None:
    for name, size in (("auth.key", 48), ("audit.key", 48)):
        path = SECRETS_DIR / name
        if not path.exists():
            create_secret_file(path)
    storage = SECRETS_DIR / "storage.key"
    if not storage.exists():
        import secrets
        storage.parent.mkdir(parents=True, exist_ok=True)
        storage.write_bytes(secrets.token_bytes(32))


def load() -> list:
    if USERS.exists():
        return json.loads(USERS.read_text(encoding="utf-8")).get("users", [])
    return []


def save(rows: list) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    USERS.write_text(json.dumps({"users": rows}, indent=2), encoding="utf-8")


def upsert(rows, username, display, role, clearance, department, password):
    if clearance not in CLEARANCE_LEVELS:
        raise SystemExit(f"clearance must be one of {list(CLEARANCE_LEVELS)}")
    rows = [r for r in rows if r["username"].lower() != username.lower()]
    rows.append({"username": username, "display_name": display, "role": role, "clearance": clearance,
                 "department": department, "disabled": False, "password_hash": hash_password(password)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="defaults", choices=["defaults", "add", "list", "disable"])
    parser.add_argument("username", nargs="?")
    parser.add_argument("--defaults", action="store_true")
    parser.add_argument("--display-name")
    parser.add_argument("--role", default="employee", choices=["employee", "manager", "knowledge_admin", "admin"])
    parser.add_argument("--clearance", default="internal")
    parser.add_argument("--department", default="All")
    parser.add_argument("--password")
    parser.add_argument("--reset", action="store_true", help="re-create the default accounts even if they exist")
    args = parser.parse_args()
    ensure_secrets()
    rows = load()
    if args.command == "list":
        for r in rows:
            print(f"{r['username']:12} {r['role']:16} {r['clearance']:13} {r['department']:12} "
                  f"{'DISABLED' if r.get('disabled') else ''}")
        return
    if args.command == "disable":
        for r in rows:
            if r["username"] == args.username:
                r["disabled"] = True
        save(rows)
        print("disabled", args.username)
        return
    if args.command == "add":
        if not args.username:
            raise SystemExit("username required")
        password = args.password or getpass.getpass(f"Password for {args.username} (12+ characters): ")
        rows = upsert(rows, args.username, args.display_name or args.username, args.role, args.clearance,
                      args.department, password)
        save(rows)
        print("saved", args.username)
        return
    existing = {r["username"] for r in rows}
    for username, display, role, clearance, department, password in DEFAULTS:
        if username in existing and not args.reset:
            continue
        rows = upsert(rows, username, display, role, clearance, department, password)
    save(rows)
    print("Accounts ready:")
    for username, display, role, clearance, department, _ in DEFAULTS:
        print(f"  {username:9} -> {role}, clearance {clearance}, department {department}")


if __name__ == "__main__":
    main()
