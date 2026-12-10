#!/usr/bin/env python3
"""Verify local Neo4j connectivity with the official Python driver."""
from pathlib import Path
import argparse
import os
import sys

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", help="Override NEO4J_URI")
    args = parser.parse_args()
    try:
        from neo4j import GraphDatabase
    except ImportError:
        parser.error("Neo4j driver missing. Install requirements with .venv/bin/pip install -r requirements.txt")
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
    uri = args.uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user, password = os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD")
    if not password:
        parser.error("Set NEO4J_PASSWORD in .env or the environment")
    try:
        with GraphDatabase.driver(uri, auth=(user, password)) as driver:
            driver.verify_connectivity()
            records, _, _ = driver.execute_query("RETURN 'PLC Graph Connected' AS message",
                                                  database_=os.getenv("NEO4J_DATABASE", "neo4j"))
        print(f"{records[0]['message']} ({uri})")
    except Exception as exc:
        print(f"Neo4j connection failed: {exc}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
