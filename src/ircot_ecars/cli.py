"""Shared command-line helpers for the scripts in ``scripts/``."""

from __future__ import annotations

import argparse
import sys

from ircot_ecars.utils.config import Config, ConfigError, load_config


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config (may use 'extends').")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="Override a config value, e.g. --set ircot.k=4 (repeatable).")
    return parser


def run_parser(description: str) -> argparse.ArgumentParser:
    parser = base_parser(description)
    parser.add_argument("--split", choices=["tune", "test"], default="tune",
                        help="Question split. Tune on 'tune'; touch 'test' only for final numbers.")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N questions of the split.")
    return parser


def load_or_exit(args: argparse.Namespace) -> Config:
    try:
        return load_config(args.config, args.overrides)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
