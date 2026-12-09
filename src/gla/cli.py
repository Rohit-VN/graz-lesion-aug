"""gla CLI:  python -m gla.cli <group> <step> [--fold f] [--limit N] [--force] [--dry-run]"""
from __future__ import annotations

from typing import Optional

import typer

from gla.utils.config import load_config

app = typer.Typer(add_completion=False, no_args_is_help=True)
data_app = typer.Typer(no_args_is_help=True)
app.add_typer(data_app, name="data")


@data_app.command("all")
def data_all(limit: Optional[int] = None, skip_if_done: bool = typer.Option(True, "--skip-if-done/--no-skip")):
    """download -> unzip -> inspect -> parse -> convert (idempotent)."""
    from gla.data.pipeline import data_all as run
    run(load_config(), limit)


@data_app.command("parse")
def data_parse(limit: Optional[int] = None):
    from gla.data.pipeline import parse_and_convert
    parse_and_convert(load_config(), limit)


@app.command("info")
def info():
    from omegaconf import OmegaConf
    print(OmegaConf.to_yaml(load_config()))


if __name__ == "__main__":
    app()
