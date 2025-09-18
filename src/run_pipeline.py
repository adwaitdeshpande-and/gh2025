"""CLI entry-point to run the CCTV analytics pipeline."""
from __future__ import annotations

import argparse
import logging
from typing import Any, Dict

import yaml

from cctv.pipeline import Pipeline


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CCTV analytics pipeline")
    parser.add_argument("--config", default="config.yaml", help="Path to configuration file")
    parser.add_argument(
        "--source",
        default=None,
        help="Override stream source (file path or RTSP). If omitted, process all configured streams.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    cfg = load_config(args.config)
    pipeline = Pipeline(cfg)
    try:
        if args.source:
            pipeline.run_stream(args.source)
        else:
            streams = cfg.get("streams", [])
            if not streams:
                raise SystemExit("No streams defined in configuration")
            for stream_cfg in streams:
                source = stream_cfg.get("source")
                if not source:
                    logging.warning("Skipping stream without source: %s", stream_cfg)
                    continue
                pipeline.run_stream(source)
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
