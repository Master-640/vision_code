"""Demonstrate the reliability-aware path with public example photos.

This is an interface smoke test, not a population benchmark. Quantitative
evidence comes from src/scripts/study_reliability.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from face_demo.config import DB_PATH, IMAGES_DIR  # noqa: E402
from face_demo.engine import GlassIDEngine  # noqa: E402
from face_demo.image_io import imread  # noqa: E402


def load(name: str):
    image = imread(IMAGES_DIR / name)
    if image is None:
        raise FileNotFoundError(IMAGES_DIR / name)
    return image


def main() -> None:
    engine = GlassIDEngine(DB_PATH)
    try:
        for image_name, person in (
            ("obama.jpg", "Barack Obama"),
            ("biden.jpg", "Joe Biden"),
            ("lin-manuel-miranda.png", "Lin-Manuel Miranda"),
        ):
            print(f"[enroll] {person:20s} <- {image_name}: {engine.enroll_image(person, load(image_name))}")

        print("\n[single-frame: reliability gate]")
        for image_name in ("obama2.jpg", "obama-240p.jpg", "alex-lacamoire.png"):
            observations = engine.observe(load(image_name))
            decision = engine.identify(observations, max_frames=1)
            print(f"{image_name:22s} -> {decision}")

        print("\n[two-frame track: defer only if first frame is uncertain]")
        tracks = {
            "Barack Obama": ("obama2.jpg", "obama-480p.jpg"),
            "Alex Lacamoire (unregistered)": ("alex-lacamoire.png", "alex-lacamoire.png"),
        }
        for label, names in tracks.items():
            observations = []
            for name in names:
                found = engine.observe(load(name))
                if not found:
                    raise RuntimeError(f"no face in {name}")
                observations.append(found[0])
            decision = engine.identify(observations, max_frames=2)
            print(f"{label:32s} -> {decision}")
        print(f"\n[store] {len(engine.registry)} identities, "
              f"{engine.registry.count_samples()} observations, "
              f"one prototype per identity -> {DB_PATH.name}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
