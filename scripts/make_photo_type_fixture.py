"""The tiny photo-type model for tests (tests/fixtures/photo_type/tiny/): random weights, seed 0, a few KB.

    python -m scripts.make_photo_type_fixture

CI never trains or downloads weights: tests load this. Its guesses are meaningless; the tests check loading,
the output shape and the routing rule, never accuracy.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path("tests/fixtures/photo_type/tiny")


def main() -> None:
    import torch

    from app.routing import photo_type as pt
    torch.manual_seed(0)
    net = pt.build_net("tiny")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), OUT / "weights.pt")
    (OUT / "meta.json").write_text(json.dumps({
        "kind": "torch", "arch": "tiny", "labels": list(pt.LABELS), "temperature": 1.0, "threshold": 0.5,
        "data_tag": "synthetic", "method": "test fixture (random weights)", "note": "tests only"}, indent=2) + "\n")
    print(f"{OUT}: {sum(p.numel() for p in net.parameters())} parameters, "
          f"{(OUT / 'weights.pt').stat().st_size} bytes")


if __name__ == "__main__":
    main()
