"""Exercise the real eight-card on-disk format, with a CPU stand-in for model inference."""
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[2]/"tests")]

from test_bc_flow import flow
from test_bc_parallel import _setup
from test_bc_native import _info
from bc_realign import acoustic, align_switch, parallel

from .test_studio import ready


def test_direct_alignment_matches_first_export_and_final(flow, tmp_path, monkeypatch):
    args, _, _, _ = _setup(flow, tmp_path, monkeypatch, closed=True)
    parallel.main(["first", *args])
    start = args.index("--asr-model")
    del args[start:start+2]

    class Model:
        def __init__(self, cfg, device):
            assert device == "cpu"

        def align_joint(self, batch):
            return [([(0, 1000), (1050, 1600), (1700, 4410)], _info()) for _ in batch]

    monkeypatch.setattr(acoustic, "Models", Model)
    align_switch.main(["first", *args])
    root = tmp_path/"bc_parallel_switch"
    assert not (root/"first_export").exists()
    with ready(root) as client:
        first = client.get("/api/first/item/2").json()
        assert len(first["current"]) == 3 and len(first["before"]) == 1
        assert first["current"][-1]["end"] == 4410
        assert first["overlap"] == 1
        assert client.get("/api/first/item/1").json()["status"] == "original"
        actions = client.get("/api/first/item/2/recast").json()["current"]["turns"]
        assert actions and actions[-1]["end"] == 4410
    align_switch.main(["first", *args, "--export"])
    align_switch.main(["finish", *args, "--abc", str(tmp_path/"abc")])
    with ready(root) as client:
        for name in ("first_export","final"):
            path = f"/api/{name}/item/2"
            view = client.get(path).json()
            assert view["current"] == first["current"]
            assert view["before"] == first["before"]
            # This fixture deliberately has no mixed WAV. The real clean WAV is still playable.
            assert view["primary"] == "clean"
            assert client.get(path+"/recast").json()["current"]["turns"] == actions
        assert client.get("/api/final/item/3").json()["grade"] == "A"
