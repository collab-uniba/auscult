"""The weights files the launch wrote are read as they are: the file name and the submodule names of the state_dict
go through the name table (kinds weights_file and state_key). Synthetic names only."""
import pytest

torch = pytest.importorskip("torch")

from ros2_anomaly.bench import bench_paths as PB  # noqa: E402

FILES = {"old_all.pt": "network_all.pt"}
KEYS = {"old_head": "head", "old_body": "body"}


class Net(torch.nn.Module):
    def __init__(self, a="head", b="body"):
        super().__init__()
        setattr(self, b, torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4)))
        setattr(self, a, torch.nn.Linear(4, 2))


@pytest.fixture
def table(monkeypatch):
    def public(kind, name, strict=False):
        return KEYS.get(name, name) if kind == PB.STATE_KEY_KIND else name

    def legacy(kind, name):
        inv = {v: k for k, v in FILES.items()} if kind == PB.WEIGHTS_FILE_KIND else {}
        return inv.get(name, name)
    monkeypatch.setattr(PB.names, "public", public)
    monkeypatch.setattr(PB.names, "legacy", legacy)


def test_a_launch_file_is_read_with_the_public_names(tmp_path, table):
    torch.manual_seed(0)
    old = Net("old_head", "old_body")
    torch.save(old.state_dict(), tmp_path / "old_all.pt")
    assert PB.weights_file(tmp_path, "network_all.pt") == tmp_path / "old_all.pt"
    state = PB.load_weights(tmp_path, "network_all.pt")
    assert list(state) == [k.replace("old_body", "body").replace("old_head", "head") for k in old.state_dict()]
    assert "body.1" in state._metadata
    new = Net()
    new.load_state_dict(state)
    x = torch.randn(5, 3)
    old.eval(), new.eval()
    assert torch.equal(old.old_head(old.old_body(x)), new.head(new.body(x)))
    assert (tmp_path / "old_all.pt").is_file() and not (tmp_path / "network_all.pt").exists()


def test_a_public_file_wins_and_a_missing_file_stops(tmp_path, table):
    torch.save(Net().state_dict(), tmp_path / "network_all.pt")
    torch.save(Net("old_head", "old_body").state_dict(), tmp_path / "old_all.pt")
    assert PB.weights_file(tmp_path, "network_all.pt") == tmp_path / "network_all.pt"
    with pytest.raises(FileNotFoundError):
        PB.load_weights(tmp_path, "network_0.pt")


def test_without_the_table_the_launch_names_do_not_load(tmp_path):
    torch.save(Net("old_head", "old_body").state_dict(), tmp_path / "network_all.pt")
    with pytest.raises(RuntimeError):
        Net().load_state_dict(PB.load_weights(tmp_path, "network_all.pt"))
