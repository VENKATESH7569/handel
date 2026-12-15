import pytest

from handel.bots import BOTS
from handel.cli import main


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--bots", "heuristic,nosuchbot"], "unknown bot 'nosuchbot'"),
        (["--bots", "heuristic"], "between 2 and 6 seats"),
        (["--bots", ",".join(["random"] * 7)], "between 2 and 6 seats"),
        (["--games", "0"], "at least 1"),
        (["--games", "-1"], "at least 1"),
    ],
)
def test_invalid_arguments_stop_before_simulation(args, message, capsys, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid arguments reached simulation")

    monkeypatch.setattr("handel.cli.simulate_many", unexpected)
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert message in err
    assert "Traceback" not in err
    if "nosuchbot" in message:
        assert ", ".join(sorted(BOTS)) in err
