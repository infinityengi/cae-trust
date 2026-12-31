import pytest


def test_version_flag_prints_version(capsys):
    from caetrust import __version__
    from caetrust.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"caetrust {__version__}"


def test_no_args_prints_help_and_succeeds(capsys):
    from caetrust.cli import main

    assert main([]) == 0
    assert "usage: caetrust" in capsys.readouterr().out
