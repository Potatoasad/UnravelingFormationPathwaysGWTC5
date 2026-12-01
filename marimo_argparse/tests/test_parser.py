from pathlib import Path

import marimo as mo
import pytest

import marimo_argparse


def make_parser(tmp_path):
    (tmp_path / "a.py").touch()
    (tmp_path / "b.py").touch()
    parser = marimo_argparse.ArgumentParser()
    parser.add_argument(
        "--model", type=Path, default=tmp_path / "a.py",
        widget=lambda v: mo.ui.file_browser(initial_path=tmp_path, value=v, multiple=False),
        from_widget=lambda files: files[0].path if files else None,
    )
    parser.add_argument("--n", type=int, default=100,
                        widget=lambda v: mo.ui.slider(10, 1000, step=10, value=v))
    parser.add_argument("--seed", type=int, default=0,
                        widget=lambda v: mo.ui.text(value=str(v)))
    parser.add_argument("-v", "--verbose", action="store_true",
                        widget=lambda v: mo.ui.checkbox(value=v))
    parser.add_argument("--cli-only", default="x")
    return parser


@pytest.fixture
def in_notebook(monkeypatch):
    monkeypatch.setattr(mo, "running_in_notebook", lambda: True)


def test_script_mode_is_plain_argparse(tmp_path):
    parser = make_parser(tmp_path)
    args = parser.parse_args(["--n", "90", "--seed", "10", "-v"])
    assert vars(args) == {"model": tmp_path / "a.py", "n": 90, "seed": 10,
                          "verbose": True, "cli_only": "x"}


def test_ui_is_none_outside_notebook(tmp_path):
    assert make_parser(tmp_path).ui() is None


def test_bad_widget_fails_in_script_mode(tmp_path):
    with pytest.raises(ValueError, match="widget for 'n'"):
        make_parser(tmp_path).parse_args(["--n", "5000"])


def test_notebook_matches_cli(tmp_path, in_notebook):
    parser = make_parser(tmp_path)
    argv = ["--model", str(tmp_path / "b.py"), "--n", "90", "--seed", "10", "-v"]
    form = parser.ui(argv, submit=False)
    assert parser.parse_args(argv, ui=form) == parser.parse_args(argv)


def test_notebook_defaults_match_cli(tmp_path, in_notebook):
    parser = make_parser(tmp_path)
    form = parser.ui([], submit=False)
    assert parser.parse_args([], ui=form) == parser.parse_args([])
