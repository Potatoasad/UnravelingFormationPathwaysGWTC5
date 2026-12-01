import marimo

app = marimo.App()


@app.cell
def _():
    import marimo as mo
    from pathlib import Path
    import marimo_argparse as argparse

    MODELS_DIR = Path(__file__).parent / "models"

    def existing_file(s):
        # absolute, like the file browser returns; checked here so a bad --model is
        # an argparse error rather than the file browser rejecting its value
        path = Path(s).resolve()
        if not path.is_file():
            raise argparse.ArgumentTypeError(f"{path} does not exist")
        return path

    parser = argparse.ArgumentParser(description="marimo-argparse demo")
    parser.add_argument(
        "--model", type=existing_file, default=MODELS_DIR / "a.py",
        widget=lambda v: mo.ui.file_browser(
            initial_path=v.parent, value=v,
            filetypes=[".py"], multiple=False, restrict_navigation=False,
        ),
        from_widget=lambda files: files[0].path if files else None,
    )
    parser.add_argument(
        "--numberofsamples", type=int, default=100,
        widget=lambda v: mo.ui.slider(10, 1000, step=10, value=v, show_value=True),
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        widget=lambda v: mo.ui.text(value=str(v)),
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        widget=lambda v: mo.ui.checkbox(value=v),
    )
    form = parser.ui()
    form
    return form, parser


@app.cell
def _(form, parser):
    args = parser.parse_args(ui=form)
    print(args)
    return


if __name__ == "__main__":
    app.run()
