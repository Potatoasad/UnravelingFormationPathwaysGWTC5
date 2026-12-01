# marimo-argparse

An `argparse.ArgumentParser` whose arguments can also be set with marimo widgets.
The same notebook gives the same arguments however it is run:

```bash
python demo.py --numberofsamples 90 --seed 10          # plain script
marimo edit demo.py -- --numberofsamples 90 --seed 10  # widgets pre-filled from the CLI
marimo edit demo.py                                    # widgets start at the defaults
```

## Usage

Everything is standard argparse, plus a `widget=` callable that builds the
marimo element from the argument's current value (CLI value, else `default`):

```python
# cell 1
import marimo_argparse as argparse

parser = argparse.ArgumentParser()
parser.add_argument("--numberofsamples", type=int, default=100,
                    widget=lambda v: mo.ui.slider(10, 1000, step=10, value=v))
parser.add_argument("--seed", type=int, default=0,
                    widget=lambda v: mo.ui.text(value=str(v)))
form = parser.ui()   # None outside a notebook
form
```

```python
# cell 2
args = parser.parse_args(ui=form)   # argparse.Namespace
```

Two cells are needed because marimo doesn't allow a cell to read the value of
a widget it creates. In a notebook, `parse_args` stops the cell until the form is
submitted.

- Pass the value on (usually `value=v`), or the CLI value is ignored in the notebook.
- String widget values go through the argument's `type`, as on the CLI.
- If a widget's value isn't the argument itself, convert it with `from_widget=`.
  For example, for a file picker:
  ```python
  parser.add_argument("--model", type=Path, default="models/a.py",
      widget=lambda v: mo.ui.file_browser(value=v, multiple=False),
      from_widget=lambda files: files[0].path if files else None)
  ```
- Widgets are built in every run mode, so a CLI value a widget can't show (for
  example, out of a slider's range) fails as a plain script too.

See [examples/demo.py](examples/demo.py).
