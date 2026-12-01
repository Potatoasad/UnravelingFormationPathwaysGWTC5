"""argparse.ArgumentParser that can also show its arguments as marimo widgets.

    parser.add_argument("--seed", type=int, default=0,
                        widget=lambda v: mo.ui.number(value=v, step=1))

`widget` is any callable `value -> mo.ui element`. It gets the argument's
current value (CLI value if given, otherwise `default`) and must pass it on,
usually as `value=v`; otherwise the CLI value is ignored in the notebook.
Arguments without a widget are CLI-only.

`from_widget` optionally converts the widget's value back, for widgets whose
value isn't the argument itself (e.g. `mo.ui.file_browser` returns FileInfos).
String widget values then go through the argument's `type`, as on the CLI.
"""
from __future__ import annotations

import argparse
from argparse import *  # noqa: F403 -- drop-in for `import argparse`

import marimo as mo

__all__ = argparse.__all__


class ArgumentParser(argparse.ArgumentParser):
    def add_argument(self, *args, widget=None, from_widget=None, **kwargs):
        action = super().add_argument(*args, **kwargs)
        action.widget = widget
        action.from_widget = from_widget
        return action

    def _widget_actions(self):
        return [a for a in self._actions if getattr(a, "widget", None) is not None]

    def _build_widgets(self, namespace):
        # marimo forbids reading .value in the creating cell, so a bad widget can
        # only surface here as a constructor error (invalid option, out of range, ...)
        widgets = {}
        for action in self._widget_actions():
            try:
                widgets[action.dest] = action.widget(getattr(namespace, action.dest))
            except (TypeError, ValueError) as error:
                raise type(error)(f"widget for {action.dest!r}: {error}") from None
        return widgets

    def ui(self, args=None, submit=True):
        """A form of widgets initialised from the CLI (or defaults); None outside marimo."""
        if not mo.running_in_notebook():
            return None
        namespace, _ = self.parse_known_args(args)
        widgets = mo.ui.dictionary(self._build_widgets(namespace))
        return widgets.form(submit_button_label="Run") if submit else widgets

    def parse_args(self, args=None, namespace=None, *, ui=None):
        """Parse the CLI as usual, then overwrite with widget values when in marimo."""
        if ui is None:
            namespace = super().parse_args(args, namespace)
            self._build_widgets(namespace)  # catch bad widgets in script runs too
            return namespace
        namespace, _ = self.parse_known_args(args, namespace)
        values = ui.value
        mo.stop(values is None, mo.md("Set the arguments above and press **Run**."))
        for action in self._widget_actions():
            value = values[action.dest]
            if action.from_widget is not None:
                value = action.from_widget(value)
            if isinstance(value, str) and callable(action.type):
                value = action.type(value)  # same conversion the CLI path applies
            setattr(namespace, action.dest, value)
        return namespace
