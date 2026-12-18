"""Tests for the reload of the ``cpb`` modules after a deploy that changes the code."""

from __future__ import annotations

import dataclasses
import os
import sys
from datetime import date
from pathlib import Path

import pytest

import cpb
from cpb import bonds, builder, ui


def test_code_signature_changes_when_a_module_changes(tmp_path: Path) -> None:
    module = tmp_path / "mod.py"
    module.write_text("x = 1\n")
    (tmp_path / "notes.txt").write_text("ignored")
    before = cpb.code_signature(tmp_path)
    assert "mod.py" in before and "notes.txt" not in before
    module.write_text("x = 22\n")
    os.utime(module, ns=(1, 1))
    assert cpb.code_signature(tmp_path) != before
    assert cpb.code_signature() == cpb.LOADED_CODE  # nothing changed during the tests


class _RerunError(Exception):
    pass


def test_reload_drops_the_package_and_reruns(monkeypatch: pytest.MonkeyPatch) -> None:
    cleared: list[str] = []
    monkeypatch.setattr(ui.st.cache_data, "clear", lambda: cleared.append("data"))
    monkeypatch.setattr(ui.st.cache_resource, "clear", lambda: cleared.append("resource"))

    def rerun() -> None:
        raise _RerunError

    monkeypatch.setattr(ui.st, "rerun", rerun)
    ui.reload_if_code_changed()  # same code: nothing happens
    assert not cleared and "cpb.bonds" in sys.modules

    saved = dict(sys.modules)
    monkeypatch.setattr(cpb, "LOADED_CODE", "code of the previous deploy")
    try:
        with pytest.raises(_RerunError):
            ui.reload_if_code_changed()
        assert not [n for n in sys.modules if n == "cpb" or n.startswith("cpb.")]
        assert cleared == ["data", "resource"]
    finally:  # the other tests keep using the modules already imported
        sys.modules.update(saved)


def test_bond_spec_of_a_previous_deploy_is_rebuilt() -> None:
    spec = bonds.BondSpec("IT", 0.03, date(2034, 3, 1), date(2019, 3, 1), 2, 0.0, "", "BTP")
    # same dataclass as before the deploy, but a different class object
    old_cls = dataclasses.make_dataclass(
        "BondSpec", [(f.name, f.type, f) for f in dataclasses.fields(bonds.BondSpec)], frozen=True
    )
    old = old_cls(**dataclasses.asdict(spec))
    assert not isinstance(old, bonds.BondSpec)
    row = {**builder.bond_to_row(spec, 0.2), builder.BOND_KEY: old}
    assert builder.is_bond_row(row)
    assert builder.rows_to_bonds([row]) == {spec.ticker: spec}
    assert builder.bond_spec("not a bond") is None
    assert builder.bond_spec(None) is None
