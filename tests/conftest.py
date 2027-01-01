"""Pick MuJoCo's EGL backend before any test module imports ``mujoco``.

``maker_arm_lab.mj`` sets the same default, but a test module that imports ``mujoco`` first
gets GLFW, and on a host with no display a failed GLFW context aborts the process on the next
render probe. An explicit ``MUJOCO_GL`` (CI sets ``disable``) still wins.
"""

import os

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")


@pytest.fixture(autouse=True)
def _own_view_folder(tmp_path_factory, monkeypatch):
    """No test takes a camera's lock on this host or writes into a running viewer's folder."""
    from maker_arm_lab.real import view

    folder = tmp_path_factory.mktemp("view")
    monkeypatch.setattr(view, "LOCK_DIR", folder)
    monkeypatch.setattr(view, "VIEW_DIR", folder / "copies")
