"""The web app must start and render every demo dataset without an error."""

import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import ROOT


@pytest.mark.parametrize("index", [0, 1, 2])
def test_demo_datasets_render(index):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    box = app.sidebar.selectbox[0]
    if index:
        box.set_value(box.options[index]).run()
    assert not app.exception
    assert not app.error
    assert app.metric[0].value != "0"
