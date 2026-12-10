"""Exercise the real app's login branch with a minimal Streamlit test double.
No browser or Streamlit dependency is required for offline CI.
"""
from contextlib import nullcontext
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from atlasdesk import ui_client


class Rerun(Exception):
    pass


@pytest.mark.parametrize('tickets', [[{'ticket_id': 'T-existing', 'status': 'open', 'question': 'Help'}], [], None])
def test_login_loads_saved_tickets(monkeypatch, tickets):
    st = SimpleNamespace(
        set_page_config=Mock(), title=Mock(), caption=Mock(),
        form=lambda *a, **kw: nullcontext(), text_input=lambda *a, **kw: 'fictional-token',
        form_submit_button=lambda *a, **kw: True,
        rerun=Mock(side_effect=Rerun), stop=Mock(), error=Mock(),
    )
    # The login branch uses both mapping membership and attribute access.
    class State(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__
    st.session_state = State()
    api = Mock()
    api.start.return_value = 's' * 32
    if tickets is None:
        api.tickets.side_effect = ui_client.UIError('list unavailable')
    else:
        api.tickets.return_value = tickets
    factory = Mock(return_value=api)
    monkeypatch.setitem(sys.modules, 'streamlit', st)
    monkeypatch.setattr(ui_client, 'LocalAPI', factory)
    with pytest.raises(Rerun):
        runpy.run_path(str(Path(__file__).resolve().parents[1] / 'app.py'))
    factory.assert_called_once_with('fictional-token')
    assert [call[0] for call in api.method_calls] == ['start', 'tickets']
    assert st.session_state.atlas_login['session_id'] == 's' * 32
    assert st.session_state.atlas_turns == []
    assert st.session_state.atlas_tickets == tickets
