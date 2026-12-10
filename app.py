"""Run with: uv run --extra ui streamlit run app.py --server.address 127.0.0.1"""
import streamlit as st
from atlasdesk.ui_client import LocalAPI, UIError

st.set_page_config(page_title='AtlasDesk | Support', page_icon='💬', layout='centered')
st.title('AtlasDesk')
st.caption('Local customer support demo · Fictional accounts and orders')
state = st.session_state
if 'atlas_login' not in state:
    with st.form('connect', clear_on_submit=True):
        token = st.text_input('Demo access token', type='password', max_chars=128)
        submitted = st.form_submit_button('Connect')
    st.caption('Copy your demo token from the local API terminal. Do not share it.')
    if submitted:
        try:
            api = LocalAPI(token)
            session_id = api.start()
            state.atlas_login = {'token': token, 'session_id': session_id}
            state.atlas_turns = []
            try:
                state.atlas_tickets = api.tickets()
            except UIError:
                # A failed list request must not be presented as an empty list.
                state.atlas_tickets = None
            st.rerun()
        except UIError as exc:
            st.error(str(exc))
    st.stop()

api = LocalAPI(state.atlas_login['token'])
with st.sidebar:
    st.header('Session')
    st.caption('Connected to local support API')
    if st.button('Sign out'):
        try:
            api.close(state.atlas_login['session_id'])
        except UIError:
            # Always discard local credentials; server idle TTL is fallback.
            pass
        for key in list(state):
            del state[key]
        st.rerun()
    if st.button('Refresh support tickets'):
        try:
            state.atlas_tickets = api.tickets()
        except UIError as exc:
            state.atlas_tickets = None
            st.error(str(exc))
    st.subheader('Support tickets')
    if state.atlas_tickets is None:
        st.warning('Support tickets could not be loaded. Refresh to retry.')
    elif not state.atlas_tickets:
        st.caption('No confirmed support tickets.')
    for ticket in state.atlas_tickets or []:
        st.text(f"{ticket['ticket_id']} · {ticket['status']}")
        st.text(ticket['question'])

prompt = st.chat_input('Ask about your order or company policies', max_chars=1000)
if prompt and prompt.strip():
    try:
        with st.spinner('Checking evidence and preparing an answer…'):
            result = api.ask(state.atlas_login['session_id'], prompt)
        state.atlas_turns = (state.atlas_turns + [{'question': prompt, 'result': result, 'sources': {}}])[-6:]
    except UIError as exc:
        st.error(str(exc))

for i, turn in enumerate(state.atlas_turns):
    result = turn['result']
    with st.chat_message('user'):
        st.text(turn['question'])
    with st.chat_message('assistant'):
        st.text(result['text'])
        st.caption(f"{result['route']} · {result['status']}")
        # Untrusted evidence and answers are rendered as plain text, never HTML/Markdown.
        seen = set()
        for claim in (result.get('answer') or {}).get('claims', []):
            for citation in claim['citations']:
                ident = citation['chunk_id']
                if ident in seen:
                    continue
                seen.add(ident)
                with st.expander(f"Source: {citation['document_id']} · v{citation['version']} · source unit {citation['page_number']}"):
                    # No source fetch until explicitly requested, using current credentials.
                    if st.button('View authorized source', key=f'source_{i}_{ident}'):
                        try:
                            turn['sources'][ident] = api.source(ident)
                        except UIError as exc:
                            turn['sources'].pop(ident, None)
                            st.error(str(exc))
                    if ident in turn['sources']:
                        source = turn['sources'][ident]
                        st.text(f"{source['filename']} · version {source['version']} · {'page' if source['filename'].lower().endswith('.pdf') else 'text unit'} {source['page_number']}")
                        st.caption('Snapshot from your last authorized view; refresh to check current availability.')
                        st.text(source['text'])
        draft = result.get('handoff')
        if draft and 'ticket' not in turn and 'declined' not in turn:
            st.caption('Proposed support ticket')
            st.text(draft['question'])
            left, right = st.columns(2)
            if left.button('Confirm ticket', key='confirm_'+draft['confirmation_id']):
                try:
                    turn['ticket'] = api.confirm(draft['confirmation_id'])
                    # Confirmation already succeeded even if the separate list refresh fails.
                    try:
                        state.atlas_tickets = api.tickets()
                    except UIError:
                        state.atlas_tickets = None
                    st.rerun()
                except UIError as exc:
                    st.error(str(exc))
            if right.button('Not now', key='decline_'+draft['confirmation_id']):
                turn['declined'] = True
                st.rerun()
        if 'ticket' in turn:
            st.success('Support ticket created.')
            st.text(turn['ticket']['ticket_id'])
        elif 'declined' in turn:
            st.caption('Ticket not confirmed from this conversation.')
