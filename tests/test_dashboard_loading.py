"""Dashboard reads stay bounded without losing results or visibility boundaries."""
from datetime import datetime, timezone

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from zevo.api.database import get_db
from zevo.api.routers.shared import runs, tickets
from zevo.db.models import Base, Run, Ticket


@pytest_asyncio.fixture
async def client(monkeypatch):
    engine = create_async_engine('sqlite+aiosqlite:///:memory:')
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as db:
        db.add(Run(
            id='large', metric='accuracy', task_name='test', status='success',
            started_at=datetime.now(timezone.utc), finished_at=datetime.now(timezone.utc),
            lifecycle={'token_budget_remeasurements': [{'status': 'published', 'cohort': [{'inference_id': 'infer-001'}],
                        'samples': 'x' * 2_000_000}], 'model_save_policy': {'destination': 'saved'}},
            holdout={'validation_source': 'supplied', 'huge_private_field': 'x' * 1_000_000},
        ))
        db.add(Run(id='active', metric='accuracy', task_name='test', status='running'))
        db.add_all([
            Ticket(id='infer-001', run_id='large', agent_id='inference', status='succeeded',
                   lane='optimization', input_format='typed', iteration=1),
            Ticket(id='private-eval', run_id='active', agent_id='evaluation', status='running',
                   lane='held_out_test', input_format='typed', iteration=1),
        ])
        await db.commit()
        db.expunge_all()
        app = FastAPI()
        app.include_router(runs.router)
        app.include_router(tickets.router)
        app.dependency_overrides[get_db] = lambda: db
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as http:
            yield http
    await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize('sort', ['started', 'cost', 'improvement'])
async def test_compact_list_retains_scores_order_and_pagination_without_journals(client, sort):
    full = await client.get('/runs', params={'sort': sort})
    compact = await client.get('/runs', params={'sort': sort, 'compact': 'true'})
    assert full.status_code == compact.status_code == 200
    assert compact.headers['X-Total-Count'] == full.headers['X-Total-Count']
    assert len(compact.content) < 20_000
    assert len(full.content) > 2_000_000
    for actual, original in zip(compact.json(), full.json()):
        assert actual['lifecycle'] == {key: value for key, value in original['lifecycle'].items()
                                       if key in runs._DASHBOARD_LIFECYCLE_KEYS}
        actual.pop('lifecycle'); original.pop('lifecycle')
        assert actual == original


@pytest.mark.asyncio
async def test_detail_never_hashes_input_files_and_preserves_remeasurement_label(client, monkeypatch):
    from zevo.engine.run import input_snapshots
    from zevo.engine.cost import budget
    def slow_check(*args):
        raise AssertionError('file hashing must not block run detail')
    monkeypatch.setattr(input_snapshots, 'detect_input_changes', slow_check)
    original = budget.snapshot_for_run
    calls = []
    async def snapshot(*args):
        calls.append(args[1])
        return await original(*args)
    monkeypatch.setattr(budget, 'snapshot_for_run', snapshot)
    response = await client.get('/runs/large?compact=true')
    assert response.status_code == 200, response.text
    data = response.json()
    assert len(response.content) < 20_000
    assert data['tickets'][0]['remeasurement'] is True
    assert data['input_changes'] == []
    assert calls == ['large']
    # Neither shrinking the response nor reading diagnostics grants private access.
    response = await client.get('/runs/active?compact=true')
    assert response.json()['tickets'] == []


@pytest.mark.asyncio
async def test_report_view_obeys_visibility_and_avoids_loading_execution_history(client, monkeypatch):
    from zevo.engine.run import remeasurement
    monkeypatch.setattr(remeasurement, 'generation_report_for_ticket',
                        lambda run, ticket, revision=None: {'benchmarks': {'math': {'examples': [{'beginning': 'sample'}]}}})
    response = await client.get('/tickets/infer-001?view=generation_report')
    assert response.status_code == 200, response.text
    assert response.json()['generation_report']['benchmarks']['math']['examples']
    assert response.json()['execution_events'] == []
    response = await client.get('/tickets/private-eval?view=generation_report')
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_transcript_cursor_pages_preserve_all_events_and_hide_private_lane():
    from starlette.requests import Request
    from fastapi import HTTPException
    from zevo.db.models import HeartbeatRun, TranscriptEvent
    from zevo.api.routers.ui.heartbeat_events import list_events
    engine = create_async_engine('sqlite+aiosqlite:///:memory:')
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as db:
        db.add(Run(id='r', status='running', metric='accuracy'))
        db.add(Ticket(id='t', run_id='r', agent_id='train', lane='optimization'))
        db.add(Ticket(id='private', run_id='r', agent_id='evaluation', lane='held_out_test'))
        db.add(HeartbeatRun(id='h', ticket_id='t', agent_id='train', driver='claude_cli', model='m'))
        db.add(HeartbeatRun(id='secret', ticket_id='private', agent_id='evaluation', driver='claude_cli', model='m'))
        db.add_all([TranscriptEvent(heartbeat_id='h', seq=i, type='text', payload={'text': str(i)})
                    for i in range(1, 1202)])
        await db.commit()
        request = Request({'type': 'http', 'headers': []})
        seq = 0; seen = []
        while True:
            page = await list_events('h', request, since_seq=seq, limit=500, db=db)
            assert len(page) <= 500
            seen.extend(event.seq for event in page)
            if not page:
                break
            seq = page[-1].seq
        assert seen == list(range(1, 1202))
        with pytest.raises(HTTPException) as error:
            await list_events('secret', request, since_seq=0, limit=500, db=db)
        assert error.value.status_code == 404
    await engine.dispose()


def test_text_preview_reads_only_displayed_characters():
    from io import StringIO
    from zevo.api.routers.shared.runs import _read_text_preview
    class BoundedStream(StringIO):
        def read(self, size=-1):
            assert size == 8000, 'preview must never read the entire file'
            return super().read(size)
    class LargeFile:
        def open(self, **kwargs):
            return BoundedStream('x' * 9000)
    assert _read_text_preview(LargeFile()) == 'x' * 8000

@pytest.mark.parametrize('lifecycle,expected', [
    ({}, False),
    ({'generation_reports': [{'ticket_id': 'infer', 'benchmarks': {}}]}, False),
    ({'generation_reports': [{'ticket_id': 'other', 'benchmarks': {'math': {}}}]}, False),
    ({'generation_reports': [{'ticket_id': 'infer', 'benchmarks': {'math': {'status': 'retained'}}}]}, False),
    ({'token_budget_remeasurements': [{'cohort': [{'inference_id': 'infer'}],
                                      'configs': {'math': '/not/read.yaml'}}]}, True),
])
def test_generation_report_availability_needs_real_members(lifecycle, expected, monkeypatch):
    from zevo.engine.run import remeasurement
    def no_config_reads(*args):
        raise AssertionError('availability must not read configs')
    monkeypatch.setattr(remeasurement, 'load_inference_config', no_config_reads)
    assert remeasurement.has_generation_report(Run(lifecycle=lifecycle), Ticket(id='infer')) is expected


@pytest.mark.asyncio
async def test_ticket_availability_without_loading_report(client, monkeypatch):
    from zevo.engine.run import remeasurement
    def no_report(*args):
        raise AssertionError('compact detail must not load diagnostic samples')
    monkeypatch.setattr(remeasurement, 'generation_report_for_ticket', no_report)
    response = await client.get('/tickets/infer-001?include_generation_report=false')
    assert response.status_code == 200, response.text
    assert response.json()['has_generation_report'] is False
    assert response.json()['generation_report'] == {}


def test_generation_report_revision_never_leaks_newer_samples(monkeypatch):
    from zevo.engine.run import remeasurement as rm
    def absent_config(*args):
        raise OSError('archived config unavailable')
    monkeypatch.setattr(rm, 'load_inference_config', absent_config)
    def batch(revision, sample):
        return {'id': revision, 'status': 'published', 'configs': {'math': '/archived'},
                'cohort': [{'source_id': 'infer', 'inference_id': 'infer',
                            'measurement_evidence': {'math': {'examples': [sample]}}}]}
    run = Run(lifecycle={rm.KEY: [batch('first', 'old sample'), batch('second', 'new sample')]})
    ticket = Ticket(id='infer', lane='optimization')
    first = rm.generation_report_for_ticket(run, ticket, revision='first')
    second = rm.generation_report_for_ticket(run, ticket, revision='second')
    assert first['benchmarks']['math']['examples'] == ['old sample']
    assert second['benchmarks']['math']['examples'] == ['new sample']
    assert rm.generation_report_for_ticket(run, ticket, revision='missing') == {}
    assert rm.generation_report_for_ticket(run, ticket, revision='') == {}


def test_postgres_detail_projects_remeasurement_identity_not_samples():
    from sqlalchemy import select
    from sqlalchemy.dialects import postgresql
    from zevo.api.run_projection import detail_columns
    sql = str(select(*detail_columns('postgresql')).compile(dialect=postgresql.dialect(),
                                                          compile_kwargs={'literal_binds': True}))
    assert 'jsonb_array_elements' in sql
    assert 'inference_attempt' in sql and 'evaluation_attempt' in sql
    assert 'active_members' in sql and 'reuse_tickets' in sql
    assert 'generation_reports' not in sql
    assert 'measurement_evidence' not in sql
    assert 'input_snapshot' not in sql
    assert all(getattr(col, 'name', '') != 'lifecycle' for col in detail_columns('postgresql'))


@pytest.mark.asyncio
async def test_compact_detail_keeps_every_display_field(client):
    full = (await client.get('/runs/large')).json()
    compact = (await client.get('/runs/large?compact=true')).json()
    # Only the intentionally excluded lifecycle branches may differ.
    full['lifecycle'] = runs._dashboard_lifecycle(full['lifecycle'])
    assert compact == full


def test_log_tail_seeks_without_reading_entire_file(tmp_path, monkeypatch):
    from zevo.api.routers.ui.heartbeats import _read_stdout
    from pathlib import Path
    log = tmp_path / 'large.log'
    log.write_text('old line\n' * 200_000 + 'first tail\n最后一行\n')
    def full_read_forbidden(*args, **kwargs):
        raise AssertionError('tail must not use read_text')
    monkeypatch.setattr(Path, 'read_text', full_read_forbidden)
    assert _read_stdout(log, 2) == 'first tail\n最后一行'
    assert _read_stdout(tmp_path / 'missing', 2) == ''


def test_heartbeat_list_can_skip_filesystem_stats(monkeypatch):
    from zevo.api.routers.ui.heartbeats import _dto
    from zevo.db import HeartbeatRun
    from pathlib import Path
    def no_stat(*args, **kwargs):
        raise AssertionError('timeline must not stat every log')
    row = HeartbeatRun(id='h', ticket_id='t', agent_id='train', driver='test', model='m',
                       stdout_path='/shared/log', exit_code=0, started_at=datetime.now(timezone.utc))
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'stat', no_stat)
        result = _dto(row, include_stdout_size=False)
    assert result.id == 'h'


@pytest.mark.asyncio
async def test_timeline_ticket_retains_progress_and_omits_full_detail_collections(client):
    full = (await client.get('/tickets/infer-001?include_generation_report=false')).json()
    lean = (await client.get('/tickets/infer-001?view=timeline')).json()
    for key in ('messages', 'notices', 'results', 'work_products', 'resolved_configs'):
        full[key] = {} if key == 'resolved_configs' else []
    assert lean == full
    assert (await client.get('/tickets/private-eval?view=timeline')).status_code == 404


def test_postgres_timeline_projection_excludes_samples_and_large_run_columns():
    from sqlalchemy import select
    from sqlalchemy.dialects import postgresql
    from zevo.api.ticket_projection import timeline_columns
    for agent in ('train', 'inference', 'evaluation', 'orchestrator'):
        sql = str(select(*timeline_columns('postgresql', agent)).compile(
            dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True}))
        assert 'input_snapshot' not in sql and 'runs.history' not in sql
        assert 'measurement_evidence' not in sql and 'examples' not in sql
        assert 'evaluation_script' not in sql

@pytest.mark.asyncio
async def test_legacy_report_recovers_only_revision_bound_statistics(monkeypatch):
    from copy import deepcopy
    from zevo.db.models import WorkProduct
    from zevo.engine.run import remeasurement as rm
    monkeypatch.setattr(rm, 'load_inference_config', lambda _: (_ for _ in ()).throw(OSError()))
    engine = create_async_engine('sqlite+aiosqlite:///:memory:')
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as db:
        def batch(revision):
            return {'id': revision, 'status': 'published', 'configs': {'math': '/archived'},
                    'cohort': [{'source_id': 'infer', 'inference_id': 'infer', 'evaluation_id': 'eval',
                                'evaluation_predictions': {'math': f'pred-{revision}'},
                                'originals': {'math': {'evidence': {'fraction': .4}}}}]}
        run = Run(id='legacy', metric='accuracy', task_name='test',
                  lifecycle={rm.KEY: [batch('first'), batch('second')]})
        ticket = Ticket(id='infer', run_id='legacy', agent_id='inference', lane='optimization')
        evaluation = Ticket(id='eval', run_id='legacy', agent_id='evaluation', lane='optimization')
        db.add_all([run, ticket, evaluation])
        for revision, fraction in [('first', .2), ('second', 0)]:
            path = f'/run/measurement-attempts/{revision}/suite/000'
            db.add_all([
                WorkProduct(id=f'pred-{revision}', ticket_id='infer', role='predictions', path=path+'/predictions.csv'),
                WorkProduct(ticket_id='infer', role='generation_diagnostics', path=path+'/generation_diagnostics.json',
                            meta={'suite_member_name': 'math', 'truncation_analysis': {
                                'fraction': fraction, 'max_new_tokens': 1024,
                                'repetition': {'repetitive_fraction_of_truncated': 0}}}),
            ])
        # A newer unscoped product must not bleed into either revision.
        db.add(WorkProduct(ticket_id='infer', role='generation_diagnostics', path='/run/suite/000/diagnostics.json',
                           meta={'suite_member_name': 'math', 'truncation_analysis': {'fraction': .99}}))
        await db.commit()
        original = deepcopy(run.lifecycle)
        for revision, fraction in [('first', .2), ('second', 0)]:
            for t in [ticket, evaluation]:
                report = await rm.load_generation_report(db, run, t, revision)
                member = report['benchmarks']['math']
                assert member['current']['fraction'] == fraction
                assert member['current']['repetition']['repetitive_fraction_of_truncated'] == 0
                assert member['previous']['fraction'] == .4
        assert run.lifecycle == original
        assert not db.dirty
        assert await rm.load_generation_report(db, run, ticket, 'missing') == {}
        # A mismatched bound prediction must not be recovered by time or member alone.
        run.lifecycle[rm.KEY][0]['cohort'][0]['evaluation_predictions']['math'] = 'pred-second'
        report = await rm.load_generation_report(db, run, ticket, 'first')
        assert report['benchmarks']['math']['current'] == {}
        # Conflicting metadata for the same revision must not silently win.
        db.add(WorkProduct(ticket_id='infer', role='generation_diagnostics',
                           path='/run/measurement-attempts/second/suite/000/other.json',
                           meta={'suite_member_name': 'math', 'truncation_analysis': {'fraction': .9}}))
        await db.flush()
        report = await rm.load_generation_report(db, run, ticket, 'second')
        assert report['benchmarks']['math']['current'] == {}
        # Modern saved evidence always wins over the legacy artifacts.
        run.lifecycle[rm.KEY][1]['cohort'][0]['measurement_evidence'] = {'math': {'fraction': .1}}
        report = await rm.load_generation_report(db, run, ticket, 'second')
        assert report['benchmarks']['math']['current']['fraction'] == .1
    await engine.dispose()


def test_full_example_recovers_original_text_and_rejects_changed_artifact(tmp_path, monkeypatch):
    import csv
    import hashlib
    from types import SimpleNamespace
    from zevo.engine.run import remeasurement as rm
    text = 'Beginning\n' + 'A complete middle paragraph.\n' * 100 + 'The real end.'
    path = tmp_path / 'predictions.csv'
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['complete_prediction'])
        writer.writeheader(); writer.writerow({'complete_prediction': text})
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    products = [
        SimpleNamespace(role='predictions', path=str(path), meta={}),
        SimpleNamespace(role='generation_diagnostics', path=str(tmp_path/'diagnostics.json'),
                        meta={'truncation_analysis': {'predictions_sha256': digest}}),
        SimpleNamespace(role='inference_config', path=str(tmp_path/'config.json'), meta={}),
    ]
    monkeypatch.setattr(rm, 'load_inference_config', lambda _: SimpleNamespace(implementation_config={}))
    evidence = {'predictions_sha256': digest, 'examples': [{'row_index': 0, 'beginning': 'Beginning', 'ending': 'end'}]}
    rm._complete_saved_example(evidence, products)
    assert evidence['examples'] == [{'row_index': 0, 'text': text}]
    path.write_text('different predictions')
    missing = {'predictions_sha256': digest, 'examples': []}
    rm._complete_saved_example(missing, products)
    assert missing['examples'] == []
