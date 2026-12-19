import asyncio,tempfile
import pytest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,AsyncMock
from sqlalchemy.ext.asyncio import create_async_engine,async_sessionmaker
from zevo.db.models import Base,Run,Ticket
from zevo.engine.run import remeasurement as rm, measurement_storage as ms
from zevo.engine.run.inference_launch import prepare_launch,digest

@pytest.mark.asyncio
async def test_advancement_serializes_across_intermediate_commits():
 with tempfile.TemporaryDirectory(prefix='zevo-concurrency-') as d:
  root=Path(d); old=root/'original.yaml';new=root/'revised.yaml'
  old.write_text('max_new_tokens: 1024');new.write_text('max_new_tokens: 2048')
  engine=create_async_engine('sqlite+aiosqlite:///'+str(root/'test.db'))
  async with engine.begin() as c:await c.run_sync(Base.metadata.create_all)
  S=async_sessionmaker(engine,expire_on_commit=False)
  with patch.object(ms,'work_dir_root',return_value=str(root/'runs')),patch.object(rm,'_release_waiting_inference',AsyncMock()),patch.object(rm,'_evidence',AsyncMock(return_value={'math':{'fraction':0}})),patch.object(rm,'record_generation_report',lambda *a,**kw:None),patch.object(rm,'_enqueue',AsyncMock()),patch('zevo.engine.run.runner._latest_slurm_resource_request',AsyncMock(return_value=None)):
   async with S() as s:
    r=Run(id='run',status='running',metric='accuracy',lifecycle={'inference_reuse_artifacts':{'target':{'original':{str(old):digest(old)}}}})
    s.add(r)
    for tid,agent in [('p0','inference'),('p1','inference'),('e0','evaluation'),('e1','evaluation'),('target','inference')]:
     s.add(Ticket(id=tid,run_id='run',agent_id=agent,lane='optimization',status='succeeded',payload={},inputs={}))
    batch={'id':'revision','status':'running','lane':'optimization','base_model':'model','reuse_tickets':True,'budget_finalized':True,'trigger_id':'p0','configs':{'math':str(new)},'cohort':[
     {'source_id':'p0','inference_id':'p0','evaluation_id':'e0','inference_attempt':{'revision':'revision'},'evaluation_attempt':{'revision':'revision'}},
     {'source_id':'p1','inference_id':'p1','evaluation_id':'e1','inference_attempt':{'revision':'revision'},'evaluation_attempt':{'revision':'revision'}},
     {'source_id':'target','inference_id':'target'}]}
    rm._store(r,batch);await s.commit()
   a_paused=asyncio.Event();b_done=asyncio.Event();begins=[]
   begin=rm._begin_attempt
   async def traced_begin(*args,**kw):
    ticket=args[4];begins.append(ticket.status)
    await begin(*args,**kw)
   async def a():
    async with S() as s:
     commit=s.commit;count=0
     async def controlled_commit():
      nonlocal count
      await commit();count+=1
      if count==1:
       a_paused.set();await b_done.wait()
     s.commit=controlled_commit
     await rm.advance(s,'run',lane='optimization')
   async def b():
    await a_paused.wait()
    async with S() as s:
     await rm.advance(s,'run',lane='optimization')
     r=await s.get(Run,'run');assert not rm.active_attempt(r,'target')  # A owns advancement across its commit.
    b_done.set()
   with patch.object(rm,'_begin_attempt',traced_begin):await asyncio.wait_for(asyncio.gather(a(),b()), timeout=10)
   assert begins == ['succeeded']
   async with S() as s:
    r=await s.get(Run,'run')
    assert rm.active_attempt(r,'target')['revision'] == 'revision'
  await engine.dispose()



def test_stale_batch_cannot_erase_a_new_attempt(tmp_path, monkeypatch):
    from copy import deepcopy
    monkeypatch.setattr(ms, "work_dir_root", lambda: str(tmp_path / "runs"))
    run = SimpleNamespace(id="run", tenant_id="", lifecycle={})
    batch = {"id": "revision", "status": "running", "reuse_tickets": True,
             "cohort": [{"inference_id": "target"}]}
    rm._store(run, batch)
    stale = deepcopy(batch)
    batch["cohort"][0]["inference_attempt"] = {"revision": "revision"}
    rm._store(run, batch)
    with pytest.raises(rm.StaleMeasurementBatch):
        rm._store(run, stale)
    assert rm.active_attempt(run, "target")["revision"] == "revision"


@pytest.mark.asyncio
async def test_repeated_begin_does_not_reset_ticket_or_snapshot():
    attempt = {"revision": "revision", "previous_status": "succeeded"}
    item = {"inference_attempt": attempt}
    ticket = SimpleNamespace(status="waiting_external")
    await rm._begin_attempt(None, None, {"id": "revision"}, item, ticket, "inference")
    assert item["inference_attempt"] is attempt
    assert ticket.status == "waiting_external"


@pytest.mark.asyncio
async def test_launch_never_falls_back_when_bound_revision_disappears(tmp_path):
    from zevo.engine.run.wakeup import WakeupDeferred
    config = tmp_path / "config.yaml"
    config.write_text("max_new_tokens: 2048")
    run = SimpleNamespace(id="run", lifecycle={})
    ticket = SimpleNamespace(id="target", _measurement_revision="revision")
    inp = SimpleNamespace(configuration_mode="reuse", reusable_predict_script_path="",
                          inference_config_path=str(config), suite_members=[])
    with pytest.raises(WakeupDeferred, match="measurement_revision_changed"):
        await prepare_launch(SimpleNamespace(execute=AsyncMock()), run, ticket, inp)
    assert "inference_reuse_artifacts" not in run.lifecycle


@pytest.mark.asyncio
async def test_enqueue_binds_measurement_revision(monkeypatch):
    queue = AsyncMock()
    monkeypatch.setattr("zevo.engine.run.wakeup.queue_wakeup", queue)
    await rm._enqueue(None, SimpleNamespace(id="target", agent_id="inference"), revision="revision")
    assert queue.call_args.kwargs["payload"] == {"measurement_revision": "revision"}


@pytest.mark.asyncio
async def test_postgres_lock_uses_dedicated_async_connection_and_unlocks_on_error(monkeypatch):
    from contextlib import asynccontextmanager
    from sqlalchemy.ext.asyncio import AsyncEngine
    engine = create_async_engine('postgresql+asyncpg://unused:unused@localhost/unused')
    connection = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(scalar=lambda: True)),
                                 invalidate=AsyncMock())
    @asynccontextmanager
    async def connect(self):
        assert self is engine
        yield connection
    monkeypatch.setattr(AsyncEngine, 'connect', connect)
    session = SimpleNamespace(bind=engine, commit=AsyncMock())
    with pytest.raises(RuntimeError, match='interrupted'):
        async with rm._advancement_lock(session, 'run') as acquired:
            assert acquired
            await session.commit()
            assert connection.execute.await_count == 1
            raise RuntimeError('interrupted')
    assert 'pg_advisory_unlock' in str(connection.execute.call_args.args[0])
    connection.invalidate.assert_not_awaited()
    await engine.dispose()


@pytest.mark.asyncio
async def test_legacy_dedicated_replay_keeps_its_revision():
    run = SimpleNamespace(lifecycle={rm.KEY: [{
        'id': 'legacy', 'status': 'running', 'cohort': [{'inference_id': 'replay'}],
    }]})
    assert rm.active_revision(run, 'replay') == 'legacy'


@pytest.mark.asyncio
async def test_old_revision_wake_cannot_run_a_new_attempt():
    from zevo.engine.run.runner import run_ticket
    from zevo.engine.run.wakeup import WakeupDeferred
    engine = create_async_engine('sqlite+aiosqlite:///:memory:')
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    try:
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            run = Run(id='run', status='running', metric='accuracy', lifecycle={rm.KEY: [
                {'id': 'old', 'status': 'published', 'reuse_tickets': True, 'cohort': []},
                {'id': 'new', 'status': 'running', 'reuse_tickets': True, 'cohort': [
                    {'inference_id': 'target', 'inference_attempt': {'revision': 'new'}},
                ]},
            ]})
            ticket = Ticket(id='target', run_id='run', agent_id='inference', status='queued')
            session.add_all([run, ticket])
            await session.commit()
            result = await run_ticket(session, ticket_id='target',
                                      activation_payload={'measurement_revision': 'old'})
            assert result.status == 'queued'
            with pytest.raises(WakeupDeferred, match='measurement_revision_unavailable'):
                await run_ticket(session, ticket_id='target',
                                 activation_payload={'measurement_revision': 'missing'})
            assert ticket.status == 'queued'
    finally:
        await engine.dispose()
