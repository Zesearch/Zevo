import json
from datetime import datetime, timezone, timedelta
import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from zevo.db import Base, Run, Ticket, WorkProduct
from zevo.api.iteration_artifacts import iteration_artifact_summaries


@pytest.mark.asyncio
async def test_database_only_summary_preserves_current_evidence_and_lane_visibility(monkeypatch):
    from zevo.api import artifacts
    def no_stat(*args):
        pytest.fail('summary must never inspect files')
    monkeypatch.setattr(artifacts, 'artifact_stat', no_stat)
    engine = create_async_engine('sqlite+aiosqlite:///:memory:')
    async with engine.begin() as c:
        await c.run_sync(Base.metadata.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as db:
        db.add_all([Run(id='r',metric='accuracy'), Run(id='other',metric='accuracy')])
        for name, lane, payload, run in [('infer','optimization',{},'r'),('held','held_out_test',{},'r'),
                ('mid','optimization',{'mid_training_checkpoint':{'ticket_id':'train'}},'r'),
                ('foreign','optimization',{},'other'),('data','optimization',{},'r'),('train','optimization',{},'r')]:
            db.add(Ticket(id=name,run_id=run,agent_id='inference',lane=lane,payload=payload))
        now=datetime.now(timezone.utc)
        specs=[('old','infer','predictions',{'suite_member_name':'math','n_rows':20}),
               ('new','infer','predictions',{'suite_member_name':'math','n_rows':30}),
               ('trial','infer','predictions',{'suite_member_name':'math','diagnostic_only':True}),
               ('test','held','predictions',{'suite_member_name':'test','n_rows':40}),
               ('mid','mid','predictions',{}),('foreign','foreign','predictions',{}),
               ('data','data','training_dataset',{'training_rows':50,'data_recipe':{'dataset_name':'org/data'}}),
               ('final','train','checkpoint',{'checkpoint_kind':'final'}),
               ('intermediate','train','checkpoint',{'checkpoint_kind':'intermediate'}),
               ('script','train','script',{})]
        for index,(id,ticket,role,meta) in enumerate(specs):
            db.add(WorkProduct(id=id,ticket_id=ticket,role=role,path='/unreadable/'+id,
                created_at=now+timedelta(seconds=index),meta={**meta,'audit_steps':['x'*100000]}))
        await db.commit()
        public=await iteration_artifact_summaries(db,'r',include_heldout=False)
        assert {p['id'] for p in public}=={'new','data','final','intermediate'}
        private=await iteration_artifact_summaries(db,'r',include_heldout=True)
        assert {p['id'] for p in private}=={'new','test','data','final','intermediate'}
        assert next(p for p in private if p['id']=='data')['meta']['dataset_name']=='org/data'
        assert all(p['availability']=='unchecked' and p['exists'] is None for p in private)
        assert len(json.dumps(private))<5000
    await engine.dispose()
