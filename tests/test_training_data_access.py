import hashlib
import json
import shlex
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from zevo.db import Base, Run, Ticket, WorkProduct
from zevo.contracts.infrastructure import InfrastructureDeviceInfo
from zevo.engine import training_data_access as access
from tests.test_cloud_device_remote_data_plane import _cloud


@pytest_asyncio.fixture
async def setup(tmp_path):
    engine = create_async_engine('sqlite+aiosqlite:///:memory:')
    async with engine.begin() as c:
        await c.run_sync(Base.metadata.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as db:
        run = Run(id='r', status='running', metric='accuracy', mode='full_pipeline')
        data = Ticket(id='data', run_id='r', agent_id='data', status='succeeded', iteration=1,
                      inputs={'device_info': {'source_ticket_id': 'infra-old'}})
        infra = Ticket(id='infra-new', run_id='r', agent_id='infrastructure', status='succeeded', payload={'purpose':'train'})
        baseline = Ticket(id='baseline', run_id='r', agent_id='inference', status='succeeded', iteration=0,
                          payload={'base_model':'test/model', 'model_source':'base_model'})
        path = tmp_path / "data with 'quote'.jsonl"
        path.write_text('{"prompt":"question","answer":"answer"}\n')
        receipt = dict(data_signature='a'*64, dataset_path=str(path), dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       profile_path='/profile.json', n_rows_before_decontamination=1, n_rows=1,
                       decontamination_removed_rows=0, record_fields=['prompt','answer'])
        rp = tmp_path / 'receipt.json'; rp.write_text(json.dumps(receipt))
        device_path = tmp_path / 'device.json'
        device_path.write_text(InfrastructureDeviceInfo(**_cloud(run_id='r', ticket_id='infra-new')).model_dump_json())
        product = WorkProduct(id='data-product', ticket_id='data', role='training_dataset', path=str(path),
                              meta={'location':'remote','remote_data_receipt_path':str(rp),'data_signature':'a'*64,'training_rows':1})
        device = WorkProduct(id='device-product', ticket_id='infra-new', role='device_info', path=str(device_path))
        db.add_all([run,data,infra,baseline,product,device]); await db.commit()
        inputs={'device_info':{'source_ticket_id':'infra-new','artifact_role':'device_info'},
                'training_dataset':{'source_ticket_id':'data','artifact_role':'training_dataset'},
                'inference_config':{'source_ticket_id':'baseline','artifact_role':'inference_config'}}
        yield SimpleNamespace(db=db,run=run,data=data,infra=infra,product=product,device=device,
                              inputs=inputs,path=path,receipt_path=rp,device_path=device_path)
    await engine.dispose()


async def validate(s, **kwargs):
    await access.validate_training_data_device(s.db,run_id='r',data_ticket=s.data,
        train_inputs=s.inputs,data_product=s.product,**kwargs)


@pytest.mark.asyncio
async def test_api_accepts_new_contract_without_network_io(setup, monkeypatch):
    from zevo.api.routers.shared.tickets import validate_pipeline_bindings
    probe=AsyncMock(); monkeypatch.setattr(access,'verify_dataset_on_device',probe)
    payload, inputs = await validate_pipeline_bindings(setup.db,owning_run=setup.run,
        body=SimpleNamespace(agent_id='train',iteration=1),inputs=setup.inputs,
        payload={'operation':'train','base_model':'test/model','model_source':'base_model','parent_selection_rationale':'Initial training'})
    assert inputs['device_info']['source_ticket_id']=='infra-new'
    assert payload['data_signature']=='a'*64
    probe.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('change',['same-host-resources','different-host'])
async def test_new_contract_requires_destination_content_verification(setup, monkeypatch, change):
    info=json.loads(setup.device_path.read_text())
    if change=='different-host':
        info['ssh']['host']='203.0.113.9';info['host']='203.0.113.9'
    else:
        info['resource_plan']['min_cpus']=16
    setup.device_path.write_text(json.dumps(info))
    probe=AsyncMock();monkeypatch.setattr(access,'verify_dataset_on_device',probe)
    await validate(setup,verify_remote=True)
    probe.assert_awaited_once()
    assert probe.call_args.args[0].ssh.host==info['ssh']['host']


@pytest.mark.asyncio
@pytest.mark.parametrize('corruption',['signature','path','foreign-device','foreign-owner','unpublished','missing-receipt','spoofed-path','foreign-product'])
async def test_changed_contract_fails_closed(setup,monkeypatch,corruption):
    s=setup;probe=AsyncMock();monkeypatch.setattr(access,'verify_dataset_on_device',probe)
    if corruption in ['signature','path']:
        receipt=json.loads(s.receipt_path.read_text());receipt['data_signature' if corruption=='signature' else 'dataset_path']='b'*64 if corruption=='signature' else '/other.jsonl'
        s.receipt_path.write_text(json.dumps(receipt))
    elif corruption=='foreign-device':
        info=json.loads(s.device_path.read_text());info['run_id']='other';s.device_path.write_text(json.dumps(info))
    elif corruption=='foreign-owner': s.infra.run_id='other'
    elif corruption=='unpublished': s.infra.status='running'
    elif corruption=='missing-receipt': s.product.meta={**s.product.meta,'remote_data_receipt_path':''}
    elif corruption=='spoofed-path': s.inputs['device_info']['path']='/unregistered.json'
    elif corruption=='foreign-product': s.inputs['device_info']['work_product_id']='data-product'
    await s.db.flush()
    with pytest.raises(ValueError): await validate(s,verify_remote=True)
    probe.assert_not_awaited()


@pytest.mark.asyncio
async def test_unchanged_binding_preserves_legacy_contract(setup,monkeypatch):
    setup.inputs['device_info']['source_ticket_id']='infra-old'
    setup.product.meta={}
    probe=AsyncMock();monkeypatch.setattr(access,'verify_dataset_on_device',probe)
    await validate(setup,verify_remote=True)
    probe.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('state',['intact','modified','missing','timeout'])
async def test_remote_probe_executes_read_only_hash_check(setup,monkeypatch,state):
    s=setup; info=InfrastructureDeviceInfo.model_validate_json(s.device_path.read_text())
    receipt=access.load_remote_dataset_receipt(s.receipt_path)
    if state=='modified':s.path.write_text('changed')
    if state=='missing':s.path.unlink()
    real_run=subprocess.run
    def ssh(command,**kwargs):
        assert 'ubuntu@203.0.113.5' in command
        if state=='timeout':raise subprocess.TimeoutExpired(command,150)
        return real_run(shlex.split(command[-1]),**kwargs)
    monkeypatch.setattr(access.subprocess,'run',ssh)
    if state=='intact':await access.verify_dataset_on_device(info,receipt)
    else:
        with pytest.raises(ValueError):await access.verify_dataset_on_device(info,receipt)


@pytest.mark.asyncio
async def test_train_preparation_checks_access_before_specialist(setup,monkeypatch,tmp_path):
    from zevo.engine.run import runner
    s=setup
    monkeypatch.delenv('WANDB_API_KEY',raising=False)
    monkeypatch.delenv('WANDB_ENTITY',raising=False)
    monkeypatch.delenv('WANDB_PROJECT',raising=False)
    class AccessDenied(ValueError): pass
    probe=AsyncMock(side_effect=AccessDenied('missing migrated data'))
    monkeypatch.setattr(access,'verify_dataset_on_device',probe)
    monkeypatch.setattr(runner,'_slurm_stage_job_contract',AsyncMock(return_value=SimpleNamespace(phase='submit')))
    inputs={**s.inputs,'device_info':{**s.inputs['device_info'],'path':str(s.device_path),'work_product_id':s.device.id},
            'training_dataset':{**s.inputs['training_dataset'],'work_product_id':s.product.id,'path':s.product.path}}
    ticket=Ticket(id='train',run_id='r',agent_id='train',iteration=1,payload={})
    s.db.add(ticket);await s.db.commit()
    with pytest.raises(AccessDenied):
        await runner._build_train_input(ticket,{'training_method_pin':'sft','base_model':'test/model'},
            inputs,str(tmp_path),'vllm',s.run,s.db)
    probe.assert_awaited_once()
