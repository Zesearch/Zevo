from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from zevo import large_fields as fields


@pytest.fixture(autouse=True)
def roots(tmp_path, monkeypatch):
    monkeypatch.setenv('ZEVO_HOLDOUT_ROOT', str(tmp_path / 'test-root'))
    monkeypatch.setenv('ZEVO_VALIDATION_CODE_ANSWERS_ROOT', str(tmp_path / 'val-root'))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    from zevo.engine.method.validation_split import _allow_large_csv_fields
    _allow_large_csv_fields()
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def test_default_20_mib_boundary_and_unicode_byte_budget(monkeypatch):
    monkeypatch.delenv('ZEVO_LARGE_FIELD_BYTES', raising=False)
    assert fields.threshold_bytes() == 20 * 1024 * 1024
    exact = 'x' * fields.DEFAULT_THRESHOLD_BYTES
    assert fields.externalize(exact, scope='test') == exact
    token = fields.externalize(exact + '界', scope='test')
    assert token.startswith(fields.PREFIX)
    assert fields.resolve(token) == exact + '界'
    monkeypatch.setenv('ZEVO_LARGE_FIELD_BYTES', '5')
    assert fields.externalize('界', scope='test') == '界'
    assert fields.resolve(fields.externalize('界界', scope='test')) == '界界'


def test_generic_fields_restore_csv_and_scope_without_test_mount(tmp_path, monkeypatch):
    monkeypatch.setenv('ZEVO_LARGE_FIELD_BYTES', '20')
    text = 'quotes "\r\n, Unicode 界 ' * 1000
    token = fields.externalize(text, scope='test')
    source = tmp_path / 'source.csv'
    write_csv(source, [{'question': 'plain', 'arbitrary_column': token, 'empty': ''}])
    fields.rehome_csv(source, scope='validation')
    assert read_csv(source)[0]['arbitrary_column'].startswith('zevo-large-field:validation:')
    monkeypatch.setenv('ZEVO_HOLDOUT_ROOT', str(tmp_path / 'unmounted'))
    restored = tmp_path / 'literal.csv'
    fields.restore_csv(source, restored)
    assert read_csv(restored) == [{'question': 'plain', 'arbitrary_column': text, 'empty': ''}]
    assert fields.has_references(source)
    assert not fields.has_references(restored)


def test_missing_blob_never_publishes_partial_output(tmp_path, monkeypatch):
    monkeypatch.setenv('ZEVO_LARGE_FIELD_BYTES', '1')
    token = fields.externalize('payload', scope='test')
    source = tmp_path / 'source.csv'; write_csv(source, [{'a': token}])
    target = tmp_path / 'target.csv'; target.write_text('original')
    monkeypatch.setenv('ZEVO_HOLDOUT_ROOT', str(tmp_path / 'unmounted'))
    with pytest.raises(ValueError, match='unavailable'):
        fields.restore_csv(source, target)
    assert target.read_text() == 'original'


@pytest.mark.parametrize('hub_id', ['Tommysha/zero-code-l1-lcb-v5-880-cq', 'other/unknown-dataset'])
def test_renamed_parquet_and_arbitrary_fields_externalize(tmp_path, monkeypatch, hub_id):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from zevo.engine.remote_datasets import _write_parquet_csv
    monkeypatch.setenv('ZEVO_LARGE_FIELD_BYTES', '32')
    payload = '界\r\n"' * 1000
    shard = tmp_path / 'sample.parquet'
    pq.write_table(pa.table({'question': ['small'], 'unknown_field': [payload],
                            'nested': [[{'a': payload}]]}), shard)
    path, _, count = _write_parquet_csv(shard_paths=[shard], out_dir=str(tmp_path / 'out'),
                                      limit=0, hub_id=hub_id)
    row = read_csv(Path(path))[0]
    assert count == 1 and row['question'] == 'small'
    assert row['unknown_field'].startswith(fields.PREFIX)
    assert fields.resolve(row['unknown_field']) == payload
    assert json.loads(fields.resolve(row['nested'])) == [{'a': payload}]


def test_public_questions_and_fingerprints_use_values_not_references(tmp_path, monkeypatch):
    from zevo.engine.artifact_validation import materialize_system_scoring_artifacts, semantic_record_fingerprints
    monkeypatch.setenv('ZEVO_LARGE_FIELD_BYTES', '10')
    prompt = 'A long question about something'
    raw = tmp_path / 'raw.csv'; source = tmp_path / 'source.csv'; submission = tmp_path / 'submission.csv'
    write_csv(raw, [{'id': '1', 'question': prompt, 'answer': 'hidden secret test'}])
    write_csv(source, [{'id': '1', 'question': fields.externalize(prompt, scope='test'),
                       'answer': fields.externalize('hidden secret test', scope='test')}])
    write_csv(submission, [{'id': '1', 'prediction': ''}])
    assert semantic_record_fingerprints(str(raw), excluded_fields=['answer']) == semantic_record_fingerprints(str(source), excluded_fields=['answer'])
    materialize_system_scoring_artifacts(scoring_source=str(source), answer_fields=['answer'],
                                        sample_submission=str(submission), out_dir=str(tmp_path / 'out'))
    assert read_csv(tmp_path / 'out/validation_questions.csv') == [{'id': '1', 'question': prompt}]


def test_remote_bundle_contains_literal_scoring_data(tmp_path, monkeypatch):
    from zevo.engine.remote_evaluation import make_bundle
    from tests.test_remote_evaluation import work
    monkeypatch.setenv('ZEVO_LARGE_FIELD_BYTES', '1')
    inp = work(tmp_path)
    write_csv(Path(inp.scoring_set), [{'question': 'q', 'answer': fields.externalize('yes', scope='validation')}])
    staging = tmp_path / 'staging'; staging.mkdir()
    make_bundle(inp, staging, '/scratch/eval')
    copied = staging / 'bundle/inputs/0/scoring_set' / Path(inp.scoring_set).name
    assert read_csv(copied) == [{'question': 'q', 'answer': 'yes'}]


def test_split_order_is_identical_to_literal_content(monkeypatch):
    from zevo.engine.method.validation_split import _order_key
    monkeypatch.setenv('ZEVO_LARGE_FIELD_BYTES', '1')
    raw = {'a': 'long data', 'b': 'answer'}
    compact = {k: fields.externalize(v, scope='test') for k, v in raw.items()}
    assert _order_key(raw, 0) == _order_key(compact, 0)


def test_old_cache_and_changed_threshold_are_rebuilt(tmp_path, monkeypatch):
    from zevo.engine import remote_datasets as remote
    monkeypatch.setenv('ZEVO_HF_DATASET_CACHE_TTL_SECONDS', '86400')
    entry = tmp_path / 'cache'; source = tmp_path / 'source.csv'
    write_csv(source, [{'a': 'value'}])
    identity = {'hub_id': 'unknown/copy', 'limit': 0}
    remote._store_materialization(entry=entry, identity=identity, source=source,
                                  columns=['a'], n_rows=1, config='default', split='test')
    assert remote._cached_materialization(entry=entry, identity=identity, out_dir=str(tmp_path / 'out'))
    monkeypatch.setenv('ZEVO_LARGE_FIELD_BYTES', '123')
    assert remote._cached_materialization(entry=entry, identity=identity, out_dir=str(tmp_path / 'out')) is None
    monkeypatch.delenv('ZEVO_LARGE_FIELD_BYTES')
    meta = json.loads((entry / 'metadata.json').read_text())
    meta.pop('large_field_projection')
    (entry / 'metadata.json').write_text(json.dumps(meta))
    assert remote._cached_materialization(entry=entry, identity=identity, out_dir=str(tmp_path / 'out')) is None


@pytest.mark.asyncio
async def test_conversion_child_failure_is_explicit_and_preserves_shards(tmp_path, monkeypatch):
    import asyncio
    from zevo.engine import remote_datasets as remote
    import httpx
    from types import SimpleNamespace
    monkeypatch.setenv('ZEVO_HF_DATASET_CACHE_TTL_SECONDS', '86400')
    shard = tmp_path / 'shard.parquet'; shard.write_bytes(b'retained')
    async def shards(*args): return [SimpleNamespace(url='https://example.com/a', size=8)]
    async def download(*args): return shard
    class Child:
        returncode = -9
        async def communicate(self, request): return b'', b''
    async def spawn(*args, **kwargs): return Child()
    monkeypatch.setattr(remote, '_parquet_shards', shards)
    monkeypatch.setattr(remote, '_download_parquet_shard', download)
    monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
    async with httpx.AsyncClient() as client:
        with pytest.raises(remote.MaterializeError, match='exit -9'):
            await remote._materialize_parquet(client=client, hub_id='unknown/copy',
                config='', split='', out_dir=str(tmp_path / 'out'), cache_entry=tmp_path / 'cache', limit=0)
    assert shard.read_bytes() == b'retained'


@pytest.mark.asyncio
async def test_custom_script_gets_original_field_not_reference(tmp_path, monkeypatch):
    from tests.test_remote_evaluation import work
    from zevo.engine.agent.drivers.evaluation_runner import EvaluationRunnerDriver
    from zevo.engine.remote_evaluation import digest
    monkeypatch.setenv('ZEVO_LARGE_FIELD_BYTES', '1')
    inp = work(tmp_path)
    write_csv(Path(inp.scoring_set), [{'question': 'q', 'answer': fields.externalize('yes', scope='validation')}])
    script = tmp_path / 'custom.py'
    script.write_text('import csv,json,sys\n'
                      'with open(sys.argv[2]) as f: row=next(csv.DictReader(f))\n'
                      'assert row["answer"] == "yes", row\n'
                      'with open(sys.argv[3],"w") as f: json.dump({"score":1.0},f)\n')
    inp.evaluation_script = str(script); inp.evaluator_sha256 = digest(script)
    result = await EvaluationRunnerDriver().run_agent(blueprint=None, input_payload=inp,
                                                     workspace_dir=str(tmp_path / 'eval'))
    assert result.output.status == 'succeeded', result.output.error_message


@pytest.mark.asyncio
async def test_real_conversion_process_handles_54_mib_field(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import httpx
    from types import SimpleNamespace
    from zevo.engine import remote_datasets as remote
    monkeypatch.delenv('ZEVO_LARGE_FIELD_BYTES', raising=False)
    large = 'x' * (54 * 1024 * 1024)
    shard = tmp_path / 'sample.parquet'
    pq.write_table(pa.table({'question': ['q'], 'private_test_cases': [large]}), shard,
                   use_dictionary=False)
    async def shards(*args): return [SimpleNamespace(url='https://example.com/a', size=shard.stat().st_size)]
    async def download(*args): return shard
    monkeypatch.setattr(remote, '_parquet_shards', shards)
    monkeypatch.setattr(remote, '_download_parquet_shard', download)
    async with httpx.AsyncClient() as client:
        path, columns, count = await remote._materialize_parquet(
            client=client, hub_id='Tommysha/zero-code-l1-lcb-v5-880-cq', config='default',
            split='test', out_dir=str(tmp_path / 'out'), cache_entry=tmp_path / 'cache', limit=0)
    assert count == 1
    assert Path(path).stat().st_size < 200
    assert fields.resolve(read_csv(Path(path))[0]['private_test_cases']) == large


@pytest.mark.asyncio
async def test_conversion_timeout_kills_child(tmp_path, monkeypatch):
    import asyncio
    import httpx
    from types import SimpleNamespace
    from zevo.engine import remote_datasets as remote
    monkeypatch.setenv('ZEVO_HF_DATASET_CACHE_TTL_SECONDS', '86400')
    monkeypatch.setenv('ZEVO_DATASET_CONVERSION_TIMEOUT_SECONDS', '0.01')
    async def shards(*args): return [SimpleNamespace(url='https://example.com/a', size=8)]
    async def download(*args): return tmp_path / 'unused.parquet'
    class Child:
        returncode = None
        killed = False
        async def communicate(self, request): await asyncio.Event().wait()
        def kill(self): self.killed = True; self.returncode = -9
        async def wait(self): return self.returncode
    child = Child()
    async def spawn(*args, **kwargs): return child
    monkeypatch.setattr(remote, '_parquet_shards', shards)
    monkeypatch.setattr(remote, '_download_parquet_shard', download)
    monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
    async with httpx.AsyncClient() as client:
        with pytest.raises(remote.MaterializeError, match='timed out'):
            await remote._materialize_parquet(client=client, hub_id='unknown/copy',
                config='', split='', out_dir=str(tmp_path / 'out'), cache_entry=tmp_path / 'cache', limit=0)
    assert child.killed


@pytest.mark.asyncio
async def test_conversion_process_preserves_parquet_fallback(tmp_path, monkeypatch):
    import httpx
    from types import SimpleNamespace
    from zevo.engine import remote_datasets as remote
    shard = tmp_path / 'bad.parquet'; shard.write_bytes(b'not parquet')
    async def shards(*args): return [SimpleNamespace(url='https://example.com/a', size=11)]
    async def download(*args): return shard
    monkeypatch.setattr(remote, '_parquet_shards', shards)
    monkeypatch.setattr(remote, '_download_parquet_shard', download)
    async with httpx.AsyncClient() as client:
        with pytest.raises(remote._ParquetUnavailable, match='cannot read converted Parquet'):
            await remote._materialize_parquet(client=client, hub_id='unknown/copy',
                config='', split='', out_dir=str(tmp_path / 'out'), cache_entry=tmp_path / 'cache', limit=0)
