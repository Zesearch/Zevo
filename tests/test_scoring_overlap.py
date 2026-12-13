"""Regression coverage for the audited 95% Training exclusion policy."""
import json
import random

from zevo.engine.artifact_validation import scoring_record_shingles, sanitize_training_against_scoring
from zevo.engine.remote_training_data import (
    ScoringOverlapMatcher, scoring_shingles, _scan_jsonl, _filter_jsonl_atomic,
    _semantic_fingerprint, build_remote_training_package, finalize_remote_training_data,
    RemoteDatasetSpec,
)


def test_inclusive_boundary_and_containment():
    # 27 unique words => 20 shingles. Changing first word replaces exactly one.
    text = ' '.join(f'word{i}' for i in range(27))
    matcher = ScoringOverlapMatcher(scoring_shingles({'question': text}))
    assert matcher.matches({'prompt': text.replace('word0 ', 'changed ', 1)})
    assert not matcher.matches({'prompt': text.replace('word0 word1 ', 'changed again ', 1)})
    assert matcher.matches({'prompt': 'Solve the programming task below in a Python markdown code block. ' + text})
    assert matcher.matches({'messages': [{'role': 'user', 'content': text.upper()}, {'role': 'assistant', 'content': 'different'}]})
    assert not matcher.matches({'messages': [{'role': 'user', 'content': 'unrelated short input'}, {'role': 'assistant', 'content': text}]})


def test_index_matches_exhaustive_comparison():
    rng = random.Random(0)
    texts = [' '.join(f'w{rng.randrange(100)}' for _ in range(rng.randrange(8, 65))) for _ in range(45)]
    groups = [g for text in texts for g in scoring_shingles({'question': text})]
    matcher = ScoringOverlapMatcher(groups)
    candidates = texts + ['wrapper words ' + t for t in texts] + [' '.join(t.split()[3:]) for t in texts]
    candidates += [t.replace(t.split()[0], 'replacement', 1) for t in texts]
    candidates += ['unrelated short question', ' '.join('unique'+str(i) for i in range(40))]
    for text in candidates:
        row = {'question': text}
        expected = any(len(set(a) & set(b))*100 >= 95*min(len(a), len(b))
                       for a in scoring_shingles(row) for b in groups)
        assert matcher.matches(row) == expected


def test_answer_free_file_and_local_remote_agree(tmp_path):
    text = ' '.join(f'token{i}' for i in range(27))
    scoring = tmp_path/'validation.jsonl'
    scoring.write_text(json.dumps({'question':text, 'answer': 'private answer words never to be used as questions'})+'\n')
    groups = scoring_record_shingles(str(scoring), excluded_fields=['answer'])
    assert groups == scoring_shingles({'question': text})
    rows = [{'question': text.replace('token0 ', 'changed ',1)}, {'question':'short exact'}, {'question':'keep this unrelated row'}]
    source=tmp_path/'data.jsonl';source.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    blocked={_semantic_fingerprint(rows[1])}
    matcher=ScoringOverlapMatcher(groups)
    assert _scan_jsonl(source, blocked=blocked, overlap=matcher)[2]==2
    output=tmp_path/'filtered.jsonl'
    _filter_jsonl_atomic(source, output, blocked=blocked, overlap=matcher)
    assert [json.loads(x) for x in output.read_text().splitlines()]==[rows[2]]
    local=sanitize_training_against_scoring(training_dataset=str(source),validation_source=str(scoring),
        blocked_fingerprints=list(blocked),blocked_scoring_shingles=groups,out_dir=str(tmp_path))
    assert local.removed_scoring_duplicates==2


def test_policy_changes_signature_and_invalidates_old_receipt(tmp_path):
    script=tmp_path/'prepare.py';script.write_text('# preparation')
    spec=RemoteDatasetSpec.model_validate({'source':{'kind':'huggingface','dataset_id':'owner/data',
        'revision':'a'*40,'split':'train'},'training_method':'full_sft','method_format':'messages'})
    args=dict(spec=spec,recipe={},prepare_script_path=script,blocked_semantic_fingerprints=[],data_intent_signature='a'*64)
    legacy=build_remote_training_package(**args)
    text=' '.join(f'word{i}' for i in range(27))
    groups=scoring_shingles({'question':text})
    new=build_remote_training_package(**args,blocked_scoring_shingles=groups)
    assert legacy.data_signature != new.data_signature
    assert build_remote_training_package(**args,blocked_scoring_shingles=groups+groups).data_signature==new.data_signature
    source=tmp_path/'prepared.jsonl';source.write_text(json.dumps({'question':'prefix '+text})+'\n'+json.dumps({'question':'keep'})+'\n')
    package=tmp_path/'package.json';output=tmp_path/'output.jsonl';receipt=tmp_path/'receipt.json'
    package.write_text(legacy.model_dump_json())
    assert finalize_remote_training_data(package_path=package,prepared_path=source,output_path=output,receipt_path=receipt).n_rows==2
    package.write_text(new.model_dump_json())
    result=finalize_remote_training_data(package_path=package,prepared_path=source,output_path=output,receipt_path=receipt)
    assert result.n_rows==1 and result.decontamination_removed_rows==1


def test_runner_covers_every_validation_and_test_member(tmp_path):
    from types import SimpleNamespace
    from zevo.engine.run.runner import _training_scoring_shingles
    import pytest
    holdout={'validation_sets': [], 'test_sets': []}
    questions=[]
    for i, key in enumerate(['validation_set', 'validation_set', 'test_set', 'test_set']):
        question=' '.join(f'set{i}word{j}' for j in range(27));questions.append(question)
        path=tmp_path/f'suite{i}.jsonl'
        path.write_text(json.dumps({'question': question,'secret':' '.join(f'answer{j}' for j in range(27))})+'\n')
        holdout[key+'s'].append({key:str(path),'answer_fields':['secret'],'name':str(i)})
    run=SimpleNamespace(holdout=holdout)
    groups=_training_scoring_shingles(run)
    matcher=ScoringOverlapMatcher(groups)
    assert all(matcher.matches({'question':'wrapper '+q}) for q in questions)
    assert not matcher.matches({'question':' '.join(f'answer{j}' for j in range(27))})
    (tmp_path/'suite3.jsonl').unlink()
    with pytest.raises(ValueError):
        _training_scoring_shingles(run)
