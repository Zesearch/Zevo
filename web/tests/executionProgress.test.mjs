import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { transformWithEsbuild } from 'vite';
const source = readFileSync(new URL('../src/lib/executionProgress.ts', import.meta.url), 'utf8');
const { code } = await transformWithEsbuild(source, 'execution.ts', { loader: 'ts' });
const { evaluationBenchmarkLabel, executionPhase, phaseLabel, inferencePreparation, latestBenchmarkEvent, activationExecution, benchmarkCounts, latestExecution, activationWorkload, workloadCanProgress } = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
const hb = (id, hour, phase) => ({id, started_at: `2026-10-26T${hour}:00:00Z`, activation_phase: phase});
const event = (hour, heartbeat, execution, name, complete = false) => ({ts: `2026-10-26T${hour}:10:00Z`, heartbeat_id: heartbeat,
  phase: 'generate', extras: {execution_id: execution, benchmark_name: name, benchmark_total: 3, benchmark_complete: complete}});

test('old activation cannot display later repair counters', () => {
  const activations = [hb('a', '10', 'submit'), hb('b', '11', 'repair')];
  const events = [event('10', 'a', 'first', 'A', true), event('11', 'b', 'second', 'A', true),
    event('11', 'b', 'second', 'B', true), event('11', 'b', 'second', 'C', true)];
  assert.deepEqual(benchmarkCounts(activationExecution(events, activations[0], activations)), {completed: 1, total: 3});
  assert.deepEqual(benchmarkCounts(activationExecution(events, activations[1], activations)), {completed: 3, total: 3});
});

test('repair without a workload is empty, collect and continue retain the execution', () => {
  const events = [event('10', 'a', 'first', 'A', true)];
  assert.deepEqual(activationExecution(events, hb('b', '11', 'repair')), []);
  for (const phase of ['collect', 'continue', 'resume']) {
    assert.deepEqual(benchmarkCounts(activationExecution(events, hb('b', '11', phase))), {completed: 1, total: 3});
  }
});

test('new execution starts at zero; replay and replicas do not double count', () => {
  const first = event('10', 'a', 'first', 'A', true);
  const fresh = event('11', 'b', 'second', 'A');
  assert.deepEqual(benchmarkCounts(latestExecution([first, fresh])), {completed: 0, total: 3});
  const replay = {...first, heartbeat_id: 'b'};
  assert.deepEqual(benchmarkCounts(activationExecution([first, replay], hb('b', '11', 'collect'))), {completed: 1, total: 3});
  assert.deepEqual(benchmarkCounts([first, first], ['A']), {completed: 1, total: 1});
});

test('evaluation shares deduplication but counts scoring completion markers', () => {
  const events = [{phase: 'scoring 1/2: A', extras: {}},
    {phase: 'scoring', extras: {phase: 'benchmark_complete', benchmark_id: 'validation:0'}}];
  assert.deepEqual(benchmarkCounts(events, undefined, "evaluation"), {completed: 1, total: 2});
  assert.deepEqual(benchmarkCounts([{phase: 'scoring', extras: {}}], undefined, "evaluation"), {completed: 0, total: 1});
});

 test('mid-training scoring cannot count inference completion as scored benchmarks', () => {
  const generated = event('10', 'a', 'train', 'A', true);
  assert.equal(benchmarkCounts([generated], undefined, "evaluation"), null);
  const scoring = {phase: 'scoring 1/1: A', extras: {benchmark_total: 1}};
  assert.deepEqual(benchmarkCounts([generated, scoring], undefined, "evaluation"), {completed: 0, total: 1});
});

test('benchmark name survives output writing and completion events', () => {
  const generation = event('10', 'a', 'first', 'val-omni', true);
  const output = {...generation, phase: 'write_outputs', extras: {execution_id: 'first'}};
  assert.equal(latestBenchmarkEvent([generation, output]), generation);
  assert.equal(latestBenchmarkEvent([output]), undefined);
});

test('verified collect fills the originating execution without leaking a retry', () => {
  const activations = [hb('a', '10', 'submit'), {...hb('b', '11', 'repair'), execution_phase: 'collect'}];
  const events = [event('10', 'a', 'first', 'A', true), event('11', 'a', 'first', 'B', true),
    event('11', 'a', 'first', 'C', true), event('12', 'c', 'second', 'D', true)];
  assert.deepEqual(benchmarkCounts(activationExecution(events, activations[0], activations)), {completed: 3, total: 3});
  assert.deepEqual(benchmarkCounts(activationExecution(events.slice(0, 3), activations[1], activations)), {completed: 3, total: 3});
});


test('preparation reports phases without fabricating generation progress', () => {
  const loading = {...event('10', 'a', 'first', ''), phase: 'load_model'};
  assert.equal(inferencePreparation([loading]).label, 'Loading model');
  const calibration = {...loading, ts: '2026-10-26T10:15:00Z', phase: 'length_calibration'};
  assert.deepEqual(inferencePreparation([loading, calibration]), {label: 'Calibrating generation length', startedAt: calibration.ts});
  assert.equal(inferencePreparation([loading, event('11', 'a', 'first', 'A')]), null);
});


test('same-second preparation follows stdout sequence regardless of API row order', () => {
  const setup = {...event('10', 'a', 'first', ''), phase: 'setup'};
  const loading = {...setup, phase: 'load_model'};
  for (const events of [[setup, loading], [loading, setup]]) {
    assert.equal(inferencePreparation(events).label, 'Loading model');
  }
  setup.extras = {...setup.extras, telemetry_sequence: 1};
  loading.extras = {...loading.extras, telemetry_sequence: 2};
  assert.equal(inferencePreparation([loading, setup]).label, 'Loading model');
  // A later explicit setup marker is authoritative, even with a tied timestamp.
  setup.extras.telemetry_sequence = 3;
  assert.equal(inferencePreparation([setup, loading]).label, 'Checking environment');
});


test('runtime preparation and library startup milestones have distinct labels', () => {
  for (const [phase, label] of [['prepare_runtime', 'Preparing runtime cache'],
    ['resolve_model', 'Resolving model architecture'], ['initialize_engine', 'Starting inference engine'],
    ['load_weights', 'Loading model weights'], ['compile_model', 'Compiling inference kernels']]) {
    assert.equal(inferencePreparation([{...event('10', 'a', 'first', ''), phase}]).label, label);
  }
});


test('Data and Train share phase labels without inventing benchmark progress', () => {
  for (const [agent, phase, label] of [
    ['data', 'generate', 'Generating training data'],
    ['data', 'validating_data_artifacts', 'Validating data'],
    ['data', 'generating_data', 'Generating data'],
    ['data', 'checkpointing', 'Saving progress'],
    ['inference', 'restoring_progress', 'Restoring saved progress'],
    ['inference', 'waiting_for_allocation', 'Waiting for a new allocation'],
    ['registry', 'starting_workload', 'Starting workload'],
    ['train', 'loading_model', 'Loading model'],
    ['train', 'loading_checkpoint', 'Restoring checkpoint'],
    ['train', 'saving_model', 'Saving model'],
    ['evaluation', 'loading_predictions', 'Loading predictions'],
  ]) {
    const result = executionPhase([{...event('10', 'a', 'first', ''), event_type: 'phase', phase}], agent);
    assert.equal(result.label, label);
    assert.equal(result.startedAt, '2026-10-26T10:10:00Z');
    assert.equal(result.total, undefined);
  }
  assert.equal(phaseLabel('deduplicate_records', 'data'), 'Deduplicate records');
});

test('repeated phase timers start at the current occurrence and terminal phases disappear', () => {
  const events = ['training', 'saving_checkpoint', 'training', 'training'].map((phase, index) =>
    ({...event(String(10 + index), 'a', 'first', ''), event_type: 'phase', phase}));
  assert.equal(executionPhase(events, 'train').startedAt, events[2].ts);
  assert.equal(executionPhase([...events, {...events[3], ts: '2026-10-26T14:00:00Z', phase: 'completed'}], 'train'), null);
  assert.equal(executionPhase([], 'data'), null);
});

test('evaluation scoring retains its benchmark and judge card instead of a duplicate phase card', () => {
  const scoring = {...event('10', 'a', 'first', 'A'), event_type: 'phase', phase: 'scoring 1/2: A'};
  assert.equal(executionPhase([scoring], 'evaluation'), null);
});


test('inference exposes output saving after generation without resurrecting completed preparation', () => {
  const generate = {...event('10', 'a', 'first', 'A'), event_type: 'phase'};
  const saving = {...event('11', 'a', 'first', ''), event_type: 'phase', phase: 'write_outputs'};
  assert.equal(executionPhase([generate, saving], 'inference').label, 'Saving outputs');
  assert.equal(executionPhase([generate, saving, {...saving, ts: '2026-10-26T12:00:00Z', phase: 'done'}], 'inference'), null);
});

const workload = (id, hour, state = 'RUNNING', job = 'shared-allocation') => ({
  id, ticket_id: 'train', instance_id: job, provider: 'cluster', status: 'ready',
  created_at: `2026-10-26T${hour}:00:00Z`, released_at: null,
  meta: {resource_request: true, scheduler_state: state},
});

test('continuation waiting on a new job cannot inherit the previous training timer', () => {
  const activations = [hb('original', '09', 'submit'), hb('resume', '12', 'submit'),
    {...hb('collect', '13', 'continue'), execution_phase: 'collect'}];
  const old = {...workload('old', '09', 'COMPLETED'), released_at: '2026-10-26T11:00:00Z'};
  // ready_at can refer to the parent allocation; scheduler state still wins.
  const queued = {...workload('new', '12', 'PENDING'), ready_at: '2026-10-26T08:00:00Z'};
  const training = {...event('10', 'original', 'old', ''), phase: 'train', event_type: 'phase'};
  const selected = activationWorkload([old, queued], 'train', activations[2], activations);
  assert.equal(selected.id, 'new');
  assert.equal(workloadCanProgress(selected), false);
  assert.deepEqual(activationExecution([training], activations[2], activations, selected), []);
  // Replayed historical timestamps/heartbeat IDs must not resurrect the old job.
  const replay = {...training, heartbeat_id: 'collect', extras: {}};
  assert.deepEqual(activationExecution([training, replay], activations[2], activations, selected), []);
  queued.meta.scheduler_state = 'RUNNING';
  assert.equal(workloadCanProgress(queued), true);
  assert.equal(executionPhase(activationExecution([training], activations[2], activations, queued), 'train'), null);
  const resumed = {...event('14', 'collect', 'new', ''), phase: 'training', event_type: 'phase'};
  const scoped = activationExecution([training, replay, resumed], activations[2], activations, queued);
  assert.equal(executionPhase(scoped, 'train').startedAt, resumed.ts);
  assert.equal(training.ts, '2026-10-26T10:10:00Z'); // historical progress remains intact
});

test('finished or suspended workloads never keep a live phase timer without an exit event', () => {
  for (const state of ['COMPLETED', 'TIMEOUT', 'FAILED', 'CANCELLED+', 'OUT_OF_MEMORY', 'PREEMPTED', 'SUSPENDED']) {
    assert.equal(workloadCanProgress(workload('job', '10', state)), false, state);
  }
  assert.equal(workloadCanProgress({...workload('job', '10'), released_at: '2026-10-26T11:00:00Z'}), false);
  assert.equal(workloadCanProgress({...workload('job', '10'), status: 'failed'}), false);
});

test('direct progress follows the workload even while its host remains ready', () => {
  for (const provider of ['instance', 'cloud']) {
    const row = {...workload('job', '10'), provider, status:'ready'};
    for (const state of ['PENDING', 'RUNNING', 'STOPPING', 'COMPLETED']) {
      row.meta = {...row.meta, direct_workload:true, scheduler_state:state};
      assert.equal(workloadCanProgress(row), state === 'RUNNING', `${provider}:${state}`);
    }
  }
});

test('historical selection and new submit activations cannot bind a different workload', () => {
  const activations = [hb('first', '09', 'submit'), hb('retry', '12', 'submit'), hb('collect', '14', 'collect')];
  const old = workload('old', '10', 'COMPLETED');
  const next = workload('new', '13');
  assert.equal(activationWorkload([next, old], 'train', activations[0], activations).id, 'old');
  assert.equal(activationWorkload([old], 'train', activations[1], activations), undefined);
  assert.equal(activationWorkload([old, next], 'train', activations[2], activations).id, 'new');
  assert.equal(activationWorkload([{...next, ticket_id: 'other'}], 'train', activations[2], activations), undefined);
});


test('legacy events without execution IDs cannot leak from a later retry into history', () => {
  const activations = [hb('original', '09', 'submit'), hb('retry', '12', 'submit')];
  const old = workload('old', '10', 'COMPLETED');
  const first = {...event('10', 'original', undefined, ''), event_type: 'phase', phase: 'train'};
  const later = {...event('13', 'retry', undefined, ''), event_type: 'phase', phase: 'train'};
  assert.deepEqual(activationExecution([first, later], activations[0], activations, old), [first]);
});

test('evaluation waits for scoring instead of the pre-allocation suite announcement', () => {
  const announcement = {phase: 'progress', extras: {
    phase: 'suite_start', benchmark_total: 16, step: 0, total: 16,
  }};
  assert.equal(benchmarkCounts([announcement], undefined, 'evaluation'), null);
  for (const phase of ['waiting_for_allocation', 'starting_workload', 'validating_inputs']) {
    assert.equal(benchmarkCounts([announcement, {phase, extras: {}}], undefined, 'evaluation'), null);
  }
  for (const phase of ['scoring', 'benchmark_start:hash', 'model_judge:hash']) {
    const started = {phase, extras: {phase: phase.split(':')[0], benchmark_total: 16}};
    assert.deepEqual(benchmarkCounts([announcement, started], undefined, 'evaluation'), {completed: 0, total: 16});
    assert.equal(benchmarkCounts([announcement, {...started, extras: {...started.extras, progress_scope: 'preflight'}}], undefined, 'evaluation'), null);
  }
});

test('polled evaluation snapshots preserve parallel completions without double counting', () => {
  const event = {phase: 'scoring', extras: {phase: 'benchmark_complete', benchmark_total: 16,
    benchmark_id: 'test:1', benchmark_name: 'B', completed_benchmarks: [
      {id: 'test:0', name: 'A'}, {id: 'test:1', name: 'B'},
    ]}};
  assert.deepEqual(benchmarkCounts([event, event], undefined, 'evaluation'), {completed: 2, total: 16});
  assert.deepEqual(benchmarkCounts([event], ['A'], 'evaluation'), {completed: 1, total: 1});
});


test('collect ignores historical zero reset and keeps completed workload', () => {
  const done = {...event('10', 'a', 'first', 'Alpaca'), phase: 'benchmark_complete:alpaca',
    extras: {execution_id: 'first', phase: 'benchmark_complete', benchmark_total: 2,
      completed_benchmarks: [{id:'a', name:'MATH'}, {id:'b',name:'Alpaca'}]}};
  const reset = {...event('11','b',undefined,''), phase:'suite_start', extras:{benchmark_total:2}};
  const scoped = activationExecution([done,reset], hb('b','11','collect'));
  assert.deepEqual(benchmarkCounts(scoped,undefined,'evaluation'),{completed:2,total:2});
  assert.deepEqual(activationExecution([done],hb('c','12','repair')),[]);
});

test('evaluation labels use structured concurrent benchmark names and completion', () => {
  const start = {phase:'benchmark_start:a',extras:{benchmark_name:'MATH',active_benchmarks:['MATH','Alpaca']}};
  assert.equal(evaluationBenchmarkLabel([start],'Final Test'),'MATH · Alpaca');
  const finish = {phase:'benchmark_finished:a',extras:{active_benchmarks:['Alpaca']}};
  assert.equal(evaluationBenchmarkLabel([start,finish],'Final Test'),'Alpaca');
  assert.equal(evaluationBenchmarkLabel([{phase:'model_judge:x',extras:{benchmark_name:'Dolly'}}],'Validation'),'Dolly');
  const completed = {phase:'completed',extras:{active_benchmarks:[],benchmark_total:2,completed_benchmarks:[{id:'a',name:'MATH'},{id:'b',name:'Alpaca'}]}};
  assert.equal(evaluationBenchmarkLabel([start,finish,completed],'Final Test'),'Completed');
  assert.deepEqual(benchmarkCounts([completed],undefined,'evaluation'),{completed:2,total:2});
});


test('queued evaluation retry does not inherit a previous execution progress bar', () => {
  const previous = {...event('10', 'a', 'old', 'A'), phase: 'scoring',
    extras: {execution_id: 'old', phase: 'benchmark_complete', benchmark_total: 1, benchmark_id: 'a'}};
  const activations = [hb('a', '09', 'submit'), hb('b', '12', 'collect')];
  const queued = workload('new', '12', 'PENDING');
  const selected = activationExecution([previous], activations[1], activations, queued);
  assert.equal(benchmarkCounts(selected, undefined, 'evaluation'), null);
  assert.deepEqual(benchmarkCounts(activationExecution([previous], activations[0], activations), undefined, 'evaluation'), {completed: 1, total: 1});
});

test('single evaluation collect receipt completes a released workload without leaking across retries', () => {
  const submit = hb('submit', '09', 'submit');
  const collect = hb('collect', '12', 'collect');
  const retry = hb('retry', '14', 'submit');
  const activations = [submit, collect, retry];
  const job = {...workload('eval-1', '10', 'COMPLETED'), released_at: '2026-10-26T11:00:00Z'};
  const scoring = {...event('10', 'submit', 'eval-1', ''), phase: 'scoring', extras: {execution_id: 'eval-1'}};
  const receipt = {...event('12', 'collect', '', ''), phase: 'completed', extras: {
    phase: 'completed', benchmark_total: 1,
    completed_benchmarks: [{id: 'validation:0', name: 'Code-R1-val-634'}],
  }};
  const events = [scoring, receipt];
  assert.deepEqual(benchmarkCounts(activationExecution(events, collect, activations, job), undefined, 'evaluation'),
    {completed: 1, total: 1});
  assert.deepEqual(benchmarkCounts(activationExecution(events, submit, activations, job), undefined, 'evaluation'),
    {completed: 0, total: 1});
  assert.deepEqual(activationExecution(events, retry, activations, workload('eval-2', '14')), []);
  const foreign = {...receipt, heartbeat_id: 'other-collect'};
  assert.deepEqual(activationExecution([scoring, foreign], collect, activations, job), [scoring]);
  const identified = {...receipt, extras: {...receipt.extras, execution_id: 'eval-1'}};
  assert.deepEqual(benchmarkCounts(activationExecution([scoring, identified], collect, activations, job), undefined, 'evaluation'),
    {completed: 1, total: 1});
});
