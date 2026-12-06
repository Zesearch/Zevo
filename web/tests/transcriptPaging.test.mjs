import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import ts from 'typescript';
async function load(name) {
 const source=readFileSync(new URL(`../src/lib/${name}.ts`, import.meta.url),'utf8');
 const code=ts.transpileModule(source,{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.ESNext}}).outputText;
 return import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
}
const {createTranscriptPager}=await load('transcriptPager');
const {generationRevision}=await load('generationRevision');
test('pages are demand driven, preserve order and allow live additions after the last page', async()=>{
 let data=[1,2,3,4,5].map(seq=>({seq})), calls=0,state;
 const pager=createTranscriptPager(async(cursor,limit)=>{calls++;return data.filter(r=>r.seq>cursor).slice(0,limit)},s=>state=s,2);
 await pager.next();assert.equal(calls,1);assert.deepEqual(state.events.map(r=>r.seq),[1,2]);assert.equal(state.hasMore,true);
 await pager.next();await pager.next();assert.deepEqual(state.events.map(r=>r.seq),[1,2,3,4,5]);assert.equal(state.hasMore,false);
 data.push({seq:6});await pager.next();assert.deepEqual(state.events.map(r=>r.seq),[1,2,3,4,5,6]);pager.dispose();
});
test('switching heartbeat cancels stale reads and concurrent loads never overlap',async()=>{
 let resolve,signal,publishes=0,calls=0;
 const pager=createTranscriptPager((c,l,s)=>{signal=s;calls++;return new Promise(r=>resolve=r)},()=>publishes++);
 const pending=pager.next();await pager.next();assert.equal(calls,1);pager.dispose();assert.equal(signal.aborted,true);
 resolve([{seq:1}]);await pending;assert.equal(publishes,1);
});
test('errors are retryable without losing the previously loaded page',async()=>{
 let fail=true,state;
 const pager=createTranscriptPager(async()=>{if(fail)throw Error('offline');return[{seq:1}]},s=>state=s);
 await pager.next();assert.match(state.error,/offline/);fail=false;await pager.next();assert.equal(state.error,null);assert.equal(state.events.length,1);
});
const attempts=[{revision:'first',started_at:'2026-12-05T00:15:42Z'},{revision:'second',started_at:'2026-12-05T17:02:59Z'}];
test('first collect keeps its revision when a later revision is registered just before the next wake',()=>{
 assert.equal(generationRevision(attempts,{started_at:'2026-12-05T00:37:04Z',activation_phase:'remeasure_collect'}),'first');
 assert.equal(generationRevision(attempts,{started_at:'2026-12-05T17:03:02Z',activation_phase:'remeasure'}),'second');
});
test('ordinary submit/collect and runs without a revision have no remeasurement report',()=>{
 for(const phase of ['submit','collect','continue',''])assert.equal(generationRevision(attempts,{started_at:'2026-12-06T00:00:00Z',activation_phase:phase}),undefined);
 assert.equal(generationRevision([],{started_at:'2026-12-05T00:00:00Z',activation_phase:'remeasure'}),undefined);
});
