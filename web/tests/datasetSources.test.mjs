import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { transformWithEsbuild } from 'vite';
const src=readFileSync(new URL('../src/lib/datasetSources.ts',import.meta.url),'utf8');
const {code}=await transformWithEsbuild(src,'datasetSources.ts',{loader:'ts'});
const {datasetSources,sourceLabel}=await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
test('mixtures retain all source identifiers instead of the final path component',()=>{
 assert.deepEqual(datasetSources({dataset_name:'org/math + org/code + other/qa'}),['org/math','org/code','other/qa']);
 assert.deepEqual(datasetSources({dataset_name:'org/math plus two pinned sources (org/code, other/qa)'}),['org/math','org/code','other/qa']);
});
test('single-source legacy labels and missing metadata remain readable',()=>{
 assert.deepEqual(datasetSources({data_recipe:{dataset_name:'org/math'}}),['org/math']);
 assert.deepEqual(datasetSources({}),[]);
 assert.equal(sourceLabel('org/math@revision'),'math');
 assert.equal(sourceLabel('/data/math/train.jsonl'),'math');
});
