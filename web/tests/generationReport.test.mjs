import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { transformWithEsbuild } from 'vite';
const require = createRequire(import.meta.url);
const source = readFileSync(new URL('../src/components/GenerationReport.tsx', import.meta.url), 'utf8');
const { code } = await transformWithEsbuild(source.replace('from "react"', `from ${JSON.stringify(pathToFileURL(require.resolve('react')).href)}`), 'GenerationReport.tsx', {
  loader: 'tsx', jsx: 'transform', jsxFactory: 'React.createElement', jsxFragment: 'React.Fragment',
});
const moduleSource = `import React from ${JSON.stringify(pathToFileURL(require.resolve('react')).href)};\n${code}`;
const { GenerationReport } = await import(`data:text/javascript;base64,${Buffer.from(moduleSource).toString('base64')}`);

test('each dataset has status and independently scoped examples, including pending datasets', () => {
  const html = renderToStaticMarkup(React.createElement(GenerationReport, { report: {
    lane: 'held_out_test', benchmarks: {
      aime: {status: 'retained', reason: 'previous_length_expansion_ineffective', evidence_scope: 'previous',
        fraction: .122, max_new_tokens: 4096, repetition: {repetitive_fraction_of_truncated: .909},
        examples: [{beginning: 'old example', ending: 'old ending'}]},
      olympiad: {status: 'running', planned_max_new_tokens: 4096, evidence_scope: 'previous'},
    },
  }}));
  assert.doesNotMatch(html, /aime|Skipped|old example/);
  assert.match(html, /olympiad · Running/);
  assert.match(html, /Pending/);
  assert.match(html, /aria-expanded="false"/);
  assert.equal((html.match(/Output examples<\/span>/g) || []).length, 1);
});

 test('completed examples stay hidden until expanded and validation notice is absent', () => {
  const html = renderToStaticMarkup(React.createElement(GenerationReport, { report: {
    lane: 'optimization', benchmarks: {CaseHOLD: {status: 'completed', evidence_scope: 'current',
      examples: [{beginning: 'response start', ending: 'response end'}]}}
  }}));
  assert.doesNotMatch(html, /response start/);
  assert.doesNotMatch(html, /response end/);
  assert.doesNotMatch(html, /available to Orchestrator/);
 });
 test('entirely skipped reports render nothing', () => {
  const html = renderToStaticMarkup(React.createElement(GenerationReport, { report: {
    benchmarks: {one: {status: 'retained'}, two: {status: 'skipped'}}
  }}));
  assert.equal(html, '');
 });

test('comparison keeps previous and current metrics and samples separate', () => {
  const html = renderToStaticMarkup(React.createElement(GenerationReport, { report: {benchmarks: {
    math: {status: 'completed', previous: {max_new_tokens: 4096, fraction: .122,
      repetition: {repetitive_fraction_of_truncated: .909}, examples: [{beginning: 'before', ending: 'old'}]},
      current: {max_new_tokens: 8192, fraction: .056,
      repetition: {repetitive_fraction_of_truncated: .75}, examples: [{beginning: 'after', ending: 'new'}]}}
  }}}));
  for (const value of ['4,096', '8,192', '12.2%', '5.6%', '90.9%', '75.0%', 'Output examples', '>Previous</th>', '>Current</th>'])
    assert.ok(html.includes(value), value);
});

 test('datasets are numbered and expanded by default while output examples remain collapsed', () => {
  const html = renderToStaticMarkup(React.createElement(GenerationReport, { expanded: true, report: {benchmarks: {
    CaseHOLD: {status: 'completed', previous: {fraction: .2}, current: {fraction: 0}},
    Law: {status: 'running'},
  }}}));
  assert.match(html, /1\. CaseHOLD/); assert.match(html, /2\. Law/);
  assert.doesNotMatch(html, /Previous measurement|Repetition is measured/);
  assert.equal((html.match(/<details[^>]* open=""/g) || []).length, 2);
  assert.equal((html.match(/aria-expanded="false"/g) || []).length, 2);
  assert.equal((html.match(/Output examples/g)||[]).length, 2);
  assert.match(html, /0.0%/);
 });
