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
const { code } = await transformWithEsbuild(source, 'GenerationReport.tsx', {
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
  assert.match(html, /aime · Remeasurement skipped/);
  assert.match(html, /olympiad · Remeasurement in progress/);
  assert.match(html, /Previous measurement: 4096 tokens/);
  assert.match(html, /90.9%/);
  assert.match(html, /old example/);
  assert.match(html, /Waiting for output examples/);
  assert.equal((html.match(/<summary class="cursor-pointer">Output examples/g) || []).length, 2);
});
