import test from 'node:test';
import assert from 'node:assert/strict';
import { parseMarkdownBlocks, parseInlineTokens } from './markdown.mjs';

test('parseMarkdownBlocks parses fenced cmd code blocks and surrounding prose', () => {
  const md = 'Para limpiar DNS:\n\n```cmd\nipconfig /flushdns\n```\n\nListo.';
  const blocks = parseMarkdownBlocks(md);
  assert.equal(blocks.length, 3);
  assert.equal(blocks[0].type, 'paragraph');
  assert.equal(blocks[1].type, 'code');
  assert.equal(blocks[1].lang, 'cmd');
  assert.equal(blocks[1].code, 'ipconfig /flushdns');
  assert.equal(blocks[2].type, 'paragraph');
});

test('parseMarkdownBlocks handles streaming unclosed code fences cleanly', () => {
  const blocks = parseMarkdownBlocks('```python\ndef hi():\n    return 1');
  assert.equal(blocks.length, 1);
  assert.equal(blocks[0].type, 'code');
  assert.equal(blocks[0].lang, 'python');
  assert.match(blocks[0].code, /def hi/);
});

test('parseInlineTokens extracts inline code, bold, and italic', () => {
  const toks = parseInlineTokens('Usa `ipconfig` con **admin** y *cuidado*.');
  assert.equal(toks.filter((t) => t.type === 'code')[0].value, 'ipconfig');
  assert.equal(toks.filter((t) => t.type === 'bold')[0].value, 'admin');
  assert.equal(toks.filter((t) => t.type === 'italic')[0].value, 'cuidado');
});
