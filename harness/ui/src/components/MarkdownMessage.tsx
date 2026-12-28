import { useState } from 'react';
import { Check, Copy } from 'lucide-react';
import { parseInlineTokens, parseMarkdownBlocks } from '../lib/markdown';

interface MarkdownMessageProps {
  content: string;
}

function InlineText({ text }: { text: string }) {
  const tokens = parseInlineTokens(text);
  return (
    <>
      {tokens.map((tok, idx) => {
        if (tok.type === 'code') {
          return (
            <code
              key={idx}
              className="rounded-md bg-[var(--surface-2)] px-1.5 py-0.5 mono text-[13px] text-[var(--ink)]"
            >
              {tok.value}
            </code>
          );
        }
        if (tok.type === 'bold') {
          return (
            <strong key={idx} className="font-semibold text-[var(--ink)]">
              {tok.value}
            </strong>
          );
        }
        if (tok.type === 'italic') {
          return (
            <em key={idx} className="italic">
              {tok.value}
            </em>
          );
        }
        return <span key={idx}>{tok.value}</span>;
      })}
    </>
  );
}

function CodeBlock({ lang, code }: { lang: string; code: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // ignore clipboard errors
    }
  };

  return (
    <div className="anm-terminal-well my-3 overflow-hidden">
      <div className="flex items-center justify-between border-b border-white/10 px-3.5 py-2">
        <span className="mono text-[12px] text-zinc-400">{lang}</span>
        <button
          type="button"
          onClick={() => void handleCopy()}
          className="inline-flex items-center gap-1.5 rounded-md border-0 bg-transparent px-2 py-1 text-[12px] text-zinc-300 hover:bg-white/10 hover:text-white cursor-pointer transition-colors duration-150"
        >
          {copied ? (
            <>
              <Check className="h-3.5 w-3.5" strokeWidth={2} />
              <span>Copiado</span>
            </>
          ) : (
            <>
              <Copy className="h-3.5 w-3.5" strokeWidth={1.75} />
              <span>Copiar</span>
            </>
          )}
        </button>
      </div>
      <pre className="m-0 overflow-x-auto px-4 py-3.5 mono text-[13px] leading-relaxed text-zinc-100">
        <code>{code}</code>
      </pre>
    </div>
  );
}

export function MarkdownMessage({ content }: MarkdownMessageProps) {
  const blocks = parseMarkdownBlocks(content);
  if (blocks.length === 0) return null;

  return (
    <div className="space-y-3 text-[14.5px] leading-[1.68] text-[var(--ink)]">
      {blocks.map((block, idx) => {
        if (block.type === 'code') {
          return <CodeBlock key={idx} lang={block.lang} code={block.code} />;
        }
        if (block.type === 'heading') {
          const cls =
            block.level === 1
              ? 'text-[19px] font-semibold tracking-[-0.02em] pt-2'
              : block.level === 2
                ? 'text-[16.5px] font-semibold tracking-[-0.015em] pt-1.5'
                : 'text-[15px] font-semibold pt-1';
          return (
            <div key={idx} className={cls}>
              <InlineText text={block.text} />
            </div>
          );
        }
        if (block.type === 'hr') {
          return <hr key={idx} className="my-3 border-0 border-t border-[var(--line)]" />;
        }
        if (block.type === 'blockquote') {
          return (
            <blockquote
              key={idx}
              className="m-0 border-l-2 border-[var(--line-strong)] pl-3.5 text-[var(--muted)]"
            >
              <InlineText text={block.text} />
            </blockquote>
          );
        }
        if (block.type === 'list') {
          const Tag = block.ordered ? 'ol' : 'ul';
          return (
            <Tag
              key={idx}
              className={`m-0 space-y-1.5 pl-5 ${block.ordered ? 'list-decimal' : 'list-disc'}`}
            >
              {block.items.map((item, j) => (
                <li key={j}>
                  <InlineText text={item} />
                </li>
              ))}
            </Tag>
          );
        }
        return (
          <p key={idx} className="m-0 max-w-[70ch] whitespace-pre-wrap break-words">
            <InlineText text={block.text} />
          </p>
        );
      })}
    </div>
  );
}
