import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { CodeBlock } from './ai/CodeBlock';

interface MarkdownMessageProps {
  content: string;
}

/**
 * Full GitHub-Flavored Markdown renderer (tables, task lists, blockquotes, links,
 * nested lists, headings, inline code, and custom monochrome CodeBlock).
 */
export function MarkdownMessage({ content }: MarkdownMessageProps) {
  if (!content || !content.trim()) return null;

  return (
    <div className="anm-prose text-[14.5px] leading-[1.7] text-[var(--ink)]">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          pre({ children }) {
            return <>{children}</>;
          },
          code({ className, children, ...props }) {
            const match = /language-([^\s]+)/.exec(className || '');
            const text = String(children ?? '');
            const isBlock = Boolean(match) || text.includes('\n');
            if (isBlock) {
              return <CodeBlock lang={match ? match[1] : 'text'} code={text} />;
            }
            return (
              <code
                {...props}
                className="rounded-md border border-[var(--line)] bg-[var(--surface-2)] px-1.5 py-0.5 mono text-[12.8px] text-[var(--ink)]"
              >
                {children}
              </code>
            );
          },
          table({ children }) {
            return (
              <div className="my-3.5 overflow-x-auto rounded-xl border border-[var(--line)]">
                <table className="w-full border-collapse text-left text-[13px] tabular">
                  {children}
                </table>
              </div>
            );
          },
          a({ href, children, ...props }) {
            return (
              <a
                {...props}
                href={href}
                target="_blank"
                rel="noreferrer"
                className="underline decoration-[var(--line-strong)] underline-offset-4 hover:decoration-[var(--ink)] text-[var(--ink)]"
              >
                {children}
              </a>
            );
          },
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}
