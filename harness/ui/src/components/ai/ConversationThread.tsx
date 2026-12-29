import type { ReactNode } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { ArrowDown } from 'lucide-react';
import { useStickToBottom } from 'use-stick-to-bottom';

const EASE_OUT: [number, number, number, number] = [0.23, 1, 0.32, 1];

interface ConversationThreadProps {
  children: ReactNode;
  centered?: boolean;
}

/**
 * StackBlitz `use-stick-to-bottom` streaming conversation viewport (the exact primitive
 * powering Vercel AI Elements <Conversation>). Stays pinned while streaming, releases
 * immediately when the user scrolls up, and reveals a floating scroll-to-bottom pill.
 */
export function ConversationThread({ children, centered = false }: ConversationThreadProps) {
  const { scrollRef, contentRef, isAtBottom, scrollToBottom } = useStickToBottom({
    resize: 'smooth',
    initial: 'instant',
  });

  return (
    <div className="relative min-h-0 flex-1 overflow-hidden">
      <div
        ref={scrollRef}
        className="h-full overflow-y-auto px-5 pt-6 pb-12 sm:px-10"
      >
        <div
          ref={contentRef}
          className={
            centered
              ? 'mx-auto flex min-h-full max-w-[740px] flex-col justify-center'
              : 'mx-auto max-w-[740px]'
          }
        >
          {children}
        </div>
      </div>

      {/* Soft edge fade above composer so scrolling prose never hard-clips */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 bottom-0 h-12 bg-gradient-to-t from-[var(--canvas)] via-[var(--canvas)]/85 to-transparent"
      />

      <AnimatePresence>
        {!isAtBottom && !centered && (
          <motion.button
            key="scroll-bottom-btn"
            type="button"
            initial={{ opacity: 0, y: 10, scale: 0.94 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 8, scale: 0.94 }}
            transition={{ duration: 0.16, ease: EASE_OUT }}
            onClick={() => void scrollToBottom()}
            aria-label="Ir al final de la conversación"
            className="absolute bottom-4 left-1/2 z-20 inline-flex h-8 -translate-x-1/2 items-center gap-1.5 rounded-full border border-[var(--line-strong)] bg-[var(--surface)]/95 px-3 text-[12px] font-medium text-[var(--ink)] shadow-lg backdrop-blur-md hover:border-[var(--ink)] active:scale-[0.96] cursor-pointer"
          >
            <ArrowDown className="h-3.5 w-3.5" strokeWidth={1.75} />
            <span>Ir al final</span>
          </motion.button>
        )}
      </AnimatePresence>
    </div>
  );
}
