import { clsx } from 'clsx';

interface WaveformOrbProps {
  active?: boolean;
  className?: string;
}

/**
 * ElevenLabs-inspired monochrome kinetic activity bars.
 * Pure CSS transform scaleY (GPU-composited), collapses gracefully under reduced motion.
 */
export function WaveformOrb({ active = false, className }: WaveformOrbProps) {
  return (
    <span
      aria-hidden="true"
      className={clsx('inline-flex h-3.5 items-center gap-[2.5px]', className)}
    >
      {[0, 1, 2, 3].map((i) => (
        <span
          key={i}
          className={clsx(
            'w-[2px] rounded-full bg-current transition-opacity duration-150',
            active ? 'anm-wave-bar opacity-90' : 'h-[3px] opacity-35',
          )}
          style={
            active
              ? {
                  animationDelay: `${i * 110}ms`,
                  height: i === 1 || i === 2 ? '12px' : '8px',
                }
              : undefined
          }
        />
      ))}
    </span>
  );
}
