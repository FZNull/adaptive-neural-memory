import { useEffect, useRef } from 'react';

interface DitherSigilProps {
  active: boolean;
  theme: 'dark' | 'light';
  size?: number;
}

// 4x4 Bayer ordered dithering threshold matrix (0..15 / 16)
const BAYER_4X4 = [
  [0, 8, 2, 10],
  [12, 4, 14, 6],
  [3, 11, 1, 9],
  [15, 7, 13, 5],
];

/**
 * Original dark-manga / underground terminal monochrome Bayer-dithered crest for ANM.
 * Renders a crisp ordered-halftone geometric neural ring + katana-aperture core on a
 * pixel grid (zero neon, zero gradients, GPU-free 2D canvas, honors prefers-reduced-motion).
 */
export function DitherSigil({ active, theme, size = 104 }: DitherSigilProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const cell = size >= 72 ? 2 : 1.5;
    const grid = Math.floor(size / cell);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    canvas.width = Math.round(size * dpr);
    canvas.height = Math.round(size * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let rafId = 0;
    let phase = 0;

    const draw = () => {
      ctx.clearRect(0, 0, size, size);
      const half = grid / 2;
      const fg = theme === 'dark' ? '#f4f4f2' : '#09090b';
      ctx.fillStyle = fg;

      const pulse = active ? 0.08 * Math.sin(phase * 2.2) : 0.03 * Math.sin(phase * 0.9);
      const rot = phase * (active ? 0.55 : 0.14);
      const cosR = Math.cos(rot);
      const sinR = Math.sin(rot);

      for (let gy = 0; gy < grid; gy++) {
        const ny = (gy + 0.5 - half) / half; // -1..1
        for (let gx = 0; gx < grid; gx++) {
          const nx = (gx + 0.5 - half) / half; // -1..1
          const r = Math.hypot(nx, ny);
          if (r > 0.99) continue;

          // Rotated coordinates for subtle geometric aperture blades
          const rx = nx * cosR - ny * sinR;
          const ry = nx * sinR + ny * cosR;
          const ang = Math.atan2(ry, rx);

          // 1) Outer halftone crest ring with manga crosshatch breaks
          const outerBand = Math.exp(-Math.pow((r - 0.84) / 0.11, 2));
          const ringCut = 0.72 + 0.28 * Math.cos(ang * 4);
          let lum = outerBand * ringCut * 0.92;

          // 2) Inner diamond/monolith frame (sharp geometric anime-cyber silhouette)
          const diamond = Math.abs(nx) * 0.92 + Math.abs(ny) * 1.08;
          const hoodBand = Math.exp(-Math.pow((diamond - 0.56) / 0.095, 2));
          lum = Math.max(lum, hoodBand * (0.86 + pulse));

          // 3) Diagonal slash bars (distinctive ANM dual-tier vector mark)
          const slashDist = Math.abs(nx * 0.74 - ny * 0.67);
          if (r < 0.72 && r > 0.24 && slashDist < 0.085) {
            lum = Math.max(lum, 0.82 - r * 0.25);
          }

          // 4) Central neural aperture core (hollow ring + crisp pupil)
          const coreRing = Math.exp(-Math.pow((r - 0.22) / 0.055, 2));
          const pupil = r < 0.085 ? (active ? 0.98 : 0.78) : 0;
          lum = Math.max(lum, coreRing * 0.95, pupil);

          // Carve crisp dark slit around core so silhouette reads like high-contrast ink
          if (r > 0.085 && r < 0.155) {
            lum *= 0.18;
          }

          const threshold = (BAYER_4X4[gy & 3][gx & 3] + 0.5) / 16;
          if (lum > threshold) {
            ctx.fillRect(gx * cell, gy * cell, cell - 0.25, cell - 0.25);
          }
        }
      }

      if (!reducedMotion) {
        phase += active ? 0.045 : 0.015;
        rafId = window.requestAnimationFrame(draw);
      }
    };

    draw();
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [active, theme, size]);

  return (
    <canvas
      ref={canvasRef}
      style={{ width: size, height: size }}
      className="block shrink-0"
      aria-hidden="true"
    />
  );
}

const PIXEL_ART = {
  terminal: [
    '###############',
    '#             #',
    '#  ##         #',
    '#    ##       #',
    '#      ##     #',
    '#    ##       #',
    '#  ##   ##### #',
    '#             #',
    '###############',
  ],
  tasks: [
    '  ###########  ',
    ' #           # ',
    ' # ##  ##### # ',
    ' #           # ',
    ' # ##  ##### # ',
    ' #           # ',
    ' # ##  ###   # ',
    ' #           # ',
    '  ###########  ',
  ],
  context: [
    '    #######    ',
    '  ##       ##  ',
    ' #   #####   # ',
    '#   #     #   #',
    '#   #  #  #   #',
    '#   #     #   #',
    ' #   #####   # ',
    '  ##       ##  ',
    '    #######    ',
  ],
} as const;

export type DitherEmptyKind = keyof typeof PIXEL_ART;

/**
 * Crisp monochrome pixel-dither empty state emblem (LocalMaxxer empty.ts spirit, ANM ink palette).
 */
export function DitherEmptyArt({
  kind,
  className = '',
}: {
  kind: DitherEmptyKind;
  className?: string;
}) {
  const rows = PIXEL_ART[kind];
  const step = 4;
  const w = rows[0].length * step;
  const h = rows.length * step;

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      width={w}
      height={h}
      aria-hidden="true"
      className={`block text-[var(--muted)] opacity-75 ${className}`}
    >
      {rows.map((row, y) =>
        Array.from(row).map((ch, x) =>
          ch === '#' ? (
            <rect
              key={`${x}_${y}`}
              x={x * step}
              y={y * step}
              width={step - 0.8}
              height={step - 0.8}
              fill="currentColor"
              fillOpacity={(x + y) % 2 === 0 ? 0.92 : 0.62}
            />
          ) : null,
        ),
      )}
    </svg>
  );
}
