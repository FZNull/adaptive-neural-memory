import { useEffect, useRef } from 'react';

interface DotSphereProps {
  active: boolean;
  theme: 'dark' | 'light';
  size?: number;
}

/**
 * Lightweight 3D Fibonacci dot-sphere canvas (monochrome, GPU-free 2D projection).
 * Orbits calmly in Standby, accelerates slightly when executing, and renders static
 * when `prefers-reduced-motion: reduce` is enabled.
 */
export function DotSphere({ active, theme, size = 76 }: DotSphereProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Precompute 136 points on a Fibonacci sphere
    const N = 136;
    const pts: [number, number, number][] = [];
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    for (let i = 0; i < N; i++) {
      const y = 1 - (i / (N - 1)) * 2;
      const r = Math.sqrt(Math.max(0, 1 - y * y));
      const theta = goldenAngle * i;
      pts.push([Math.cos(theta) * r, y, Math.sin(theta) * r]);
    }

    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let rafId = 0;
    let angle = 0.4;

    const draw = () => {
      ctx.clearRect(0, 0, size, size);
      const cx = size / 2;
      const cy = size / 2;
      const radius = size * 0.41;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle);
      const tilt = 0.28;
      const cosT = Math.cos(tilt);
      const sinT = Math.sin(tilt);

      const baseRgb = theme === 'dark' ? '235, 238, 244' : '18, 20, 24';

      for (let i = 0; i < N; i++) {
        const [x0, y0, z0] = pts[i];
        // Rotate around Y then slight X tilt
        const x1 = x0 * cosA - z0 * sinA;
        const z1 = x0 * sinA + z0 * cosA;
        const y2 = y0 * cosT - z1 * sinT;
        const z2 = y0 * sinT + z1 * cosT;

        const depth = (z2 + 1.25) / 2.25; // 0.11 .. 1.0
        const px = cx + x1 * radius;
        const py = cy + y2 * radius;
        const dotR = 0.55 + depth * (active ? 1.15 : 0.9);
        const alpha = 0.14 + depth * (active ? 0.82 : 0.68);

        ctx.fillStyle = `rgba(${baseRgb}, ${alpha.toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(px, py, dotR, 0, Math.PI * 2);
        ctx.fill();
      }

      if (!reducedMotion) {
        angle += active ? 0.022 : 0.0055;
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
