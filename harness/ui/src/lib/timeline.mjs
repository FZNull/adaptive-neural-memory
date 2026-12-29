/**
 * Pairs sequential tool_call + tool_result steps into one unified execution entry.
 * Pure module so it stays unit-testable under Node without DOM/Vite bundling.
 */
export function pairToolSteps(steps, liveRunning = false) {
  const out = [];
  for (let i = 0; i < steps.length; i++) {
    const s = steps[i];
    if (s.kind === 'tool_call') {
      const next = steps[i + 1];
      if (next && next.kind === 'tool_result' && (!s.tool_name || next.tool_name === s.tool_name)) {
        out.push({
          id: `tool_${s.seq}_${next.seq}`,
          toolName: s.tool_name || next.tool_name || s.title,
          callStep: s,
          resultStep: next,
          running: false,
        });
        i += 1;
      } else {
        out.push({
          id: `tool_${s.seq}`,
          toolName: s.tool_name || s.title,
          callStep: s,
          running: liveRunning && i === steps.length - 1,
        });
      }
    } else if (s.kind === 'tool_result') {
      out.push({
        id: `tool_res_${s.seq}`,
        toolName: s.tool_name || s.title,
        resultStep: s,
        running: false,
      });
    }
  }
  return out;
}
