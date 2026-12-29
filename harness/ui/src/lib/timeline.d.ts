import type { TrajectoryStep } from './api';

export interface PairedToolExecution {
  id: string;
  toolName: string;
  callStep?: TrajectoryStep;
  resultStep?: TrajectoryStep;
  running?: boolean;
}

export function pairToolSteps(
  steps: TrajectoryStep[],
  liveRunning?: boolean,
): PairedToolExecution[];
