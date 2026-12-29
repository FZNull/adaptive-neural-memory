export type FidelityMode = 'precision' | 'balanced' | 'fast' | 'turbo';

export interface FidelityMetaItem {
  id: FidelityMode;
  label: string;
  badge: string;
  shortDesc: string;
  vramPct: number;
  ramPct: number;
  nvmePct: number;
  humanevalPass: string;
  humanevalSpeed: string;
  nvmeSpeed: string;
  gateSummary: string;
}

export declare const FIDELITY_META: Record<FidelityMode, FidelityMetaItem>;
export declare function describeModelCompat(model: {
  model_kind?: string;
  architecture?: string;
  quant_label?: string;
  estimated_bpw?: number;
  anm_capable?: boolean;
  supported_by_engine?: boolean;
} | null | undefined): { tag: string; tone: 'strong' | 'subtle' | 'muted' };
export declare function formatBytes(bytes: number): string;
export declare function formatMibAsGib(mib: number): string;
export declare function parseThinkingContent(raw: string): { thinking: string; content: string };
export declare function filterModels<
  T extends {
    display_name: string;
    file_name: string;
    architecture: string;
    quant_label: string;
    model_kind: string;
  },
>(models: T[], kindFilter: 'all' | 'moe' | 'dense' | 'aux', searchQuery: string): T[];
export declare function formatCompactCount(n: number): string;
export declare function formatEta(seconds: number | null | undefined): string;
export declare function splitRepoId(repoId: string): { org: string; name: string };
export declare function formatShardBadge(shardCount: number, currentShard?: number): string;
export declare function groupHfFiles<
  T extends {
    is_auxiliary?: boolean;
    fit: { memory_tier: string; fits_disk: boolean };
    probe?: { is_auxiliary?: boolean; supported_by_engine?: boolean } | null;
  },
>(files: T[]): { recommended: T[]; nvme: T[]; other: T[] };
