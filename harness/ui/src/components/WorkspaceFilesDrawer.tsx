import { useEffect, useState } from 'react';
import { ChevronRight, FileText, Folder, RefreshCw, X } from 'lucide-react';
import { toast } from 'sonner';
import { api } from '../lib/api';

interface WorkspaceFilesDrawerProps {
  open: boolean;
  workspaceDir: string;
  onClose: () => void;
}

interface ParsedEntry {
  kind: 'dir' | 'file';
  size: number;
  name: string;
}

function parseFsList(output: string): ParsedEntry[] {
  return output
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => {
      const m = line.match(/^(dir|file)\s+(\d+)\s+(.+)$/);
      if (!m) return null;
      return { kind: m[1] as 'dir' | 'file', size: Number(m[2]), name: m[3].trim() };
    })
    .filter((x): x is ParsedEntry => x !== null)
    .sort((a, b) => (a.kind === b.kind ? a.name.localeCompare(b.name) : a.kind === 'dir' ? -1 : 1));
}

export function WorkspaceFilesDrawer({ open, workspaceDir, onClose }: WorkspaceFilesDrawerProps) {
  const [subpath, setSubpath] = useState('');
  const [entries, setEntries] = useState<ParsedEntry[]>([]);
  const [loading, setLoading] = useState(false);
  const [selectedFile, setSelectedFile] = useState<string | null>(null);
  const [fileContent, setFileContent] = useState('');

  const loadDir = async (rel: string) => {
    setLoading(true);
    try {
      const res = await api.runToolDirect('fs_list', { subpath: rel }, undefined, workspaceDir);
      if (res.ok) {
        setEntries(parseFsList(res.output));
        setSubpath(rel);
      } else {
        toast.error(res.output);
      }
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Error leyendo workspace');
    } finally {
      setLoading(false);
    }
  };

  const openFile = async (relPath: string) => {
    setSelectedFile(relPath);
    try {
      const res = await api.runToolDirect('fs_read', { path: relPath }, undefined, workspaceDir);
      setFileContent(res.output);
    } catch (e) {
      setFileContent(e instanceof Error ? e.message : 'Error leyendo archivo');
    }
  };

  useEffect(() => {
    if (open) {
      void loadDir('');
    }
  }, [open, workspaceDir]);

  if (!open) return null;

  const parentSubpath = subpath.includes('/')
    ? subpath.slice(0, subpath.lastIndexOf('/'))
    : '';

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-5 backdrop-blur-xs"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Explorador de archivos del workspace"
    >
      <div
        className="flex h-[80vh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl border border-[var(--line-strong)] bg-[var(--canvas)] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between gap-3 border-b border-[var(--line)] px-5 py-3.5">
          <div className="min-w-0">
            <div className="text-[14px] font-semibold text-[var(--ink)]">
              Explorador de Workspace
            </div>
            <div className="mono text-[12px] text-[var(--subtle)] truncate">
              {workspaceDir}
              {subpath ? `\\${subpath.replace(/\//g, '\\')}` : ''}
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => void loadDir(subpath)}
              className="anm-btn anm-btn-sm anm-btn-ghost"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} strokeWidth={1.75} />
              <span>Actualizar</span>
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Cerrar explorador"
              className="anm-btn anm-btn-sm anm-btn-ghost"
            >
              <X className="h-4 w-4" strokeWidth={1.75} />
            </button>
          </div>
        </div>

        <div className="grid min-h-0 flex-1 grid-cols-12">
          <div className="col-span-4 overflow-y-auto border-r border-[var(--line)] p-3">
            {subpath && (
              <button
                type="button"
                onClick={() => void loadDir(parentSubpath)}
                className="mb-1 flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-[12.5px] text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] border-0 bg-transparent cursor-pointer"
              >
                <ChevronRight className="h-3.5 w-3.5 rotate-180" strokeWidth={1.75} />
                <span>.. (subir)</span>
              </button>
            )}
            <div className="space-y-0.5">
              {entries.map((entry) => {
                const fullRel = subpath ? `${subpath}/${entry.name}` : entry.name;
                const active = selectedFile === fullRel;
                return (
                  <button
                    key={fullRel}
                    type="button"
                    onClick={() =>
                      entry.kind === 'dir' ? void loadDir(fullRel) : void openFile(fullRel)
                    }
                    className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-left text-[13px] border-0 cursor-pointer ${
                      active
                        ? 'bg-[var(--pill-active-bg)] text-[var(--pill-active-ink)]'
                        : 'bg-transparent text-[var(--ink)] hover:bg-[var(--surface-2)]'
                    }`}
                  >
                    <span className="flex min-w-0 items-center gap-2">
                      {entry.kind === 'dir' ? (
                        <Folder className="h-3.5 w-3.5 shrink-0 opacity-75" strokeWidth={1.75} />
                      ) : (
                        <FileText className="h-3.5 w-3.5 shrink-0 opacity-65" strokeWidth={1.75} />
                      )}
                      <span className="truncate">{entry.name}</span>
                    </span>
                    {entry.kind === 'file' && (
                      <span className="mono text-[11.5px] text-[var(--subtle)] tabular shrink-0">
                        {entry.size >= 1024 ? `${(entry.size / 1024).toFixed(1)}K` : `${entry.size}B`}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="col-span-8 flex min-h-0 flex-col bg-[var(--inset)]">
            <div className="border-b border-[var(--line)] px-4 py-2.5 mono text-[12px] text-[var(--muted)]">
              {selectedFile ?? 'Selecciona un archivo para inspeccionar su contenido'}
            </div>
            <pre className="m-0 flex-1 overflow-auto p-4 mono text-[12.5px] leading-relaxed text-[var(--ink)] whitespace-pre-wrap">
              {fileContent || 'Sin archivo seleccionado.'}
            </pre>
          </div>
        </div>
      </div>
    </div>
  );
}
