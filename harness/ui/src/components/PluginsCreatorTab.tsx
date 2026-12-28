import { useState } from 'react';
import { Play, Plus, Puzzle, Trash2 } from 'lucide-react';
import { toast } from 'sonner';
import { api, type PluginDescriptor, type ToolExecutionResult } from '../lib/api';

interface PluginsCreatorTabProps {
  plugins: PluginDescriptor[];
  activeSessionId?: string;
  workspaceDir: string;
  onPluginsChange: (list: PluginDescriptor[]) => void;
  onToolExecuted: () => Promise<void>;
}

const TEMPLATES = [
  {
    id: 'custom.git_status',
    name: 'Inspector Git',
    description: 'Muestra rama activa y archivos modificados en el repositorio.',
    tool_name: 'git_status_short',
    tool_description: 'Devuelve git status --short del workspace.',
    command_template: 'git status --short',
  },
  {
    id: 'custom.py_env',
    name: 'Entorno Python',
    description: 'Verifica versión de Python y paquetes instalados.',
    tool_name: 'python_env_info',
    tool_description: 'Inspecciona python --version y directorio actual.',
    command_template: 'python --version; Get-Location',
  },
];

export function PluginsCreatorTab({
  plugins,
  activeSessionId,
  workspaceDir,
  onPluginsChange,
  onToolExecuted,
}: PluginsCreatorTabProps) {
  const [id, setId] = useState('');
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [toolName, setToolName] = useState('');
  const [toolDesc, setToolDesc] = useState('');
  const [command, setCommand] = useState('');
  const [lastResult, setLastResult] = useState<ToolExecutionResult | null>(null);
  const [testingTool, setTestingTool] = useState<string | null>(null);

  const handleToggle = async (plugin: PluginDescriptor) => {
    try {
      const next = await api.togglePlugin(plugin.id, !plugin.enabled);
      onPluginsChange(next);
      toast.success(`${plugin.name} ${!plugin.enabled ? 'activado' : 'desactivado'}.`);
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Error cambiando estado del plugin');
    }
  };

  const handleDelete = async (pluginId: string) => {
    try {
      const next = await api.deletePlugin(pluginId);
      onPluginsChange(next);
      toast.success(`Plugin ${pluginId} eliminado.`);
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Error eliminando plugin');
    }
  };

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      await api.createPlugin({
        id: id.trim(),
        name: name.trim(),
        description: description.trim(),
        tool_name: toolName.trim(),
        tool_description: toolDesc.trim(),
        command_template: command.trim(),
      });
      const list = await api.listPlugins();
      onPluginsChange(list);
      setId('');
      setName('');
      setDescription('');
      setToolName('');
      setToolDesc('');
      setCommand('');
      toast.success('Plugin personalizado creado y montado en el agente.');
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Error creando plugin');
    }
  };

  const handleTestTool = async (tName: string) => {
    setTestingTool(tName);
    try {
      const defaultArgs: Record<string, unknown> =
        tName === 'fs_list'
          ? { subpath: '' }
          : tName === 'fs_search'
            ? { query: 'SpecGate' }
            : tName === 'hf_search_gguf'
              ? { query: 'Qwen3-30B-A3B' }
              : tName === 'shell_exec'
                ? { command: 'Get-Date' }
                : {};
      const res = await api.runToolDirect(tName, defaultArgs, activeSessionId, workspaceDir);
      setLastResult(res);
      await onToolExecuted();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Error ejecutando herramienta');
    } finally {
      setTestingTool(null);
    }
  };

  return (
    <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
      {/* Left: Installed & Built-in Plugins */}
      <div className="space-y-4 lg:col-span-7 lg:border-r lg:border-[var(--line)] lg:pr-8">
        <div>
          <h2 className="m-0 text-[16px] font-semibold text-[var(--ink)]">
            Arquitectura de plugins ({plugins.length})
          </h2>
          <p className="mt-1 m-0 text-[13px] text-[var(--muted)]">
            Activa, desactiva o prueba cada capacidad del agente en tiempo real.
          </p>
        </div>

        <div className="divide-y divide-[var(--line)] border-t border-[var(--line)]">
          {plugins.map((p) => (
            <div key={p.id} className="py-4">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <Puzzle className="h-4 w-4 text-[var(--ink)]" strokeWidth={1.75} />
                    <span className="text-[14.5px] font-semibold text-[var(--ink)]">{p.name}</span>
                    <span className="mono text-[11.5px] text-[var(--subtle)]">{p.id}</span>
                    {!p.builtin && (
                      <span className="bg-[var(--surface-2)] px-1.5 py-0.5 text-[11px] font-medium text-[var(--ink)]">
                        Creator
                      </span>
                    )}
                  </div>
                  <p className="mt-1 m-0 text-[13px] text-[var(--muted)]">{p.description}</p>
                </div>

                <div className="flex shrink-0 items-center gap-2">
                  <button
                    type="button"
                    onClick={() => void handleToggle(p)}
                    className={`anm-btn anm-btn-sm ${p.enabled ? 'anm-btn-primary' : ''}`}
                  >
                    {p.enabled ? 'Activo' : 'Inactivo'}
                  </button>
                  {!p.builtin && (
                    <button
                      type="button"
                      onClick={() => void handleDelete(p.id)}
                      aria-label={`Eliminar ${p.name}`}
                      className="anm-btn anm-btn-sm"
                    >
                      <Trash2 className="h-3.5 w-3.5" strokeWidth={1.75} />
                    </button>
                  )}
                </div>
              </div>

              <div className="mt-3 flex flex-wrap gap-2">
                {p.tools.map((t) => (
                  <button
                    key={t.name}
                    type="button"
                    disabled={!p.enabled || testingTool === t.name}
                    onClick={() => void handleTestTool(t.name)}
                    className="inline-flex min-h-[30px] items-center gap-1.5 rounded-lg border border-[var(--line)] bg-transparent px-2.5 mono text-[12px] text-[var(--ink)] hover:border-[var(--ink)] disabled:opacity-40 cursor-pointer"
                    title={t.description}
                  >
                    <Play className="h-3 w-3" strokeWidth={1.75} />
                    <span>{testingTool === t.name ? 'Ejecutando…' : t.name}</span>
                  </button>
                ))}
              </div>
            </div>
          ))}
        </div>

        {lastResult && (
          <div className="border-t border-[var(--line)] pt-4">
            <div className="flex items-center justify-between text-[12.5px]">
              <span className="font-semibold text-[var(--ink)] mono">
                Salida directa: {lastResult.tool_name} ({lastResult.ok ? 'OK' : 'ERROR'})
              </span>
              <span className="mono text-[var(--subtle)] tabular">{lastResult.duration_ms} ms</span>
            </div>
            <pre className="mt-2 max-h-56 overflow-auto bg-[var(--surface-2)] p-3 mono text-[12px] text-[var(--muted)] whitespace-pre-wrap">
              {lastResult.output}
            </pre>
          </div>
        )}
      </div>

      {/* Right: Creator Mode — Author & Mount Custom Plugins Live */}
      <div className="space-y-4 lg:col-span-5">
        <div>
          <h2 className="m-0 text-[16px] font-semibold text-[var(--ink)]">Creator Mode</h2>
          <p className="mt-1 m-0 text-[13px] text-[var(--muted)]">
            Extiende el harness desde dentro creando herramientas nativas persistentes en JSON.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          {TEMPLATES.map((tpl) => (
            <button
              key={tpl.id}
              type="button"
              onClick={() => {
                setId(tpl.id);
                setName(tpl.name);
                setDescription(tpl.description);
                setToolName(tpl.tool_name);
                setToolDesc(tpl.tool_description);
                setCommand(tpl.command_template);
              }}
              className="min-h-[30px] rounded-lg border border-[var(--line)] bg-transparent px-2.5 text-[12px] text-[var(--muted)] hover:border-[var(--ink)] hover:text-[var(--ink)] cursor-pointer"
            >
              Plantilla: {tpl.name}
            </button>
          ))}
        </div>

        <form onSubmit={handleCreate} className="space-y-3 border-t border-[var(--line)] pt-4">
          <div className="grid grid-cols-2 gap-3">
            <input
              required
              value={id}
              onChange={(e) => setId(e.target.value)}
              placeholder="ID (ej. custom.lint)"
              className="anm-input !min-h-[38px] text-[13.5px] mono"
            />
            <input
              required
              value={toolName}
              onChange={(e) => setToolName(e.target.value)}
              placeholder="Herramienta (ej. run_lint)"
              className="anm-input !min-h-[38px] text-[13.5px] mono"
            />
          </div>
          <input
            required
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Nombre visible del plugin"
            className="anm-input !min-h-[38px] w-full text-[13.5px]"
          />
          <input
            required
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="Qué hace este plugin"
            className="anm-input !min-h-[38px] w-full text-[13.5px]"
          />
          <input
            required
            value={toolDesc}
            onChange={(e) => setToolDesc(e.target.value)}
            placeholder="Descripción para que el modelo sepa cuándo llamarlo"
            className="anm-input !min-h-[38px] w-full text-[13.5px]"
          />
          <textarea
            required
            rows={3}
            value={command}
            onChange={(e) => setCommand(e.target.value)}
            placeholder="Comando PowerShell (usa $env:ANM_TOOL_INPUT para recibir parámetros)"
            className="anm-input w-full py-2 mono text-[12.5px]"
          />
          <button type="submit" className="anm-btn anm-btn-primary w-full">
            <Plus className="h-4 w-4" strokeWidth={1.75} />
            <span>Montar plugin en el harness</span>
          </button>
        </form>
      </div>
    </div>
  );
}
