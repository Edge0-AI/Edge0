import { useEffect, useRef, useState } from 'react';
import { flushSync } from 'react-dom';
import { createRoot } from 'react-dom/client';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { fetch } from '@tauri-apps/plugin-http';
import { buildRequest, explainFailure, streamChat, type Message } from './chat';
import { validateServerPort, type GenerationPhase } from './conversation';
import { Icon, type IconName } from './Icon';
import { Chat } from './pages/Chat';
import { Models } from './pages/Models';
import { Status } from './pages/Status';
import { DeleteConversation } from './Workspace';
import { Service, type Health } from './pages/Service';
import { Settings as SettingsPage } from './pages/Settings';
import { defaultSettings, generateToken, resolveDefaultModel, temperatures, type Settings } from './state/settings';
import { contextDraft, nextContext, type ContextDraft } from './state/context';
import { groupHistory, newConversation, editAndResend, regenerate, title, type Archive, type Conversation } from './state/history';
import { aggregateTotals, emptyTotals, observeTotals, resetTotals, type SavedTotals } from './state/totals';
import { usePolling } from './state/polling';
import { ArchiveWrites, SettingsWrites, WriteQueue } from './state/persistence';
import { waitForHealth } from './state/health';
import { deviceLabel, parseInfo, type EngineStatus, type Inspection } from './status';
import { downloadBusy } from './download-logic';
import { LangProvider, resolveLang, translate, type Key } from './i18n';
import { deleteDownload, diskFree, measureDownload, pauseDownload, startDownload, useDownloads } from './download-host';
import { DownloadingBadge } from './download-view';
import { LoadingBanner } from './loading-banner';
import logo from '../src-tauri/icons/icon.png';
import 'streamdown/styles.css';
import './theme.css';
import './style.css';
type Page = 'chat' | 'models' | 'status' | 'service' | 'settings';
interface RunningService { url: string; pid: number; memory_warning?: string | null; }
interface AttachedService { url: string; pid: number; model: string; }
interface Model { id: string; context_length?: number; capabilities: { thinking: boolean; thinking_default: boolean }; }
/** A finished download stores its directory in the on-disk assets list. Take that list, leave every
 *  other field as the page currently holds it (including edits not saved yet), then inspect. */
export async function refreshDownloadedAssets(
  seen: number | null,
  generation: number,
  current: () => Settings,
  load: () => Promise<Settings>,
  adopt: (next: Settings) => void,
  inspect: (settings: Settings) => Promise<unknown>,
): Promise<Settings | undefined> {
  if (seen == null || generation === seen) return;
  const loaded = await load();
  const next = { ...current(), assets: [...loaded.assets] };
  adopt(next);
  await inspect(next);
  return next;
}
export function App() {
  const [settings, setSettings] = useState(defaultSettings), settingsRef = useRef(defaultSettings);
  const [page, setPage] = useState<Page>('chat'), [archives, setArchives] = useState<Archive[]>([]);
  const [conversation, setConversation] = useState(() => newConversation()), conversationRef = useRef(conversation);
  const [phase, setPhase] = useState<GenerationPhase>('idle'), [draft, setDraft] = useState('');
  const [service, setService] = useState<RunningService>(), [model, setModel] = useState<Model>(), [activePath, setActivePath] = useState(''), [loadingPath, setLoadingPath] = useState<string>();
  const [assets, setAssets] = useState<Inspection[]>([]), [status, setStatus] = useState<EngineStatus>(), [health, setHealth] = useState<Health>({});
  const [savedTotals, setSavedTotals] = useState<SavedTotals>(emptyTotals), totalsRef = useRef(savedTotals);
  const tokenRef = useRef('');
  const [token, setToken] = useState(''), [lanHost, setLanHost] = useState<string | null>(null), [portText, setPortText] = useState('18082'), [contextText, setContextText] = useState<ContextDraft>(() => contextDraft(null));
  const [initializing, setInitializing] = useState(true), [loading, setLoading] = useState(false), [unloading, setUnloading] = useState(false), [error, setError] = useState('');
  const runtimeSettings = useRef<Settings | null>(null);
  const controller = useRef<AbortController | null>(null), serviceEpoch = useRef(0), persistence = useRef(new WriteQueue());
  const settingsWrites = useRef(new SettingsWrites<Settings>(next => persistence.current.enqueue(() => invoke<void>('save_settings', { settings: next }))));
  const archiveWrites = useRef(new ArchiveWrites<Conversation>(persistence.current, conversation => invoke<void>('save_conversation', { id: conversation.id, conversation }), id => invoke<void>('delete_conversation', { id })));
  const [deleting, setDeleting] = useState(false), deletingRef = useRef(false);
  const busy = phase !== 'idle', disabled = busy || loading || initializing || deleting;
  const memoryWarning = service?.memory_warning ?? '';
  const lang = resolveLang(settings.language);
  const tr = (key: Key, vars?: Record<string, string | number>) => translate(lang, key, vars);
  const report = (failure: unknown) => setError(String(failure));
  function changeConversation(next: Conversation) { conversationRef.current = next; setConversation(next); }
  function remember(next: Conversation) {
    if (!next.messages.length || !archiveWrites.current.available(next.id)) return;
    setArchives(previous => [...previous.filter(a => a.id !== next.id), { id: next.id, conversation: next, error: null }]);
    void archiveWrites.current.save(next).catch(report);
  }
  function keepTotals(next: SavedTotals) { totalsRef.current = next; setSavedTotals(next); void persistence.current.enqueue(() => invoke<void>('save_totals', { totals: next })).catch(report); }
  async function inspect(next = settingsRef.current) { const result = await invoke<Inspection[]>('inspect_assets', { settings: next }); setAssets(result); return result; }
  function newChat(thinking = model?.capabilities.thinking_default ?? false, nextSettings = settingsRef.current) { if (busy || loading || deletingRef.current) return; remember(conversationRef.current); changeConversation(newConversation(nextSettings.system_prompt, thinking && !!model?.capabilities.thinking, activePath)); setDraft(''); setPage('chat'); setError(''); }
  useEffect(() => {
    let active = true;
    Promise.all([invoke<Settings>('load_settings'), invoke<Archive[]>('list_conversations'), invoke<SavedTotals | null>('load_totals'), invoke<string | null>('read_api_token'), invoke<string | null>('lan_address').catch(() => null)]).then(async ([stored, history, totals, storedToken, hostIp]) => {
      if (!active) return;
      const next = { ...defaultSettings, ...stored, port: stored.port ?? defaultSettings.port };
      setSettings(next); settingsRef.current = next; setPortText(next.port?.toString() ?? '18082'); setContextText(contextDraft(next.context)); setArchives(history); tokenRef.current = storedToken ?? ''; setToken(tokenRef.current); setLanHost(hostIp);
      if (totals?.version === 1 && totals.instances && totals.baselines) { totalsRef.current = totals; setSavedTotals(totals); }
      changeConversation(newConversation(next.system_prompt));
      const inspected = next.executable ? await inspect(next) : [];
      // Re-attach to a background service left running by a previous session without interrupting it.
      let attachedReady = false;
      const attached = await invoke<AttachedService | null>('attach_service').catch(() => null);
      if (active && attached) {
        try {
          const modelsResp = await fetch(attached.url + '/v1/models');
          if (modelsResp.ok) {
            const selected: Model | undefined = (await modelsResp.json()).data?.[0];
            if (active && selected?.capabilities) {
              attachedReady = true;
              runtimeSettings.current = next;
              setActivePath(attached.model);
              setModel(selected);
              setService({ url: attached.url, pid: attached.pid });
              const statusResp = await fetch(attached.url + '/status').catch(() => undefined);
              if (active && statusResp?.ok) {
                const st: EngineStatus = await statusResp.json();
                setStatus(st);
              }
            }
          }
        } catch {
          // Service not reachable on HTTP yet; fall through to auto-load default model.
        }
      }
      if (active && !attachedReady && next.executable) {
        const autoModel = resolveDefaultModel(inspected, next.default_model);
        if (autoModel) {
          setInitializing(false);
          void select(autoModel, undefined, next, true);
          return;
        }
      }
    }).catch(report).finally(() => { if (active) setInitializing(false); });
    return () => { active = false; controller.current?.abort(); settingsWrites.current.cancel(); };
  }, []);
  useEffect(() => {
    const media = matchMedia('(prefers-color-scheme: dark)');
    const apply = () => { document.documentElement.dataset.theme = settings.theme === 'system' ? media.matches ? 'dark' : 'light' : settings.theme; };
    apply(); media.addEventListener('change', apply); return () => media.removeEventListener('change', apply);
  }, [settings.theme]);
  async function readStatus() {
    if (!service) return;
    const epoch = serviceEpoch.current;
    try { const response = await fetch(service.url + '/status'); if (!response.ok) throw new Error(`Status failed (${response.status})`); const next: EngineStatus = await response.json(); if (epoch !== serviceEpoch.current) return; setStatus(next); keepTotals(observeTotals(totalsRef.current, next)); } catch (failure) { if (epoch === serviceEpoch.current) report(failure); }
  }
  usePolling(readStatus, !!service && (page === 'status' || page === 'service'));
  useEffect(() => {
    if (!service) return;
    let cancelled = false; const epoch = serviceEpoch.current;
    const timer = setInterval(() => { void invoke<{ running: boolean; detail: string }>('service_status').then(next => { if (!cancelled && epoch === serviceEpoch.current && !next.running) { controller.current?.abort(); serviceEpoch.current++; setService(undefined); setModel(undefined); setError(explainFailure(`The model service exited. ${next.detail}`, service.memory_warning ?? '')); } }).catch(report); }, 1500);
    return () => { cancelled = true; clearInterval(timer); };
  }, [service]);
  useEffect(() => {
    let alive = true;
    const unsubs: Array<() => void> = [];
    void Promise.all([
      listen<string>('tray-service-starting', event => {
        if (!alive) return;
        controller.current?.abort();
        serviceEpoch.current++;
        setError('');
        setService(undefined);
        setModel(undefined);
        setLoadingPath(event.payload);
        setLoading(true);
      }),
      listen<AttachedService>('tray-service-started', async event => {
        if (!alive) return;
        const started = event.payload;
        const epoch = ++serviceEpoch.current;
        try {
          const modelsResp = await fetch(started.url + '/v1/models');
          if (modelsResp.ok) {
            const selected: Model | undefined = (await modelsResp.json()).data?.[0];
            if (alive && epoch === serviceEpoch.current && selected?.capabilities) {
              runtimeSettings.current = settingsRef.current;
              setActivePath(started.model);
              setModel(selected);
              setService({ url: started.url, pid: started.pid });
              setError('');
              const statusResp = await fetch(started.url + '/status').catch(() => undefined);
              if (alive && epoch === serviceEpoch.current && statusResp?.ok) {
                setStatus(await statusResp.json());
              }
            }
          }
        } catch (failure) {
          if (alive) report(failure);
        } finally {
          if (alive) {
            setLoadingPath(undefined);
            setLoading(false);
          }
        }
      }),
      listen<string>('tray-service-failed', event => {
        if (!alive) return;
        setLoadingPath(undefined);
        setLoading(false);
        setError(explainFailure(event.payload, ''));
      }),
      listen('tray-service-stopped', () => {
        if (!alive) return;
        controller.current?.abort();
        serviceEpoch.current++;
        setLoadingPath(undefined);
        setLoading(false);
        setError('');
        setService(undefined);
        setModel(undefined);
        setStatus(previous => (previous ? { ...previous, current: null } : undefined));
      }),
    ]).then(fns => {
      if (!alive) fns.forEach(fn => fn());
      else unsubs.push(...fns);
    });
    return () => {
      alive = false;
      unsubs.forEach(fn => fn());
    };
  }, []);
  async function stopService() { if (busy) return; serviceEpoch.current++; setLoading(true); setUnloading(true); try { await invoke('stop_service'); setService(undefined); setModel(undefined); setStatus(previous => previous ? { ...previous, current: null } : undefined); } catch (failure) { report(failure); } finally { setLoading(false); setUnloading(false); } }
  async function ensureToken() { const current = tokenRef.current || generateToken(); if (!tokenRef.current) { await invoke('write_api_token', { token: current }); tokenRef.current = current; setToken(current); } return current; }
  async function select(path: string, restore?: Conversation, nextSettings = settingsRef.current, allowInit = false) {
    if (controller.current || busy || (!allowInit && initializing) || deletingRef.current) return;
    remember(conversationRef.current); setError(''); setLoadingPath(path); setLoading(true); serviceEpoch.current++; setService(undefined); setModel(undefined);
    const abort = new AbortController(); controller.current = abort;
    try {
      if (nextSettings.lan_access) await ensureToken();
      const started = await invoke<RunningService>('start_service', { settings: nextSettings, model: path }); abort.signal.throwIfAborted();
      await waitForHealth(fetch, started.url, abort.signal);
      const response = await fetch(started.url + '/v1/models', { signal: abort.signal }); if (!response.ok) throw new Error(`Model capabilities failed (${response.status})`);
      const selected: Model | undefined = (await response.json()).data?.[0]; if (!selected?.capabilities) throw new Error('The service does not provide model capabilities. Rebuild edge0-infer.');
      runtimeSettings.current = nextSettings; setActivePath(path); setModel(selected); setService(started); setStatus(undefined);
      // The sidebar shows the device from /status, which is otherwise polled only on the Status and Service pages.
      const loadedEpoch = serviceEpoch.current; void fetch(started.url + '/status').then(r => r.ok ? r.json() as Promise<EngineStatus> : undefined).then(next => { if (next && loadedEpoch === serviceEpoch.current) setStatus(next); }).catch(() => undefined);
      changeConversation(restore ?? newConversation(nextSettings.system_prompt, selected.capabilities.thinking && selected.capabilities.thinking_default, path)); setDraft(''); setPage('chat');
    } catch (failure) { if (!abort.signal.aborted) report(failure); await invoke('stop_service').catch(report); }
    finally { controller.current = null; setLoadingPath(undefined); setLoading(false); }
  }
  async function generate(history: Message[]) {
    if (!service || !model || busy || loading || initializing || controller.current || deletingRef.current) return;
    const base = conversationRef.current, id = base.id;
    const started = { ...base, messages: [...history, { role: 'assistant' as const, content: '' }], updatedAt: Date.now() };
    changeConversation(started); remember(started); setDraft(''); setError(''); setPhase('generating');
    const abort = new AbortController(); controller.current = abort; let failed = false;
    try { await streamChat(fetch, service.url, buildRequest(history, base.thinking, model.id, temperatures[settingsRef.current.generation_style], base.systemPrompt), abort.signal, message => {
      if (abort.signal.aborted || conversationRef.current.id !== id) return;
      const previous = conversationRef.current; changeConversation({ ...previous, messages: [...previous.messages.slice(0, -1), { ...message, reasoningExpanded: previous.messages.at(-1)?.reasoningExpanded }] });
    }); } catch (failure) { failed = true; if (!abort.signal.aborted) setError(explainFailure(failure, memoryWarning)); }
    finally {
      if (conversationRef.current.id === id) { const previous = conversationRef.current; const messages = previous.messages.map((message, index) => index === previous.messages.length - 1 ? { ...message, stopped: abort.signal.aborted, ...((failed || abort.signal.aborted) ? { metrics: undefined } : {}) } : message); const next = { ...previous, updatedAt: Date.now(), messages }; changeConversation(next); remember(next); }
      controller.current = null; setPhase('idle');
    }
  }
  function send(text: string) { if (text.trim()) void generate([...conversationRef.current.messages, { role: 'user', content: text.trim() }]); }
  function stop() { if (loading) { controller.current?.abort(); setLoadingPath(undefined); setLoading(false); void invoke('stop_service').catch(report); return; } if (phase !== 'generating' || !controller.current) return; flushSync(() => setPhase('stopping')); controller.current.abort(); }
  async function copy(text: string) { try { await navigator.clipboard.writeText(text); } catch { setError('Clipboard access was denied by the WebView.'); } }
  // Built-in chosen on the page: the backend knows the app's own edge0-infer (Settings > Engine and the Service
  // page's check read `executable`); take it from what it returns, keeping every other field the page holds.
  async function refillBuiltIn() { const stored = await invoke<Settings>('load_settings'); if (settingsRef.current.engine_source !== 'builtin' || !stored.executable) return; const merged = { ...settingsRef.current, executable: stored.executable }; settingsRef.current = merged; setSettings(merged); }
  async function saveSettings(next: Settings) { await settingsWrites.current.commit(next); }
  function updateSettings(next: Settings) {
    const previous = runtimeSettings.current; setSettings(next); settingsRef.current = next;
    settingsWrites.current.schedule(next, async () => { if (next.engine_source === 'builtin' && !next.executable) await refillBuiltIn(); if (previous && (previous.engine_source !== next.engine_source || (next.engine_source === 'custom' && previous.executable !== next.executable) || previous.device !== next.device || previous.prefill_device !== next.prefill_device || previous.port !== next.port)) await stopService(); }, report);
  }
  // Context length does not stop the service: the page offers Reload model while the loaded model runs with another setting.
  function changeContext(next: ContextDraft) { setContextText(next); const value = nextContext(settingsRef.current.context ?? null, next); if (value !== undefined) updateSettings({ ...settingsRef.current, context: value }); }
  function reloadModel() { const current = conversationRef.current; void select(activePath, current).then(() => setPage('settings')); }
  async function deleteArchive(id: string) {
    if (disabled || deletingRef.current) return;
    deletingRef.current = true; setDeleting(true);
    if (conversationRef.current.id === id) { changeConversation(newConversation(settingsRef.current.system_prompt, model?.capabilities.thinking_default ?? false, activePath)); setDraft(''); }
    try { await archiveWrites.current.remove(id); setArchives(previous => previous.filter(archive => archive.id !== id)); }
    catch (failure) { report(failure); }
    finally { deletingRef.current = false; setDeleting(false); }
  }
  async function pick(directory: boolean) { const chosen = await invoke<string | null>('choose_path', { directory }); return chosen?.replace(/[\\/]$/, '') || undefined; }
  async function addLocation() { try { const path = await pick(true); if (!path) return; const next = { ...settingsRef.current, assets: [...new Set([...settingsRef.current.assets, path])] }; await saveSettings(next); settingsRef.current = next; setSettings(next); await inspect(next); } catch (failure) { report(failure); } }
  async function removeLocation(path: string) { if (disabled || (service && assets.some(asset => asset.path === activePath && (asset.location ?? asset.path) === path))) return; try { const next = { ...settingsRef.current, assets: settingsRef.current.assets.filter(asset => asset !== path) }; await saveSettings(next); settingsRef.current = next; setSettings(next); setAssets(previous => previous.filter(asset => (asset.location ?? asset.path) !== path)); } catch (failure) { report(failure); } }
  async function healthCheck() { try { const info = parseInfo(await invoke<string>('engine_info', { executable: settingsRef.current.executable })); const assets = await inspect(); setHealth({ info, assets: assets.find(a => a.path === activePath) }); } catch (failure) { setHealth({ error: String(failure) }); } }
  async function network(nextToken = false) { if (disabled) return; try { if (nextToken) { const value = generateToken(); await invoke('write_api_token', { token: value }); tokenRef.current = value; setToken(value); } else if (!settingsRef.current.lan_access) await ensureToken(); const next = { ...settingsRef.current, lan_access: nextToken || !settingsRef.current.lan_access }; await saveSettings(next); settingsRef.current = next; setSettings(next); if (service && activePath) { const current = conversationRef.current; const previousPage = page; await select(activePath, current, next); setPage(previousPage); } } catch (failure) { report(failure); } }
  const downloads = useDownloads();
  const seenGeneration = useRef<number | null>(null);
  useEffect(() => {
    if (!downloads) return;
    const previous = seenGeneration.current;
    seenGeneration.current = downloads.generation;
    // The backend already wrote the new directory into settings.json. Reload assets before inspect
    // so this process scans it, without replacing settings fields the page has not saved yet.
    void refreshDownloadedAssets(previous, downloads.generation, () => settingsRef.current, () => invoke<Settings>('load_settings'), next => { settingsRef.current = next; setSettings(next); }, inspect).catch(report);
  }, [downloads]);
  const loaded = !!service && !!model;
  const defaultPath = resolveDefaultModel(assets, settings.default_model);
  const nav: [Page, string, IconName][] = [['chat', tr('nav.chat'), 'chat'], ['models', tr('nav.models'), 'box'], ['status', tr('nav.status'), 'pulse'], ['service', tr('nav.service'), 'server']];
  return <LangProvider lang={lang}><div className="app window"><aside className="sidebar"><div className="brand"><img className="logo" src={logo} alt="Edge0"/><div><b>Edge0 Chat</b><small>{tr('app.brandTagline')}</small></div></div><button className="new-chat" disabled={disabled} onClick={() => newChat()}><Icon name="plus"/>{tr('app.newChat')}</button><nav className="nav">{nav.map(([target, label, icon]) => <a key={target} className={page === target ? 'on' : ''} onClick={() => setPage(target)}><Icon name={icon}/>{label}{target === 'status' && busy && <span className="badge"><span className="dot busy"/>{tr('app.generating')}</span>}{target === 'models' && <DownloadingBadge active={downloadBusy(downloads?.jobs ?? [])}/>}</a>)}</nav><div className="history">{Object.entries(groupHistory(archives)).filter(([, entries]) => entries.length).map(([group, entries]) => <section key={group}><h6>{group}</h6>{entries.map(archive => <div key={archive.id} className={`thread${archive.id === conversation.id ? ' on' : ''}`}><button className="thread-title" disabled={disabled || !archive.conversation} title={archive.error ?? undefined} onClick={() => { if (!archive.conversation || disabled || deletingRef.current || !archiveWrites.current.available(archive.id)) return; remember(conversationRef.current); if (archive.conversation.modelPath && (!loaded || activePath !== archive.conversation.modelPath)) { void select(archive.conversation.modelPath, archive.conversation); } else { changeConversation(archive.conversation); setPage('chat'); setDraft(''); } }}>{archive.conversation ? title(archive.conversation.messages) : tr('app.unableToOpen')}</button><DeleteConversation disabled={disabled} onDelete={() => void deleteArchive(archive.id)}/></div>)}</section>)}</div><div className="side-foot">{loaded && <><span className="dot"/>{model.id} · {status?.model.device ? deviceLabel(status.model.device, status.engine.devices) : tr('app.deviceUnknown')}</>}<button className="icon-btn settings-link" title={tr('app.settings')} onClick={() => setPage('settings')}><Icon name="gear"/></button></div></aside><section className="main">{error && <div role="alert" className="error">{error}</div>}{memoryWarning && !error && <div role="alert" className="warning">{memoryWarning}</div>}{loading && <LoadingBanner unloading={unloading} cancel={stop}/>}
    {page === 'chat' && <Chat conversation={conversation} phase={phase} loaded={loaded} model={model?.id ?? ''} device={settings.device} capacity={model?.context_length} supported={model?.capabilities.thinking ?? false} draft={draft} setDraft={setDraft} send={send} stop={stop} newThinking={thinking => changeConversation({ ...conversation, thinking })} reasoningExpanded={(index, expanded) => { const next = { ...conversationRef.current, messages: conversationRef.current.messages.map((message, i) => i === index ? { ...message, reasoningExpanded: expanded } : message) }; changeConversation(next); if (!busy) remember(next); }} edit={(index, text) => { if (!disabled) void generate(editAndResend(conversationRef.current.messages, index, text)); }} redo={() => { if (!disabled) void generate(regenerate(conversationRef.current.messages)); }} copy={text => void copy(text)} models={() => setPage('models')}/>}
    {page === 'models' && <Models lang={lang} assets={assets} activePath={loaded ? activePath : undefined} loadingPath={loading && !unloading ? loadingPath : undefined} defaultPath={defaultPath} capacity={model?.context_length} disabled={disabled} load={path => void select(path)} cancelLoad={stop} unload={() => void stopService()} setDefault={path => updateSettings({ ...settingsRef.current, default_model: path })} chat={() => setPage('chat')} refresh={() => { void inspect().catch(report); }} add={() => void addLocation()} remove={path => void removeLocation(path)} download={downloads ? { platform: downloads.platform, saveDirectory: downloads.save_directory, jobs: downloads.jobs, measure: measureDownload, disk: diskFree, start: startDownload, pause: pauseDownload, remove: deleteDownload, browse: () => pick(true), report } : undefined}/>}
    {page === 'status' && <Status status={status} live={loaded} allTime={aggregateTotals(savedTotals)} reset={() => keepTotals(resetTotals(totalsRef.current))}/>}
    {page === 'service' && <Service status={status} running={loaded} disabled={disabled} lan={settings.lan_access} lanHost={lanHost} token={token} device={settings.device} health={health} assets={assets} activePath={loaded ? activePath : undefined} port={settings.port} keepInBackground={settings.keep_running_in_background} load={path => { const current = conversationRef.current; void select(path, current).then(() => setPage('service')); }} toggleBackground={() => updateSettings({ ...settingsRef.current, keep_running_in_background: !settingsRef.current.keep_running_in_background })} restart={() => { const current = conversationRef.current; void select(activePath, current).then(() => setPage('service')); }} stop={() => void stopService()} toggle={() => void network()} newToken={() => void network(true)} copy={text => void copy(text)} check={() => void healthCheck()}/>}
    {page === 'settings' && <SettingsPage settings={settings} port={portText} disabled={disabled} update={updateSettings} setPort={text => { setPortText(text); const valid = validateServerPort(text); if (valid.valid) updateSettings({ ...settingsRef.current, port: valid.port }); }} browse={() => { void pick(false).then(path => { if (path) updateSettings({ ...settingsRef.current, executable: path }); }).catch(report); }} context={{ draft: contextText, change: changeContext, running: loaded && runtimeSettings.current ? { model: model.id, setting: runtimeSettings.current.context ?? null, length: model.context_length } : undefined, reload: reloadModel }}/>}
  </section></div></LangProvider>;
}
if (typeof document !== 'undefined') {
  const root = document.getElementById('root');
  if (root) createRoot(root).render(<App/>);
}
