import type { LanguageSetting } from '../i18n';

export interface PartialDownload { id: string; directory: string; }
/** `builtin`: the edge0-infer shipped with the app (the backend fills `executable` in, never saves it); `custom`: `executable` as chosen. */
export type EngineSource = 'builtin' | 'custom';
export interface Settings { engine_source: EngineSource; executable: string; assets: string[]; device: string; prefill_device: string; port: number | null; context: number | null; theme: 'system' | 'light' | 'dark'; language: LanguageSetting; generation_style: 'precise' | 'balanced' | 'creative'; system_prompt: string; lan_access: boolean; keep_running_in_background: boolean; default_model: string; download_directory: string; partial_downloads: PartialDownload[]; settings_version: number; }
export const defaultSettings: Settings = { engine_source: 'builtin', executable: '', assets: [], device: 'cpu', prefill_device: '', port: 18082, context: 524288, theme: 'system', language: 'system', generation_style: 'precise', system_prompt: '', lan_access: false, keep_running_in_background: true, default_model: '', download_directory: '', partial_downloads: [], settings_version: 1 };
export function resolveDefaultModel(assets: { path: string; ok?: boolean }[], configured?: string): string | undefined {
  const okAssets = assets.filter(a => a.ok !== false);
  const trimmed = configured?.trim();
  if (trimmed) {
    const exact = okAssets.find(a => a.path === trimmed);
    if (exact) return exact.path;
  }
  const preferred = okAssets.find(a => a.path.toLowerCase().includes('edge0-145b-nvfp4'));
  return preferred?.path ?? okAssets[0]?.path;
}
export const temperatures = { precise: 1.0, balanced: 1.0, creative: 1.0 } as const;
export function generateToken(random: Pick<Crypto, 'getRandomValues'> = crypto): string {
  const bytes = random.getRandomValues(new Uint8Array(32));
  return 'e0_sk_' + btoa(String.fromCharCode(...bytes)).replaceAll('+', '-').replaceAll('/', '_').replaceAll('=', '');
}
export const maskToken = (token: string) => token ? `e0_sk_${'•'.repeat(20)}${token.slice(-4)}` : '';
