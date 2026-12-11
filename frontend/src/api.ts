export type Model = {
  id: string; repo: string; revision: string; family: string; license: string | null;
  gated: boolean; parameter_count: number; fp32_bytes: number; architecture: string;
}
export type Tensor = {
  name: string; shape: number[]; dtype: string; device: string; elements: number;
  bytes: number; aliases?: string[]; trainable?: boolean;
}
export type Component = {
  id: string; name: string; role: string; type: string; parent: string | null; children: string[];
  parameters: Tensor[]; buffers: Tensor[]; parameter_count: number;
  source: { module: string; class_name: string };
}
export type Graph = { version: number; root: string; nodes: Record<string, Component> }
export type Source = { file: string; line: number; text: string; truncated: boolean }
export type Resources = { cpu_count: number; memory_total: number; memory_available: number; disk_available: number }
export async function api<T>(path: string, body?: object): Promise<T> {
  const response = await fetch('/api/v1' + path, body ? {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  } : undefined)
  if (!response.ok) {
    const error = await response.json().catch(() => ({}))
    throw new Error(typeof error.detail === 'string' ? error.detail : `Request failed (${response.status})`)
  }
  return response.json()
}
export const count = (value: number) => Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 2 }).format(value)
export const memory = (value: number) => value >= 2 ** 30 ? `${(value / 2 ** 30).toFixed(1)} GiB` : `${(value / 2 ** 20).toFixed(1)} MiB`
