export const format = (value: number) => Number.isFinite(value) ? Number(value.toFixed(4)).toString() : '−∞'
export const vector = (values: number[]) => `[${values.map(format).join(', ')}]`
export function softmax(scores: number[]) {
  const peak = Math.max(...scores)
  const exp = scores.map(value => Math.exp(value - peak))
  const total = exp.reduce((sum, value) => sum + value, 0)
  return exp.map(value => value / total)
}

export function attention(q: number[], keys: number[][], values: number[][], position: number, causal: boolean) {
  const raw = keys.map(key => key.reduce((sum, value, i) => sum + value * q[i], 0))
  const scaled = raw.map(value => value / Math.sqrt(q.length))
  const masked = scaled.map((value, i) => causal && i > position ? -Infinity : value)
  const weights = softmax(masked)
  const contributions = values.map((row, i) => row.map(value => value * weights[i]))
  const result = values[0].map((_, i) => contributions.reduce((sum, row) => sum + row[i], 0))
  return { raw, scaled, masked, weights, contributions, result }
}

export type Control = { label: string; value: number; min?: number; max?: number; step?: number }
export type Exercise = { controls: Control[]; readouts: (values: number[]) => string[] }
const x: Control[] = [{ label: 'Input feature 1', value: 2 }, { label: 'Input feature 2', value: -1 }]
const logits: Control[] = [{ label: 'Logit A', value: 2 }, { label: 'Logit B', value: 1 }, { label: 'Logit C', value: -1 }]
const embeddings = [[0.3, -0.8], [0.1, 0.7], [-0.6, 0.2]]

export const exercises: Record<string, Exercise> = {
  block: {
    controls: [{ label: 'Input feature', value: 2 }, { label: 'Attention update', value: 0.5 }, { label: 'MLP update', value: -1 }],
    readouts: ([input, attentionUpdate, mlpUpdate]) => [
      `Attention branch update: ${format(attentionUpdate)}`, `First sum: ${format(input + attentionUpdate)}`,
      `MLP branch update: ${format(mlpUpdate)}`, `Block output: ${format(input + attentionUpdate + mlpUpdate)}`,
    ],
  },
  mlp: {
    controls: x,
    readouts: ([a, b]) => {
      const features = [a + b, a - b, -a + 2 * b]
      const activated = features.map(value => Math.max(0, value))
      return [vector(features), vector(activated), vector([activated[0] + activated[2], activated[1] - activated[2]])]
    },
  },
  layernorm: {
    controls: x,
    readouts: ([a, b]) => {
      const mean = (a + b) / 2
      const centered = [a - mean, b - mean]
      const divisor = Math.sqrt((centered[0] ** 2 + centered[1] ** 2) / 2 + 1e-5)
      return [vector(centered), format(divisor), vector(centered.map(value => value / divisor))]
    },
  },
  embedding: {
    controls: [{ label: 'Token ID', value: 0, min: 0, max: 2, step: 1 }],
    readouts: ([id]) => [`Token ID ${id}`, embeddings.map((row, i) => `${i}: ${vector(row)}`).join(' · '), vector(embeddings[id])],
  },
  residual: {
    controls: [...x, { label: 'Update feature 1', value: 1 }, { label: 'Update feature 2', value: 0.5 }],
    readouts: ([a, b, u, v]) => [vector([a, b]), vector([u, v]), vector([a + u, b + v])],
  },
  rmsnorm: {
    controls: x,
    readouts: ([a, b]) => {
      const divisor = Math.sqrt((a * a + b * b) / 2 + 1e-5)
      return [vector([a, b]), `√(mean(x²) + 0.00001) = ${format(divisor)}`, vector([a / divisor, b / divisor])]
    },
  },
  linear: {
    controls: x,
    readouts: ([a, b]) => [vector([a, b]), `W = [[2, 1], [1, −1]] → ${vector([2 * a + b, a - b])}`, `Bias [0.5, −0.5] → ${vector([2 * a + b + 0.5, a - b - 0.5])}`],
  },
  softmax: {
    controls: [...logits, { label: 'Temperature', value: 1, min: 0.1, max: 5 }],
    readouts: ([a, b, c, temperature]) => {
      const scaled = [a, b, c].map(value => value / temperature)
      const shifted = scaled.map(value => value - Math.max(...scaled))
      return [vector([a, b, c]), `Shifted scaled logits: ${vector(shifted)}`, vector(softmax(scaled))]
    },
  },
  loss: {
    controls: [...logits, { label: 'Target class (A=0, B=1, C=2)', value: 1, min: 0, max: 2, step: 1 }],
    readouts: ([a, b, c, target]) => {
      const scores = [a, b, c]
      const peak = Math.max(...scores)
      const loss = Math.log(scores.reduce((sum, score) => sum + Math.exp(score - peak), 0)) + peak - scores[target]
      return [`Target ${'ABC'[target]}, logits ${vector(scores)}`, `p(target) = ${format(softmax(scores)[target])}`, `Loss = ${format(loss)}`]
    },
  },
  gradient: {
    controls: [{ label: 'Starting weight', value: -2 }, { label: 'Learning rate', value: 0.1, min: 0, max: 2 }],
    readouts: ([weight, rate]) => {
      const gradient = 2 * (weight - 2)
      const next = weight - rate * gradient
      return [`L(${format(weight)}) = ${format((weight - 2) ** 2)}`, `dL/dw = ${format(gradient)}`, `New w = ${format(next)} · New loss = ${format((next - 2) ** 2)}`]
    },
  },
}
