import type { Graph } from './api'

export type Step = { id: string; title: string; detail: string; x: number; row: number; module?: string; open?: string }
export type Link = { from: string; to: string; tensor: string; skip?: boolean }
export type View = { steps: Step[]; links: Link[] }

export function diagramModel(graph: Graph) {
  const modelType = graph.nodes[graph.root]?.type
  const blockTypes: Record<string, string> = {
    GPT2LMHeadModel: 'GPT2Block',
    LlamaForCausalLM: 'LlamaDecoderLayer',
    Qwen2ForCausalLM: 'Qwen2DecoderLayer',
    Qwen3ForCausalLM: 'Qwen3DecoderLayer',
  }
  const blockType = blockTypes[modelType]
  if (!blockType) return null
  const gpt = modelType === 'GPT2LMHeadModel'
  const qwen = modelType === 'Qwen2ForCausalLM' || modelType === 'Qwen3ForCausalLM'
  const blocks = (graph.nodes[gpt ? 'transformer.h' : 'model.layers']?.children ?? [])
    .map(id => graph.nodes[id]).filter(node => node?.type === blockType)
    .sort((a, b) => Number(a.name) - Number(b.name))
  return blocks.length ? { gpt, qwen, blocks } : null
}

export type AttentionConfig = { layer_types?: string[]; sliding_window?: number | null }

export function makeDiagram(graph: Graph, blockId: string, level: 'model' | 'block' | 'attention', config?: AttentionConfig): View {
  const model = diagramModel(graph)
  if (!model) return { steps: [], links: [] }
  const { gpt, qwen, blocks } = model
  const block = blocks.find(item => item.id === blockId) ?? blocks[0]
  const attention = `${block.id}.${gpt ? 'attn' : 'self_attn'}`
  const qkNorm = Boolean(graph.nodes[`${attention}.q_norm`] && graph.nodes[`${attention}.k_norm`])
  const sliding = config?.layer_types?.[Number(block.name)] === 'sliding_attention'
  const embedding = gpt ? 'transformer.wte' : 'model.embed_tokens'
  const weight = graph.nodes[embedding]?.parameters.find(parameter => parameter.name === 'weight')
  const hidden = `[B, T, ${weight?.shape[1] ?? 'C'}]`
  const head = '[B, H, T, D]'
  const scores = '[B, H, T, T]'
  const steps: Step[] = []
  const links: Link[] = []
  function step(id: string, title: string, row: number, detail: string, module?: string, x = 0, open?: string) {
    steps.push({ id, title, row, detail, module: module && graph.nodes[module] ? module : undefined, x, open })
  }
  function link(from: string, to: string, tensor = hidden, skip = false) { links.push({ from, to, tensor, skip }) }
  function chain(ids: string[], tensor = hidden) { ids.slice(1).forEach((id, i) => link(ids[i], id, tensor)) }

  if (level === 'model') {
    const offset = gpt ? 2 : 0
    step('prompt', 'Prompt', 0, 'The text supplied to the generation pipeline.')
    step('tokenizer', 'Tokenizer', 1, 'Converts prompt text to token IDs outside the neural network.')
    step('embed', 'Token embeddings', 2, 'Looks up a learned vector for each token ID.', embedding)
    link('prompt', 'tokenizer', 'text')
    link('tokenizer', 'embed', '[B, T] token IDs')
    if (gpt) {
      step('position-ids', 'Position IDs', 1, 'The model derives position indices for the input sequence.', undefined, 265)
      step('positions', 'Position embeddings', 2, 'Looks up learned vectors using position IDs.', 'transformer.wpe', 265)
      step('sum-embed', 'Add embeddings', 3, 'Adds the token and position vectors.')
      step('drop', 'Embedding dropout', 4, 'Dropout is an identity during evaluation.', 'transformer.drop')
      link('position-ids', 'positions', '[B or 1, T]')
      chain(['embed', 'sum-embed', 'drop'])
      link('positions', 'sum-embed', '[B, T, C] position vectors')
    }
    step('blocks', `${blocks.length} transformer blocks`, 3 + offset, 'Each numbered block receives the previous block’s output. Open the stack to choose a block.', undefined, 0, 'block')
    step('norm', gpt ? 'Final LayerNorm' : 'Final RMSNorm', 4 + offset, 'Normalizes the output of the final block.', gpt ? 'transformer.ln_f' : 'model.norm')
    step('head', 'Language model head', 5 + offset, 'Projects hidden states to vocabulary scores.', 'lm_head')
    step('decode', 'Next-token selection', 6 + offset, 'Generation selects from the final position’s logits and decodes token IDs to text.')
    chain([gpt ? 'drop' : 'embed', 'blocks', 'norm', 'head'])
    link('head', 'decode', `[B, S, ${weight?.shape[0] ?? 'V'}] logits`)
  } else if (level === 'block') {
    step('in', 'Block input', 0, 'Hidden states from the embedding stage or preceding block.')
    step('norm1', gpt ? 'LayerNorm 1' : 'Pre-attention RMSNorm', 1, 'Normalizes the original block input.', `${block.id}.${gpt ? 'ln_1' : 'input_layernorm'}`)
    step('attn', 'Causal self-attention', 2, 'Mixes information from current and earlier token positions.', attention, 0, 'attention')
    step('add1', 'Add attention residual', 3, 'Adds the attention result to the original block input.')
    step('norm2', gpt ? 'LayerNorm 2' : 'Post-attention RMSNorm', 4, 'Normalizes the first residual sum.', `${block.id}.${gpt ? 'ln_2' : 'post_attention_layernorm'}`)
    step('mlp', 'Feed-forward network', 5, 'Transforms each token position independently.', `${block.id}.mlp`)
    step('add2', 'Add MLP residual', 6, 'Adds the MLP result to the first residual sum.')
    step('out', 'Block output', 7, 'Passes the updated hidden states to the next block or to final normalization.')
    chain(['in', 'norm1', 'attn', 'add1', 'norm2', 'mlp', 'add2', 'out'])
    link('in', 'add1', 'skip · block input', true)
    link('add1', 'add2', 'skip · first residual sum', true)
  } else {
    step('in', 'Normalized hidden states', 0, 'The same input supplies the query, key and value branches.')
    if (gpt) {
      step('qkv', 'Combined QKV projection', 1, 'One projection produces the query, key and value channels.', `${attention}.c_attn`)
      link('in', 'qkv')
    }
    const row = gpt ? 2 : 1
    ;(['Query', 'Key', 'Value'] as const).forEach((name, index) => {
      const id = name[0].toLowerCase()
      step(id, gpt ? `Split ${name} heads` : `${name} projection`, row,
        `Forms the ${name.toLowerCase()} heads from the projected channels.`, gpt ? undefined : `${attention}.${id}_proj`, (index - 1) * 245)
      link(gpt ? 'qkv' : 'in', id, gpt ? `${name} channels` : hidden)
    })
    const extraRow = Number(qkNorm)
    if (qkNorm) {
      step('q-norm', 'Query RMSNorm', 2, 'Normalizes the query head dimension before rotary encoding.', `${attention}.q_norm`, -245)
      step('k-norm', 'Key RMSNorm', 2, 'Normalizes the key head dimension before rotary encoding.', `${attention}.k_norm`)
      link('q', 'q-norm', head)
      link('k', 'k-norm', '[B, Hkv, T, D]')
    }
    if (!gpt) {
      step('rope', 'Rotary position encoding', 2 + extraRow, 'Applies position-dependent rotations to queries and keys. Grouped attention shares key and value heads across query groups.', 'model.rotary_emb', -125)
      link(qkNorm ? 'q-norm' : 'q', 'rope', head)
      link(qkNorm ? 'k-norm' : 'k', 'rope', '[B, Hkv, T, D]')
    }
    step('dot', 'Query × key transpose', 3 + extraRow, 'Forms pairwise attention scores for each query head.', undefined, -125)
    if (gpt) { link('q', 'dot', head); link('k', 'dot', head) }
    else link('rope', 'dot', 'rotated Q, K')
    step('scale', 'Scale scores', 4 + extraRow, 'Applies the attention score scaling from the implementation and configuration.', undefined, -125)
    step('mask', sliding ? 'Sliding-window causal mask' : 'Causal mask', 5 + extraRow,
      sliding ? `Restricts each query to current and recent positions in the configured window${config?.sliding_window ? ` of ${config.sliding_window} tokens` : ''}.`
        : qwen && !config ? 'Prevents attention to future positions. Qwen can also restrict attention to a per-layer sliding window.'
          : 'Prevents a position from attending to later tokens.', undefined, -125)
    step('softmax', 'Attention softmax', 6 + extraRow, 'Normalizes each query’s allowed scores into attention weights.', undefined, -125)
    step('mix', 'Weights × values', 7 + extraRow, 'Combines value vectors with the normalized attention weights.', undefined, -125)
    chain(['dot', 'scale', 'mask', 'softmax', 'mix'], scores)
    link('v', 'mix', gpt ? head : '[B, Hkv, T, D]', true)
    step('merge', 'Concatenate heads', 8 + extraRow, 'Restores one vector per token by merging the heads.', undefined, -125)
    step('project', 'Output projection', 9 + extraRow, 'Projects the merged attention heads back to the hidden width.', `${attention}.${gpt ? 'c_proj' : 'o_proj'}`, -125)
    link('mix', 'merge', head)
    link('merge', 'project', '[B, T, H×D]')
  }
  return { steps, links }
}
