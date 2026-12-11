import { ArrowDown, ArrowUpRight, ChevronRight } from 'lucide-react'
import type { Component, Graph } from './api'

export function llamaForwardBlocks(graph: Graph): Component[] {
  if (graph.nodes[graph.root]?.type !== 'LlamaForCausalLM') return []
  return (graph.nodes['model.layers']?.children ?? [])
    .map(id => graph.nodes[id])
    .filter(node => node?.type === 'LlamaDecoderLayer')
    .sort((a, b) => Number(a.name) - Number(b.name))
}

function Signal({ children }: { children: string }) {
  return <div className="flow-signal"><ArrowDown size={15} aria-hidden="true" />{children}</div>
}

function Stage({ title, description, moduleId, selected, onSelect }: {
  title: string; description: string; moduleId?: string; selected: string; onSelect: (id: string) => void;
}) {
  return <article className={`flow-stage ${moduleId === selected ? 'active' : ''}`}>
    <div><h3>{title}</h3><p>{description}</p></div>
    {moduleId && <button type="button" className="button flow-inspect" aria-label={`Inspect ${title}`}
      onClick={() => onSelect(moduleId)}>Inspect <ArrowUpRight size={13} /></button>}
  </article>
}

function Attention({ prefix, inspect }: { prefix: string; inspect: (id: string) => void }) {
  return <details className="flow-attention">
    <summary><ChevronRight size={14} /> Inside the attention heads</summary>
    <p>Each projection reads the same normalized hidden states.</p>
    <div className="flow-branches" aria-label="Parallel attention projections">
      {([['Query', 'q_proj'], ['Key', 'k_proj'], ['Value', 'v_proj']] as const).map(([label, suffix]) =>
        <button key={suffix} type="button" className="button" onClick={() => inspect(`${prefix}.${suffix}`)}>{label}</button>)}
    </div>
    <Signal>Queries and keys receive rotary position encoding</Signal>
    <p>Causal attention compares queries to keys at the current and earlier positions. Each head uses those scores to mix the value vectors.</p>
    <Signal>Head outputs are concatenated</Signal>
    <button type="button" className="button" onClick={() => inspect(`${prefix}.o_proj`)}>Inspect output projection <ArrowUpRight size={13} /></button>
  </details>
}

export function ForwardFlow({ graph, blocks, selected, onSelect }: {
  graph: Graph; blocks: Component[]; selected: string; onSelect: (id: string) => void;
}) {
  const stageProps = { selected, onSelect }
  const hiddenSize = graph.nodes['model.embed_tokens'].parameters.find(param => param.name === 'weight')?.shape[1]
  const vocabSize = graph.nodes.lm_head.parameters.find(param => param.name === 'weight')?.shape[0]
  const hiddenShape = `Hidden states [batch, sequence, ${hiddenSize ?? 'hidden size'}]`
  return <section className="forward-flow" aria-label="Forward execution flow">
    <div className="flow-heading">
      <h2>From prompt to next-token scores</h2>
      <p>Follow the arrows from top to bottom. Expand a transformer block to see how attention and the feed-forward network update the hidden states.</p>
      <span className="eyebrow">Llama forward path · architecture view</span>
    </div>
    <Stage title="Input text" description="The prompt enters the generation pipeline as text." {...stageProps} />
    <Signal>Prompt text</Signal>
    <Stage title="Tokenizer" description="Converts the prompt into token IDs before the model runs." {...stageProps} />
    <Signal>Token IDs [batch, sequence]</Signal>
    <Stage title="Token embeddings" description="Looks up a learned vector for each token ID." moduleId="model.embed_tokens" {...stageProps} />
    <Signal>{hiddenShape}</Signal>
    <details className="flow-stack">
      <summary><ChevronRight size={16} /><span><strong>{blocks.length} transformer blocks</strong>
        <span>Block {blocks[0].name} → Block {blocks.at(-1)?.name} · each block passes its output to the next</span></span></summary>
      <div className="flow-blocks">
        {blocks.map((block, index) => <div key={block.id}>
          {index > 0 && <Signal>Hidden states from previous block</Signal>}
          <details className="flow-block">
            <summary><ChevronRight size={14} /> Transformer block {block.name}</summary>
            <div className="flow-block-body">
              <div className="flow-residual">
                <div>
                  <Stage title="Pre-attention RMSNorm" description="Normalizes the incoming hidden states." moduleId={`${block.id}.input_layernorm`} {...stageProps} />
                  <Signal>Normalized hidden states</Signal>
                  <Stage title="Causal self-attention" description="Mixes information across token positions using attention heads." moduleId={`${block.id}.self_attn`} {...stageProps} />
                  <Attention prefix={`${block.id}.self_attn`} inspect={onSelect} />
                </div>
                <span className="flow-skip">Block input bypasses attention ↓</span>
              </div>
              <Signal>Attention output</Signal>
              <Stage title="Add attention residual" description="Adds the attention output to the original block input." {...stageProps} />
              <Signal>Updated hidden states</Signal>
              <div className="flow-residual">
                <div>
                  <Stage title="Post-attention RMSNorm" description="Normalizes the updated hidden states before the feed-forward network." moduleId={`${block.id}.post_attention_layernorm`} {...stageProps} />
                  <Signal>Normalized hidden states</Signal>
                  <Stage title="Feed-forward network (MLP)" description="Applies a gated transformation independently at each token position." moduleId={`${block.id}.mlp`} {...stageProps} />
                </div>
                <span className="flow-skip">Updated states bypass the MLP ↓</span>
              </div>
              <Signal>Feed-forward output</Signal>
              <Stage title="Add feed-forward residual" description="Adds the feed-forward output to the states from the attention residual." {...stageProps} />
            </div>
          </details>
        </div>)}
      </div>
    </details>
    <Signal>{hiddenShape}</Signal>
    <Stage title="Final RMSNorm" description="Normalizes the hidden states after the last transformer block." moduleId="model.norm" {...stageProps} />
    <Signal>Normalized hidden states</Signal>
    <Stage title="Language model head" description="Projects each selected position’s hidden state to one score per vocabulary token." moduleId="lm_head" {...stageProps} />
    <Signal>{`Logits [batch, scored positions, ${vocabSize ?? 'vocabulary size'}]`}</Signal>
    <Stage title="Next-token selection and decoding" description="Generation uses the last position’s scores to choose a token, decodes IDs to text, and repeats with the new token." {...stageProps} />
    <p className="flow-provenance">This view describes the text-generation path from the installed Llama implementation and the imported module structure. Tensor dimensions are symbolic and no prompt is executed here.</p>
  </section>
}
