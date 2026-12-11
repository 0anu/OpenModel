import { useEffect, useState } from 'react'
import { Background, Controls, Handle, MarkerType, Position, ReactFlow, applyNodeChanges, getSmoothStepPath, type Edge, type EdgeProps, type Node, type NodeProps } from '@xyflow/react'
import { ArrowDown, ArrowRight, ArrowUp } from 'lucide-react'
import { api, type Graph } from './api'
import { diagramModel, makeDiagram, type AttentionConfig, type Link, type Step, type View } from './diagram'

type FlowNode = Node<{ step: Step }, 'flowStep'>
type Location = 'model' | 'block' | 'attention'
export type DiagramTarget = { level: Location; node: string; block?: string }
export type DiagramStudyOrigin = { target: DiagramTarget; module?: string; label: string }

function FlowCard({ data: { step }, selected }: NodeProps<FlowNode>) {
  return <div className={`diagram-node ${selected ? 'is-selected' : ''}`}>
    <Handle type="target" position={Position.Bottom} />
    <Handle type="target" id="skip-in" position={Position.Right} />
    <span>{step.title}</span>{step.open && <ArrowRight size={15} />}
    <Handle type="source" position={Position.Top} />
    <Handle type="source" id="skip-out" position={Position.Right} />
  </div>
}

function SkipEdge({ sourceX, sourceY, targetX, targetY, markerEnd, style, label }: EdgeProps) {
  const x = Math.max(sourceX, targetX) + (sourceX === targetX ? 125 : 24)
  return <g>
    <path d={`M ${sourceX} ${sourceY} H ${x} V ${targetY} H ${targetX}`} fill="none" markerEnd={markerEnd} style={style} />
    <text x={x + 6} y={(sourceY + targetY) / 2} className="diagram-skip-label">{label}</text>
  </g>
}

function TensorEdge(props: EdgeProps) {
  const [path, labelX, labelY] = getSmoothStepPath(props)
  return <g>
    <path d={path} fill="none" markerEnd={props.markerEnd} style={props.style} />
    <text x={labelX + 8} y={labelY + 3} className="diagram-tensor-label">{props.label}</text>
  </g>
}

const nodeTypes = { flowStep: FlowCard }
const edgeTypes = { residual: SkipEdge, tensor: TensorEdge }

function connected(id: string, links: Link[], direction: 'up' | 'down') {
  const seen = new Set([id])
  const pending = [id]
  const [source, target] = direction === 'up' ? ['to', 'from'] as const : ['from', 'to'] as const
  while (pending.length) {
    const current = pending.pop()
    for (const link of links) {
      if (link[source] === current && !seen.has(link[target])) {
        seen.add(link[target])
        pending.push(link[target])
      }
    }
  }
  return seen
}

function DiagramCanvas({ data, selected, select, open }: {
  data: View; selected: Step | undefined; select: (step: Step) => void; open: (step: Step) => void;
}) {
  const last = Math.max(...data.steps.map(step => step.row))
  const [nodes, setNodes] = useState<FlowNode[]>(() => data.steps.map(step => ({
    id: step.id, type: 'flowStep', position: { x: step.x, y: (last - step.row) * 94 }, data: { step },
    ariaLabel: step.title,
  })))
  const upstream = selected && connected(selected.id, data.links, 'up')
  const downstream = selected && connected(selected.id, data.links, 'down')
  const edges: Edge[] = data.links.map(link => {
    const feeds = upstream?.has(link.from) && upstream.has(link.to)
    const leads = downstream?.has(link.from) && downstream.has(link.to)
    const color = feeds ? '#9dcfff' : leads ? '#d3eb87' : link.skip ? '#879e68' : '#778687'
    return {
      id: `${link.from}:${link.to}`, source: link.from, target: link.to, label: link.tensor,
      type: link.skip ? 'residual' : 'tensor',
      sourceHandle: link.skip ? 'skip-out' : undefined, targetHandle: link.skip ? 'skip-in' : undefined,
      markerEnd: { type: MarkerType.ArrowClosed, color, width: 16, height: 16 },
      style: { stroke: color, strokeWidth: feeds || leads ? 2.2 : 1.25, opacity: selected && !feeds && !leads ? .35 : 1 },
    }
  })
  const stepsById = new Map(data.steps.map(step => [step.id, step]))
  return <ReactFlow nodes={nodes.map(node => {
    const step = stepsById.get(node.id) ?? node.data.step
    return { ...node, data: { step }, ariaLabel: step.title, selected: node.id === selected?.id }
  })}
    edges={edges} nodeTypes={nodeTypes} edgeTypes={edgeTypes} colorMode="dark" fitView minZoom={0.2}
    fitViewOptions={{ padding: 0.18, maxZoom: 1.15 }} nodesConnectable={false} edgesFocusable={false}
    deleteKeyCode={null} onNodesChange={changes => setNodes(items => applyNodeChanges(changes, items))}
    onNodeClick={(_, node) => select(node.data.step)} onNodeDoubleClick={(_, node) => open(node.data.step)}
    >

    <Background color="#383a3b" gap={20} size={1} />
    <Controls showInteractive={false} />
  </ReactFlow>
}

export function ArchitectureDiagram({ graph, modelId, onInspect, target, onStudy }: {
  graph: Graph; modelId: string; onInspect: (id: string, target: DiagramTarget) => void; target?: DiagramTarget;
  onStudy: (lesson: string, origin: DiagramStudyOrigin) => void;
}) {
  const model = diagramModel(graph)!
  const [level, setLevel] = useState<Location>(target?.level ?? 'model')
  const [block, setBlock] = useState(model.blocks.some(item => item.id === target?.block) ? target!.block! : model.blocks[0].id)
  const [stepId, setStepId] = useState(target?.node ?? '')
  const [config, setConfig] = useState<AttentionConfig>()
  useEffect(() => {
    if (!model.qwen) return
    let active = true
    api<AttentionConfig>(`/models/${modelId}/config`).then(value => {
      if (active) setConfig(value)
    }).catch(() => {})
    return () => { active = false }
  }, [model.qwen, modelId])
  const data = makeDiagram(graph, block, level, config)
  const step = data.steps.find(item => item.id === stepId)
  const lesson = step && (
    ['attn', 'q', 'k', 'v', 'qkv', 'dot', 'scale', 'mask', 'mix'].includes(step.id) ? 'attention' :
    step.id === 'blocks' ? 'block' : step.id === 'mlp' ? 'mlp' :
    step.id === 'softmax' ? 'softmax' : step.id === 'embed' ? 'embedding' :
    ['add1', 'add2'].includes(step.id) ? 'residual' :
    step.title.includes('RMSNorm') ? 'rmsnorm' : step.title.includes('LayerNorm') ? 'layernorm' : undefined
  )
  function study(id: string, node?: Step) {
    const attentionModule = `${block}.${model.gpt ? 'attn' : 'self_attn'}`
    const module = node?.module ?? (id === 'block' ? block : level === 'attention' ? attentionModule : undefined)
    const label = id === 'block' ? `Transformer block ${graph.nodes[block].name}` : node?.title ?? 'Causal self-attention'
    onStudy(id, { target: { level, node: node?.id ?? stepId, block }, module, label })
  }
  function navigate(next: Location) { setStepId(''); setLevel(next) }
  function select(node: Step) { setStepId(node.id); if (node.module) onInspect(node.module, { level, node: node.id, block }) }
  function open(node: Step) { if (node.open === 'block' || node.open === 'attention') navigate(node.open) }
  return <section className="architecture-diagram" aria-label="Architecture diagram">
    <div className="diagram-toolbar">
      <button type="button" className="button" aria-pressed={level === 'model'} onClick={() => navigate('model')}>Model</button>
      {level !== 'model' && <><label>Block <select aria-label="Transformer block" value={block} onChange={event => { setBlock(event.target.value); setStepId('') }}>
        {model.blocks.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
      </select></label><button type="button" className="button" aria-pressed={level === 'block'} onClick={() => navigate('block')}>Block diagram</button></>}
      {level === 'block' && <button type="button" className="button" onClick={() => study('block')}>Learn about this block</button>}
      {level === 'attention' && <><span>Attention detail</span><button type="button" className="button" onClick={() => study('attention')}>Learn about attention</button></>}
    </div>
    <div className="diagram-body">
      <DiagramCanvas key={`${level}:${block}`} data={data} selected={step} select={select} open={open} />
      <div className="diagram-legend"><ArrowUp size={13} /> Read from bottom to top · source-defined flow</div>
      {step && <div className="diagram-selection">
        <strong>{step.title}</strong><p>{step.detail}</p>
        {step.open && <button type="button" className="button" onClick={() => open(step)}>{step.open === 'block' ? 'Open transformer block' : 'Open attention detail'} <ArrowRight size={13} /></button>}
        {lesson && <button type="button" className="button" onClick={() => study(lesson, step)}>Study this concept <ArrowRight size={13} /></button>}
        {data.links.filter(link => link.from === step.id || link.to === step.id).map(link => {
          const incoming = link.to === step.id
          const neighbor = data.steps.find(item => item.id === (incoming ? link.from : link.to))!
          return <button type="button" className={`diagram-neighbor ${incoming ? 'incoming' : 'outgoing'}`} key={`${link.from}:${link.to}`} onClick={() => select(neighbor)}>
            {incoming ? <ArrowDown size={13} /> : <ArrowUp size={13} />}
            <span>{incoming ? 'From' : 'To'} {neighbor.title}<small>{link.tensor}</small></span>
          </button>
        })}
      </div>}
    </div>
  </section>
}
