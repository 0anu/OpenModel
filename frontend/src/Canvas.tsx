import { useEffect, useState } from 'react'
import { Background, Controls, Handle, MiniMap, Position, ReactFlow, applyNodeChanges, type Node, type NodeProps } from '@xyflow/react'
import { Box, ChevronRight, Layers3 } from 'lucide-react'
import type { Component, Graph } from './api'
import '@xyflow/react/dist/style.css'

type ModuleNode = Node<{ component: Component; container: boolean }, 'module'>

function ModuleCard({ data, selected }: NodeProps<ModuleNode>) {
  const { component, container } = data
  return <div className={`module-card ${selected ? 'selected' : ''} ${container ? 'container-node' : ''}`}>
    {!container && <Handle type="target" position={Position.Top} />}
    <div className="node-type">{component.children.length ? <Layers3 size={13} /> : <Box size={13} />}{component.role}</div>
    <div className="node-name" title={component.type}>{component.name}</div>
    <div className="node-detail">{component.children.length ? `${component.children.length} children` : component.type}{component.children.length > 0 && <ChevronRight size={13} />}</div>
    {container && <Handle type="source" position={Position.Bottom} />}
  </div>
}
const nodeTypes = { module: ModuleCard }

function layout(graph: Graph, scope: Component): ModuleNode[] {
  const columns = scope.children.length <= 6 ? Math.min(2, scope.children.length || 1) : 4
  return [scope.id, ...scope.children].map((id, index) => ({
    id, type: 'module',
    position: index === 0 ? { x: (columns - 1) * 120, y: 0 } :
      { x: ((index - 1) % columns) * 240, y: 152 + Math.floor((index - 1) / columns) * 124 },
    data: { component: graph.nodes[id], container: index === 0 },
  }))
}

export function Canvas({ graph, scope, selected, onSelect, onOpen }: {
  graph: Graph; scope: Component; selected: string; onSelect: (id: string) => void; onOpen: (id: string) => void;
}) {
  const [nodes, setNodes] = useState(() => layout(graph, scope))
  useEffect(() => {
    setNodes(items => items.map(node => ({ ...node, selected: node.id === selected })))
  }, [selected])
  const edges = scope.children.length > 12 ? [] : scope.children.map(id => ({
    id, source: scope.id, target: id, type: 'smoothstep', style: { stroke: '#555748', strokeDasharray: '4 4' },
  }))
  return <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} colorMode="dark" fitView
    fitViewOptions={{ padding: 0.24, maxZoom: 1.13 }}
    onNodesChange={changes => setNodes(items => applyNodeChanges(changes, items))}
    onNodeClick={(_, node) => onSelect(node.id)} onNodeDoubleClick={(_, node) => onOpen(node.id)}
    nodesConnectable={false} deleteKeyCode={null} onlyRenderVisibleElements>
    <Background color="#383a3b" gap={20} size={1.2} />
    <Controls showInteractive={false} position="bottom-left" />
    <MiniMap position="bottom-right" pannable zoomable nodeColor="#9eaa61" maskColor="#111215b3" />
  </ReactFlow>
}
