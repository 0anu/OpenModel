import { useEffect, useState, type FormEvent } from 'react'
import { createRoot } from 'react-dom/client'
import { ArrowDownToLine, ArrowLeft, ArrowRight, BookOpen, Box, ChevronDown, ChevronRight, CircleHelp, Code2, Database, ExternalLink, GitBranch, Layers3, Plus, Search, X } from 'lucide-react'
import { api, count, memory, type Component, type Graph, type Model, type Resources, type Source } from './api'
import { Canvas } from './Canvas'
import { ForwardFlow, llamaForwardBlocks } from './ForwardFlow'
import { ArchitectureDiagram, type DiagramStudyOrigin, type DiagramTarget } from './ArchitectureDiagram'
import { StudyWorkspace, type StudyContext } from './StudyWorkspace'
import { lessonForComponent } from './studyLessons'
import { diagramModel } from './diagram'
import './style.css'

const starter = 'HuggingFaceTB/SmolLM2-135M'
type Tab = 'Overview' | 'Parameters' | 'Source' | 'Config'

function Inspector({ model, component, onLearn }: { model: Model; component: Component; onLearn?: () => void }) {
  const [tab, setTab] = useState<Tab>('Overview')
  const [content, setContent] = useState<Source | string | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    let active = true
    setContent(null)
    setError('')
    if (tab === 'Source' || tab === 'Config') {
      const request = tab === 'Source'
        ? api<Source>(`/models/${model.id}/nodes/${encodeURIComponent(component.id)}/source`)
        : api<object>(`/models/${model.id}/config`).then(data => JSON.stringify(data, null, 2))
      request.then(data => { if (active) setContent(data) }).catch(reason => { if (active) setError(reason.message) })
    }
    return () => { active = false }
  }, [model.id, component.id, tab])
  return <aside className="inspector">
    <div className="panel-title"><Box size={15} /> Component inspector</div>
    <div className="inspector-head"><div className="eyebrow">{component.role}</div><h2>{component.name}</h2><p className="mono wrap">{component.id === '$' ? model.architecture : component.id}</p></div>
    {onLearn && <div className="inspector-study"><button type="button" className="button" onClick={onLearn}><BookOpen size={14} /> Learn about this component</button></div>}
    <div className="tabs" aria-label="Inspector view">{(['Overview', 'Parameters', 'Source', 'Config'] as const).map(item =>
      <button key={item} aria-pressed={tab === item} onClick={() => setTab(item)}>{item}</button>)}</div>
    <div className="inspect-content">
      {tab === 'Overview' && <>
        <dl><dt>Module class</dt><dd>{component.type}</dd><dt>Unique parameters in subtree</dt><dd>{component.parameter_count.toLocaleString()}</dd><dt>Child modules</dt><dd>{component.children.length}</dd><dt>Extraction</dt><dd>PyTorch introspection</dd><dt>Tensor device</dt><dd>meta</dd><dt>Input and output tensors</dt><dd>Awaiting runtime trace</dd></dl>
        <section className="note"><GitBranch size={15} /><p>The hierarchy shows module ownership. The diagram shows the source-defined forward path where supported. Runtime tensor values require a trace.</p></section>
      </>}
      {tab === 'Parameters' && <>
        <p className="muted">Direct tensors · metadata from meta initialization</p>
        {[...component.parameters, ...component.buffers].map(tensor => <section key={tensor.name} className="tensor">
          <strong>{tensor.name}</strong><p className="mono">[{tensor.shape.join(', ')}] · {tensor.dtype}</p>
          <p>{tensor.elements.toLocaleString()} elements · {tensor.bytes.toLocaleString()} bytes at this dtype</p>
          {tensor.aliases && tensor.aliases.length > 1 && <p className="wrap">Shared by {tensor.aliases.join(', ')}</p>}
        </section>)}
        {!component.parameters.length && !component.buffers.length && <p>Select a child module to inspect its direct tensors.</p>}
      </>}
      {(tab === 'Source' || tab === 'Config') && (error ? <p role="alert">{error}</p> : !content ? <p>Loading {tab.toLowerCase()}…</p> :
        typeof content === 'string' ? <pre>{content}</pre> :
          <><p className="mono wrap">{content.file}:{content.line}</p><pre>{content.text}</pre>{content.truncated && <p>Showing the first 500 lines.</p>}</>)}
    </div>
  </aside>
}

function ImportDialog({ onClose, onImport, busy, error }: {
  onClose: () => void; onImport: (repo: string, revision: string) => void; busy: boolean; error: string;
}) {
  const [repo, setRepo] = useState(starter)
  const [revision, setRevision] = useState('main')
  const [query, setQuery] = useState('')
  const [allTasks, setAllTasks] = useState(false)
  const [results, setResults] = useState<{ repo: string; gated: boolean; license: string | null; task: string | null }[]>([])
  const [searchStatus, setSearchStatus] = useState('Loading Hub models…')
  useEffect(() => {
    let active = true
    const timer = window.setTimeout(async () => {
      try {
        const found = await api<typeof results>(`/hub/search?${new URLSearchParams({
          q: query.trim(), all_tasks: String(allTasks),
        })}`)
        if (active) {
          setResults(found)
          setSearchStatus(found.length ? '' : 'No matching public models.')
        }
      } catch (reason) {
        if (active) setSearchStatus((reason as Error).message)
      }
    }, query ? 300 : 0)
    return () => { active = false; window.clearTimeout(timer) }
  }, [query, allTasks])
  function resetSearch() {
    setResults([])
    setSearchStatus('Loading Hub models…')
  }
  const selectedResult = results.find(result => result.repo === repo)
  return <div className="overlay"><section className="dialog" role="dialog" aria-modal="true" aria-labelledby="import-title">
    <div className="dialog-heading"><div className="brand-icon"><ArrowDownToLine size={19} /></div><button className="icon-button" aria-label="Close import" onClick={onClose} disabled={busy}><X size={18} /></button></div>
    <h2 id="import-title">Import a model</h2><p className="muted">Explore a Hugging Face architecture using its configuration and installed implementation.</p>
    <form onSubmit={(event: FormEvent) => { event.preventDefault(); onImport(repo.trim(), revision.trim() || 'main') }}>
      <label htmlFor="hub-query">Search Hugging Face</label>
      <input autoFocus id="hub-query" type="search" maxLength={100} placeholder="Model name or organization" value={query}
        onChange={event => { resetSearch(); setQuery(event.target.value) }} disabled={busy} />
      <label className="catalog-scope"><input type="checkbox" checked={allTasks}
        onChange={event => { resetSearch(); setAllTasks(event.target.checked) }} disabled={busy} /> Show all model tasks</label>
      <label htmlFor="hub-model">Hugging Face models</label>
      <select id="hub-model" value={selectedResult?.repo ?? ''} onChange={event => setRepo(event.target.value)} disabled={busy || !results.length}>
        <option value="" disabled>{searchStatus || 'Choose a public model'}</option>
        {results.map(result => <option key={result.repo} value={result.repo}>
          {[result.repo, result.license, result.gated ? 'gated' : null].filter(Boolean).join(' · ')}
        </option>)}
      </select>
      {selectedResult && <p className="muted model-detail">{selectedResult.task ?? 'Task unspecified'} · {selectedResult.license ?? 'License unspecified'}{selectedResult.gated ? ' · Access required' : ''}</p>}
      <label htmlFor="repo">Repository ID</label>
      <input id="repo" required value={repo} onChange={event => setRepo(event.target.value)} disabled={busy} />
      <label htmlFor="revision">Revision</label><input id="revision" value={revision} onChange={event => setRevision(event.target.value)} disabled={busy} />
      {error && <p role="alert" className="error">{error}</p>}
      <div className="dialog-actions"><button className="button" type="button" onClick={onClose} disabled={busy}>Cancel</button><button className="button primary" disabled={busy}>{busy ? 'Importing architecture…' : 'Import architecture'}<ArrowRight size={15} /></button></div>
    </form>
  </section></div>
}

function App() {
  const [workspace, setWorkspace] = useState<'architecture' | 'study'>('architecture')
  const [lesson, setLesson] = useState('attention')
  const [origin, setOrigin] = useState<{ modelId: string; module?: string; label: string; target?: DiagramTarget }>()
  const [diagramInspected, setDiagramInspected] = useState<{ module: string; target: DiagramTarget }>()
  const [diagramTarget, setDiagramTarget] = useState<DiagramTarget>()
  const [models, setModels] = useState<Model[]>([])
  const [model, setModel] = useState<Model | null>(null)
  const [graph, setGraph] = useState<Graph | null>(null)
  const [resources, setResources] = useState<Resources | null>(null)
  const [view, setView] = useState<'diagram' | 'flow' | 'hierarchy'>('diagram')
  const [scopeId, setScope] = useState('$')
  const [selected, setSelected] = useState('$')
  const [query, setQuery] = useState('')
  const [modal, setModal] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [importError, setImportError] = useState('')
  const [help, setHelp] = useState(false)

  useEffect(() => {
    api<Model[]>('/models').then(list => { setModels(list); setModel(list[0] ?? null) }).catch(reason => setError(reason.message))
    api<Resources>('/system/resources').then(setResources).catch(() => {})
  }, [])
  useEffect(() => {
    let current = true
    setGraph(null)
    setQuery('')
    setView('diagram')
    setDiagramTarget(undefined)
    setDiagramInspected(undefined)
    setOrigin(undefined)
    setScope('$')
    setSelected('$')
    if (model) api<Graph>(`/models/${model.id}/architecture`).then(value => {
      if (current) setGraph(value)
    }).catch(reason => { if (current) setError(reason.message) })
    return () => { current = false }
  }, [model])
  function open(id: string) {
    setSelected(id)
    if (graph?.nodes[id].children.length) setScope(id)
  }
  async function importModel(repo: string, revision: string) {
    setBusy(true)
    setImportError('')
    try {
      const imported = await api<Model>('/models/import', { repo, revision })
      setModels(list => [imported, ...list.filter(item => item.id !== imported.id)])
      setError('')
      setModel(imported)
      setModal(false)
    } catch (reason) { setImportError((reason as Error).message) }
    finally { setBusy(false) }
  }
  const blocks = graph ? llamaForwardBlocks(graph) : []
  const hasFlow = Boolean(blocks.length && graph?.nodes['model.embed_tokens'] && graph.nodes['model.norm'] && graph.nodes.lm_head)
  const hasDiagram = Boolean(graph && diagramModel(graph))
  const showingDiagram = hasDiagram && view === 'diagram'
  const showingFlow = hasFlow && view === 'flow'
  const scope = graph?.nodes[scopeId]
  const component = graph?.nodes[selected]
  const matching = graph && query.trim()
    ? Object.values(graph.nodes).filter(node => `${node.id} ${node.role} ${node.type}`.toLowerCase().includes(query.trim().toLowerCase()))
    : null
  const tree = matching ?? (scope ? [scope, ...scope.children.map(id => graph!.nodes[id])] : [])
  const crumbs: Component[] = []
  for (let current = scope; current; current = current.parent ? graph?.nodes[current.parent] : undefined) crumbs.unshift(current)

  const componentLesson = component && lessonForComponent(component)
  const studyContext: StudyContext | undefined = origin && origin.modelId === model?.id ? {
    model: model.repo, label: origin.label,
    component: origin.module ? graph?.nodes[origin.module] : undefined,
    children: (origin.module ? graph?.nodes[origin.module]?.children ?? [] : []).flatMap(id => {
      const child = graph?.nodes[id]
      return child ? [child] : []
    }),
  } : undefined
  function studyConcept(id: string, from?: DiagramStudyOrigin) {
    if (model && from) setOrigin({ ...from, modelId: model.id })
    setLesson(id)
    setHelp(false)
    setWorkspace('study')
  }
  function learnComponent() {
    if (!model || !component || !componentLesson) return
    const label = componentLesson === 'block' ? `Transformer block ${component.name}` : component.role
    const target = showingDiagram && diagramInspected?.module === component.id ? diagramInspected.target : undefined
    setOrigin({ modelId: model.id, module: component.id, label, target })
    studyConcept(componentLesson)
  }
  function returnToComponent() {
    if (origin?.target) {
      setDiagramTarget(origin.target)
      setView('diagram')
    } else if (studyContext?.component) {
      setSelected(studyContext.component.id)
    }
    setWorkspace('architecture')
  }
  function openLessonDiagram(target: DiagramTarget) {
    setDiagramTarget({ ...target, block: origin?.target?.block })
    setView('diagram')
    setHelp(false)
    setWorkspace('architecture')
  }
  function showImport() { setImportError(''); setModal(true) }
  return <div className="app">
    <header className="topbar">
      <div className="brand"><div className="brand-icon"><Layers3 size={19} strokeWidth={2.5} /></div>OpenModel <span>Lab</span></div>
      <div className="toolbar"><nav className="view-switch workspace-switch" aria-label="Workspace">
          <button type="button" aria-pressed={workspace === 'architecture'} onClick={() => { setDiagramTarget(undefined); setWorkspace('architecture') }}>Architecture</button>
          <button type="button" aria-pressed={workspace === 'study'} onClick={() => studyConcept(lesson)}>Study</button>
        </nav>
        {models.length > 0 && <label className="model-picker"><Database size={14} /><select aria-label="Imported model" value={model?.id} onChange={event => setModel(models.find(item => item.id === event.target.value) ?? null)}>{models.map(item => <option key={item.id} value={item.id}>{item.repo.split('/').at(-1)} · {item.revision.slice(0, 7)}</option>)}</select></label>}
      </div>
      <div className="top-actions">{workspace === 'architecture' && <button className="icon-button" aria-label="Workspace help" onClick={() => setHelp(!help)}><CircleHelp size={18} /></button>}<button className="button primary" onClick={showImport}><Plus size={16} /> Import model</button></div>
    </header>
    {workspace === 'study' ? <StudyWorkspace lessonId={lesson} setLesson={setLesson} onCatalogSelect={id => { setOrigin(undefined); setLesson(id) }}
      context={studyContext} onReturn={returnToComponent} modelName={model?.repo.split('/').at(-1)}
      openDiagram={hasDiagram && (lesson !== 'rmsnorm' || graph?.nodes[graph.root]?.type !== 'GPT2LMHeadModel') ? openLessonDiagram : undefined} /> :
    <div className="workspace">
      <aside className="explorer">
        <div className="panel-title"><Layers3 size={15} /> Model explorer</div>
        {model ? <div className="repo-summary"><div className="eyebrow">{model.family} · {count(model.parameter_count)} parameters</div><h2>{model.repo.split('/').at(-1)}</h2>
          <a href={`https://huggingface.co/${model.repo}/tree/${model.revision}`} target="_blank" rel="noreferrer">{model.revision.slice(0, 10)} <ExternalLink size={11} /></a>
          <p>{model.license ?? 'License unspecified'} · {memory(model.fp32_bytes)} FP32 weights</p></div> :
          <div className="sidebar-empty"><Database size={18} /><p>Imported models appear here.</p></div>}
        <label className="component-search"><Search size={15} /><input placeholder="Find a component…" aria-label="Find a component" value={query} disabled={!graph} onChange={event => setQuery(event.target.value)} /></label>
        <div className="tree-title">{matching ? `${tree.length} matches` : 'MODULE HIERARCHY'}</div>
        <div className="tree">
          {scope?.parent && !matching && <button className="tree-row" onClick={() => { setView('hierarchy'); open(scope.parent!) }}><ArrowLeft size={14} /> Parent module</button>}
          {tree.slice(0, 160).map(node => <button key={node.id} className={`tree-row ${selected === node.id ? 'current' : ''}`} title={node.id}
            onClick={() => { setView('hierarchy'); if (matching) { setScope(node.parent ?? node.id); setQuery(''); setSelected(node.id) } else open(node.id) }}>
            {node.id === scopeId ? <ChevronDown size={14} /> : node.children.length ? <ChevronRight size={14} /> : <Box size={13} />}
            <span>{matching ? node.id : node.name}</span>
          </button>)}
          {tree.length > 160 && <p className="muted">Showing 160 components. Refine your search.</p>}
        </div>
      </aside>
      <main className="main">
        <div className="canvas-head"><div className="breadcrumbs"><GitBranch size={15} /><span>Architecture</span>
          {!showingFlow && !showingDiagram && crumbs.map(node => <span key={node.id}><ChevronRight size={13} /><button onClick={() => open(node.id)}>{node.id === '$' ? 'Model' : node.name}</button></span>)}</div>
          {graph && (hasDiagram ? <div className="view-switch" aria-label="Architecture view">
            <button type="button" aria-pressed={showingDiagram} onClick={() => setView('diagram')}>Diagram</button>
            {hasFlow && <button type="button" aria-pressed={showingFlow} onClick={() => setView('flow')}>Walkthrough</button>}
            <button type="button" aria-pressed={!showingFlow && !showingDiagram} onClick={() => setView('hierarchy')}>Module hierarchy</button>
          </div> : <span className="canvas-label" title="The execution diagram is currently available for GPT-2, Llama, Qwen2, and Qwen3 text models">Module hierarchy</span>)}
        </div>
        <div className="canvas">
          {graph && showingDiagram ? <ArchitectureDiagram key={model?.id} modelId={model!.id} graph={graph} onInspect={(module, target) => { setSelected(module); setDiagramInspected({ module, target }) }} target={diagramTarget} onStudy={studyConcept} /> :
          graph && showingFlow ? <ForwardFlow key={model?.id} graph={graph} blocks={blocks} selected={selected} onSelect={setSelected} /> :
          graph && scope ? <Canvas key={`${model?.id}:${scopeId}`} graph={graph} scope={scope} selected={selected} onSelect={setSelected} onOpen={open} /> :
            <div className="empty"><div className="empty-icon"><GitBranch size={32} strokeWidth={1.5} /></div>
              <h1>{model ? 'Loading architecture' : 'Explore a model from the inside'}</h1>
              <p>{error || (model ? 'Reading the stored module hierarchy…' : 'Import a Hugging Face model to explore its layers, parameter shapes, and PyTorch source.')}</p>
              {!model && <button className="button primary" onClick={showImport}>Import an architecture <ArrowRight size={16} /></button>}
            </div>}
          {help && <div className="help"><strong>{showingFlow ? 'Forward flow' : 'Canvas controls'}</strong>{showingDiagram ? <p>Start at the bottom. Select a node to follow its inputs and outputs. Double-click the transformer stack or attention to open its diagram.</p> : showingFlow ? <p>Read from top to bottom. Expand a block to follow attention and the residual paths, or select Inspect to view its actual parameter metadata.</p> : <p>Drag to pan. Scroll to zoom. Double-click a module to open its children. Dashed lines show module containment.</p>}</div>}
        </div>
      </main>
      {model && component ? <Inspector model={model} component={component} onLearn={componentLesson ? learnComponent : undefined} /> : <aside className="inspector"><div className="panel-title"><Box size={15} /> Component inspector</div><div className="sidebar-empty"><Code2 size={19} /><p>Select a module to inspect its details.</p></div></aside>}
    </div>}
    <footer className="status"><span><i /> Local workspace</span><span>{graph ? `${Object.keys(graph.nodes).length} modules · meta device` : 'Architecture-only loading'}</span>{resources && <span className="system-status">{resources.cpu_count} CPUs · {memory(resources.memory_available)} RAM available</span>}<a href="/docs" target="_blank" rel="noreferrer">API docs <ExternalLink size={11} /></a></footer>
    {modal && <ImportDialog onClose={() => setModal(false)} onImport={importModel} busy={busy} error={importError} />}
  </div>
}

createRoot(document.getElementById('root')!).render(<App />)
