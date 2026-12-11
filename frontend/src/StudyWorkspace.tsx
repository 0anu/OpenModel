import { useState } from 'react'
import { ArrowLeft, ArrowRight, BookOpen, ExternalLink, FlaskConical, RotateCcw, Search } from 'lucide-react'
import { lessonForComponent, lessons, type Lesson } from './studyLessons'
import { attention, exercises, format, vector, type Control } from './studyMath'
import type { Component } from './api'
import './study.css'

export type StudyContext = { model: string; label: string; component?: Component; children: Component[] }

function ArchitectureContext({ context, onReturn, onLearn }: {
  context: StudyContext; onReturn: () => void; onLearn: (id: string) => void;
}) {
  return <section className="study-context" aria-label="Selected architecture component">
    <div className="study-context-head">
      <div><p className="eyebrow">{context.model}</p><h2>{context.label}</h2>
        {context.component && <p className="mono wrap">{context.component.id}</p>}
      </div>
      <button type="button" className="button" onClick={onReturn}><ArrowLeft size={14} /> Back to component</button>
    </div>
    {context.component?.type === 'Qwen3Attention' && <p className="study-context-detail">
      This Qwen3 attention module normalizes queries and keys after projection and before rotary position encoding.
    </p>}
    {context.component?.type === 'GPT2Attention' && context.children.some(child => child.name === 'c_attn') && <p className="study-context-detail">
      This GPT-2 attention module projects channels together. In self-attention, it splits that projection into queries, keys, and values.
    </p>}
    {context.children.length > 0 && <div className="study-context-modules">
      <h3>Modules inside {context.component?.name}</h3>
      <ul>{context.children.map(module => {
        const concept = lessonForComponent(module)
        const tutorial = lessons.find(item => item.id === concept)
        return <li key={module.id}>
          <span><strong>{module.name}</strong><span>{module.type}</span></span>
          {tutorial && <button type="button" className="button" onClick={() => onLearn(tutorial.id)}>Learn {tutorial.title.toLowerCase()}</button>}
        </li>
      })}</ul>
    </div>}
  </section>
}

function Slider({ control, value, change }: { control: Control; value: number; change: (value: number) => void }) {
  return <label className="study-slider">
    <span>{control.label}<span className="study-slider-value" aria-hidden="true">{format(value)}</span></span>
    <input type="range" aria-label={control.label} min={control.min ?? -6} max={control.max ?? 6}
      step={control.step ?? 0.1} value={value} onChange={event => change(Number(event.target.value))} />
  </label>
}

const defaultQ = [[1, 0], [1, 1], [0, 1]]
const defaultK = [[1, 0], [0, 1], [2, 1]]
const defaultV = [[1, 0], [0, 2], [3, 3]]

function AttentionPlayground({ stage }: { stage: number }) {
  const [position, setPosition] = useState(1)
  const [causal, setCausal] = useState(true)
  const [queries, setQueries] = useState(defaultQ)
  const [keys, setKeys] = useState(defaultK)
  const [values, setValues] = useState(defaultV)
  const [editor, setEditor] = useState<'Q' | 'K' | 'V'>('Q')
  const result = attention(queries[position], keys, values, position, causal)
  const matrix = editor === 'Q' ? queries : editor === 'K' ? keys : values
  const setMatrix = editor === 'Q' ? setQueries : editor === 'K' ? setKeys : setValues
  const titles = ['Raw score', 'Scaled', 'After mask', 'Weight', 'Weighted value']
  const columns = [result.raw, result.scaled, result.masked, result.weights]
  const active = stage === 1 ? 1 : stage === 2 ? 2 : stage === 3 ? 3 : stage === 4 ? 4 : -1

  return <>
    <div className="study-controls">
      <label>Query position <select value={position} onChange={event => setPosition(Number(event.target.value))}>
        {queries.map((_, i) => <option key={i} value={i}>Query {i + 1}</option>)}
      </select></label>
      <label><input type="checkbox" checked={causal} onChange={event => setCausal(event.target.checked)} /> Causal mask</label>
      <button type="button" className="button" onClick={() => { setQueries(defaultQ); setKeys(defaultK); setValues(defaultV); setPosition(1); setCausal(true); setEditor('Q') }}>
        <RotateCcw size={13} /> Reset
      </button>
    </div>
    <div className="study-vector-tabs" aria-label="Edit attention vectors">
      {(['Q', 'K', 'V'] as const).map(name => <button className="button" type="button" key={name} aria-pressed={editor === name} onClick={() => setEditor(name)}>
        {name === 'Q' ? 'Queries' : name === 'K' ? 'Keys' : 'Values'}
      </button>)}
    </div>
    <div className="study-vector-grid">
      {matrix.map((row, index) => <fieldset key={index}>
        <legend>{editor}{index + 1} <span>{vector(row)}</span></legend>
        {row.map((value, dimension) => <Slider key={dimension} value={value} control={{ label: `${editor}${index + 1} feature ${dimension + 1}`, value }}
          change={next => setMatrix(items => items.map((item, i) => i === index ? item.map((entry, j) => j === dimension ? next : entry) : item))} />)}
      </fieldset>)}
    </div>
    <div className="study-table-scroll"><table className="study-table" aria-label="Attention calculation">
      <thead><tr><th scope="col">Key position</th>{titles.map((title, i) => <th scope="col" key={title} className={active === i ? 'active' : ''}>{title}</th>)}</tr></thead>
      <tbody>{keys.map((_, i) => <tr key={i}><th scope="row">{i + 1}</th>
        {columns.map((column, j) => <td key={j} className={active === j ? 'active' : ''}>{format(column[i])}</td>)}
        <td className={active === 4 ? 'active' : ''}>{vector(result.contributions[i])}</td>
      </tr>)}</tbody>
    </table></div>
    <div className="study-result"><span>Attention output for query {position + 1}</span><output aria-label="Attention output">{vector(result.result)}</output></div>
  </>
}

function NumericPlayground({ lesson, stage }: { lesson: Lesson; stage: number }) {
  const exercise = exercises[lesson.id]
  const initial = exercise.controls.map(control => control.value)
  const [values, setValues] = useState(initial)
  return <>
    <div className="study-controls"><button type="button" className="button" onClick={() => setValues(initial)}><RotateCcw size={13} /> Reset</button></div>
    <div className="study-numeric-controls">{exercise.controls.map((control, index) =>
      <Slider key={control.label} control={control} value={values[index]} change={next => setValues(items => items.map((item, i) => i === index ? next : item))} />)}</div>
    <dl className="study-readouts">
      {exercise.readouts(values).map((readout, index) => <div key={index} className={stage === index ? 'active' : ''}>
        <dt>{lesson.steps[index].title}</dt><dd>{readout}</dd>
      </div>)}
    </dl>
  </>
}

function LessonContent({ lesson, modelName, openDiagram, context, onReturn, onLearn }: {
  lesson: Lesson; modelName?: string; openDiagram?: (target: NonNullable<Lesson['diagram']>) => void;
  context?: StudyContext; onReturn: () => void; onLearn: (id: string) => void;
}) {
  const [tab, setTab] = useState<'tutorial' | 'playground'>('tutorial')
  const [stage, setStage] = useState(0)
  return <main className="study-content">
    <header className="study-heading">
      <p className="eyebrow">{lesson.group}</p>
      <h1>{lesson.title}</h1>
      <p>{lesson.intro}</p>
    </header>
    {context && <ArchitectureContext context={context} onReturn={onReturn} onLearn={onLearn} />}
    <div className="study-tabs" aria-label="Lesson view">
      <button type="button" aria-pressed={tab === 'tutorial'} onClick={() => setTab('tutorial')}><BookOpen size={15} /> Tutorial</button>
      <button type="button" aria-pressed={tab === 'playground'} onClick={() => setTab('playground')}><FlaskConical size={15} /> Playground</button>
    </div>
    <div className="study-beads" aria-label="Concept data flow">
      {lesson.steps.map((step, index) => <div className="study-bead" key={step.title}>
        {index > 0 && <ArrowRight size={15} aria-hidden="true" />}
        <button type="button" aria-pressed={stage === index} onClick={() => setStage(index)}>{step.title}</button>
      </div>)}
    </div>
    <section className="study-explanation">
      <h2>{lesson.steps[stage].title}</h2>
      <p>{lesson.steps[stage].text}</p>
      {tab === 'tutorial' && <div className="study-actions">
        {stage > 0 && <button type="button" className="button" onClick={() => setStage(stage - 1)}>Previous step</button>}
        {stage + 1 < lesson.steps.length
          ? <button type="button" className="button" onClick={() => setStage(stage + 1)}>Next step <ArrowRight size={14} /></button>
          : <button type="button" className="button primary" onClick={() => setTab('playground')}>Try it in the playground <ArrowRight size={14} /></button>}
      </div>}
    </section>
    <section className="study-exercise" hidden={tab !== 'playground'} aria-label="Interactive toy example">
      <div className="study-panel-heading"><h2>Interactive example</h2><span>Toy data</span></div>
      {lesson.id === 'attention' ? <AttentionPlayground stage={stage} /> : <NumericPlayground lesson={lesson} stage={stage} />}
      <p className="study-challenge"><strong>Try this</strong> {lesson.challenge}</p>
    </section>
    <footer className="study-links">
      {lesson.diagram && openDiagram && <button type="button" className="button" onClick={() => openDiagram(lesson.diagram!)}>
        Open in {modelName} <ArrowRight size={14} />
      </button>}
      <a href={lesson.source.url} target="_blank" rel="noreferrer">{lesson.source.title} <ExternalLink size={12} /></a>
    </footer>
  </main>
}

export function StudyWorkspace({ lessonId, setLesson, onCatalogSelect, modelName, openDiagram, context, onReturn }: {
  lessonId: string; setLesson: (id: string) => void; onCatalogSelect: (id: string) => void; modelName?: string;
  context?: StudyContext; onReturn: () => void;
  openDiagram?: (target: NonNullable<Lesson['diagram']>) => void;
}) {
  const [query, setQuery] = useState('')
  const filtered = lessons.filter(lesson => `${lesson.title} ${lesson.group} ${lesson.intro}`.toLowerCase().includes(query.trim().toLowerCase()))
  const lesson = lessons.find(item => item.id === lessonId) ?? lessons[0]
  const groups = [...new Set(filtered.map(item => item.group))]
  return <div className="study-workspace">
    <aside className="study-library">
      <div className="panel-title"><BookOpen size={15} /> Concept library</div>
      <label className="component-search"><Search size={15} /><input aria-label="Search concepts" placeholder="Search concepts…" value={query} onChange={event => setQuery(event.target.value)} /></label>
      {groups.map(group => <section key={group}><h2>{group}</h2>
        {filtered.filter(item => item.group === group).map(item =>
          <button key={item.id} type="button" className="tree-row" aria-current={lesson.id === item.id ? 'page' : undefined} onClick={() => onCatalogSelect(item.id)}>{item.title}</button>)}
      </section>)}
      {!filtered.length && <p className="study-no-results">No lessons match that search.</p>}
    </aside>
    <LessonContent key={lesson.id} lesson={lesson} modelName={modelName} openDiagram={openDiagram}
      context={context} onReturn={onReturn} onLearn={setLesson} />
  </div>
}
