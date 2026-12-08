import { lazy, Suspense, useState } from "react";
import { Link } from "react-router-dom";
import useSWR from "swr";
import { ChevronRight, Search } from "lucide-react";
import { Modal } from "./Modal";
import { agentExecutionLabel, gpuAllocationLabel } from "../lib/runSummary";
import { fmtMetric, shortModel } from "../lib/format";
import { requestSuite, type RunRequest, type InputBinding, type InputSuite } from "../lib/runRequest";
import "./taskDetails.css";
const FileSetView = lazy(() => import("./FileSetView").then(m => ({default:m.FileSetView})));

function Query({label, text}: {label:string; text:string}) {
  return <div className="task-query"><span>{label}</span><div>{text}</div></div>;
}
function Binding({ file, publicOnly }: {file: InputBinding; publicOnly: boolean}) {
  const [preview, setPreview] = useState(false);
  const label = file.detail.split("/").pop() || file.name;
  const remoteUrl = /^https?:\/\//i.test(file.url) ? file.url : "";
  return <div className="task-file-binding"><span>{file.role}</span><div>
    {file.kind === "none" ? <span className="text-slate-500">{file.role === "training data" ? "Zevo decides" : "Not provided"}</span>
      : file.kind === "query" ? <><strong>Zevo decides</strong><Query label="Data query" text={file.detail}/></>
      : file.remote && remoteUrl ? <a href={remoteUrl} target="_blank" rel="noopener noreferrer">{file.name || label} ↗</a>
      : file.kind === "registered" && !file.remote ? <button className="task-file-link" title={file.role.includes("script") ? label : file.detail} aria-expanded={preview} onClick={() => setPreview(v => !v)}>{label}</button>
      : <strong title={file.role.includes("script") ? label : file.detail}>{file.kind === "columns" || file.kind === "huggingface" ? file.detail || file.name : label}</strong>}
    {file.query && <Query label="Data query" text={file.query}/>}
    </div>{file.kind === "registered" && <p>{file.name}</p>}
    {preview && <div className="task-file-preview"><Suspense fallback={<p>Loading file…</p>}><FileSetView fileOnly name={file.name} file={file.detail} {...{publicOnly}}/></Suspense></div>}
  </div>;
}
function InputRow({ item, index, publicOnly }: {item:InputSuite; index:number; publicOnly:boolean}) {
  const [open,setOpen] = useState(false);
  const training = item.files.length === 1 && item.files[0].role === "training data";
  const chosenByZevo = training && ["none", "query"].includes(item.files[0].kind);
  if (chosenByZevo) {
    const file = item.files[0];
    const query = (file.kind === "query" ? file.detail : file.query || "").trim();
    if (!query) return <div className="task-dataset-static"><span className="task-dataset-name"><strong>Zevo decides</strong></span></div>;
    return <details className="task-inline-dataset task-training-query">
      <summary className="task-dataset-row"><span className="task-dataset-name"><strong>Zevo decides</strong></span><ChevronRight size={17}/></summary>
      <div className="task-inline-details"><div className="task-file-binding"><span>Data query</span><div className="task-inference-query">{query}</div></div></div>
    </details>;
  }
  return <details className="task-inline-dataset" onToggle={e => setOpen(e.currentTarget.open)}>
    <summary className="task-dataset-row"><span className="task-dataset-name">{!training && <span className="task-row-number">{String(index+1).padStart(2,"0")}</span>}<strong>{item.name}</strong></span><ChevronRight size={17}/></summary>
    {open && <div className="task-inline-details">{item.files.map((f,i) => <Binding key={`${f.role}-${i}`} file={f} publicOnly={publicOnly}/>)}{item.inference_query !== undefined && <div className="task-file-binding"><span>inference query</span><div>{item.inference_query ? <div className="task-inference-query">{item.inference_query}</div> : <span className="text-slate-500">Not recorded</span>}</div></div>}</div>}
  </details>;
}
function InputGroup({ title, items, search, publicOnly }: {title:string; items:InputSuite[]; search:string; publicOnly:boolean}) {
  const [all,setAll] = useState(false);
  const matches = items.map((item,index) => ({item,index})).filter(({item}) => `${item.name} ${item.inference_query || ""} ${item.files.map(f=>f.name+" "+f.detail).join(" ")}`.toLowerCase().includes(search.toLowerCase()));
  const visible = all || search ? matches : matches.slice(0,3);
  const zevoDecides = title === "Training data" && items.every(item => item.files.every(file => file.kind === "none" || file.kind === "query"));
  return <section className="task-input-group"><div className="task-group-heading"><h3>{title}{!zevoDecides && <span className="task-count">{items.length}</span>}</h3></div>
    {visible.map(({item,index})=><InputRow key={item.name+index} item={item} index={index} publicOnly={publicOnly}/>)}
    {!matches.length && <p className="task-empty">{search ? "No matching inputs." : "Not provided"}</p>}
    {!search && matches.length>3 && <button className="task-show-all" onClick={()=>setAll(v=>!v)}>{all?"Show less":`Show all ${matches.length}`}</button>}
  </section>;
}
function TaskContents({request, publicOnly}:{request:RunRequest;publicOnly:boolean}) {
  const [search,setSearch] = useState("");
  const settings = [

                  ["model", shortModel(request.base_model) || "Zevo decides"],
                  ...(request.model_query ? [["model query", request.model_query]] : []),
                  ["method", request.training_method || "Zevo decides"],
                  ...(request.method_query ? [["method query", request.method_query]] : []),
                  ...(request.training_method === "gkd" ? [[
                    "teacher model", String(request.method_config?.teacher_model || "\u2014"),
                  ]] : []),
                  ...(request.training_method === "online_dpo" ? [[
                    "reward model", String(request.method_config?.reward_model || "\u2014"),
                  ]] : []),
                  [
                    "maximum GPUs",
                    `${request.gpu_provider} · ${request.num_gpus ? request.num_gpus : "∞"}`,
                  ],
                  ["GPU allocation", gpuAllocationLabel(request.gpu_allocation_mode)],
                  ["generation backend", request.generation_backend],
                  ["Mid-training evaluation", request.adaptive_mid_training_evaluation ? "Agent decides" : "Off"],
                  ["queue limit", request.max_queue_wait_hours ? `${request.max_queue_wait_hours} h` : "Unlimited"],
                  ["final model destination", request.model_save_policy ? (request.model_save_policy.weights === "hf" ? "Hugging Face" : "GPU machine") : "Not recorded"],
                  ["model save path", request.model_save_policy ? (request.model_save_policy.weights === "hf" ? request.model_save_policy.hf_repo_id : request.model_save_policy.remote_dir) || "Not set" : "Not recorded"],
                  ...(request.model_save_policy?.weights === "hf" ? [["repository visibility", request.model_save_policy.hf_private ? "Private" : "Public"]] : []),
                  ["iterations", request.iteration_budget ? String(request.iteration_budget) : "\u221e"],
                  ["budget", request.max_cost_usd ? `$${request.max_cost_usd}` : "\u221e"],
                  ["time limit", request.max_runtime_hours ? `${request.max_runtime_hours} h` : "\u221e"],
                  ["test metric / target", `${fmtMetric(request.metric)} · ${request.metric_direction === "min" ? "Min" : "Max"}`],
                  ["validation metric / target", `${fmtMetric(request.validation_metric)} · ${request.validation_metric_direction === "min" ? "Min" : "Max"}`],
                  ["stop threshold", request.stop_threshold != null ? String(request.stop_threshold) : "not set"],
  ] as [string,string][];
  const training = request.files.filter(f=>f.role === "training data").map(f=>({name:f.kind === "none" || f.kind === "query" ? "Zevo decides" : f.detail.split("/").pop() || f.name,files:[f]}));
  const other = request.files.filter(f=>f.role !== "training data" && !f.role.startsWith("validation ") && !f.role.startsWith("test ") && f.kind !== "none").map(f=>({name:f.name || f.role,files:[f]}));
  return <div className="task-detail-layout"><aside className="task-overview">
    <section className="task-side-objective"><h2>Objective</h2><p className="task-objective">{request.task_objective || "No objective recorded."}</p></section>
    <section className="task-side-settings"><h3>Settings</h3><dl className="task-config">{settings.map(([k,v])=><div className="task-setting-row" key={k}><dt>{k}</dt><dd title={k.endsWith(" query") ? undefined : v} className={k.endsWith(" query") ? "task-setting-query-value" : undefined}>{v}</dd></div>)}</dl></section>
    <section className="task-side-agents"><h3>Agent configuration</h3><dl className="task-config">{request.agents.filter(a=>a.agent_id!=="evaluation").map(a=><div key={a.agent_id}><dt>{a.agent_id}</dt><dd>{a.variants.filter(v=>v.model!=="no-llm").map(v=>agentExecutionLabel(v.driver,shortModel(v.model))).filter(Boolean).join(", ") || "No model execution recorded"}</dd></div>)}</dl>{!request.agents.length && <p className="text-slate-500">No agent executions recorded.</p>}</section>
  </aside><div className="task-inputs-scroll"><div className="task-inputs-heading"><label className="task-search"><Search size={17}/><input aria-label="Search datasets" placeholder="Find a dataset…" value={search} onChange={e=>setSearch(e.target.value)}/></label></div>
    <InputGroup title="Validation sets" items={requestSuite(request,"validation")} search={search} publicOnly={publicOnly}/>
    {request.test_inputs_restricted ? <section className="task-input-group"><h3>Test sets</h3><p className="task-empty">Available after the run completes.</p></section> : <InputGroup title="Test sets" items={requestSuite(request,"test")} search={search} publicOnly={publicOnly}/>}
    {!!training.length && <InputGroup title="Training data" items={training} search={search} publicOnly={publicOnly}/>}
    {!!other.length && <InputGroup title="Other inputs" items={other} search={search} publicOnly={publicOnly}/>}
  </div></div>;
}
export function TaskDetailsModal({run,onClose,publicOnly=false}:{run:{id:string;name:string}|null;onClose:()=>void;publicOnly?:boolean}) {
  const {data,error,mutate}=useSWR<RunRequest>(run ? `/api/runs/${run.id}/request` : null);
  return <Modal open={!!run} fullscreen title={data?.task_name || run?.name || "Task details"} kicker="Task details" subtitle={data?.setting_name ? <div className="task-setting-subtitle"><span>Setting</span><span>{data.setting_name}</span>{!publicOnly && data.task_ref && data.setting_ref && <Link to={`/tasks?task=${encodeURIComponent(data.task_ref)}&setting=${encodeURIComponent(data.setting_ref)}&q=${encodeURIComponent(data.task_name)}`} onClick={onClose}>Open Setting ↗</Link>}</div> : undefined} badge={!publicOnly && data?.task_predefined && data.task_ref ? <Link className="task-open-link" to={`/tasks?task=${encodeURIComponent(data.task_ref)}&q=${encodeURIComponent(data.task_name)}`} onClick={onClose}>Open in Tasks ↗</Link> : undefined} onClose={onClose}>
    {error ? <div className="p-8"><p role="alert">Unable to load task details.</p><button className="btn mt-4" onClick={()=>void mutate()}>Retry</button></div> : data && run ? <TaskContents key={run.id} request={data} publicOnly={publicOnly}/> : <p role="status" className="p-8">Loading task details…</p>}
  </Modal>;
}
