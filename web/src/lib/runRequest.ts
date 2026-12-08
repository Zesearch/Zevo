import type { GenerationBackend, GpuProvider } from "./api";
export type InputBinding = {role:string; query?:string; kind:"registered"|"huggingface"|"uploaded"|"query"|"path"|"none"|"columns"; name:string; detail:string; remote:boolean; url:string};
export type InputSuite = {name:string; metric?:string; inference_query?:string; metric_direction?:string; files:InputBinding[]};
export type RunRequest = {
  task_name: string;
  task_predefined: boolean;
  task_ref?: string | null;
  setting_ref?: string | null;
  setting_name?: string;
  task_objective: string;
  model_query?: string;
  method_query?: string;
  base_model: string;
  training_method: string;
  method_config: Record<string, unknown>;
  iteration_budget: number;
  stop_threshold: number | null;
  metric: string;
  metric_direction: "max" | "min";
  validation_metric: string;
  validation_metric_direction: "max" | "min";
  max_cost_usd: number;
  max_runtime_hours: number;
  max_queue_wait_hours: number;
  gpu_allocation_mode: string;
  model_save_policy?: import("../components/ModelSaveFields").ModelSavePolicy | null;
  gpu_provider: GpuProvider;
  num_gpus: number;
  adaptive_mid_training_evaluation?: boolean;
  generation_backend: GenerationBackend;
  files: InputBinding[];
  validation_sets?: InputSuite[];
  test_sets?: InputSuite[];
  test_inputs_restricted?: boolean;
  // What each role actually ran on, read back from this run's heartbeats.
  agents: {
    agent_id: string;
    heartbeats: number;
    variants: { driver: string; model: string; heartbeats: number }[];
  }[];
};

/** Older servers expose a single lane binding instead of a named suite. */
export function requestSuite(request: RunRequest, lane: "validation" | "test"): InputSuite[] {
  const suite = request[`${lane}_sets`];
  if (suite !== undefined) return suite;
  const files = request.files.filter(f => f.role.startsWith(`${lane} `));
  const dataset = files.find(f => f.role === `${lane} set`);
  if (!dataset || dataset.kind === "none") return [];
  return [{name:dataset.detail.split("/").pop() || dataset.name || lane, files:files.map(f => ({...f,role:f.role.slice(lane.length + 1)}))}];
}
