from zevo.api.run_inputs import input_suites


def classify(path):
    return {"kind": "path" if path else "none", "name": path.rsplit("/", 1)[-1], "detail": path, "remote": False, "url": ""}


def test_all_members_keep_original_bindings_and_match_by_name():
    saved = [{"name": name, "test_set": f"original/{name}.csv", "sample_submission": f"{name}_submission.csv"} for name in ["law", "case", "pro"]]
    active = [{"name": name, "test_set": f"frozen/{name}.csv", "answer_fields": [f"{name}_answer"], "metric": "accuracy", "inference_query": f"Solve {name}: {{problem}}"} for name in ["pro", "law", "case"]]
    suites = input_suites({"validation_sets": active}, {"validation_sets": saved, "test_sets": saved}, {"test_sets": active}, reveal_holdout=True, classify=classify)
    for lane in ("validation", "test"):
        assert [m["name"] for m in suites[lane]] == ["law", "case", "pro"]
        for m in suites[lane]:
            assert m["inference_query"] == f'Solve {m["name"]}: {{problem}}'
            assert m["files"][0]["detail"] == f'original/{m["name"]}.csv'
            assert m["files"][1]["detail"] == f'{m["name"]}_answer'
            assert m["files"][2]["detail"] == f'{m["name"]}_submission.csv'


def test_hidden_holdout_does_not_leak_from_any_source():
    member = {"name": "private", "test_set": "private/questions.csv", "inference_query": "Private prompt"}
    suites = input_suites({"test_sets": [member], "test_set": "private/scalar.csv"}, {"test_sets": [member]}, {"test_sets": [member]}, reveal_holdout=False, classify=classify)
    assert suites == {"validation": [], "test": []}


def test_legacy_scalars_and_missing_optional_files():
    suites = input_suites({"validation_set":"validation.csv", "validation_answer_fields":["answer"], "validation_metric":"accuracy"}, {}, {"test_set":"test.csv", "test_answer_fields":["label"], "evaluation_script":"score.py"}, reveal_holdout=True, classify=classify)
    assert len(suites["validation"]) == len(suites["test"]) == 1
    assert suites["validation"][0]["files"][1]["detail"] == "answer"
    assert suites["validation"][0]["files"][2]["kind"] == "none"
    assert suites["test"][0]["files"][3]["detail"] == "score.py"


def test_named_members_do_not_borrow_unrelated_bindings():
    suites = input_suites({"validation_sets":[{"name":"wrong","answer_fields":["secret"]}]}, {"validation_sets":[{"name":"right","test_set":"right.csv"}]}, {}, reveal_holdout=True, classify=classify)
    assert suites["validation"][0]["files"][1]["kind"] == "none"


import inspect
import pytest
from starlette.requests import Request
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from zevo.db.models import Base, Run, Ticket, Task, TaskSetting
from zevo.api.routers.shared.runs import get_run_request


@pytest.mark.asyncio
@pytest.mark.parametrize("status, visible", [("running", False), ("success", True)])
async def test_request_endpoint_reports_complete_suites_without_holdout_leak(status, visible):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    members = [{"name":n,"test_set":f"/inputs/{n}.csv","answer_fields":["answer"],"metric":"accuracy"} for n in ["A","B","C"]]
    async with sessions() as db:
        run = Run(id="suite-request",task_name="",task_objective="suite",agent_objective="suite",status=status,metric="suite_average",input_snapshot={"sources":{"validation_sets":members,"test_sets":members}},holdout={"test_sets":members},history=[])
        db.add(run)
        await db.commit()
        kwargs = {"ctx":("service",None)} if "ctx" in inspect.signature(get_run_request).parameters else {}
        result = await get_run_request(run.id, Request({"type":"http","headers":[]}), db, **kwargs)
        assert [x["name"] for x in result.validation_sets] == ["A","B","C"]
        assert len(result.test_sets) == (3 if visible else 0)
        assert result.test_inputs_restricted is not visible
        assert result.setting_ref is None
        assert result.setting_name == ""
        assert any(f["role"].startswith("test ") for f in result.files) is visible
    await engine.dispose()


def test_saved_queries_override_active_queries_by_member_identity():
    suites = input_suites({"validation_sets":[{"name":"math","inference_query":"new"}]},
        {"validation_sets":[{"name":"math","inference_query":"original {problem}"}]}, {},
        reveal_holdout=False, classify=classify)
    assert suites["validation"][0]["inference_query"] == "original {problem}"


def test_legacy_queries_and_missing_queries_are_explicit():
    suites = input_suites({"validation_set":"v.csv","validation_inference_query":"Validate {question}"}, {},
        {"test_set":"t.csv","inference_query":"Test {question}"}, reveal_holdout=True, classify=classify)
    assert suites["validation"][0]["inference_query"] == "Validate {question}"
    assert suites["test"][0]["inference_query"] == "Test {question}"
    missing = input_suites({"validation_sets":[{"name":"unknown"}]}, {}, {}, reveal_holdout=False, classify=classify)
    assert missing["validation"][0]["inference_query"] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("dataset", ["", "org/pinned-dataset"])
async def test_request_preserves_queries_and_catalogue_reference(dataset):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with sessions() as db:
        task = Task(name="catalogue-task", task_objective="Solve problems", metric="accuracy", metric_direction="max")
        if hasattr(task, "tenant_id"):
            task.tenant_id = "test-tenant"
        db.add(task)
        await db.flush()
        setting = TaskSetting(task_name=task.name, name="s1")
        if hasattr(setting, "task_id"):
            setting.task_id = task.id
            setting.tenant_id = task.tenant_id
        db.add(setting)
        await db.flush()
        run = Run(id="query-run",task_name=task.name,task_objective="Solve problems",
                  agent_objective="Solve problems",status="success",metric="accuracy",history=[])
        if hasattr(task, "id"):
            run.task_id = task.id
        db.add(run)
        await db.flush()
        query = "Use org/examples and keep only verified terminating solutions."
        ticket = Ticket(id="query-supervisor",run_id=run.id,agent_id="orchestrator",
            payload={"user_request":{"dataset":dataset,"data_query":query,
                "model_query":"Choose model", "method_query":"Choose method"}})
        db.add(ticket)
        await db.flush()
        run.supervisor_ticket_id = ticket.id
        run.setting_id = setting.id
        run.setting_name = setting.name
        await db.commit()
        kwargs = {"ctx":("service",None)} if "ctx" in inspect.signature(get_run_request).parameters else {}
        result = await get_run_request(run.id, Request({"type":"http","headers":[]}), db, **kwargs)
        training = result.files[0]
        assert (training["query"] if dataset else training["detail"]) == query
        assert result.model_query == "Choose model"
        assert result.method_query == "Choose method"
        assert result.setting_ref == setting.id
        assert result.setting_name == "s1"
        assert result.task_predefined
        assert result.task_ref == getattr(task, "id", task.name)
    await engine.dispose()
