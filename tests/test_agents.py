import asyncio
import json

from modelpick.dataset import load_task
from modelpick.mcp_server import build_server
from modelpick.service import EvalService
from modelpick.testing import FakeProvider


def _payload(result):
    if isinstance(result, tuple):  # some SDK versions return (content, structured)
        result = result[1] if isinstance(result[1], dict) else result[0]
    if isinstance(result, dict):
        return result.get("result", result)
    sc = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
    if sc:
        return sc["result"] if set(sc) == {"result"} else sc
    content = getattr(result, "content", result)
    return json.loads(content[0].text)


def test_mcp_parallel_jobs(examples_dir, tmp_path):
    tasks = [examples_dir / "health_intent.yaml", examples_dir / "text_to_sql.yaml"]
    fake = FakeProvider.for_task(*[load_task(t) for t in tasks])

    async def go():
        svc = EvalService(fake.config(), transport=fake.transport(), use_cache=False)
        server = build_server(svc)
        names = {t.name for t in await server.list_tools()}
        assert {"start_eval", "job_status", "job_result", "generate_examples", "ask"} <= names
        provs = _payload(await server.call_tool("list_providers", {}))
        assert provs["providers"][0]["name"] == "fake" and "fake-key" not in json.dumps(provs)
        started = _payload(
            await server.call_tool("start_eval", {"task_paths": [str(t) for t in tasks], "out_dir": str(tmp_path)})
        )["started"]
        assert len(started) == 2
        for _ in range(400):
            status = _payload(await server.call_tool("job_status", {}))
            if all(j["status"] != "running" for j in status["jobs"]):
                break
            await asyncio.sleep(0.05)
        results = [_payload(await server.call_tool("job_result", {"job_id": s["job_id"]})) for s in started]
        await svc.aclose()
        return results

    results = asyncio.run(go())
    assert all(r["status"] == "done" for r in results), results
    assert {r["result"]["best"] for r in results} == {"fake/oracle"}


def test_serve_openai_compatible(examples_dir, tmp_path):
    from starlette.testclient import TestClient

    from modelpick.serve import build_app

    task = load_task(examples_dir / "health_intent.yaml")
    fake = FakeProvider.for_task(task)
    picked = tmp_path / "picked.yaml"
    picked.write_text(
        json.dumps({"task": "health-intent", "system": task.system, "params": {}, "chain": [{"ref": "fake/oracle"}]})
    )
    client = TestClient(build_app([picked], config=fake.config(), transport=fake.transport()))
    assert client.get("/v1/models").json()["data"][0]["id"] == "health-intent"
    r = client.post(
        "/v1/chat/completions",
        json={"model": "health-intent", "messages": [{"role": "user", "content": task.examples[1].input}]},
    )
    assert r.status_code == 200 and "create_goal" in r.json()["choices"][0]["message"]["content"]
    s = client.post(
        "/v1/chat/completions",
        json={
            "model": "health-intent",
            "stream": True,
            "messages": [{"role": "user", "content": task.examples[1].input}],
        },
    )
    assert "data: [DONE]" in s.text
    assert client.post("/v1/chat/completions", json={"model": "nope", "messages": []}).status_code == 404
