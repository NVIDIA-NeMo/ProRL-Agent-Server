import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from polar.platform.result_store import list_result_paths, read_result_json, write_result_json
from polar.rollout import server
from polar.rollout.balancer import NodeScheduler
from polar.rollout.client import load_task_result, submit_and_wait
from polar.rollout.manager import RolloutManager
from polar.rollout.models import SessionResult, TaskRequest, TaskResult
from polar.rollout.pipeline import Pipeline


def sample(session):
    return SessionResult(
        task_id="t", session_id=session, status="COMPLETED",
        trajectory={"status": "COMPLETED", "traces": [{
            "prompt_ids": [1], "response_ids": [2, 3], "loss_mask": [1, 0],
            "response_logprobs": [-0.3, 0.0], "reward": 1.0,
            "metadata": {"source": "东京"},
        }]},
    )


@pytest.mark.asyncio
async def test_store_releases_early_and_restores_submission_order(tmp_path, monkeypatch):
    scheduler = NodeScheduler()
    pipeline = Pipeline(callback_url="http://control", save_dir=str(tmp_path),
                        scheduler=scheduler)
    manager = RolloutManager(pipeline=pipeline, scheduler=scheduler)
    order = []
    done, release = asyncio.Event(), asyncio.Event()
    delivered = []

    async def dispatch(session):
        order.append(session.session_id)
        return None

    async def wait(session, request, future):
        if session.session_id == order[0]:
            await release.wait()
        return sample(session.session_id)

    async def callback(url, result):
        delivered.append(result)
        done.set()

    monkeypatch.setattr(pipeline, "_dispatch_session", dispatch)
    monkeypatch.setattr(pipeline, "_wait_for_result", wait)
    monkeypatch.setattr(manager, "_post_callback", callback)
    task = TaskRequest(task_id="t", num_samples=3, instruction="test", agent={"harness": "test"},
                       callback_url="http://callback", result_delivery="paths")
    try:
        await manager.submit_task(task)
        async with asyncio.timeout(4):
            while manager.get_task("t").completed_sessions < 2:
                await asyncio.sleep(0.01)
        assert manager.get_task("t").results == []
        assert not manager._tasks["t"].results
        summary = manager.list_tasks()[0]
        assert (summary["status"], summary["mean_reward"], summary["mean_traces"]) == ("running", 1, 1)
        release.set()
        await asyncio.wait_for(done.wait(), 3)
        status = manager.get_task("t")
        assert status.status == "completed"
        assert status.result_paths == delivered[0].result_paths
        assert status.results == delivered[0].results == []
        hydrated = load_task_result(delivered[0], allowed_root=tmp_path, expected_sessions=3)
        assert hydrated.results == [sample(sid) for sid in order]
        assert len(manager.list_sessions_for("t")) == 3

        def reply(request):
            if request.method == "POST":
                return httpx.Response(200, json={"task_id": "t"})
            return httpx.Response(200, json=status.model_dump(mode="json"))

        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            result = await submit_and_wait(client, "http://test", task.model_dump(mode="json"),
                                           allowed_root=tmp_path, poll_interval=0)
            assert result == hydrated
    finally:
        release.set()
        await pipeline.close()


def test_storage_validation_and_legacy_reader(tmp_path):
    root = tmp_path / "allowed"
    root.mkdir()
    plain = root / "ses_s.json"
    path = root / "ses_s.json.zst"
    payload = Pipeline._storage_payload(sample("s"))
    plain.write_text(json.dumps(payload))
    write_result_json(path, payload)
    assert read_result_json(plain) == read_result_json(path)
    assert list_result_paths(root) == [path]

    def load(*paths):
        task = TaskResult(task_id="t", status="completed", result_paths=list(map(str, paths)))
        return load_task_result(task, allowed_root=root, expected_sessions=len(paths))

    assert load(plain).results == [sample("s")]
    with pytest.raises(ValueError, match="duplicate"):
        load(path, plain)
    write_result_json(path, dict(payload, task_id="other"))
    with pytest.raises(ValueError, match="task_id"):
        load(path)
    write_result_json(path, dict(payload, session_id="other"))
    with pytest.raises(ValueError, match="session_id"):
        load(path)
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="failed to read"):
        load(path)
    outside = tmp_path / "ses_x.json"
    outside.write_text(json.dumps(payload))
    link = root / outside.name
    link.symlink_to(outside)
    with pytest.raises(ValueError, match="outside"):
        load(link)


@pytest.mark.asyncio
async def test_paths_require_storage():
    scheduler = NodeScheduler()
    pipeline = Pipeline(callback_url="http://control", save_dir=None, scheduler=scheduler)
    manager = RolloutManager(pipeline=pipeline, scheduler=scheduler)
    with pytest.raises(ValueError, match="save directory"):
        await manager.submit_task(TaskRequest(task_id="t", instruction="test",
                                  agent={"harness": "example"}, result_delivery="paths"))


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", ["inline", "paths"])
async def test_task_id_with_slash_runs_and_polls(tmp_path, monkeypatch, delivery):
    scheduler = NodeScheduler()
    pipeline = Pipeline(callback_url="http://control", save_dir=str(tmp_path), scheduler=scheduler)
    manager = RolloutManager(pipeline=pipeline, scheduler=scheduler)
    monkeypatch.setattr(server, "get_state", lambda: SimpleNamespace(manager=manager))
    dispatched = []

    async def dispatch(session):
        dispatched.append(session.session_id)

    async def wait(session, request, future):
        return sample(session.session_id).model_copy(update={"task_id": session.task_id})

    monkeypatch.setattr(pipeline, "_dispatch_session", dispatch)
    monkeypatch.setattr(pipeline, "_wait_for_result", wait)

    def payload(task_id):
        return {"task_id": task_id, "instruction": "test", "agent": {"harness": "test"},
                "result_delivery": delivery}

    try:
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport) as client, asyncio.timeout(4):
            result = await submit_and_wait(client, "http://test", payload("swe/foo-1"),
                                           allowed_root=tmp_path, poll_interval=0.01)
            assert (result.status, result.results[0].task_id) == ("completed", "swe/foo-1")
            sessions = await client.get("http://test/tasks/swe/foo-1/sessions")
            assert sessions.json()["sessions"][0]["reward"] == 1.0
            for bad in ("a/../../b", ".."):
                response = await client.post("http://test/rollout/task/submit", json=payload(bad))
                assert response.status_code == 409
        assert len(dispatched) == 1
    finally:
        await pipeline.close()
