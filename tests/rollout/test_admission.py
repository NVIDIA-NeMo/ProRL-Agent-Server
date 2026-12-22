"""Admission at both scheduler and gateway boundaries."""

import asyncio
import time
from types import SimpleNamespace

import httpx
import pytest

from polar.gateway.dispatcher import GatewayCapacityError, ManagedSession, SessionDispatcher
from polar.rollout.balancer import NodeScheduler
from polar.rollout.models import NodeRegistrationRequest, NodeStageMetrics, SessionContext, TaskRequest
from polar.rollout.pipeline import Pipeline


def register(scheduler, name="pinned", cap=4):
    return scheduler.register_node(NodeRegistrationRequest(
        node_id=name, gateway_url=f"http://{name}", max_init_workers=4,
        max_run_workers=4, max_postrun_workers=4, max_active_sessions=cap,
    ))


def test_pin_does_not_spill_and_every_stage_counts():
    scheduler = NodeScheduler()
    assert register(scheduler).max_active_sessions == 4
    register(scheduler, "other")
    scheduler.heartbeat("pinned", metrics=NodeStageMetrics(
        init_inflight=1, ready_depth=1, run_inflight=1, postrun_inflight=1,
    ))
    assert scheduler.acquire_node("pinned") is None
    assert scheduler.acquire_node().node_id == "other"
    scheduler.heartbeat("pinned", metrics=NodeStageMetrics(ready_depth=3))
    assert scheduler.acquire_node("pinned").dispatch_reservations == 1
    assert scheduler.acquire_node("pinned") is None
    scheduler.release_reservation("pinned")
    assert scheduler.acquire_node("pinned") is not None


@pytest.mark.asyncio
async def test_gateway_checks_last_slot_under_lock(tmp_path):
    dispatcher = SessionDispatcher(max_init_workers=1, max_run_workers=1,
                                   max_postrun_workers=1, max_active_sessions=1)
    waiting, release = asyncio.Event(), asyncio.Event()

    async def stage(session):
        pass

    async def cleanup(session):
        waiting.set()
        await release.wait()

    def session(i):
        return ManagedSession(request=SimpleNamespace(session_id=str(i)), timer=None,
                              session_dir=tmp_path, artifacts_dir=tmp_path)

    dispatcher.on_init = dispatcher.on_run = stage
    dispatcher.on_postrun = cleanup
    await dispatcher.start()
    try:
        results = await asyncio.gather(*(dispatcher.enqueue(session(i)) for i in range(5)),
                                       return_exceptions=True)
        assert results.count(None) == 1
        assert sum(isinstance(e, GatewayCapacityError) for e in results) == 4
        await asyncio.wait_for(waiting.wait(), 1)
        with pytest.raises(GatewayCapacityError):
            await dispatcher.enqueue(session(6))
        release.set()
        async with asyncio.timeout(1):
            while await dispatcher.active_count():
                await asyncio.sleep(0)
        await dispatcher.enqueue(session(7))
    finally:
        await dispatcher.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("response_code", [429, 409])
async def test_capacity_retries_and_duplicate_recovery(response_code):
    scheduler = NodeScheduler()
    register(scheduler, cap=1)
    register(scheduler, "other")
    pipeline = Pipeline(callback_url="http://control", save_dir=None, scheduler=scheduler,
                        dispatch_poll_interval_seconds=0.001)
    task = TaskRequest(task_id="t", instruction="test", agent={"harness": "test"},
                       metadata={"required_gateway_node_id": "pinned"})
    session = SessionContext("s", "t", task, time.monotonic() + 2)
    methods = []

    def respond(request):
        assert request.url.host == "pinned"
        methods.append(request.method)
        if len(methods) == 1:
            return httpx.Response(response_code)
        return httpx.Response(200, json={"task_id": "t", "session_id": "s"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        pipeline._client = client
        assert (await pipeline._dispatch_session(session)).session_id == "s"
    assert methods == ["POST", "POST" if response_code == 429 else "GET"]
    assert scheduler.get_node("pinned").healthy
    assert scheduler.get_node("pinned").dispatch_reservations == 1
