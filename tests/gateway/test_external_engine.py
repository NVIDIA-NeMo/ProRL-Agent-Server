import asyncio
import json

import httpx
import pytest

from polar.config.topology import GatewayNodeConfig
from polar.gateway.engine import InferenceEngine, get_engine
from polar.gateway.proxy import InferenceClient, UpstreamHTTPError


class Payload(dict):
    pass


class Provider(InferenceEngine):
    completion_endpoint = "/generate"
    identity_header_names = frozenset({"x-session", "authorization"})
    retry_statuses = frozenset({503})

    def prepare_request(self, request):
        payload = Payload(seed=request["id"] + 10)
        payload.local_context = request["id"]
        return payload

    def request_metadata(self, prepared):
        return {"seed": prepared["seed"]}

    def decode_response(self, response):
        return json.loads(response.text.removeprefix("data: "))

    def attach_request_metadata(self, prepared, response):
        return {**response, "context": prepared.local_context}


def test_provider_resolution():
    path = f"{__name__}:Provider"
    node = GatewayNodeConfig(inference={"import_path": path})
    engine = get_engine(node.engine, import_path=node.inference.import_path)
    assert isinstance(engine, Provider)
    assert GatewayNodeConfig.model_validate(node.model_dump()) == node
    with pytest.raises(ValueError, match="either"):
        GatewayNodeConfig(inference={"engine": "sglang", "import_path": path})
    with pytest.raises(TypeError):
        get_engine("sglang", import_path="builtins:str")


@pytest.mark.asyncio
async def test_context_identity_and_seed_across_concurrent_retries():
    calls = []

    async def handler(request):
        assert request.url.path == "/generate"
        assert request.headers["x-session"] == "session"
        assert "authorization" not in request.headers
        assert "x-other" not in request.headers
        body = json.loads(request.content)
        assert list(body) == ["seed"]
        calls.append(body["seed"])
        await asyncio.sleep(0)
        if body["seed"] == 11 and calls.count(11) == 1:
            return httpx.Response(503)
        return httpx.Response(200, text="data: " + json.dumps(body))

    provider = InferenceClient("http://example", Provider())
    async with httpx.AsyncClient(base_url="http://example", transport=httpx.MockTransport(handler)) as c:
        provider._client = c
        headers = {"x-session": "session", "authorization": "forbidden", "x-other": "no"}
        req = [{"id": 1}, {"id": 2}]
        out = await asyncio.gather(*(provider.completion(r, identity_headers=headers) for r in req))
        assert out == [{"context": 1, "seed": 11}, {"context": 2, "seed": 12}]
        assert [r["seed"] for r in req] == [11, 12]
        assert sorted(calls) == [11, 11, 12]
        assert provider._inflight_generations == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("status,attempts", [(400, 1), (503, 3)])
async def test_error_releases_generation_slot(status, attempts):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status)

    provider = InferenceClient("http://example", Provider())
    async with httpx.AsyncClient(base_url="http://example", transport=httpx.MockTransport(handler)) as c:
        provider._client = c
        with pytest.raises(UpstreamHTTPError):
            await provider.completion({"id": 1})
        assert len(calls) == attempts
        with pytest.raises(KeyError):
            await provider.completion({})
        assert provider._inflight_generations == 0


@pytest.mark.asyncio
async def test_pause_and_resume_with_unnamed_provider():
    provider = InferenceClient("http://example", Provider())
    status = await provider.pause_generation()
    assert (status["paused"], status["engine"]) == (True, "external")
    assert (await provider.resume_generation())["paused"] is False
