import httpx
import pytest

from impactdesk.web import app

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://desk") as c:
        yield c


async def test_index_serves_page(client):
    r = await client.get("/")
    assert r.status_code == 200
    assert "impact" in r.text.lower()


async def test_studies_lists_all_seven(client):
    r = await client.get("/api/studies")
    assert r.status_code == 200
    studies = r.json()["studies"]
    assert len(studies) == 7
    assert sum(s["graded"] for s in studies) == 4  # the Meridian ones carry truth


async def test_analyze_offer_ab(client):
    r = await client.get("/api/analyze/meridian-offer-ab")
    assert r.status_code == 200
    body = r.json()
    assert body["guard"]["passed"] is True
    assert body["guard"]["violations"] == []
    assert body["chart"]["kind"] == "ab"
    assert body["chart"]["truth"] == 1.8
    assert body["verdict"] == "worked"


async def test_analyze_did_chart_series(client):
    r = await client.get("/api/analyze/meridian-regional-did")
    body = r.json()
    assert body["chart"]["kind"] == "did"
    assert len(body["chart"]["times"]) == 18
    assert len(body["chart"]["treated"]) == len(body["chart"]["control"]) == 18


async def test_unknown_study_404(client):
    r = await client.get("/api/analyze/atlantis")
    assert r.status_code == 404
