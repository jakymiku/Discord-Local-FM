"""No live services, binaries, or user's cache needed."""

import asyncio
from collections import Counter

import httpx
import pytest

from discord_local_fm.config import IntelConfig
from discord_local_fm.core.intel_fetcher import IntelFetcher, resolve_weather_area

_FEED = """<rss><channel><item>
<title>ゲームショウ開催</title>
<link>http://127.0.0.1/private</link>
<description><![CDATA[<p>新作発表。</p><script>unsafe()</script>[pause] @everyone
https://bad.example/ \u202e]]></description></item></channel></rss>"""


async def test_partial_results_no_follow_and_persisted_playback_ack(tmp_path):
    urls = []

    def reply(request):
        url = request.url
        urls.append(str(url))
        if url.path.endswith("130000.json"):
            return httpx.Response(200, json={"targetArea": "東京都", "text": "晴れ"})
        if url.path.endswith("map.json"):
            return httpx.Response(200, json=[{"headlineText": "北海道で大雨警報"}])
        if url.path.endswith(".xml"):
            return httpx.Response(200, text=_FEED)
        if url.path == "/search":
            assert url.params["format"] == "json"
            return httpx.Response(
                200,
                json={
                    "results": [{"title": "ゲームショウ開催", "url": "http://127.0.0.1/private"}]
                },
            )
        if url.path == "/scrape" and "jartic" in url.params["url"]:
            return httpx.Response(200, json={"markdown": "東名高速 通行止め"})
        raise httpx.ReadTimeout("offline")

    async def render(url):
        if "traininfo.jreast" in url:
            return "<tr><td>東北新幹線</td><td>運転見合わせ</td></tr>"
        raise RuntimeError("unavailable")

    options = dict(cache_dir=tmp_path, transport=httpx.MockTransport(reply), render=render)
    fetcher = IntelFetcher(IntelConfig(), **options)
    items = await fetcher.fetch()
    assert {x.category for x in items} >= {"weather", "rail", "highway"}
    assert {x.summary for x in items if x.category == "weather"} == {"晴れ", "北海道で大雨警報"}
    assert not any("private" in url or "bad.example" in url for url in urls)
    news = [x for x in items if x.title == "ゲームショウ開催"]
    assert len(news) == 1 and news[0].summary == "新作発表。"
    assert len(news[0].source_hash) == 64
    calls = len(urls)
    assert await fetcher.fetch() == items
    weather = next(x for x in items if x.category == "weather")
    fetcher.mark_read(weather)
    assert weather.source_hash not in fetcher._cache.read
    assert await fetcher.fetch() == items
    fetcher._cache.read.append(weather.source_hash)  # Legacy cache
    fetcher.mark_read(news[0])
    reopened = IntelFetcher(IntelConfig(), **options)
    assert await reopened.fetch() == [x for x in items if x != news[0]]
    assert len(urls) == calls


async def test_cadence_and_single_refresh_for_concurrent_readers(tmp_path):
    calls = Counter()
    now = 0

    def reply(request):
        url = request.url
        if url.path.endswith("130000.json"):
            calls["weather"] += 1
            return httpx.Response(200, json={"targetArea": "東京", "text": "雨"})
        if url.path.endswith(".xml"):
            calls[url.path] += 1
            return httpx.Response(200, text=_FEED.replace("ゲームショウ開催", url.path))
        if url.path == "/search":
            calls["traffic" if "全国" in url.params["q"] else "news"] += 1
        return httpx.Response(503)

    fetcher = IntelFetcher(
        IntelConfig(), transport=httpx.MockTransport(reply), cache_dir=tmp_path, clock=lambda: now
    )
    first, second = await asyncio.gather(fetcher.fetch(), fetcher.fetch())
    assert first == second
    assert {item.category for item in first} == {"weather", "general", "game", "tech", "ai"}
    for instant, counts in [(0, (1, 0, 4)), (900, (1, 0, 4)), (1200, (1, 0, 8)), (1800, (2, 0, 8))]:
        now = instant
        await fetcher.fetch()
        assert (calls["weather"], calls["traffic"], calls["news"]) == counts


async def test_unsafe_and_failed_sources_are_isolated(tmp_path):
    (tmp_path / "intel.json").write_text("broken")
    requested = []

    async def reply(request):
        url = request.url
        requested.append(str(url))
        if url.path.endswith("130000.json"):
            await asyncio.sleep(1)
        if url.path.endswith("016000.json"):
            return httpx.Response(200, json={"targetArea": "北海道", "text": "雪"})
        if url.path.endswith("270000.json"):
            return httpx.Response(200, json={"targetArea": "大阪", "text": "a" * 600_000})
        if url.path.endswith("index.xml"):
            return httpx.Response(200, text='<!DOCTYPE rss [<!ENTITY x "payload">]>' + _FEED)
        return httpx.Response(302, headers={"Location": "https://evil.example/"})

    fetcher = IntelFetcher(
        IntelConfig(news_categories=["game", "https://evil.example/"]),
        cache_dir=tmp_path,
        transport=httpx.MockTransport(reply),
        timeout=0.2,
    )
    assert [x.title for x in await fetcher.fetch()] == ["北海道"]
    assert all("evil.example" not in url for url in requested)


def test_reject_untrusted_configuration(tmp_path):
    for url in ("https://bad.example", "http://127.0.0.1@bad.example", "http://localhost/go"):
        with pytest.raises(ValueError):
            IntelFetcher(IntelConfig(rustxng_url=url), cache_dir=tmp_path)
    with pytest.raises(ValueError):
        IntelFetcher(IntelConfig(lightpanda_bin="untrusted.cmd"), enable_lightpanda=True)


async def test_traffic_refresh_failure_does_not_reemit_previous_disruption(tmp_path):
    now = 0

    def reply(request):
        if request.url.path == "/scrape" and "jartic" in request.url.params.get("url", ""):
            if not now:
                return httpx.Response(200, json={"markdown": "東名高速 通行止め"})
        return httpx.Response(503)

    fetcher = IntelFetcher(
        IntelConfig(news_categories=[]), transport=httpx.MockTransport(reply),
        cache_dir=tmp_path, clock=lambda: now,
    )
    assert [item.title for item in await fetcher.fetch()] == ["東名高速 通行止め"]
    now = 900
    assert await fetcher.fetch() == []


def test_runtime_enables_lightpanda_only_with_both_switches(tmp_path):
    from discord_local_fm.config import AppConfig
    from discord_local_fm.core.runtime import build_local_runtime

    cfg = AppConfig()
    cfg.intel.lightpanda_enabled = True
    assert build_local_runtime(cfg, {}, data_dir=tmp_path).intel._render is None
    cfg.intel.enabled = True
    with pytest.raises(ValueError, match="Lightpanda"):
        build_local_runtime(cfg, {}, data_dir=tmp_path)
    binary = tmp_path / "lightpanda.exe"
    binary.write_bytes(b"fixture-only")
    cfg.intel.lightpanda_bin = str(binary)
    assert callable(build_local_runtime(cfg, {}, data_dir=tmp_path).intel._render)


async def test_article_links_encodings_and_request_boundaries(tmp_path):
    from discord_local_fm.core.intel_fetcher import _parse, _Source

    source = _Source("game", "rss", "https://www.4gamer.net/rss/index.xml")
    base = "https://www.4gamer.net/"
    first, second, rejected = _parse(source, f"""
        <feed>
        <item><title>記事</title><link>{base}one</link></item>
        <entry><title>続報</title><link href="{base}two"/></entry>
        <entry><title>不正</title><link href="https://www.4gamer.net.evil.org/a"/></entry>
        </feed>""")
    assert rejected.source_url == source.url
    blocked = [rejected] + [first.model_copy(update={"source_url": link}) for link in (
        "http://www.4gamer.net/test", "https://www.itmedia.co.jp/test", base,
        "https://www.4gamer.net@localhost/private", None,
    )]
    calls = []
    body = "日本語の記事です。" * 50

    def respond(request):
        calls.append(str(request.url))
        if request.url.path == "/two":
            return httpx.Response(200, text=f'<meta name="description" content="{body}"/>')
        html = f"<article><nav>メニュー</nav><p>{body}</p><aside>広告</aside></article>"
        return httpx.Response(200, content=html.encode("cp932"))

    fetcher = IntelFetcher(
        IntelConfig(), cache_dir=tmp_path, transport=httpx.MockTransport(respond)
    )
    result = await fetcher.fetch_article_bodies([first, *blocked, second])
    assert sorted(calls) == [base + "one", base + "two"]
    assert result[0].summary == result[-1].summary == body
    assert result[1:-1] == blocked and not first.summary


async def test_article_failures_are_bounded_and_keep_originals(tmp_path):
    from discord_local_fm.core.models import IntelItem

    calls = []

    def respond(request):
        calls.append(request.url.path)
        if request.url.path == "/redirect":
            return httpx.Response(302, headers={"Location": "https://localhost/private"})
        if request.url.path == "/large":
            return httpx.Response(200, content=b"<p>" + b"a" * 524288 + b"</p>")
        raise httpx.ReadTimeout("offline")

    items = [
        IntelItem(
            category="general", title=path, summary="概要", source_hash=path,
            source_url=f"https://news.yahoo.co.jp/{path}",
        )
        for path in ("redirect", "large", "timeout", "over-budget")
    ]
    fetcher = IntelFetcher(
        IntelConfig(), cache_dir=tmp_path, transport=httpx.MockTransport(respond)
    )
    assert await fetcher.fetch_article_bodies(items, max_articles=3) == items
    assert sorted(calls) == ["/large", "/redirect", "/timeout"]


def test_long_jma_forecast_keeps_dated_and_background_paragraphs():
    import json

    from discord_local_fm.core.intel_fetcher import _parse, _Source

    forecast = "今日は、" + "晴れの見込みです。" * 60
    data = json.dumps({"targetArea": "東京", "text": "気圧配置です。\n" + forecast})
    source = _Source("weather", "forecast", "https://www.jma.go.jp/130000.json")
    assert _parse(source, data)[0].summary == forecast + " 気圧配置です。"


async def test_weather_scope_and_labels(tmp_path):
    offices = {
        "130000": "東京都", "270000": "大阪府", "230000": "愛知県",
        "016000": "石狩・空知・後志地方", "400000": "福岡県",
    }
    calls = []

    def reply(request):
        if request.url.host == "www.jma.go.jp":
            code = request.url.path.split("/")[-1].removesuffix(".json")
            calls.append(code)
            if code in offices:
                return httpx.Response(200, json={"targetArea": offices[code], "text": "晴れ"})
        return httpx.Response(503)

    options = dict(cache_dir=tmp_path, transport=httpx.MockTransport(reply))
    items = await IntelFetcher(IntelConfig(), **options).fetch()
    assert Counter(calls) == Counter(["map", *offices])
    assert {i.title for i in items} == {"東京", "大阪", "名古屋", "札幌", "福岡"}
    calls.clear()
    await IntelFetcher(IntelConfig(weather_scope="national"), **options).fetch()
    assert len(calls) == 57 and "471000" in calls


@pytest.mark.parametrize(("name", "code", "label"), [
    ("　札幌 ", "016000", "札幌"), ("北海道", "016000", "北海道"),
    ("愛知県", "230000", "愛知"), ("横浜市", "140000", "横浜"),
    ("那覇", "471000", "那覇"), ("宗谷", "011000", "宗谷"),
    ("鹿児島", "460100", "鹿児島"), ("京都府", "260000", "京都"),
])
def test_resolve_weather_area(name, code, label):
    assert resolve_weather_area(name) == (code, label)


@pytest.mark.parametrize("name", ["", "　", "東京\n", "静\x00岡", "../大阪", "火星"])
def test_invalid_weather_area(name):
    with pytest.raises(ValueError):
        resolve_weather_area(name)


async def test_weather_area_bypasses_cache(tmp_path):
    calls = []

    def reply(request):
        calls.append(str(request.url))
        if len(calls) > 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"targetArea": "神奈川県", "text": "今日は晴れ。"})

    fetcher = IntelFetcher(IntelConfig(), cache_dir=tmp_path, transport=httpx.MockTransport(reply))
    item = await fetcher.fetch_weather_area("横浜")
    assert item.title == "横浜" and item.summary == "今日は晴れ。"
    fetcher.mark_read(item)
    assert (await fetcher.fetch_weather_area("横浜")).source_hash == item.source_hash
    assert await fetcher.fetch_weather_area("横浜") is None
    assert calls == ["https://www.jma.go.jp/bosai/forecast/data/overview_forecast/140000.json"] * 3


async def test_filters_rustxng_reference_engines_and_rail_boilerplate(tmp_path):
    def reply(request):
        url = request.url
        if url.path == "/search":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "engine": "mdn",
                            "title": "CSS 生成コンテンツ",
                            "url": "https://developer.mozilla.org/ja/docs/Web/CSS",
                        },
                        {
                            "engine": "wikipedia",
                            "title": "ニュース",
                            "url": "https://ja.wikipedia.org/wiki/ニュース",
                        },
                        {
                            "engine": "wikinews",
                            "title": "新しい技術発表",
                            "url": "https://ja.wikinews.org/wiki/example",
                        },
                    ]
                },
            )
        if url.path == "/scrape" and "traininfo.jreast" in url.params.get("url", ""):
            return httpx.Response(
                200,
                json={
                    "markdown": (
                        "## 新幹線の運休情報\n"
                        "4時～翌2時の間、東北新幹線の運休情報をお知らせします。\n"
                        "東北新幹線で運転見合わせ\n"
                    )
                },
            )
        return httpx.Response(503)

    fetcher = IntelFetcher(
        IntelConfig(news_categories=["ai"]),
        cache_dir=tmp_path,
        transport=httpx.MockTransport(reply),
    )
    items = await fetcher.fetch()
    assert [i.title for i in items if i.category == "ai"] == ["新しい技術発表"]
    assert [i.title for i in items if i.category == "rail"] == ["東北新幹線で運転見合わせ"]


async def test_parses_yahoo_rail_table_and_cnexco_alerts(tmp_path):
    yahoo_html = """
    <div class="elmTblLstLine trouble"><table><tbody>
      <tr><th>路線</th><th>状況</th><th>詳細</th></tr>
      <tr><td><a href="/diainfo/196/0">身延線</a></td>
        <td><span>列車遅延</span></td><td>甲府駅での接続待ち...</td></tr>
      <tr><td><a href="/diainfo/1/0">山手線</a></td>
        <td><span>平常運転</span></td><td>事故・遅延情報はありません</td></tr>
    </tbody></table></div>
    """
    nexco_html = """
    <section class="important--area"><dl class="important--news">
      <dt><a>大雪による予防的通行止めの可能性区間のお知らせ</a></dt>
      <dd><div class="emargency_body">
        <p>E1東名等で予防的通行止めを実施する可能性があります。</p>
        <p>詳しくはこちらをご覧ください。</p></div></dd>
      <dt><a>アプリ更新のお知らせ</a></dt>
      <dd><div class="emargency_body"><p>新機能を追加しました。</p></div></dd>
    </dl></section>
    """

    def reply(request):
        if request.url.host == "transit.yahoo.co.jp" and request.url.path.endswith("/5"):
            return httpx.Response(200, text=yahoo_html)
        if request.url.host == "www.c-nexco.co.jp":
            return httpx.Response(200, text=nexco_html)
        return httpx.Response(503)

    fetcher = IntelFetcher(
        IntelConfig(news_categories=[]),
        cache_dir=tmp_path,
        transport=httpx.MockTransport(reply),
    )
    items = await fetcher.fetch()
    rail = [i for i in items if i.category == "rail"]
    highway = [i for i in items if i.category == "highway"]
    assert [(i.title, i.summary) for i in rail] == [
        ("身延線（列車遅延）", "中部：甲府駅での接続待ち…")
    ]
    assert [i.title for i in highway] == ["大雪による予防的通行止めの可能性区間のお知らせ"]
    assert "こちら" not in highway[0].summary and "E1東名" in highway[0].summary
