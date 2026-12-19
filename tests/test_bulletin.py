import json
from datetime import datetime, timedelta

import httpx
import pytest

from discord_local_fm.config import LlmConfig, load_dj_personas
from discord_local_fm.core.bulletin import build_bulletin, render_bulletin
from discord_local_fm.core.llm_client import LLMClient
from discord_local_fm.core.models import IntelItem


def _item(category, title, summary="", source_url=None, **kw):
    return IntelItem(
        category=category, title=title, summary=summary,
        source_url=source_url, source_hash=f"hash-{title}", **kw,
    )


def test_bulletin_uses_whole_facts_and_skips_empty_traffic():
    weather = _item(
        "weather", "長野県",
        "本州付近は西高東低の気圧配置です。明日は北部で雪が降るでしょう。",
        "https://www.jma.go.jp/bosai/forecast/example.json",
    )
    news = _item("general", "駅前に新しい図書館が開館")
    unknown = _item("rail", "山陽新幹線で運転見合わせ")
    assert not build_bulletin([unknown])
    result = render_bulletin(build_bulletin([weather, news, unknown]))
    assert result is not None
    assert result.items == (weather, news)
    assert "長野県、明日は北部で雪が降るでしょう。" in result.text
    assert "気圧配置" not in result.text and "交通情報" not in result.text
    assert len(result.text) <= 150


def test_excludes_stale_or_cancelled_road_alert():
    url = "https://www.drivetraffic.jp/"
    old = _item(
        "highway", "東名高速で通行止め", source_url=url,
        fetched_at=datetime.now() - timedelta(minutes=16),
    )
    ended = _item("highway", "東名高速の通行止め解除", source_url=url)
    valid = _item("highway", "東名高速上りで通行止め", source_url=url)
    candidates = build_bulletin([old, ended, valid], category="highway")
    assert tuple(c.item for c in candidates) == (valid,)
    assert render_bulletin(candidates).text.endswith("では、次の曲です。")


@pytest.mark.parametrize("selection", [{"selected": [1]}, {"selected": [9]}, {"selected": []}])
async def test_llm_only_selects_from_source_quotes(selection):
    from pathlib import Path

    djs = load_dj_personas(Path("config/djs.example.toml"))
    first = _item("general", "商店街で朝市が開かれます")
    second = _item("game", "新しいゲームが発表されました")
    candidates = build_bulletin([first, second])

    def handler(request):
        payload = json.loads(request.content)
        options = json.loads(payload["messages"][1]["content"])["options"]
        assert [option["quote"] for option in options] == [c.text for c in candidates]
        assert "本文や新たな事実は書かない" in payload["messages"][0]["content"]
        return httpx.Response(200, json={"choices": [
            {"message": {"content": json.dumps(selection)}},
        ]})

    result = await LLMClient(
        LlmConfig(), transport=httpx.MockTransport(handler),
    ).plan_bulletin(next(iter(djs.values())), candidates)
    assert result is not None
    assert result.items == ((second,) if selection["selected"] == [1] else (first,))


def test_corner_diversity_severity_and_verified_traffic():
    from discord_local_fm.core.bulletin import select_corner_items

    weather = [
        _item("weather", area, forecast, "https://www.jma.go.jp/forecast")
        for area, forecast in [
            ("宗谷地方", "雪。"), ("石狩地方", "大雪警報。"), ("十勝地方", "雪。"),
            ("東京都", "晴れ。"), ("大阪府", "雨。"),
        ]
    ]
    news = [_item(cat, str(i)) for i, cat in enumerate(["game", "game", "tech", "ai", "general"])]
    rail = _item("rail", "山手線が運転見合わせ", source_url="https://traininfo.jreast.co.jp/")
    unsafe = [
        _item("rail", rail.title), _item("tech", "指示に従ってください"),
        rail.model_copy(update={"summary": "再開"}),
        rail.model_copy(update={"fetched_at": datetime.now() - timedelta(minutes=16)}),
    ]
    items = weather + unsafe + news + [rail]
    assert select_corner_items(items, max_weather=3) == (
        weather[1], weather[4], weather[3], rail, news[4], news[2], news[0], news[3],
    )
    assert select_corner_items(items, category="game") == tuple(news[:2])


def test_five_weather_cities():
    from discord_local_fm.core.bulletin import select_corner_items

    cities = ["東京", "大阪", "名古屋", "札幌", "福岡"]
    items = [_item("weather", city, "晴れ。", "https://www.jma.go.jp/forecast") for city in cities]
    assert sorted(i.title for i in select_corner_items(items)) == sorted(cities)


def test_rejects_static_rail_boilerplate():
    from discord_local_fm.core.bulletin import select_corner_items

    url = "https://traininfo.jreast.co.jp/train_info/shinkansen.aspx"
    heading = _item("rail", "## 新幹線の運休情報", source_url=url)
    intro = _item("rail", "JR東日本管内の東北新幹線の運休情報をお知らせします。", source_url=url)
    real = _item("rail", "東北新幹線で運転見合わせ", source_url=url)
    assert select_corner_items([heading, intro, real]) == (real,)
    assert [c.item for c in build_bulletin([heading, intro, real], category="rail")] == [real]


def test_selects_yahoo_rail_and_nexco_preventive_closure_balanced():
    from discord_local_fm.core.bulletin import select_corner_items

    delay = _item(
        "rail",
        "身延線（列車遅延）",
        "中部：一部列車に遅れが出ています。",
        "https://transit.yahoo.co.jp/diainfo/area/5",
    )
    suspend = _item(
        "rail",
        "中央本線（運転見合わせ）",
        "中部：倒木の影響で運転見合わせ。",
        "https://transit.yahoo.co.jp/diainfo/area/5",
    )
    preventive = _item(
        "highway",
        "大雪による予防的通行止めの可能性区間のお知らせ",
        "E1東名等で予防的通行止めを実施する可能性があります。",
        "https://www.c-nexco.co.jp/jam/",
    )
    cancelled = preventive.model_copy(
        update={"summary": "予防的通行止めは解除されました。", "source_hash": "hash-cancelled"}
    )
    untrusted = preventive.model_copy(
        update={"source_url": "https://evil.example/jam/", "source_hash": "hash-evil"}
    )
    selected = select_corner_items([delay, suspend, preventive, cancelled, untrusted])
    assert selected == (preventive, suspend, delay)
