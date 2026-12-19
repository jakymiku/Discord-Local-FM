"""Bounded, pull-based national bulletin collection.

Only configured sources and category-allowlisted HTTPS articles are fetched.
Search results and article text never supply request URLs.
Lightpanda is optional: supply a renderer or explicitly opt into a trusted binary.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import stat
import time
import unicodedata
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from html.parser import HTMLParser
from itertools import zip_longest
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from xml.etree import ElementTree

import httpx
from pydantic import BaseModel, Field

from discord_local_fm.config import IntelConfig
from discord_local_fm.core.models import IntelItem

_LOG = logging.getLogger(__name__)
_LIMIT = 512 * 1024
_CACHE_LIMIT = 2 * 1024 * 1024
_JMA = "https://www.jma.go.jp/bosai"
# Forecast districts; Hokkaido and Okinawa each have several forecast offices.
_OFFICES = (
    "011000 012000 013000 014100 015000 016000 017000".split()
    + [f"{i:02}0000" for i in range(2, 46)]
    + "460100 471000 472000 473000 474000".split()
)
_FORECAST = f"{_JMA}/forecast/data/overview_forecast"
_MAJOR_CITIES = (
    ("130000", "東京"), ("270000", "大阪"), ("230000", "名古屋"),
    ("016000", "札幌"), ("400000", "福岡"),
)
_CITY_LABELS = {
    "東京都": "東京", "大阪府": "大阪", "愛知県": "名古屋",
    "石狩・空知・後志地方": "札幌", "福岡県": "福岡",
}
# Prefecture order follows JIS X 0401. Use representative offices for split areas.
_PREFECTURES = (
    "北海道 青森県 岩手県 宮城県 秋田県 山形県 福島県 茨城県 栃木県 群馬県 埼玉県 千葉県 "
    "東京都 神奈川県 新潟県 富山県 石川県 福井県 山梨県 長野県 岐阜県 静岡県 愛知県 三重県 "
    "滋賀県 京都府 大阪府 兵庫県 奈良県 和歌山県 鳥取県 島根県 岡山県 広島県 山口県 "
    "徳島県 香川県 愛媛県 高知県 福岡県 佐賀県 長崎県 熊本県 大分県 宮崎県 鹿児島県 沖縄県"
).split()
_AREA_CODES = {
    name: {1: "016000", 46: "460100", 47: "471000"}.get(i, f"{i:02}0000")
    for i, name in enumerate(_PREFECTURES, 1)
}
_AREA_CODES.update({name[:-1]: code for name, code in _AREA_CODES.items()})
_AREA_CODES.update({city: code for code, city in _MAJOR_CITIES})
for _code, _names in {
    "011000": "宗谷 稚内", "012000": "旭川 上川 留萌", "013000": "網走 北見 紋別",
    "014100": "釧路 根室 帯広 十勝", "015000": "室蘭 胆振 日高",
    "016000": "石狩 空知 後志 小樽", "017000": "函館 渡島 檜山",
    "030000": "盛岡", "040000": "仙台", "080000": "水戸", "090000": "宇都宮",
    "100000": "前橋", "110000": "さいたま", "140000": "横浜 川崎 相模原",
    "170000": "金沢", "190000": "甲府", "200000": "松本", "220000": "浜松",
    "240000": "津", "250000": "大津", "270000": "堺", "280000": "神戸 姫路",
    "320000": "松江", "370000": "高松", "380000": "松山", "400000": "北九州",
    "471000": "那覇", "472000": "南大東", "473000": "宮古島", "474000": "石垣",
}.items():
    _AREA_CODES.update(dict.fromkeys(_names.split(), _code))


def resolve_weather_area(area: str) -> tuple[str, str]:
    if not isinstance(area, str) or any(unicodedata.category(c).startswith("C") for c in area):
        raise ValueError("不正な地名です")
    name = unicodedata.normalize("NFKC", area).strip()
    if name.endswith("市") and name[:-1] not in _PREFECTURES:
        name = name[:-1]
    if name not in _AREA_CODES:
        raise ValueError("対応していない地名です")
    label = "北海道" if name == "北海" else name
    if name in _PREFECTURES and name != "北海道":
        label = name[:-1]
    return _AREA_CODES[name], label


_TRAFFIC = {
    "rail": (
        "全国 新幹線 在来線 運転見合わせ 遅延 運行情報",
        "https://traininfo.jreast.co.jp/train_info/shinkansen.aspx",
        "https://traininfo.jr-central.co.jp/shinkansen/pc/ja/index.html",
        "https://trafficinfo.westjr.co.jp/sanyo.html",
        "https://www.jrkyushu.co.jp/trains/info/",
    ),
    "highway": (
        "全国 高速道路 渋滞 通行止め 交通情報",
        "https://www.drivetraffic.jp/",
        "https://www.jartic.or.jp/",
    ),
}
_YAHOO_RAIL_AREAS = (
    ("https://transit.yahoo.co.jp/diainfo/area/2", "北海道"),
    ("https://transit.yahoo.co.jp/diainfo/area/3", "東北"),
    ("https://transit.yahoo.co.jp/diainfo/area/4", "関東"),
    ("https://transit.yahoo.co.jp/diainfo/area/5", "中部"),
    ("https://transit.yahoo.co.jp/diainfo/area/6", "近畿"),
    ("https://transit.yahoo.co.jp/diainfo/area/7", "九州"),
    ("https://transit.yahoo.co.jp/diainfo/area/8", "中国"),
    ("https://transit.yahoo.co.jp/diainfo/area/9", "四国"),
)
_CNEXCO_JAM = "https://www.c-nexco.co.jp/jam/"
_RAIL_STATUS = re.compile(r"運転見合わせ|運転を見合わせ|運休|列車遅延|運転状況|運転計画")
_HIGHWAY_ALERT = re.compile(r"通行止|予防的通行止め|渋滞|規制")
_ARTICLE_HOSTS = {
    "general": {"news.yahoo.co.jp"},
    "game": {"www.4gamer.net"},
    "tech": {"www.itmedia.co.jp"},
    "ai": {"www.itmedia.co.jp"},
}
_NEWS = {
    "general": (
        "国内 主要ニュース",
        "https://news.yahoo.co.jp/rss/topics/top-picks.xml",
        "https://news.yahoo.co.jp/",
    ),
    "game": (
        "ゲーム 最新ニュース",
        "https://www.4gamer.net/rss/index.xml",
        "https://www.4gamer.net/",
    ),
    "tech": (
        "テクノロジー 最新ニュース",
        "https://rss.itmedia.co.jp/rss/2.0/news_bursts.xml",
        "https://www.itmedia.co.jp/news/",
    ),
    "ai": (
        "生成AI 最新ニュース",
        "https://rss.itmedia.co.jp/rss/2.0/aiplus.xml",
        "https://www.itmedia.co.jp/aiplus/",
    ),
}
_INTERVAL = {"weather": 1800, "rail": 900, "highway": 900, **dict.fromkeys(_NEWS, 1200)}
_NON_NEWS_ENGINES = frozenset({
    "mdn", "wikipedia", "wikipedia any words", "wikipedia entities", "wiktionary",
    "wikibooks", "wikiquote", "wikisource", "wikispecies", "wikiversity", "wikivoyage",
    "wikidata", "wikicommons", "crates.io", "npm", "packagist", "repology", "iconify",
    "openverse", "photon", "openstreetmap", "stack overflow", "github", "dailymotion",
    "mixcloud", "arxiv", "crossref", "semantic scholar", "europepmc", "artic",
})
_NON_NEWS_HOST_SUFFIXES = (
    "developer.mozilla.org", "wikipedia.org", "wiktionary.org", "wikibooks.org",
    "wikiquote.org", "wikisource.org", "wikispecies.org", "wikiversity.org",
    "wikivoyage.org", "wikidata.org",
)
_TRAFFIC_BOILERPLATE = re.compile(
    r"情報(?:を|の)?(?:お知らせ|ご案内)|遅延証明書|"
    r"^[\s#*・ー\-]*(?:[\w・ー]+)?(?:新幹線|在来線|高速道路)の?(?:運行|運休|遅延|渋滞|交通)情報[。！]?\s*$"
)
_Render = Callable[[str], Awaitable[str]]


def _is_non_news_result(result: dict) -> bool:
    engine = str(result.get("engine") or "").strip().lower()
    if engine in _NON_NEWS_ENGINES:
        return True
    raw_url = result.get("url")
    if isinstance(raw_url, str) and raw_url:
        try:
            host = (urlsplit(raw_url).hostname or "").lower()
        except ValueError:
            return False
        if any(host == suffix or host.endswith(f".{suffix}") for suffix in _NON_NEWS_HOST_SUFFIXES):
            return True
    return False


def local_endpoint(base: str, path: str = "") -> str:
    """Only explicit loopback services; deny credentials, queries and alternate paths."""
    url = base.removesuffix("/")
    pattern = r"https?://(?:127\.0\.0\.1|localhost|\[::1\])(?::[1-9][0-9]{0,4})?"
    if not re.fullmatch(pattern + re.escape(path), url):
        raise ValueError("Expected a loopback service URL")
    if (httpx.URL(url).port or 0) > 65535:
        raise ValueError("Invalid port")
    return url.replace("://localhost", "://127.0.0.1")


async def bounded_request(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    timeout: float,
    limit: int = _LIMIT,
    **kwargs,
) -> bytes:
    """Enforce total time and byte budgets, including slow streaming responses."""
    async with asyncio.timeout(timeout):
        async with client.stream(
            method,
            url,
            headers={"Accept-Encoding": "identity"},
            follow_redirects=False,
            timeout=timeout,
            **kwargs,
        ) as response:
            response.raise_for_status()
            if response.headers.get("content-encoding", "identity").lower() != "identity":
                raise ValueError("Unexpected content encoding")
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > limit:
                    raise ValueError("Response too large")
                body.extend(chunk)
            return bytes(body)


class _VisibleText(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in {"script", "style", "template", "noscript", "head", "nav", "footer"}:
            self.hidden += 1
        if tag in {"tr", "p", "li", "br", "article", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "template", "noscript", "head", "nav", "footer"}:
            self.hidden = max(0, self.hidden - 1)

    def handle_data(self, data: str) -> None:
        if not self.hidden and data.strip():
            self.parts.extend((data.strip(), " "))


def _visible(html: str) -> str:
    parser = _VisibleText()
    parser.feed(html)
    parser.close()
    return "".join(parser.parts)


def clean_text(value: object, limit: int) -> str:
    """Plain text only, with no hidden controls, URLs, pings or TTS markup."""
    if not isinstance(value, str):
        return ""
    text = _visible(value[: limit * 8])
    text = re.sub(r"https?://\S+|@\S+|<[^>]*>|\[[^\]]*\]", " ", text, flags=re.I)
    text = "".join(
        " " if unicodedata.category(c).startswith("C") or c in "<>[]`" else c for c in text
    )
    return " ".join(text.split())[:limit]


@dataclass(frozen=True)
class _Source:
    category: str
    kind: str
    url: str
    query: str = ""
    label: str = ""


def _sources(category: str, render: bool, *, weather_scope: str = "major_cities") -> list[_Source]:
    if category == "weather":
        codes = _OFFICES if weather_scope == "national" else [code for code, _ in _MAJOR_CITIES]
        return [
            _Source(category, "warning", f"{_JMA}/warning/data/warning/map.json"),
            *(
                _Source(category, "forecast", f"{_FORECAST}/{code}.json")
                for code in codes
            ),
        ]
    if category in _TRAFFIC:
        _, *pages = _TRAFFIC[category]
        # Prefer lightweight structured HTML feeds; keep operator pages for JS renderers.
        static = (
            [
                _Source("rail", "yahoo_rail", url, label=area)
                for url, area in _YAHOO_RAIL_AREAS
            ]
            if category == "rail"
            else [_Source("highway", "nexco_alert", _CNEXCO_JAM)]
        )
        primary = [_Source(category, "render", url) for url in pages] if render else []
        return [*static, *primary, *(_Source(category, "scrape", url) for url in pages)]
    else:
        query, feed, page = _NEWS[category]
        primary = [_Source(category, "rss", feed)]
        pages = [page]
    # RustXNG can render a static version even when Lightpanda isn't available.
    return [
        *primary,
        _Source(category, "search", pages[0], query),
        *(_Source(category, "scrape", url) for url in pages),
    ]


def _article_url(category: str, link: str | None) -> httpx.URL | None:
    if not link or category not in _ARTICLE_HOSTS:
        return None
    try:
        url = httpx.URL(link)
        if (
            url.scheme == "https"
            and url.host in _ARTICLE_HOSTS[category]
            and not url.userinfo
            and url.port is None
        ):
            return url
    except (httpx.InvalidURL, ValueError, UnicodeError):
        pass
    return None


class _ArticleText(HTMLParser):
    _hidden = {"script", "style", "template", "noscript", "nav", "footer", "header", "aside"}

    def __init__(self) -> None:
        super().__init__()
        self.hidden = self.region = 0
        self.paragraph = False
        self.description = ""
        self.main: list[str] = []
        self.other: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self._hidden:
            self.hidden += 1
        if self.hidden:
            return
        if tag in {"article", "main"}:
            self.region += 1
        elif tag == "p":
            self.paragraph = True
        elif tag == "meta":
            fields = dict(attrs)
            if (fields.get("name") or "").lower() == "description":
                self.description = fields.get("content") or ""

    def handle_endtag(self, tag):
        if tag in self._hidden:
            self.hidden = max(0, self.hidden - 1)
        elif not self.hidden:
            if tag in {"article", "main"}:
                self.region = max(0, self.region - 1)
                self.paragraph = False
            elif tag == "p":
                self.paragraph = False

    def handle_data(self, data):
        if not self.hidden and data.strip():
            if self.region:
                self.main.append(data)
            elif self.paragraph:
                self.other.append(data)


def _extract_article_body(html: str) -> str:
    parser = _ArticleText()
    parser.feed(html)
    parser.close()
    body = clean_text(" ".join(parser.main or parser.other), 1500)
    if len(body) < 80:
        return max(body, clean_text(parser.description, 1500), key=len)
    return body


def _rss(text: str):
    # No DTD, entities, external resolution, or XInclude processing.
    if re.search(r"<!\s*(?:DOCTYPE|ENTITY)", text, re.I) or "\0" in text:
        raise ValueError("Unsupported feed declaration")
    root = ElementTree.fromstring(text)
    for entry in root.iter():
        if entry.tag.rsplit("}", 1)[-1] not in ("item", "entry"):
            continue
        fields = {x.tag.rsplit("}", 1)[-1]: x.text for x in entry}
        link = next((
            x.get("href") or x.text for x in entry
            if x.tag.rsplit("}", 1)[-1] == "link" and x.get("rel", "alternate") == "alternate"
        ), None)
        yield fields.get("title"), fields.get("description") or fields.get("summary"), link


class _YahooRailTable(HTMLParser):
    """Extract active disruption rows from Yahoo! Transit regional tables."""

    def __init__(self) -> None:
        super().__init__()
        self.in_trouble = 0
        self.in_row = False
        self.in_cell = False
        self.cell: list[str] = []
        self.row: list[str] = []
        self.rows: list[tuple[str, str, str]] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        classes = dict(attrs).get("class") or ""
        if tag == "div":
            if self.in_trouble:
                self.in_trouble += 1
            elif "elmTblLstLine" in classes and "trouble" in classes:
                self.in_trouble = 1
        elif self.in_trouble:
            if tag == "tr":
                self.in_row = True
                self.row = []
            elif tag == "td" and self.in_row:
                self.in_cell = True
                self.cell = []

    def handle_endtag(self, tag: str) -> None:
        if not self.in_trouble:
            return
        if tag == "td" and self.in_cell:
            self.in_cell = False
            self.row.append(" ".join("".join(self.cell).split()))
        elif tag == "tr" and self.in_row:
            self.in_row = False
            if len(self.row) >= 3:
                self.rows.append((self.row[0], self.row[1], self.row[2]))
        elif tag == "div":
            self.in_trouble -= 1

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self.cell.append(data)


def _yahoo_rail(html: str, area: str):
    parser = _YahooRailTable()
    parser.feed(html)
    parser.close()
    for line, status, detail in parser.rows:
        if not line or "平常運転" in status or "情報はありません" in detail:
            continue
        if not _RAIL_STATUS.search(status):
            continue
        prefix = f"{area}：" if area else ""
        # Keep route sections while avoiding square brackets reserved for TTS tags.
        route = line.replace("[", "（").replace("]", "）")
        # Keep clipped snippets clearly marked so the LLM never guesses missing text.
        note = detail[:-3].rstrip() + "…" if detail.endswith("...") else detail
        yield f"{route}（{status}）", f"{prefix}{note}" if note else f"{prefix}{status}"


class _CNexcoAlerts(HTMLParser):
    """Extract road closure/restriction advisories from NEXCO Central's important notice list."""

    def __init__(self) -> None:
        super().__init__()
        self.in_list = False
        self.in_dt = False
        self.in_dd = False
        self.hidden = 0
        self.title: list[str] = []
        self.body: list[str] = []
        self.current_title = ""
        self.items: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        classes = dict(attrs).get("class") or ""
        if tag == "dl" and "important--news" in classes:
            self.in_list = True
        elif not self.in_list:
            return
        elif tag in {"script", "style", "img"}:
            if tag != "img":
                self.hidden += 1
        elif tag == "dt":
            self.in_dt = True
            self.title = []
        elif tag == "dd":
            self.in_dd = True
            self.body = []
        elif tag in {"p", "br", "li", "h2", "h3"} and self.in_dd:
            self.body.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if not self.in_list:
            return
        if tag in {"script", "style"} and self.hidden:
            self.hidden -= 1
        elif tag == "dt" and self.in_dt:
            self.in_dt = False
            self.current_title = " ".join("".join(self.title).split())
        elif tag == "dd" and self.in_dd:
            self.in_dd = False
            body = " ".join("".join(self.body).split())
            if self.current_title:
                self.items.append((self.current_title, body))
            self.current_title = ""
        elif tag == "dl":
            self.in_list = False

    def handle_data(self, data: str) -> None:
        if not self.in_list or self.hidden:
            return
        if self.in_dt:
            self.title.append(data)
        elif self.in_dd:
            self.body.append(data)


def _nexco_alerts(html: str):
    parser = _CNexcoAlerts()
    parser.feed(html)
    parser.close()
    for title, body in parser.items:
        # Drop web navigation prompts so FM scripts keep only factual advisory sentences.
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[。！？])|\s*[■●]\s*", body)
            if s.strip() and "こちら" not in s and "クリック" not in s
        ]
        cleaned = " ".join(sentences)
        if _HIGHWAY_ALERT.search(f"{title} {cleaned}"):
            yield title, cleaned


def _rows(source: _Source, text: str):
    if source.kind == "rss":
        yield from _rss(text)
        return
    if source.kind == "yahoo_rail":
        yield from _yahoo_rail(text, source.label)
        return
    if source.kind == "nexco_alert":
        yield from _nexco_alerts(text)
        return
    if source.kind == "render":
        page = _visible(text)
    else:
        data = json.loads(text)
        if source.kind == "forecast":
            body = data.get("text")
            if isinstance(body, str) and body.strip():
                # Keep whole dated paragraphs, including same-paragraph sentences
                # starting with 「このため」, ahead of synoptic background.
                dated, background = [], []
                for paragraph in body.splitlines():
                    if re.search(
                        r"(?:[0-9０-９]{1,2}日|今日|明日|今夜|きょう|あす)は[、,]", paragraph
                    ):
                        dated.append(paragraph.strip())
                    else:
                        background.append(paragraph.strip())
                area = data.get("targetArea")
                yield source.label or _CITY_LABELS.get(area, area), "\n".join(dated + background)
            return
        if source.kind == "warning":
            # Use official wording, never guess a warning level from a numeric code.
            reports = data if isinstance(data, list) else [data]
            for report in reports:
                if isinstance(report, dict) and report.get("headlineText"):
                    yield "気象庁 警報・注意報", report["headlineText"]
            return
        if source.kind == "search":
            for result in data.get("results", [])[:10]:
                if isinstance(result, dict) and not (
                    source.category in _NEWS and _is_non_news_result(result)
                ):
                    yield result.get("title"), result.get("content")
            return
        if data.get("url", source.url) != source.url:
            return
        if source.category in _NEWS:
            yield data.get("title"), data.get("description")
            return
        page = data.get("markdown", "")
    for line in page.splitlines():
        if 6 <= len(line) <= 500:
            yield line, ""


def _parse(source: _Source, text: str) -> list[IntelItem]:
    items = []
    cat = source.category
    for title, summary, *links in _rows(source, text):
        label, detail = clean_text(title, 120), clean_text(summary, 1500)
        source_url = None if source.kind == "search" else source.url
        if source.kind == "rss" and links[0]:
            if article := _article_url(cat, links[0].strip()):
                source_url = str(article)
        if not label:
            continue
        if cat in _TRAFFIC and source.kind not in {"yahoo_rail", "nexco_alert"}:
            line = f"{label} {detail}"
            pattern = (
                r"(?:新幹線|線).*(?:遅延|運休|見合わせ)"
                if cat == "rail"
                else (r"(?:高速|道|IC|JCT).*(?:渋滞|通行止)")
            )
            if (
                not re.search(pattern, line)
                or re.search("情報はありません|平常運転", line)
                or _TRAFFIC_BOILERPLATE.search(label)
                or _TRAFFIC_BOILERPLATE.search(line)
            ):
                continue
        # Duplicate headlines across news feeds count once, even if teasers vary.
        key = label if cat in _NEWS else f"{cat}:{label}:{detail}"
        key = unicodedata.normalize("NFKC", key).casefold()
        items.append(
            IntelItem(
                category=cat,
                title=label,
                summary=detail,
                source_url=source_url,
                source_hash=hashlib.sha256(key.encode()).hexdigest(),
            )
        )
        if len(items) >= (80 if source.kind == "warning" else 10):
            break
    return items


async def _lightpanda(binary: Path, url: str) -> str:
    if not any(url in group[1:] for group in _TRAFFIC.values()):
        raise ValueError("Unknown traffic source")
    # Called under the same deadline as HTTP; drain without buffering unlimited stdout.
    process = await asyncio.create_subprocess_exec(
        str(binary),
        "fetch",
        url,
        "--dump",
        "html",
        "--fail-on-http-error",
        "--dump-max-bytes",
        str(_LIMIT),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env={k: os.environ[k] for k in ("SystemRoot", "TEMP", "TMP") if k in os.environ},
    )
    assert process.stdout is not None
    output = bytearray()
    try:
        while chunk := await process.stdout.read(16384):
            if len(output) + len(chunk) > _LIMIT:
                raise ValueError("Page too large")
            output.extend(chunk)
        if await process.wait():
            raise ValueError("Renderer failed")
        return output.decode()
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
            await process.communicate()


class _Cache(BaseModel):
    weather_scope: str = ""
    checked: dict[str, float] = Field(default_factory=dict)
    items: list[IntelItem] = Field(default_factory=list)
    read: list[str] = Field(default_factory=list, max_length=2048)


class IntelFetcher:
    def __init__(
        self,
        config: IntelConfig,
        *,
        cache_dir: Path = Path("data/cache"),
        transport: httpx.AsyncBaseTransport | None = None,
        render: _Render | None = None,
        enable_lightpanda: bool = False,
        clock: Callable[[], float] = time.time,
        timeout: float = 8,
    ) -> None:
        self._rust = local_endpoint(config.rustxng_url)
        self._categories = ["weather", "rail", "highway"]
        self._categories.extend(c for c in _NEWS if c in config.news_categories)
        self._transport = transport
        self._render = render
        if enable_lightpanda:
            from discord_local_fm.engines import _absolute_local, checked_stat

            try:
                bin_path = _absolute_local(config.lightpanda_bin)
                info = checked_stat(bin_path)
                if bin_path.name.lower() not in {"lightpanda", "lightpanda.exe"} or (
                    not stat.S_ISREG(info.st_mode) or not info.st_size
                ):
                    raise ValueError
            except (OSError, ValueError) as exc:
                raise ValueError("Configure an absolute, trusted Lightpanda executable") from exc
            self._render = lambda url: _lightpanda(bin_path, url)
        self._clock = clock
        self._timeout = timeout
        self._lock = asyncio.Lock()
        self._cache_path = cache_dir / "intel.json"
        try:
            with self._cache_path.open("rb") as stream:
                self._cache = _Cache.model_validate_json(stream.read(_CACHE_LIMIT))
        except (ValueError, OSError):
            self._cache = _Cache()
        self._weather_scope = config.weather_scope
        if self._cache.weather_scope != self._weather_scope:
            self._cache.checked.pop("weather", None)
            self._cache.weather_scope = self._weather_scope

    def _save(self) -> None:
        path = self._cache_path
        tmp = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as file:
                tmp = Path(file.name)
                file.write(self._cache.model_dump_json().encode())
            tmp.replace(path)
        except OSError:
            _LOG.warning("Intel cache unavailable; retaining state in memory")
            if tmp:
                with suppress(OSError):
                    tmp.unlink(missing_ok=True)

    def mark_read(self, item: IntelItem) -> None:
        """Acknowledge after actual playback, never during speculative fetching."""
        if item.category == "weather":
            return
        if item.source_hash not in self._cache.read:
            self._cache.read = [*self._cache.read[-2047:], item.source_hash]
            self._save()

    async def _collect(
        self, source: _Source, client: httpx.AsyncClient, gate: asyncio.Semaphore
    ) -> list[IntelItem]:
        async with gate:
            try:
                async with asyncio.timeout(self._timeout):
                    if source.kind == "render":
                        assert self._render is not None
                        text = await self._render(source.url)
                        if len(text.encode()) > _LIMIT:
                            raise ValueError("Page too large")
                    else:
                        url, params = source.url, {}
                        if source.kind == "search":
                            url = self._rust + "/search"
                            params = {"q": source.query, "format": "json"}
                        elif source.kind == "scrape":
                            url = self._rust + "/scrape"
                            params = {"url": source.url, "formats": "markdown"}
                        body = await bounded_request(
                            client,
                            "GET",
                            url,
                            params=params,
                            timeout=self._timeout,
                            limit=4 * _LIMIT if source.kind == "warning" else _LIMIT,
                        )
                        text = body.decode("utf-8-sig")
                    return _parse(source, text)
            except Exception as exc:
                # Attribute failures without logging untrusted third-party data.
                _LOG.debug("Skipped %s %s: %s", source.category, source.kind, type(exc).__name__)
                return []

    async def fetch_article_bodies(
        self, items: Sequence[IntelItem], *, max_articles: int = 4
    ) -> list[IntelItem]:
        result = list(items)
        gate = asyncio.Semaphore(4)

        async def enrich(index: int, url: str) -> None:
            item = items[index]
            try:
                async with gate:
                    raw = await bounded_request(
                        client, "GET", url, timeout=self._timeout, limit=_LIMIT
                    )
                try:
                    html = raw.decode("utf-8-sig")
                except UnicodeDecodeError:
                    html = raw.decode("cp932", errors="replace")
                body = _extract_article_body(html)
                if len(body) > max(len(item.summary), 40):
                    result[index] = item.model_copy(update={"summary": body})
            except Exception:
                pass  # Optional enrichment must never discard a usable headline.

        async with httpx.AsyncClient(transport=self._transport, trust_env=False) as client:
            tasks = []
            for index, item in enumerate(items):
                if len(tasks) >= max_articles:
                    break
                url = _article_url(item.category, item.source_url)
                if (
                    url and len(item.summary) < 240 and url.path.strip("/")
                    and not url.path.lower().endswith(".xml")
                ):
                    tasks.append(enrich(index, str(url)))
            await asyncio.gather(*tasks)
        return result

    async def fetch_weather_area(self, area: str) -> IntelItem | None:
        code, label = resolve_weather_area(area)
        source = _Source("weather", "forecast", f"{_FORECAST}/{code}.json", label=label)
        async with httpx.AsyncClient(transport=self._transport, trust_env=False) as client:
            items = await self._collect(source, client, asyncio.Semaphore(1))
        return items[0] if items and items[0].summary else None

    async def fetch(self) -> list[IntelItem]:
        """Refresh only due categories, returning unread items in round-robin order."""
        async with self._lock:
            now = self._clock()
            due = [
                cat
                for cat in self._categories
                if not 0 <= now - self._cache.checked.get(cat, float("-inf")) < _INTERVAL[cat]
            ]
            if due:
                web, weather, renderer = (
                    asyncio.Semaphore(6),
                    asyncio.Semaphore(3),
                    asyncio.Semaphore(2),
                )
                async with httpx.AsyncClient(transport=self._transport, trust_env=False) as client:
                    tasks = []
                    for cat in due:
                        for src in _sources(
                            cat, self._render is not None, weather_scope=self._weather_scope
                        ):
                            gate = weather if cat == "weather" else web
                            tasks.append(
                                asyncio.create_task(
                                    self._collect(
                                        src,
                                        client,
                                        renderer if src.kind == "render" else gate,
                                    )
                                )
                            )
                    try:
                        await asyncio.wait(tasks, timeout=40)
                    finally:
                        for task in tasks:
                            if not task.done():
                                task.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
                self._cache.items = [i for i in self._cache.items if i.category not in due]
                for task in tasks:
                    if not task.cancelled():
                        self._cache.items.extend(task.result())
                self._cache.checked.update(dict.fromkeys(due, now))
                self._save()
            groups = [
                [item for item in self._cache.items if item.category == cat]
                for cat in self._categories
            ]
            read = set(self._cache.read)
            seen = set()
            result = []
            for row in zip_longest(*groups):
                for item in row:
                    if item and item.source_hash not in seen and (
                        item.category == "weather" or item.source_hash not in read
                    ):
                        seen.add(item.source_hash)
                        result.append(item.model_copy())
            return result
