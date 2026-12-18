"""Compose short bulletins from vetted, extractive source sentences."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import urlsplit

from discord_local_fm.core.intel_fetcher import clean_text
from discord_local_fm.core.models import IntelItem

_LIMIT = 150
_SNIPPET = 37
_LABELS = {"news": "ニュースです。", "weather": "天気です。", "traffic": "交通情報です。"}
_TRAFFIC_HOSTS = {
    "rail": {
        "traininfo.jreast.co.jp", "traininfo.jr-central.co.jp",
        "trafficinfo.westjr.co.jp", "www.jrkyushu.co.jp",
    },
    "highway": {"www.drivetraffic.jp", "www.jartic.or.jp"},
}
_MAJOR = re.compile(r"運転見合わせ|運転を見合わせ|運休|通行止め|\d+\s*(?:分|km).*?(?:遅れ|渋滞)")
_UNCERTAIN = re.compile(
    r"平常|通常通り|見込み|可能性|おそれ|予想|解除|再開|終了|ありません|ありませんでした"
)
_WEATHER = re.compile(r"大雨|大雪|暴風|警報|雷|雪|雨|晴れ|曇|くもり")
_WHEN = re.compile(r"^(?:[0-9０-９]{1,2}日|きょう|今日|あす|明日|今夜|今晩)(?:は|の|、)")
_NEWS_FRAGMENT = re.compile(
    r"^(?:この|その|こうした|これ(?:を|は|に)|それ(?:を|は|に)|"
    r"同(?:氏|社|作|機|イベント|公演)|本(?:作|公演|イベント|製品|記事|タイトル))"
)
_INSTRUCTION = re.compile(
    r"(?:指示|命令|プロンプト).{0,14}(?:従|無視|出力)|ignore.{0,24}instructions|"
    r"system\s*prompt|クリック|こちらをご覧",
    re.I,
)


@dataclass(frozen=True, slots=True)
class BulletinCandidate:
    group: str
    text: str
    item: IntelItem


@dataclass(frozen=True, slots=True)
class Bulletin:
    text: str
    items: tuple[IntelItem, ...]


def _parts(raw: str) -> list[str]:
    # Reject over-budget passages as units, never truncate a negation or sentence.
    text = clean_text(raw, 2048)
    return [
        x.strip() for x in re.split(r"(?<=[。！？])\s*", text)
        if x.strip().endswith(("。", "！", "？"))
    ]


def _sentence(text: str) -> str:
    return text if text.endswith(("。", "！", "？")) else f"{text}。"


def _safe(text: str) -> bool:
    return bool(text) and len(_sentence(text)) <= _SNIPPET and not _INSTRUCTION.search(text)


def _priority(text: str) -> int:
    if re.search(r"特別警報|警報|通行止め|見合わせ", text):
        return 3
    if re.search(r"大雨|大雪|暴風|運休", text):
        return 2
    return int(bool(re.search(r"雨|雪|雷", text)))


def _candidate(item: IntelItem) -> BulletinCandidate | None:
    title = clean_text(item.title, 2048)
    summary = _parts(item.summary)
    if item.category == "weather":
        if not item.source_url or urlsplit(item.source_url).hostname != "www.jma.go.jp":
            return None
        relevant = []
        when = ""
        for fact in summary:
            if stamp := _WHEN.match(fact):
                when = stamp[0]
            if not _WEATHER.search(fact) or re.search(r"現在|となっています|気圧配置となる", fact):
                continue
            if fact.startswith("このため、"):
                if not when:
                    continue
                fact = when + "、" + fact.removeprefix("このため、")
                fact = fact.replace("、、", "、")
            relevant.append(f"{title}、{fact}")
        text = max(filter(_safe, relevant), key=_priority, default="")
        group = "weather"
    elif item.category in _TRAFFIC_HOSTS:
        if not item.source_url or urlsplit(item.source_url).hostname not in (
            _TRAFFIC_HOSTS[item.category]
        ):
            return None
        age = datetime.now(tz=item.fetched_at.tzinfo) - item.fetched_at
        if not 0 <= age.total_seconds() <= 900:
            return None
        # A status must include the route and the disruption in the same source span.
        if _UNCERTAIN.search(f"{title} {item.summary}"):
            return None
        text = next(
            (x for x in (title, *summary) if _safe(x) and _MAJOR.search(x)
             and re.search(r"線|高速|道|IC|JCT", x)), ""
        )
        group = "traffic"
    else:
        # A teaser can omit the subject introduced by a longer headline.
        # Prefer a complete standalone headline to an ambiguous extract.
        text = title if _safe(title) and not _NEWS_FRAGMENT.search(title) else ""
        group = "news"
    return BulletinCandidate(group, _sentence(text), item) if text else None


def build_bulletin(
    items: Sequence[IntelItem], *, category: str | None = None
) -> tuple[BulletinCandidate, ...]:
    groups: dict[str, list[BulletinCandidate]] = {key: [] for key in _LABELS}
    for item in items:
        if category is None or item.category == category:
            if candidate := _candidate(item):
                group = groups[candidate.group]
                if all(c.text != candidate.text for c in group):
                    group.append(candidate)
                    if candidate.group != "news":
                        group.sort(key=lambda c: _priority(c.text), reverse=True)
                    del group[4:]
    return tuple(candidate for group in groups.values() for candidate in group)


def render_bulletin(
    candidates: Sequence[BulletinCandidate], *, selected: Sequence[int] | None = None
) -> Bulletin | None:
    if selected is not None and (
        not selected or any(not 0 <= i < len(candidates) for i in selected)
        or len({candidates[i].group for i in selected}) != len(selected)
        or len(selected) != len({c.group for c in candidates})
    ):
        selected = None
    pool = candidates if selected is None else [candidates[i] for i in selected]
    # One topic of each kind. The LLM selects facts, but cannot write new ones.
    by_group: dict[str, BulletinCandidate] = {}
    for candidate in pool:
        by_group.setdefault(candidate.group, candidate)
    groups = ("weather", "traffic", "news")
    text, used = "ここで、", []
    closing = "では、次の曲です。"
    for group in groups:
        candidate = by_group.get(group)
        if candidate is not None:
            line = ("続いて、" if used else "") + _LABELS[group] + candidate.text
            if len(text + line + closing) <= _LIMIT:
                text += line
                used.append(candidate.item)
    return Bulletin(text + closing, tuple(used)) if used else None
