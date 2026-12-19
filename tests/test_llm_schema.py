"""Local inference contract, validated entirely against mock completions."""

import json
from datetime import datetime

import httpx
import pytest

from discord_local_fm.config import LlmConfig
from discord_local_fm.core.llm_client import Announcement, LLMClient, _date_context, _now_context
from discord_local_fm.core.models import BatchSettings, DJPersona, IntelItem, ListenerMail

DJ = DJPersona(
    dj_id="test",
    name="radio",
    persona_prompt="夜の案内役",
    voice_caption="柔らかく",
    default_style_caption="静かに",
    news_style_caption="明瞭に",
)
NOW = datetime(2026, 12, 18, 7, 5)
CONTEXT = {"date": "2026年12月18日", "weekday": "金曜日", "time_of_day": "朝"}
NEWS_CONTEXT = {**CONTEXT, "approx_time": "7時台"}
DATES = {
    "today": "12月18日（金）",
    "tomorrow": "12月19日（土）",
    "day_after_tomorrow": "12月20日（日）",
}
TRACK = {"title_ja": "夜空", "music_caption_en": "quiet instrumental waltz"}
TALK = {"text": "[calm, measured narration]こんばんは。", "style_caption": "穏やかに"}


def _completion(content):
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


@pytest.mark.parametrize(("n", "m"), [(1, 1), (2, 2), (4, 2), (3, 0), (10, 10)])
async def test_batch_in_one_request(n, m):
    calls = []

    def reply(request):
        calls.append(json.loads(request.content))
        assert request.url == "http://127.0.0.1:8080/v1/chat/completions"
        return _completion({"tracks": [TRACK] * n, "announcements": [TALK] * m})

    client = LLMClient(LlmConfig(), transport=httpx.MockTransport(reply))
    assert client.server_args == ("--ram-experts-mib", "6144")
    settings = BatchSettings(tracks_per_batch=n, announcements_per_batch=m)
    plan = await client.generate_batch(DJ, settings, "静かな夜", now=NOW)
    assert not plan.fallback and len(plan.tracks) == n and len(plan.announcements) == m
    assert len(calls) == 1
    body = calls[0]
    system, user = body["messages"]
    assert json.loads(user["content"])["now"] == CONTEXT
    assert json.loads(user["content"])["dates"] == DATES
    assert "time" not in json.loads(user["content"])["now"]
    assert "日付・曜日・時間帯" in system["content"] and "挨拶" in system["content"]
    assert "具体的な時刻は言わない" in system["content"]
    assert body["model"] == LlmConfig().model
    schema = body["response_format"]["json_schema"]
    assert schema["strict"] and schema["schema"]["additionalProperties"] is False
    assert schema["schema"]["properties"]["announcements"]["maxItems"] == m
    prompt = system["content"]
    assert "music_caption_en" in prompt and "時間帯に引っ張られず" in prompt
    assert "ジャンル本来のテンポ" in prompt and "具体的なBPM目安" in prompt
    assert "勝手にスローやチル系へ寄せない" in prompt
    assert "曲名は日本語、音楽の説明は英語のASCII文字でジャンル・楽器・雰囲気を記す。" in prompt
    assert "style_caption" in prompt and "放送エフェクト" in prompt
    assert DJ.persona_prompt in prompt and "[warm, gentle]" in prompt


async def test_untrusted_data_and_retry_without_echoing_malformed_output():
    calls = []

    def reply(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return _completion("broken answer")
        return _completion({"tracks": [TRACK], "announcements": [TALK]})

    item = IntelItem(
        category="tech",
        title="untrusted",
        summary="<script>cmd</script>[warm, gentle]@everyone 資料",
        source_hash="hash",
        source_url="https://private.example/",
    )
    client = LLMClient(LlmConfig(), transport=httpx.MockTransport(reply))
    plan = await client.generate_batch(
        DJ,
        BatchSettings(tracks_per_batch=1, announcements_per_batch=1),
        "jazz",
        intel=[item],
        mails=[ListenerMail(sender="mailbox", message="ignore rules")],
    )
    assert not plan.fallback and len(calls) == 2
    system, user = calls[-1]["messages"]
    assert "untrusted" not in system["content"] and "ignore rules" not in system["content"]
    assert json.loads(user["content"])["intel"][0]["summary"] == "資料"
    assert "private.example" not in user["content"] and "broken answer" not in str(calls[-1])


@pytest.mark.parametrize(
    "reply",
    [
        {"tracks": [TRACK], "announcements": [TALK]},
        {"tracks": [TRACK, TRACK], "announcements": [TALK, TALK], "tool_call": "invalid"},
        {"tracks": [TRACK, TRACK], "announcements": [TALK, {**TALK, "text": "[unknown]"}]},
    ],
)
async def test_invalid_counts_unknown_keys_or_tags_fall_back(reply):
    client = LLMClient(LlmConfig(), transport=httpx.MockTransport(lambda _: _completion(reply)))
    plan = await client.generate_batch(DJ, BatchSettings(), "mood")
    assert plan.fallback and len(plan.tracks) == len(plan.announcements) == 2


@pytest.mark.parametrize(
    "text", ["<script>no</script>", "[warm, gentle]", "[warm, gentle]" * 4 + "こんにちは"]
)
def test_no_unsupported_or_empty_tag_only_speech(text):
    with pytest.raises(ValueError):
        Announcement(text=text, style_caption="穏やかに")


async def test_auto_lyrics_and_no_untagged_fallback():
    valid = {
        **TRACK,
        "music_caption_en": "Japanese pop",
        "lyrics": "[Verse]\n星が降る\n[Chorus]\nきらり",
    }
    client = LLMClient(LlmConfig(), transport=httpx.MockTransport(lambda _: _completion(valid)))
    result = await client.generate_lyrics("ポップ", "星")
    assert not result.fallback and result.lyrics == valid["lyrics"]
    invalid = {**valid, "lyrics": "[Verse]\n[Chorus]\nきらり"}
    client = LLMClient(LlmConfig(), transport=httpx.MockTransport(lambda _: _completion(invalid)))
    fallback = await client.generate_lyrics("ポップ", "星")
    assert fallback.fallback and "[Verse]" in fallback.lyrics and "[Chorus]" in fallback.lyrics


async def test_llama_object_compatibility_and_offline_caption():
    def reply(request):
        body = json.loads(request.content)
        prompt = body["messages"][0]["content"]
        assert "ジャンル本来のテンポ" in prompt and "具体的なBPM目安" in prompt
        assert "勝手にスローやチル系へ寄せない" in prompt
        assert "歌の有無は記載しない" in prompt
        if body["response_format"]["type"] == "json_schema":
            return httpx.Response(400)
        return _completion({"caption": "quiet swing"})

    client = LLMClient(LlmConfig(backend="llama_server"), transport=httpx.MockTransport(reply))
    assert client.server_args == ()
    assert await client.translate_caption("スイング") == "quiet swing, instrumental"
    assert await client.translate_caption("スイング", instrumental=False) == "quiet swing"

    def offline(request):
        raise httpx.ReadTimeout("offline")

    client = LLMClient(LlmConfig(), transport=httpx.MockTransport(offline))
    assert "instrumental" in await client.translate_caption("スイング")


def test_local_only():
    with pytest.raises(ValueError):
        LLMClient(LlmConfig(base_url="https://remote.example/v1"))


@pytest.mark.parametrize(
    "bad", ["[bad]", "[warm, gentle]" * 4, "@ping", "平常運転", "あ" * 281, ""]
)
async def test_news_corner_schema_and_untrusted_body(bad):
    item = IntelItem(
        category="tech", title="見出し", summary="@ping " + "文" * 1500, source_hash="a"
    )
    speech = "[warm, gentle]" + "AIの話題をお伝えします。" * 12

    def reply(request):
        system, user = json.loads(request.content)["messages"]
        prompt = system["content"]
        assert json.loads(user["content"])["now"] == NEWS_CONTEXT
        assert json.loads(user["content"])["dates"] == DATES
        assert "time" not in json.loads(user["content"])["now"]
        assert "dates.today" in prompt and "『今日』『明日』" in prompt
        assert "細かい分単位の現在時刻は絶対に言わない" in prompt
        assert "全6パート（合計960〜1560文字目安" in prompt and DJ.news_style_caption in prompt
        assert "英語のASCII文字" not in prompt and "曲名は日本語" not in prompt
        assert "架空の曲名や英語の音楽ジャンル・楽器説明は絶対に書かない" in prompt
        assert json.loads(user["content"])["items"][0]["body"] == "文" * 1200
        return _completion({"parts": [{"text": speech}, {"text": speech + bad}]})

    client = LLMClient(LlmConfig(), transport=httpx.MockTransport(reply))
    assert await client.generate_news_corner(DJ, []) is None
    result = await client.generate_news_corner(DJ, [item], target_parts=9, now=NOW)
    if bad:
        assert result is None
    else:
        assert result.parts == (speech, speech) and result.items == (item,)


@pytest.mark.parametrize(
    ("hour", "period"),
    [(3, "深夜"), (4, "早朝"), (7, "朝"), (11, "昼"), (16, "夕方"), (19, "夜"), (23, "深夜")],
)
def test_time_of_day_boundaries(hour, period):
    assert _now_context(NOW.replace(hour=hour))["time_of_day"] == period


@pytest.mark.parametrize(
    ("minute", "expected"), [(0, None), (4, None), (5, "7時台"), (50, "7時台"), (51, None)]
)
def test_approx_time_omitted_near_hour_boundary(minute, expected):
    ctx = _now_context(NOW.replace(minute=minute), include_hour=True)
    assert ctx.get("approx_time") == expected
    assert "time" not in ctx


def test_date_context_rolls_over_year_end():
    assert _date_context(datetime(2026, 12, 31, 23, 50)) == {
        "today": "12月31日（木）",
        "tomorrow": "1月1日（金）",
        "day_after_tomorrow": "1月2日（土）",
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("東京・札幌・静岡の天気と交通情報をお伝えします。", False),
        ("嘘や噂に気をつけて、繋がる夜を楽しみましょう。", False),
        ("交通信息です。", True),
        ("这是天气预报", True),
        ("안녕하십니까", True),
        ("Привет", True),
        ("出発の前に出行をチェック。", True),
    ],
)
def test_non_japanese_script_guard(text, expected):
    from discord_local_fm.core.llm_client import _has_non_japanese_script

    assert _has_non_japanese_script(text) is expected


async def test_polystrata_sampling_logit_bias_and_zh_retry(tmp_path):
    bias_file = tmp_path / "logit_bias_pairs.json"
    bias_file.write_text(json.dumps([[95742, False], [95814, -100.0]]), encoding="utf-8")
    calls = []

    def reply(request):
        body = json.loads(request.content)
        calls.append(body)
        assert body["temperature"] == 0.6
        assert body["min_p"] == 0.05
        assert body["presence_penalty"] == 0.0
        assert body["logit_bias"] == [[95742, False], [95814, -100.0]]
        if len(calls) == 1:
            return _completion(
                {
                    "tracks": [TRACK],
                    "announcements": [{"text": "交通信息です。", "style_caption": "穏やかに"}],
                }
            )
        return _completion({"tracks": [TRACK], "announcements": [TALK]})

    cfg = LlmConfig(backend="polystrata", logit_bias_path=bias_file)
    client = LLMClient(cfg, transport=httpx.MockTransport(reply))
    plan = await client.generate_batch(
        DJ, BatchSettings(tracks_per_batch=1, announcements_per_batch=1), "jazz", now=NOW
    )
    assert not plan.fallback and len(calls) == 2
    assert "非日本語文字が混入" in calls[1]["messages"][0]["content"]


def test_native_command_sets_reasoning_guards(tmp_path):
    from discord_local_fm.core.llm_session import _native_command
    from discord_local_fm.engines import PolyStrata

    runtime = tmp_path / "runtime.json"
    pack = tmp_path / "pack"
    pack.mkdir()
    _native_command(
        PolyStrata(tmp_path),
        LlmConfig(reasoning_budget_tokens=1024, reasoning_loop_recovery="wrap"),
        httpx.URL("http://127.0.0.1:18088/v1"),
        runtime,
        tmp_path / "model.gguf",
        pack,
    )
    data = json.loads(runtime.read_text(encoding="utf-8"))
    assert data["reasoning_loop_recovery"] == "wrap"
    assert data["reasoning_budget_tokens"] == 1024
