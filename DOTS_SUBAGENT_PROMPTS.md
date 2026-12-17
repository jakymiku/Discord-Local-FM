# Discord Local FM — Dots サブエージェント向けタスク指示書

このドキュメントは、`Discord-Local-FM` の初期構成をリポジトリへ反映したあと、**Dots（および配下のサブエージェント群）** にそのまま渡して並列開発を進めるための指示書です。

---

## 0. Dots（親エージェント）への全体指示

以下のプロンプトを Dots のメインセッションへ投入し、Subagent 1〜5 を依存関係に沿ってディスパッチしてください。

```text
リポジトリ直下の PLAN.md・AGENTS.md・DOTS_SUBAGENT_PROMPTS.md を読み込み、Discord Local FM（パッケージ: discord_local_fm / CLI: dlfm）の実装を進めてください。

実行方針:
- 共通データ契約（src/discord_local_fm/core/models.py）と単一コントローラー（src/discord_local_fm/core/controller.py）を全サブエージェントの正（Single Source of Truth）とする。
- Step 1（並列ディスパッチ）: Subagent 1・Subagent 2・Subagent 3 を同時に起動し、独立モジュールと各ユニットテストを実装させる。
- Step 2（統合ディスパッチ）: Step 1 のテスト通過後、Subagent 4（ミキサー・スケジューラー・Discord Bot・Textual TUI）と Subagent 5（プリベイク・MCPサーバー）を起動する。
- Step 3（最終検証）: `uv run pytest` と `uv run ruff check src tests` を全通過させ、Windows 11 x64（RTX 4070 Ti 12GB VRAM / 32GB RAM）実機での動作確認手順と計測ログの取り方をまとめる。
```

---

## 1. Subagent 1：GPU排他制御 & ACE Music 音楽ワーカー担当（並列可）

- **担当ファイル**：`src/discord_local_fm/core/gpu_arbiter.py`, `src/discord_local_fm/core/music_worker.py`, `tests/test_music_and_arbiter.py`
- **依頼内容**：

```text
PLAN.md §3.1・§3.4 および AGENTS.md に従い、12GB VRAM 環境で OOM を防ぐ GPU 排他制御と音楽生成ワーカーを実装してください。

要件:
1. core/gpu_arbiter.py
   - 単一の asyncio.Lock により Slot A（ACE Music）/ Slot B（PolyStrata LLM）/ Slot C（Irodori-TTS）を厳密に直列実行する。
   - ComfyImaGen の Strata ⇄ 外部GPUワーカー交互実行パターンを参考に、各スロット終了時のプロセス終了／アンロード待機と状態更新（RadioState.active_gpu_slot）を実装する。
   - `gamemode_enabled=True` の間は新規GPUジョブを即座に拒否（または保留）し、実行中ワーカーがあれば安全終了して VRAM 0MB を保証する。

2. core/music_worker.py
   - old-pgmrs-will/AceRadio の acemusic CLI サブプロセス呼び出しと連番保存（0001-s<seed>.mp3 等）を Windows 11 対応で実装する。
   - config.toml の `acemusic_staged`（--staged）および `acemusic_low_vram`（環境変数 ACEMUSIC_LOW_VRAM=1）を反映する。
   - LyricsMode（instrumental / auto / custom）に対応し、歌詞ありの場合は data/lyrics/ へ書き出したファイルを `--lyrics-file` で渡す。
   - 1曲完了ごとにサブプロセス終了を確認して VRAM を完全解放する。

3. テスト（tests/test_music_and_arbiter.py）
   - モックサブプロセスを用いて、直列ロックの排他性・ゲームモード時のジョブ遮断・歌詞3モードのCLI引数生成を検証し、pytest を通過させること。
```

---

## 2. Subagent 2：適応型 Irodori-TTS v5 エンジン担当（並列可）

- **担当ファイル**：`src/discord_local_fm/core/tts_engine.py`, `tests/test_tts_fallback.py`
- **依頼内容**：

```text
PLAN.md §3.5 および core/models.py に従い、Irodori-TTS v5 のフルモデルとターボ（MeanFlow）モデルを自動切替する TTS エンジンを実装してください。

要件:
1. フル／ターボ両モデル対応
   - フルモデル: Aratako/Irodori-TTS-v5-Small（--voice-caption, --style-caption, インラインタグ対応）
   - ターボモデル: Aratako/Irodori-TTS-v5-Small-MF（4ステップ高速生成。--voice-caption 非対応のため --ref-wav を使用）
   - サブプロセスまたはワーカー単位で実行し、生成完了後に VRAM を確実に解放する。

2. 基準リファレンス音声（ref.wav）自動生成＆キャッシュ
   - DJPersona ごとに data/refs/ref_<dj_id>.wav が未存在の場合、フルモデル＋voice_caption で約10秒の基準音声を1回生成して保存・再利用する。

3. 動的デッドライン判定＆RTFトラッキング
   - 直近の生成所要時間から移動平均 RTF（音声1秒あたりの生成秒数）をモデル別に記録する。
   - リアルタイムモード時は `T_budget = T_rem - T_music_est - T_llm_est - tts_safety_margin_sec` を算出し、
     - `D_sec * RTF_full <= T_budget` かつ通常進行 → フルモデル使用
     - `D_sec * RTF_full > T_budget` または緊急フラグ（速報・スキップ直後） → ターボモデル＋ref_<dj_id>.wav へ自動フォールバック
   - プリベイクモード時（force_full=True）は常にフルモデルを使用する。

4. テスト（tests/test_tts_fallback.py）
   - モック推論ランナーで、余裕あり→フル選択、時間切迫→ターボ＋ref.wav切替、緊急フラグ→ターボ優先、プリベイク→フル強制の全分岐を pytest で検証すること。
```

---

## 3. Subagent 3：3段ハイブリッド情報取得 & PolyStrata LLM クライアント担当（並列可）

- **担当ファイル**：`src/discord_local_fm/core/intel_fetcher.py`, `src/discord_local_fm/core/llm_client.py`, `tests/test_intel_fetcher.py`, `tests/test_llm_schema.py`
- **依頼内容**：

```text
PLAN.md §3.6・§3.4 および core/models.py に従い、現実情報取得フェッチャーと PolyStrata LLM クライアントを実装してください。

要件:
1. core/intel_fetcher.py（3段ハイブリッド＋重複排除）
   - 全国の天気（curl / httpx: 気象庁公式JSON・警報/注意報、30分間隔）
   - 全国の新幹線＋主要在来線の遅延・見合わせ（Lightpanda `lightpanda fetch` + RustXNG 補完、15分間隔）
   - 全国の高速道路の渋滞・通行止め（Lightpanda + RustXNG `/search`・`/scrape`、15分間隔）
   - ニュース4ジャンル（総合・ゲーム・テック・AI：RSS + RustXNG `/search?format=json` & `/scrape`、20分間隔）
   - IntelItem 形式で data/cache/ へキャッシュし、読み上げ済み source_hash を管理して重複読み上げを防ぐ。
   - 一部ソースが失敗・タイムアウトしても全体を止めず、取得成功分のみ返すフェイルセーフ構成にする。

2. core/llm_client.py（PolyStrata / OpenAI互換 /v1）
   - モデル: Qwen4-35B-A3B-Enpitsu-JA-v2.1（base_url: http://127.0.0.1:8080/v1、`--ram-experts-mib` 管理対応、llama-server 互換）
   - DJPersona.persona_prompt と Irodori-TTS v5 インラインタグ規則をシステムプロンプトへ注入し、Strict JSON で以下を生成する：
     a) バッチDJ台本＋次曲英語caption（`tracks_per_batch` 曲分と `announcements_per_batch` 本分を1回で生成）
     b) おまかせ歌詞（`music_caption_en`, セクションタグ付き `lyrics`, `title_ja`）
     c) 任意歌詞／インスト曲の日本語ムード → 英語 `caption` 変換
   - JSON パース失敗時の自動リトライとフォールバックを実装する。

3. テスト（tests/test_intel_fetcher.py, tests/test_llm_schema.py）
   - 外部通信をモックし、重複排除・一部ソース障害耐性・可変バッチ数（1T/1A, 2T/2A, 4T/2A, 3T/0A）・おまかせ歌詞スキーマを pytest で検証すること。
```

---

## 4. Subagent 4：スケジューラー・ffmpegミキサー・Discord Bot・矢印キーTUI担当（Step 2）

- **担当ファイル**：`src/discord_local_fm/core/scheduler.py`, `src/discord_local_fm/core/mixer.py`, `src/discord_local_fm/bot/*`, `src/discord_local_fm/tui/app.py`, `src/discord_local_fm/main.py`, `tests/test_scheduler.py`
- **依頼内容**：

```text
PLAN.md §3.1・§3.2・§3.7 に従い、放送編成・音声ミキシング・Discord Bot・Textual TUI を RadioController 経由で統合実装してください。

要件:
1. core/scheduler.py
   - 優先リクエストキュー（TrackRequest）を自動無限生成より優先して生成・再生し、リクエスト曲前にはリクエスト者・テーマを紹介するDJトークを挟む。
   - 1バッチあたりの曲数・アナウンス数（BatchSettings: responsive / balanced / low_load / custom）を動的反映する。
   - 3曲ごと（news_interval_tracks）にニュース・天気・交通コーナーを編成する。
   - 先読みキュー枯渇時は data/tracks/ の既生成曲から過去再生間隔が最長の曲をリピートし、無音停止を防ぐ。
   - ゲームモードON時はGPU生成を止め、指定プリベイク番組（ShowManifest）または既生成トラックのみを再生する。

2. core/mixer.py
   - ffmpeg フィルター（sidechaincompress または音量エンベロープ）でBGM音量を -12dB〜-15dB に下げながらDJ音声を合成（ダッキング）し、Discord VC 向け PCM ストリームへ出力する。

3. bot/（discord_radio.py, commands.py, modals.py）
   - 単一サーバー・単一VC前提。すべてのコマンドは RadioController を呼び出す。
   - `/radio join`, `/radio leave`, `/radio queue`（mood + lyrics_mode[instrumental|auto|custom] + lyrics_theme + duration、custom時は複数行歌詞用 Modal 起動）, `/radio queue_list`, `/radio mood`, `/radio dj`, `/radio dj add`（Modal）, `/radio batch`, `/radio prebake`, `/radio gamemode`, `/radio mail`, `/radio news`, `/radio status` を実装する。

4. tui/app.py & main.py
   - Textual 製 TUI をデフォルト起動（`dlfm --headless` で無効化）。
   - 矢印キー（↑↓←→）とショートカット（Enter/Space, n, g, b, p, r, q）で、再生キュー・DJ・バッチ粒度・ゲームモード・プリベイク・GPUスロット状態・RTFをリアルタイム表示＆操作できるようにする。

5. テスト（tests/test_scheduler.py）
   - 優先リクエスト順序、3曲ごとニュース編成、バッチ粒度変更、無音防止リピート、ゲームモード時のGPU非呼び出しを pytest で検証すること。
```

---

## 5. Subagent 5：プリベイク番組生成 & MCPサーバー担当（Step 2）

- **担当ファイル**：`src/discord_local_fm/core/prebaker.py`, `src/discord_local_fm/mcp/server.py`, `tests/test_prebaker.py`, `tests/test_mcp_server.py`
- **依頼内容**：

```text
PLAN.md §3.3・§3.7 に従い、ゲームモード用のプリベイク番組一括生成と MCP サーバーを実装してください。

要件:
1. core/prebaker.py
   - 指定分数（例: 60 / 120 / 180分）から必要曲数とニュース・アナウンス本数を計算する。
   - gpu_arbiter.py 経由で 3ステップ一括生成を行う：
     Step 1: PolyStrata 1回起動で全台本・英語captionを一括生成
     Step 2: acemusic で全曲を連続生成
     Step 3: Irodori-TTS フルモデル（force_full=True）で全トークを最高品質生成
   - 完成した番組を ShowManifest として data/shows/show_YYYYMMDD_HHMM.json へ保存し、進捗コールバックで TUI / Discord へ通知可能にする。

2. mcp/server.py
   - 共通の RadioController を操作する MCP サーバーを `stdio` および `Streamable HTTP`（デフォルト 127.0.0.1:8765/mcp、任意 auth_token 対応）で実装する。
   - 公開ツール: `radio_get_status`, `radio_queue_track`, `radio_set_batch`, `radio_prebake_show`, `radio_set_gamemode`, `radio_set_mood`, `radio_set_dj`, `radio_add_dj`, `radio_send_mail`, `radio_trigger_news`, `radio_skip_track`。

3. テスト（tests/test_prebaker.py, tests/test_mcp_server.py）
   - プリベイクの尺計算・3ステップ順序・ShowManifest 保存読み込み、および MCP 全ツールの入出力・エラー処理（不正DJ ID・不正バッチ数等）を pytest で検証すること。
```
