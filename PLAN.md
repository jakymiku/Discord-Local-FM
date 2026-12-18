# Discord Local FM 開発設計書・実装プラン（Neon / Astra / Codex 向け）

## 1. プロジェクト概要

**Discord Local FM**（リポジトリ名：`discord-local-fm` / CLI：`dlfm`）は、ローカルAIによる「24時間自律型Discord FMラジオ局」を構築するオープンソースプロジェクト（MITライセンス想定）。
既存の音楽生成ラジオ `old-pgmrs-will/AceRadio` のヘッドレス生成ループおよびキーボード操作TUIの発想をベースに、`ComfyImaGen` で実証済みの **PolyStrata / Strata ⇄ 外部GPUワーカー交互実行（VRAMハンドオフ）機構** とLLMプロンプト生成部をPythonへ移植・統合し、現実世界の天気・交通・ニュースを定期的に取り込んで **Irodori-TTS v5** のAI DJが喋りながら無限に音楽を流し続ける。

操作窓口は **矢印キー操作のCLI（TUI）** を基本とし、**Discordスラッシュコマンド** と **MCPサーバー** の3系統すべてが同一の内部コントローラー（`RadioController`）を操作する構成とする。また、**1バッチあたりの曲数・アナウンス数の動的調整（負荷軽減 vs レスポンス優先）** と、PCゲーム時などにGPUを完全に空けられる **プリベイク（作り置き）＆ゲームモード** を備える。

### 確定方針・制約条件

| 項目 | 決定事項 |
| :--- | :--- |
| **プロジェクト名 / CLI** | **Discord Local FM**（`discord-local-fm` / パッケージ：`discord_local_fm` / CLI：`dlfm`） |
| **言語・パッケージ管理** | Python 3.12+（`uv` で統一管理。ComfyUIは非導入） |
| **ベースOSS** | `old-pgmrs-will/AceRadio`（`acemusic` CLI連続生成・連番管理および Textual TUI 設計を参考） |
| **音楽生成エンジン** | `ACE Music v1 Flash`（`am-server` / CLI）＋ 任意で `YuE2`（`yue-server` / Vulkan 等。交互＋歌詞あり優先、スペック別時間予算チューニング対応） |
| **LLM推論基盤** | PolyStrata / `llama-server`（OpenAI互換 `/v1` API。PCスペック別推奨＋自動セットアップ選択可） |
| **使用LLMモデル** | `Qwen4-35B-A3B-Enpitsu-JA-v2.1` 等（現在の日付・曜日・時刻・時間帯を自動供給） |
| **TTSエンジン** | `Aratako/Irodori-TTS-v5-Small`（フル）＋ `Aratako/Irodori-TTS-v5-Small-MF`（ターボ）の自動切替（実在クリーン参照音声 `ref_wav_path` 対応） |
| **現実情報取得（任意ON/OFF）** | 気象庁JSON（主要5都市：東京・大阪・名古屋・札幌・福岡＋47都道府県オンデマンド地名取得）＋ RSS/記事本文要約（約2分3パートコーナー）＋ 任意で `RustXNG` / `Lightpanda` |
| **負荷・応答チューニング** | 1バッチあたりの生成曲数（`tracks_per_batch`）とアナウンス数（`announcements_per_batch`）をプリセット／数値で調整可 |
| **動作モード** | **Discord VC 配信モード**（`--discord`、DAVE E2EE / 無人VC自動退出 / ホスト管理者ID / サーバー切替）＋ **スタンドアロン PC スピーカー再生モード**（`--standalone`、Windows `winmm.dll`、Discord不要）＋ **プリベイク＆ゲームモード**（GPU 0%） |
| **操作インターフェース** | **開局ランチャー＆ライブ TUI**（Textual・矢印キー操作・12バンド FFT ビジュアライザー・`--launcher` / `--setup` / `--update` / `--headless`）＋ Discordスラッシュコマンド（`/radio volume` / `/radio save` / `/radio news area:...` 等）＋ **MCPサーバー（stdio / Streamable HTTP）** |
| **Discord運用スコープ** | 単一サーバー・単一VC専用（OSS公開時も1インスタンス1局前提のシンプル設計） |
| **ターゲット実機環境** | Windows 11 x64 / Intel Core i7-13700K / 32 GB RAM / NVIDIA RTX 4070 Ti（12 GB VRAM） |
| **開発体制** | Antigravity（**Neon**：設計・指示出し・レビュー / **Astra**：統合・Windows実機検証）＋ **Codex**（独立モジュール・テスト並列実装） |

---

## 2. システム全体アーキテクチャ

```mermaid
flowchart TD
    subgraph Interfaces["3系統の操作インターフェース (共通コントローラー経由)"]
        TUI["tui/app.py (矢印キー操作CLI / Textual TUI)"]
        BOT["bot/discord_radio.py (Discord スラッシュコマンド + 歌詞Modal)"]
        MCP["mcp/server.py (MCP Server: stdio / Streamable HTTP)"]
        CTRL["core/controller.py (RadioController: キュー・DJ・バッチ粒度・プリベイク・ゲームモード制御)"]
        TUI --> CTRL
        BOT --> CTRL
        MCP --> CTRL
    end

    subgraph External["外部情報取得 (CPU / 軽量バックグラウンド)"]
        CURL["curl (気象庁JSON / RSS)"]
        RXNG["RustXNG (/search & /scrape)"]
        LP["Lightpanda (lightpanda fetch)"]
        FETCH["core/intel_fetcher.py (定期キャッシュ & 重複排除)"]
        CURL --> FETCH
        RXNG --> FETCH
        LP --> FETCH
    end

    subgraph GPU["単一GPU排他ワーカー (core/gpu_arbiter.py / ゲームモード時は完全停止)"]
        ARB["Strata交互実行パターン (ComfyImaGen流用)"]
        SLOTA["Slot A: ACE Music CLI (acemusic + --lyrics-file)"]
        SLOTB["Slot B: PolyStrata (Qwen4-35B-A3B-Enpitsu-JA-v2.1)"]
        SLOTC["Slot C: Irodori-TTS v5 (Full / MF Turbo 自動切替)"]
        ARB --> SLOTA
        ARB --> SLOTB
        ARB --> SLOTC
    end

    subgraph Broadcast["放送・Discord配信"]
        QUEUE["先読み再生キュー (優先リクエスト枠 + バッチ生成枠 + プリベイク番組パック)"]
        MIX["core/mixer.py (ffmpeg BGMダッキング & クロスフェード)"]
        VC["Discord VC 連続ストリーミング (ゲームモード時はGPU 0%再生)"]
        QUEUE --> MIX --> VC
    end

    CTRL --> QUEUE
    CTRL --> ARB
    FETCH --> SLOTB
    SLOTA --> QUEUE
    SLOTB -- "英語caption / おまかせ歌詞" --> SLOTA
    SLOTB -- "Irodoriタグ付きDJ台本" --> SLOTC
    SLOTC --> QUEUE
```

### ディレクトリ構成案

```text
discord-local-fm/
├── pyproject.toml              # uv / Python 3.12+ 依存管理（textual, discord.py, mcp 等 / script: dlfm）
├── config.toml                 # 全体設定（パス・VRAM・バッチ粒度・監視エリア・放送編成・MCP設定）
├── config/
│   └── djs.toml                # DJプリセット3人分＋カスタムDJ定義（ペルソナ・口調・voice_caption）
├── data/
│   ├── tracks/                 # 生成曲（0001-s<seed>.mp3 等）
│   ├── favorites/              # /radio save および TUI の f キーで保存したお気に入り曲
│   ├── lyrics/                 # リクエスト曲の歌詞テキスト
│   ├── voices/                 # Irodori-TTS 生成済みDJトーク音声
│   ├── refs/                   # 各DJの基準リファレンス音声（ref_<dj_id>.wav 等）
│   ├── shows/                  # プリベイク済み番組マニフェスト（show_YYYYMMDD_HHMM.json）
│   └── cache/                  # 取得済み天気・交通・ニュースのJSONキャッシュ＆読み上げ履歴
├── scripts/
│   ├── start_radio.bat         # Windows ワンクリック開局ランチャー
│   └── start_radio.ps1         # PowerShell 開局ランチャー起動スクリプト
├── src/
│   └── discord_local_fm/
│       ├── main.py             # エントリポイント（--launcher / --standalone / --discord / --setup / --update / --headless）
│       ├── config.py           # TOMLローダー・バリデーション・アトミック永続保存
│       ├── engines.py          # ローカルエンジン検証・アクティベーション
│       ├── setup_manager.py    # PCスペック自動診断・推奨モデル算出・安全DL・バージョン更新管理
│       ├── core/
│       │   ├── controller.py   # TUI / Discord / Standalone / MCP 共通のファサード
│       │   ├── gpu_arbiter.py  # GPU排他ロック・ゲームモード完全遮断
│       │   ├── music_worker.py # ACE Music (am-server/CLI) + YuE2 (yue-server) 生成ワーカー
│       │   ├── llm_client.py   # PolyStrata/llama-server (/v1) クライアント・日時認識・2分ニュース要約・歌詞生成
│       │   ├── tts_engine.py   # Irodori-TTS フル／ターボ自動切替・ref.wav生成・RTF計測
│       │   ├── intel_fetcher.py# 気象庁主要5都市/47都道府県オンデマンド＋RSS本文取得＋RustXNG/Lightpanda
│       │   ├── bulletin.py     # コーナー項目選定＆短縮速報フォールバック
│       │   ├── prebaker.py     # 指定分数分の番組パック一括生成
│       │   ├── scheduler.py    # 番組編成（バッチ粒度・リクエスト優先・ニュース枠・ゲームモード再生）
│       │   ├── spectrum.py     # 12バンド FFT オーディオビジュアライザー
│       │   ├── local_player.py # スタンドアロン PC スピーカー再生（Windows winmm.dll / POSIX）
│       │   └── mixer.py        # ffmpeg 定常BGMダッキング・リアルタイムPCM音量スケーリング
│       ├── tui/
│       │   ├── app.py          # Textual製 ランチャー・ライブTUI・設定/サーバー/管理者モーダル
│       │   └── setup_ui.py     # 矢印キー操作の自動セットアップ＆更新ウィザード画面
│       ├── bot/
│       │   ├── discord_radio.py# discord.py ボイスクライアント＆再生ループ
│       │   ├── commands.py     # スラッシュコマンド定義（/radio ...）
│       │   └── modals.py       # 任意歌詞（複数行）・カスタムDJ登録用 Discord Modal
│       └── mcp/
│           └── server.py       # MCPサーバー（stdio / Streamable HTTP、RadioController連携）
└── tests/
    ├── test_tts_fallback.py    # フル vs ターボ デッドライン判定テスト
    ├── test_intel_fetcher.py   # 各ソースのモック／パーステスト
    ├── test_llm_schema.py      # DJ台本JSON・おまかせ歌詞・Irodoriタグ検証テスト
    ├── test_scheduler.py       # バッチ粒度・優先リクエストキュー・ニュース編成・ゲームモード再生テスト
    ├── test_prebaker.py        # プリベイク番組マニフェスト生成・尺計算テスト
    └── test_mcp_server.py      # MCPツール入出力・バリデーションテスト
```

---

## 3. コアモジュール詳細設計

### 3.1 GPU排他制御・交互実行とバッチ粒度調整 (`core/gpu_arbiter.py`, `core/scheduler.py`)

`ComfyImaGen` で稼働している「Strata ⇄ ComfyUI 交互実行（VRAMハンドオフ）」の制御フローをPythonへ移植し、切り替え先を3スロットへ一般化する。

- **基本原則**：12 GB VRAM上で `PolyStrata`・`ACE Music v1 Flash`・`Irodori-TTS v5` を同時常駐させない。単一の非同期ロック（`asyncio.Lock`）配下で厳密に直列実行する。
- **Slot A（楽曲生成）**：`acemusic` CLI をサブプロセス起動（`--staged` 約4.2 GiB、または `ACEMUSIC_LOW_VRAM=1` + INT8 LM 約8.4 GiB）。完了ごとにプロセス終了してVRAM返却。
- **Slot B（LLM推論）**：PolyStrata を `--ram-experts-mib 6144` 等のRAM上限付きで起動し、設定されたバッチ単位（`tracks_per_batch` 曲分＋`announcements_per_batch` 本のアナウンス台本）を一括生成してから終了／アンロード。
- **Slot C（TTS生成）**：Irodori-TTS をサブプロセスまたは専用ワーカーで実行し、生成完了後にVRAM解放。
- **ゲームモード遮断（`gamemode_enabled`）**：ゲームモードONの間は新規GPUジョブを完全ブロックし、VRAM使用量を0MBに保つ。

#### バッチ粒度プリセット（PC負荷軽減 vs コマンド即応性の選択）

`tracks_per_batch`（1バッチでまとめて生成する曲数）と `announcements_per_batch`（1バッチ内のDJアナウンス本数）をTUI・Discord・MCPからいつでも切り替え可能にする。

| プロファイル | `tracks_per_batch` | `announcements_per_batch` | 特徴・向いている場面 |
| :--- | :--- | :--- | :--- |
| **`responsive`（レスポンス重視）** | `1` 曲 | `1` 本 | 曲調変更・お便り・リクエストが最短で次曲に反映。会話やリクエスト回し向き |
| **`balanced`（標準）** | `2` 曲 | `2` 本 | 切替ロスとコマンド反映速度のバランス型（デフォルト） |
| **`low_load`（低負荷・省切替）** | `4` 曲 | `2` 本 | PolyStrataの起動・アンロード回数を大幅削減し、作業中のPC負荷を抑える |
| **`custom`（任意指定）** | `1〜10` 曲 | `0〜10` 本 | ユーザー任意の曲数・アナウンス本数（アナウンス0本でノンストップ音楽専用も可） |

### 3.2 矢印キー操作CLI / TUI (`tui/app.py`)

`old-pgmrs-will/AceRadio` の操作感を継承し、Textual ベースのキーボード完結型TUIをデフォルトUIとして提供する（サービス運用時は `dlfm --headless` でTUIなし起動も可能）。

- **画面レイアウト**
  - **上部ステータスバー**：動作モード（Realtime / GameMode / Prebaking）、アクティブGPUスロット（Idle / Slot A / B / C）、直近TTS（Full / Turbo + RTF）、現在のバッチ設定（例：`2T / 2A`）
  - **左ペイン（再生キュー＆プリベイク番組）**：現在再生中の曲＋先読みキュー／リクエスト待ち一覧。`↑↓` で選択、`Enter` で再生・切替、`n` でスキップ
  - **中央ペイン（コントロール＆ログ）**：現在のムード・取得済み最新ニュース/天気/交通サマリー・生成ログ
  - **右ペイン（クイック切替パネル）**：`←→` でパネル移動し、`↑↓` + `Enter` だけで **DJ切替 / バッチ粒度プリセット切替 / ゲームモードON-OFF / プリベイク実行** を即操作
- **主なキーバインド**
  - `↑` / `↓` / `←` / `→`：ペイン移動・項目選択
  - `Enter` / `Space`：選択項目の確定・再生/一時停止
  - `n`：次の曲へスキップ / `g`：ゲームモード（GPU 0%再生）トグル / `b`：バッチ粒度サイクル切替 / `p`：プリベイク開始 / `r`：即時ニュース速報 / `q`：安全終了（GPUワーカー停止・VC切断）

### 3.3 プリベイク（作り置き）＆ゲームモード (`core/prebaker.py`)

PCゲーム中や重い作業中にGPUを完全に空けるため、あらかじめ指定時間分（例：60分・120分・180分）の番組を一括生成しておく機能。

- **3ステップ一括バッチ生成**：指定分数 `M` から必要曲数 `N` とアナウンス本数を算出 → **Step 1（PolyStrata 1回）** 全台本・英語プロンプト一括生成 → **Step 2（`acemusic` 連続）** 全曲生成 → **Step 3（`Irodori-TTS` フルモデル連続）** 締切なしのため100%フルモデルで最高品質生成。
- **番組マニフェスト保存**：再生順序・ダッキング設定を `data/shows/show_YYYYMMDD_HHMM.json` へ保存。
- **ゲームモード再生（GPU使用率 0%）**：TUI（`g`キー）・Discord（`/radio gamemode on`）・MCPからワンアクションでGPU生成を完全停止し、プリベイク番組（または既生成トラック）を `ffmpeg` のみで再生する。

### 3.4 楽曲リクエスト＆歌詞3モード制御 (`core/music_worker.py`)

| 歌詞モード (`lyrics_mode`) | ユーザー入力 | 内部処理フロー | `acemusic` への渡し方 |
| :--- | :--- | :--- | :--- |
| **`instrumental`（歌詞なし）** | 曲調のみ | LLMで曲調を英語 `caption` 化し、`instrumental` を明示 | 歌詞なし（`--lyrics-file` 省略） |
| **`auto`（おまかせ歌詞）** | 曲調 ＋ 歌詞のテーマ/内容 | PolyStrata（エンピツv2.1）が英語 `caption` と `[Verse]` / `[Chorus]` 等付き歌詞を生成し `data/lyrics/` へ保存 | `--lyrics-file <生成ファイル>` |
| **`custom`（任意歌詞）** | 曲調 ＋ 任意の歌詞全文（Discord Modal / MCP対応） | 曲調を英語 `caption` 化。入力歌詞を `data/lyrics/` へ保存 | `--lyrics-file <ユーザー歌詞ファイル>` |

- リクエスト曲は優先キューに入り、再生前のDJトークでリクエスト者名・テーマを自然に紹介してから流す。

### 3.5 適応型TTSエンジン (`core/tts_engine.py`)

- **フルモデル**：`Aratako/Irodori-TTS-v5-Small`（`--voice-caption`・`--style-caption`・インラインタグ対応）
- **ターボモデル**：`Aratako/Irodori-TTS-v5-Small-MF`（4ステップ高速生成・`--ref-wav` 使用）
- DJ初回登録時にフルモデルで10秒前後の基準音声 `data/refs/ref_<dj_id>.wav` を自動生成・キャッシュ。
- リアルタイムモード時は再生残り時間と移動平均RTFから `T_budget = T_rem - T_music_est - T_llm_est - 25s` を計算し、間に合うならフルモデル、間に合わない場合や緊急割り込み時はターボ＋`ref.wav` へ自動フォールバック。

### 3.6 DJペルソナ管理＆現実情報取得3段ハイブリッド (`core/llm_client.py`, `core/intel_fetcher.py`)

- **DJペルソナ**：初期3枠（`dj_1`〜`dj_3`）を `config/djs.toml` で外出し管理し、`persona_prompt`（性格・語尾・口調）とIrodoriタグ規則をLLMへ注入してStrict JSON（台本・話し方・次曲英語caption・おまかせ歌詞）を出力。
- **現実情報取得（全国デフォルト）**：
  - **全国の天気**：`curl`（気象庁公式JSON・警報/注意報）30分更新
  - **全国の新幹線＋在来線の遅延・見合わせ**：`Lightpanda`（`lightpanda fetch`）＋ `RustXNG` 15分更新
  - **全国の高速道路の渋滞・通行止め**：`Lightpanda` ＋ `RustXNG` 15分更新
  - **ニュース（総合・ゲーム・テック・AI）**：`curl`（RSS）＋ `RustXNG`（`/search`・`/scrape`）20分更新
- 読み上げ済み `source_hash` による重複排除・一部取得失敗時のフェイルセーフ対応。

### 3.7 ミキサー・Discordコマンド・MCPサーバー (`core/mixer.py`, `bot/`, `mcp/server.py`)

- **BGMダッキング (`core/mixer.py`)**：`ffmpeg` で曲のイントロ・アウトロ／ジングル上のBGM音量を自動低下（-12dB〜-15dB）させてDJ音声を合成。先読みキュー枯渇時は既生成曲を自動リピートして無音停止を防止。
- **Discordスラッシュコマンド**：
  - `/radio join` / `/radio leave`
  - `/radio queue <mood> <lyrics_mode: instrumental|auto|custom> [lyrics_theme] [duration]`（`custom` は複数行Modal起動）
  - `/radio queue_list` / `/radio mood <prompt> [now]` / `/radio dj <preset>` / `/radio dj add`
  - `/radio batch <preset|custom> [tracks] [announcements]`（1バッチの曲数・アナウンス数変更）
  - `/radio prebake <minutes> [mood] [dj]` / `/radio gamemode <on|off> [show_id]`
  - `/radio mail <message>` / `/radio news [category]` / `/radio status`
- **MCPサーバー (`mcp/server.py`)**：`stdio` / `Streamable HTTP`（`http://127.0.0.1:8765/mcp`）で `radio_get_status`, `radio_queue_track`, `radio_set_batch`, `radio_prebake_show`, `radio_set_gamemode`, `radio_set_mood`, `radio_set_dj`, `radio_add_dj`, `radio_send_mail`, `radio_trigger_news`, `radio_skip_track` を公開。

---

## 4. 設定ファイルスキーマ例

### `config.toml`（抜粋）

```toml
[ui]
default_tui = true              # dlfm --headless 指定時のみTUIを無効化

[discord]
guild_id = 0                    # 単一サーバー固定用
default_track_duration = 165    # 150〜180秒推奨
news_interval_tracks = 3        # 3曲ごとにニュース・天気・交通枠

[batch]
profile = "balanced"            # "responsive" | "balanced" | "low_load" | "custom"
tracks_per_batch = 2            # 1バッチで生成する曲数
announcements_per_batch = 2     # 1バッチで生成するアナウンス本数（0で曲のみ）

[mcp]
enabled = true
transport = "streamable-http"   # "stdio" | "streamable-http"
host = "127.0.0.1"
port = 8765
auth_token = ""

[gpu]
acemusic_bin = "acemusic"
acemusic_low_vram = true
acemusic_staged = true
tts_safety_margin_sec = 25.0

[llm]
backend = "polystrata"          # "polystrata" | "llama_server"
base_url = "http://127.0.0.1:8080/v1"
model = "Qwen4-35B-A3B-Enpitsu-JA-v2.1"
ram_experts_mib = 6144

[tts]
full_checkpoint = "Aratako/Irodori-TTS-v5-Small"
turbo_checkpoint = "Aratako/Irodori-TTS-v5-Small-MF"
prefer_full = true

[prebake]
default_minutes = 120
always_use_full_tts = true

[intel]
rustxng_url = "http://127.0.0.1:29483"
lightpanda_bin = "lightpanda"
weather_scope = "national"
rail_scope = "national_shinkansen_and_major"
highway_scope = "national_congestion_and_closure"
news_categories = ["general", "game", "tech", "ai"]
```

### `config/djs.toml`（初期3枠のテンプレート）

```toml
[djs.dj_1]
name = "[DJ 1 Name]"
voice_caption = "[後から設定: 例 落ち着いた低めの声の男性]"
default_style_caption = "穏やかに、深夜ラジオのパーソナリティのように話す"
news_style_caption = "落ち着いて聞き取りやすく、ニュースを丁寧に伝える"
persona_prompt = "[後から設定: 性格・一人称・語尾・得意トーク]"

[djs.dj_2]
name = "[DJ 2 Name]"
voice_caption = "[後から設定: 例 明るく張りのある若い女性の声]"
default_style_caption = "テンポよく楽しげに、リスナーに語りかけるように話す"
news_style_caption = "ハキハキと明瞭に、要点をわかりやすく伝える"
persona_prompt = "[後から設定: 性格・一人称・語尾・得意トーク]"

[djs.dj_3]
name = "[DJ 3 Name]"
voice_caption = "[後から設定: 例 知的でクールな中性的ボイス]"
default_style_caption = "クールに淡々としながらも、時折ユーモアを交えて話す"
news_style_caption = "報道アナウンサーのように正確で引き締まったトーンで話す"
persona_prompt = "[後から設定: 性格・一人称・語尾・得意トーク]"
```

---

## 5. 開発フェーズ計画（Neon → Astra / Codex）

| Phase | 実装タスク | 主担当 | 並列可否 | 完了条件（DoD） |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1: 基盤・GPU交互実行・AceRadio抽出** | `uv` プロジェクト構築（`discord-local-fm` / `dlfm`）、`config.py`・`controller.py` 骨格、`ComfyImaGen` から Strata ⇄ GPUワーカー交互制御を `gpu_arbiter.py` へ移植、`AceRadio` から `music_worker.py` をWindows対応＋`--lyrics-file` 対応で抽出 | **Astra** | 基準フェーズ | PolyStrata（エンピツv2.1）で英語プロンプト生成 → ハンドオフ → `acemusic` でインスト曲・歌詞付き曲の2曲を連続生成し、VRAMリークなしで完了すること |
| **Phase 2: 適応型TTSエンジン** | `tts_engine.py` 実装。フルモデルによる `ref_<dj_id>.wav` 自動生成＆キャッシュ、フル vs ターボ（MF）のRTF実測ベンチマーク、デッドライン判定による自動切替 | **Codex** | Phase 1と並列可 | 同一台本でフル／ターボ両方の生成時間・RTFを記録し、閾値超過・緊急フラグ時にターボ＋`ref.wav` へ切り替わる `pytest` が全通過すること |
| **Phase 3: 情報取得3段＋DJ台本・おまかせ歌詞LLM** | `intel_fetcher.py`（`curl` 気象庁JSON/RSS + `RustXNG` + `Lightpanda`）と `llm_client.py`（DJペルソナ注入・Irodoriタグ付き台本JSON・おまかせ歌詞・可変バッチ数対応） | **Codex** | Phase 2と並列可 | 全国の天気・新幹線/在来線・高速道路・4ジャンルニュースを取得し、指定バッチ数分の台本JSONおよびセクションタグ付きおまかせ歌詞が返ること |
| **Phase 4: ミキサー・Discord Bot・矢印キーTUI統合** | `mixer.py`（`ffmpeg` BGMダッキング）、`scheduler.py`（バッチ粒度・優先リクエスト・ニュース枠）、`bot/`（`/radio queue` 歌詞3モード＋Modal・`/radio batch` 等）、`tui/app.py`（Textual 矢印キー操作UI） | **Astra** | Phase 1〜3完了後 | TUIの矢印キーとDiscordコマンド双方からDJ・バッチ粒度・リクエストを操作でき、VCで「曲 → DJトーク（ダッキング）→ 次曲」が3ループ無音なしで再生できること |
| **Phase 5: プリベイク＆ゲームモード・MCP・1時間耐久試験** | `prebaker.py`（3ステップ一括生成＆`show.json`保存）、`/radio prebake`・`/radio gamemode`、`mcp/server.py`（全MCPツール）、`/radio dj add`・`mail`・`news` 完成、1時間連続稼働テスト | **Astra + Codex + Neonレビュー** | 最終フェーズ | 30分番組パックをプリベイクし、`gamemode on` 中のGPU使用率0%・VRAM 0MBで連続再生できること。TUI・Discord・MCPすべてが同期動作し、1時間稼働でOOM・無音停止ゼロであること |

---

## 6. Antigravity（Neon）投入用スタートプロンプト

新規セッション開始時に以下をそのまま Neon へ渡してオーケストレーションを開始する。

```text
リポジトリ直下の PLAN.md に基づき、Discord Local FM（パッケージ名: discord_local_fm / CLI: dlfm）の開発を Phase 1 から順に進行してください。

前提と役割分担:
- あなたの役割（Neon）: タスク分解、Astra への実装指示、Codex 並列モジュールとのインターフェース整合性チェック、各 Phase の DoD レビュー。
- ターゲット環境: Windows 11 x64 / i7-13700K / 32GB RAM / RTX 4070 Ti (12GB VRAM) / Python 3.12+ (uv)。
- 流用資産:
  1. old-pgmrs-will/AceRadio の acemusic CLI 生成ループ（--lyrics-file 対応）および Textual ベースの矢印キー操作 TUI 設計
  2. ComfyImaGen の PolyStrata / Strata ⇄ 外部GPUワーカー交互実行（VRAMハンドオフ）設計および LLM プロンプト生成ロジック
- 絶対ルール:
  - 矢印キー操作 TUI（デフォルト起動、`--headless` 対応）・Discord スラッシュコマンド・MCP サーバーの3系統は、必ず共通の core/controller.py（RadioController）を経由する設計にし、ロジックを二重化しないこと。
  - 1バッチあたりの生成曲数（tracks_per_batch）とアナウンス本数（announcements_per_batch）をプリセット（responsive / balanced / low_load）および任意数値で動的変更可能にし、PC負荷軽減とコマンド即応性を切り替えられること。
  - リクエスト曲キューは「歌詞なし（instrumental）」「おまかせ歌詞（テーマからLLMがセクションタグ付き歌詞を生成）」「任意歌詞（Discord Modal / MCP経由の全文）」の3モードをサポートすること。
  - プリベイク（作り置き）モードは「LLM一括 → acemusic一括 → Irodori-TTSフルモデル一括」で番組マニフェスト（data/shows/）を焼き、ゲームモードON中はGPUジョブを完全遮断してVRAM 0MBで再生のみ行うこと。
  - 12GB VRAM で OOM を起こさないよう、PolyStrata・acemusic・Irodori-TTS は必ず core/gpu_arbiter.py 経由で直列実行・解放すること。
  - リアルタイムモード時の Irodori-TTS は再生残り時間と実測 RTF に基づき、間に合うならフルモデル（voice_caption）、間に合わないならターボモデル（Irodori-TTS-v5-Small-MF + キャッシュ済み ref.wav）へ自動切替すること。
  - 各 Phase 完了時に DoD の検証コマンドを実行し、実測ログ（VRAM・生成秒数・テスト結果）を確認してから次 Phase へ進むこと。

まずは Phase 1 の詳細タスクを切って Astra に着手させ、並行して Codex に渡す Phase 2（tts_engine.py）と Phase 3（intel_fetcher.py / llm_client.py）のインターフェース定義を確定してください。
```
