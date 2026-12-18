# Discord Local FM (`dlfm`)

ローカルAI（音楽生成・LLM・日本語TTS）とリアルタイム情報取得を組み合わせた、24時間自律稼働型のローカル AI FM ラジオ局システムです。
**Discord VC での配信** に加え、Discord なしで PC スピーカーから直接聴ける **スタンドアロンモード** にも対応しています。

> 設計の詳細は [PLAN.md](PLAN.md)、Windows 実機チェック手順は [WINDOWS_HANDOFF.md](docs/WINDOWS_HANDOFF.md)、音楽・TTS エンジンの技術メモは [AUDIO_ENGINE_FOLLOWUP.md](docs/AUDIO_ENGINE_FOLLOWUP.md) を参照してください。

---

## 主な機能

- **ハイブリッド音楽生成（ACE Music v1 Flash + YuE2）**
  - インスト曲・おまかせ歌詞（LLM 自動作詞）・任意歌詞の 3 モードに対応。
  - **YuE2** を有効にした場合は、インスト曲で ACE ↔ YuE2 を交互実行しつつ、歌詞あり曲は極力 YuE2 を優先選択（ライブ残時間が厳しいときは安全に ACE 音声を維持）。ACE のみでの軽量運用も選択できます。
  - 指定した曲調（`dubstep`・ロック等）の本来の BPM・エネルギー感を維持するよう英語キャプションを生成します。
- **AI DJ トーク（PolyStrata / llama.cpp + Irodori-TTS v5）**
  - ローカルの現在日付・曜日・時刻・時間帯を把握し、時間帯に合った挨拶や時報コメント、天気の「今日・明日」言い換えを交えて自然な DJ トークを生成。
  - ライブ放送では既定で高速な **`Irodori-TTS-v5-Small-MF`（ターボ）** を使用し、設定（`tts.prefer_full = true`）では残り再生時間と実測 RTF に応じて `Irodori-TTS-v5-Small`（フル）と自動切替します。プリベイク時は常に 100% フルモデルを使用します。`config/djs.toml` の `ref_wav_path` による実在クリーン参照音声にも対応。
  - トーク中は BGM を `-13 dB` で一定ダッキングし、曲間のポンピングを防止します。
- **約 2 分間の記事本文要約ニュース＆天気コーナー（任意 ON/OFF）**
  - 天気はデフォルトでわかりやすい **主要 5 都市（東京・大阪・名古屋・札幌・福岡）** を気象庁から取得。さらに `/radio news area:静岡` や TUI の `w` キーで、全 47 都道府県・主要都市をその場でオンデマンド取得できます。
  - ニュースは許可済み配信元（Yahoo! ニュース / ITmedia News / 4Gamer / ITmedia AI+）から記事本文を取得してローカル LLM が 3 パート構成で要約。未取得の交通情報を「平常運転」と捏造しない安全設計です。
  - 情報取得を OFF にしていても、DJ LLM へ現在の日付・時刻だけは渡るため、音楽＋時報ラジオとして動作します。
- **2 つの再生モード（Discord VC / スタンドアロン PC スピーカー）**
  - **Discord モード (`--discord`)**: 単一サーバーの VC へ DAVE E2EE 対応（`davey>=0.1.6,<0.2.0`）で連続配信。無人 VC の自動退出（既定 60 秒）や、ホスト本人用の `admin_user_ids`・登録サーバー一覧（`[[discord.guilds]]`）の簡単切替に対応。
  - **スタンドアロンモード (`--standalone`)**: Discord トークン・サーバー ID 不要。Windows 標準の `winmm.dll`（追加ライブラリ不要）で PC スピーカーへ直接出力します。
- **矢印キー操作の開局ランチャー＆ライブ TUI**
  - [scripts/start_radio.bat](scripts/start_radio.bat) のダブルクリック、または `dlfm --launcher` で開局メニューを起動。
  - 放送中は **12 バンドカラー FFT オーディオビジュアライザー** と現在ステータス（モード・GPU・TTS・音量・情報 ON/OFF・接続先・再生中曲名）を常時表示。音量変更（`+`/`-`）や設定変更（`c`）はリアルタイム反映＆`config.toml` 永続保存されます。
- **自動セットアップ＆バージョン更新ウィザード (`--setup` / `--update`)**
  - GPU / VRAM / RAM / CPU を自動診断し、スペック別のおすすめ LLM（`PolyStrata` / `llama-server`）と YuE2 の有無・推奨時間予算を自動算出。
  - 許可された公式配布元から必要ファイル・モデルを安全に取得（SHA256・ZipSlip 対策）し、新バージョンの確認・更新も行えます。
- **12GB VRAM 排他制御 & プリベイク／ゲームモード**
  - `ACE Music`・`YuE2`・`PolyStrata / llama-server`・`Irodori-TTS` を単一ロック配下で直列実行し、完了後に確実に VRAM を解放。
  - 指定分数分の番組を作り置き（プリベイク）して保存でき、ゲームモード中は新規 GPU 生成を完全停止（管理プロセス GPU 0% / VRAM 0MB）して完成済み音声のみを再生します。
- **共通コントローラー原則 & MCP 対応**
  - TUI・Discord Bot・スタンドアロンプレイヤー・MCP サーバー（`stdio` / ループバック `Streamable HTTP`）がすべて共通の `RadioController` を経由します。

---

## クイックスタート

Python 3.12+ と `uv` を使用します。

```powershell
uv sync --locked --extra dev
uv run dlfm --setup        # 矢印キー対話の自動セットアップウィザード（初回）
uv run dlfm --launcher     # 開局ランチャー（Discord / スタンドアロン / 設定 / 更新）
```

Windows では [scripts/start_radio.bat](scripts/start_radio.bat) をダブルクリックするだけでランチャーが開きます。
環境変数なしで動かす場合は、`config.toml` に `gpu.ffmpeg_bin`・`tts.irodori_infer_py`・`tts.irodori_python` 等を記載してください（`--setup` 実行時は自動反映されます）。

### 主な CLI コマンド

```powershell
uv run dlfm --launcher          # 開局ランチャー（おすすめ）
uv run dlfm --standalone        # スタンドアロン再生（PCスピーカー・Discord不要）
uv run dlfm --discord           # Discord Bot + ライブ TUI（ビジュアライザー付き）
uv run dlfm --discord --headless# Discord Bot のみ（画面なし）
uv run dlfm --discord --mcp     # Discord Bot + ローカル MCP HTTP + ライブ TUI
uv run dlfm --setup             # 自動セットアップウィザード
uv run dlfm --setup --headless  # PCスペック診断と推奨プロファイルを JSON 出力
uv run dlfm --update            # 各コンポーネントの最新バージョン確認
uv run dlfm --update --apply    # 更新可能な管理対象を自動更新
uv run dlfm --library           # 過去の生成曲一覧（お題・曲調付き）を CUI 表示
uv run dlfm --standalone --play-track 1  # 指定した過去曲からスタンドアロン再生開始
uv run dlfm --check             # 設定と DJ プリセットの検証のみ
uv run dlfm --check-engines     # エンジンパスの検証のみ
uv run dlfm --check-models      # モデルパスの存在確認のみ
uv run dlfm --smoke             # オフライン単発生成テスト（Discord未接続）
uv run dlfm --compare-music     # ACE Flash vs YuE2 の 30 秒 A/B 比較
```

---

## Discord Bot のセットアップと招待権限

Discord Developer Portal の **OAuth2 → URL Generator** で以下だけを選択すれば最小権限で動作します。

- **Scopes**: `bot`, `applications.commands`
- **Bot Permissions（Integer: `3146752`）**:
  - General: `View Channels`（チャンネルを見る）
  - Voice: `Connect`（接続）, `Speak`（発言）
- **Bot タブの Privileged Gateway Intents**: **すべて OFF のままでOK**（`guilds` と `voice_states` のみ使用）
- **友人サーバーへ招待する場合**:
  - Bot タブの **Public Bot** を ON にして同じ招待 URL を渡します（招待後に OFF へ戻しても動作継続）。
  - ランチャーの **「接続サーバーを切り替え・登録」** に友人サーバーの ID と名前を登録し、**「ホスト管理者 ID を登録・管理」** にご自身の Discord ユーザー ID を入れておくと、友人サーバーでサーバー管理権限がなくてもご自身で放送を操作できます。
- **トークンの保存**: プロジェクト直下の `.env`（git 管理外）に `DISCORD_TOKEN=あなたのトークン` を記載してください（`--setup` からも入力・保存できます）。

---

## 操作一覧

### Discord スラッシュコマンド（`/radio ...`）

| コマンド | 権限 | 機能 |
| --- | --- | --- |
| `/radio join` / `leave` | 管理者 / ホスト | 参加中の通常 VC で放送開始 / 終了・切断 |
| `/radio volume [level] [delta]` | 管理者 / ホスト | 再生中の音量をリアルタイム変更（10〜150% または増減） |
| `/radio save [back] [public]` | VC 内全員 | 今流れている曲（または最大 5 曲前）を MP3 添付共有＋`data/favorites/` 保存 |
| `/radio library [pick] [page]` | VC 内全員 | 過去の生成曲一覧（お題・曲調付き）を表示、`pick:番号` で次の曲として即予約 |
| `/radio queue <mood> [lyrics_mode] ...` | VC 内全員 | 曲を匿名リクエスト（再生目安時間付き・バッチ早期切り上げで優先生成） |
| `/radio queue_list` | VC 内全員 | リクエスト待ち一覧（作成完了 / 生成中 / 待ち状態と再生目安時間） |
| `/radio mail <message>` | VC 内全員 | DJ への匿名お便り送信 |
| `/radio status` | VC 内全員 | モード・GPU・音量・リクエスト進捗＆再生目安・作り置き状況の確認 |
| `/radio news [category] [area]` | 管理者 / ホスト | ニュース＆天気コーナー予約（`area:静岡` 等で 47 都道府県・主要都市をオンデマンド取得） |
| `/radio mood [prompt] [now] [reset]` | 管理者 / ホスト | 曲調を変更（`now:true` で現在曲もスキップ、`reset:true` または `prompt` 省略で初期設定へリセット） |
| `/radio skip` | 管理者 / ホスト | 再生中の音声をスキップ |
| `/radio batch <preset> ...` | 管理者 / ホスト | バッチ粒度変更（`responsive` / `balanced` / `low_load` / `custom`） |
| `/radio prebake <minutes> ...` | 管理者 / ホスト | 指定分数分の番組を作り置き |
| `/radio gamemode <on\|off> [show_id]` | 管理者 / ホスト | ゲームモード切替（GPU 生成完全停止） |
| `/radio dj select` / `add` | 管理者 / ホスト | DJ プリセット切替 / カスタム DJ 登録 |

### TUI キーボードショートカット（Discord / スタンドアロン共通）

| キー | 機能 |
| --- | --- |
| `←` `→` `↑` `↓` `Enter` / `Space` | パネル移動・項目選択・決定 |
| `+` / `-` | 再生中の音量をリアルタイム上下（±10%） |
| `n` | 再生中の音声を即スキップ |
| `a` | 曲リクエストを追加 |
| `m` | 曲調を変更（空欄で Enter すると初期設定にリセット） |
| `f` / `k` | お気に入り保存（`data/favorites/`） / 過去曲一覧（お題・曲調付き）から即再生予約 |
| `r` / `w` | ニュース＆主要5都市天気予約 / 地名指定天気の予約 |
| `d` / `b` | DJ 切替 / バッチプリセット切替 |
| `g` / `p` / `l` | ゲームモード切替 / 作り置き実行 / 保存済み番組の選択再生 |
| `c` | 設定画面（接続サーバー・管理者・情報ON/OFF・天気地点数・ニュース件数・パート数・TTS 優先モード・曲調初期化・YuE2・自動退出・初期音量） |
| `s` | 12 バンド FFT オーディオビジュアライザー表示切替 |
| `q` | 安全に終了 |

---

## PC 内の既存モデル・エンジンを使う

`config.example.toml` を `config.toml` にコピーするか、`dlfm --setup` で生成して参照先を指定します。
相対パスは `config.toml` の場所基準、別ドライブは絶対パス（`'C:/AI/...'` 形式）で指定できます。既存のモデルやアプリ設定を勝手に移動・上書きしません。

| 設定 | 用途 |
| --- | --- |
| `gpu.acemusic_bin` / `gpu.acemusic_models_dir` | ACE Music CLI またはネイティブ `am-server.exe` とモデルルート |
| `gpu.yue2_bin` / `gpu.yue2_model_path` / `gpu.yue2_vae_path` | YuE2 `yue-server.exe` と GGUF / VAE 重み（任意） |
| `gpu.ffmpeg_bin` | 同梱またはローカルの `ffmpeg.exe` |
| `llm.backend` / `llm.polystrata_dir` / `llm.model_path` | `polystrata` または `llama_server` と GGUF モデル |
| `tts.irodori_infer_py` / `tts.irodori_python` / `tts.full_checkpoint_path` / `tts.turbo_checkpoint_path` | Irodori-TTS v5 実行環境とチェックポイント |

---

## 開発・テスト

```powershell
uv run pytest
uv run ruff check src tests
```

- **Windows 11 実機検証済み環境**: Intel Core i7-13700K / 32 GB RAM / NVIDIA RTX 4070 Ti (12 GB VRAM) / Python 3.13
- 実機確認済み項目: ACE Flash (`CUDA0`)・YuE2 (`Vulkan0`)・PolyStrata (`Qwen4-35B-A3B`)・Irodori-TTS v5 (`Turbo` / `Full` + 実在クリーン参照音声)・2 分間記事本文要約ニュース＆天気コーナー・Discord VC 配信（DAVE E2EE `davey 0.1.7`）・Windows `WinMMOutput` スタンドアロン再生・自動セットアップ診断＆更新照会。
- 本番に使うトークン、`.env`、`config.toml`、`config/djs.toml`、生成音源、モデル重みは `.gitignore` で除外されており、Git へは含めません。

---

## クレジット・関連 OSS

- [old-pgmrs-will/AceRadio](https://github.com/old-pgmrs-will/AceRadio) (MIT)
- [ACE-Music/ACE-Music-V1-Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash)
- [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS) (MIT)
- [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata) (MIT)
- [RustXNG](https://github.com/RustXNG/RustXNG) (AGPL-3.0-or-later)
- [Lightpanda](https://lightpanda.io/)

## ライセンス

MIT License — 詳細は [LICENSE](LICENSE) を参照してください。
※ 各 AI モデルの重み・音声コーパス・外部ツールの利用はそれぞれのライセンスおよび利用規約に従ってください。
