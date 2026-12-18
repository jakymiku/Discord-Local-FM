# Discord Local FM (`dlfm`)

ローカル AI（音楽生成・LLM・日本語 TTS）と天気・ニュース取得を組み合わせた、24 時間自律稼働型のローカル AI FM ラジオ局です。  
**Discord のボイスチャンネル配信** に加えて、Discord なしで PC スピーカーから直接聴ける **スタンドアロン再生** にも対応しています。

---

## 主な特徴

- **ローカル AI による自動作曲（ACE Music v1 Flash / YuE2）**  
  インスト曲・AI 自動作詞・任意歌詞に対応。YuE2 有効時はインスト曲で ACE と交互生成し、歌入り曲は YuE2 を優先します（ACE のみの軽量運用も可）。
- **自然な日本語 AI DJ トーク（PolyStrata / llama.cpp + Irodori-TTS v5）**  
  現在の日時・時間帯を踏まえたトークを生成し、BGM を自動で下げて（`-13 dB`）放送します。ライブ時は高速な Turbo モデルを既定とし、作り置き（プリベイク）時は高品位な Full モデルを使用します。
- **天気＆ニュースコーナー（任意 ON/OFF）**  
  主要 5 都市（東京・大阪・名古屋・札幌・福岡）の天気とニュース記事本文をローカル LLM が要約してお届けします。コマンドや TUI から任意の都道府県・都市の天気も取得できます。
- **矢印キー操作のランチャー＆ライブ TUI**  
  放送中は 12 バンドのカラーオーディオビジュアライザーとステータスを表示。音量・曲調・DJ・設定の変更がリアルタイムに反映されます。
- **12 GB VRAM 排他制御＆ゲームモード**  
  音楽・LLM・TTS の各エンジンを直列実行し、生成完了ごとに VRAM を解放します。ゲームモード中は GPU 生成を完全停止し、保存済み番組や過去曲のみを再生します。
- **自動セットアップ＆更新ウィザード**  
  PC スペックを診断し、推奨 LLM や必要コンポーネントの取得・更新を対話形式で進められます。

---

## 動作環境（目安）

- **OS**: Windows 11 x64（検証環境: Core i7-13700K / RAM 32 GB / RTX 4070 Ti 12 GB VRAM）
- **ランタイム**: Python 3.12+ / [`uv`](https://docs.astral.sh/uv/)

---

## クイックスタート

```powershell
uv sync --locked --extra dev
uv run dlfm --setup      # 初回セットアップウィザード（モデル・エンジンの導入）
uv run dlfm --launcher   # 開局ランチャーを起動
```

Windows では [scripts/start_radio.bat](scripts/start_radio.bat) をダブルクリックするだけでランチャーが開きます。

---

## Discord Bot の準備

[Discord Developer Portal](https://discord.com/developers/applications) の **OAuth2 → URL Generator** で以下を選択して招待 URL を作成します。

- **Scopes**: `bot`, `applications.commands`
- **Bot Permissions（Integer: `3146752`）**: `View Channels` / `Connect` / `Speak`
- **Privileged Gateway Intents**: すべて **OFF のままでOK**

取得した Bot トークンは、プロジェクト直下の `.env` に保存してください（`dlfm --setup` からも設定できます）。

```env
DISCORD_TOKEN=your_bot_token_here
```

> 友人サーバーへ招待する場合は Bot 設定で **Public Bot** を一時的に ON にして同じ招待 URL を渡し、ランチャーの「接続サーバーを切り替え・登録」と「ホスト管理者 ID」を設定すると便利です。

---

## 主な操作

### Discord スラッシュコマンド（`/radio ...`）

| コマンド | 権限 | 内容 |
| --- | --- | --- |
| `/radio join` / `leave` | 管理者 / ホスト | 参加中の VC で放送開始 / 終了 |
| `/radio queue <mood> ...` | 全員 | 曲リクエスト（待ち状況・再生目安つき） |
| `/radio queue_list` / `status` | 全員 | リクエスト進捗・再生目安・局ステータスの確認 |
| `/radio library [pick] [page]` | 全員 | 過去曲一覧（お題・曲調つき）の表示・即予約 |
| `/radio save [back] [public]` | 全員 | 再生中（または最大 5 曲前）の曲を保存・共有 |
| `/radio mail <message>` | 全員 | DJ への匿名お便り送信 |
| `/radio volume [level] [delta]` | 管理者 / ホスト | 再生音量の変更（10〜150%） |
| `/radio mood [prompt] [now] [reset]` | 管理者 / ホスト | 曲調の変更（`reset:true` または空欄で初期設定へ戻す） |
| `/radio news [category] [area]` | 管理者 / ホスト | ニュース・天気予約（`area:静岡` 等で地名指定可） |
| `/radio skip` | 管理者 / ホスト | 再生中の音声をスキップ |
| `/radio dj select` / `add` | 管理者 / ホスト | DJ の切替・カスタム DJ の追加 |
| `/radio batch <preset>` | 管理者 / ホスト | バッチ粒度切替（`responsive` / `balanced` / `low_load`） |
| `/radio prebake <minutes>` | 管理者 / ホスト | 指定分数分の番組を作り置き |
| `/radio gamemode <on\|off> [show_id]` | 管理者 / ホスト | ゲームモード切替（GPU 生成停止） |

<details>
<summary>TUI キーボードショートカット一覧</summary>

| キー | 操作 |
| --- | --- |
| `←` `→` `↑` `↓` `Enter` / `Space` | 移動・選択・決定 |
| `+` / `-` | 音量上下（±10%） |
| `n` | スキップ |
| `a` | 曲リクエストを追加 |
| `m` | 曲調を変更（空欄 Enter で初期設定へ戻す） |
| `f` / `k` | お気に入り保存 / 過去曲一覧から即予約 |
| `r` / `w` | ニュース＆天気予約 / 地名指定天気の予約 |
| `d` / `b` | DJ 切替 / バッチプリセット切替 |
| `g` / `p` / `l` | ゲームモード / 作り置き / 保存済み番組の再生 |
| `c` | 設定画面（サーバー・管理者・ニュース・TTS・YuE2・音量など） |
| `s` | オーディオビジュアライザー表示切替 |
| `q` | 安全に終了 |

</details>

<details>
<summary>CLI オプション・既存モデルの利用・開発用コマンド</summary>

### 主な CLI コマンド

```powershell
uv run dlfm --launcher                    # 開局ランチャー
uv run dlfm --standalone                  # スタンドアロン再生（PCスピーカー）
uv run dlfm --discord                     # Discord Bot + TUI
uv run dlfm --discord --headless          # Discord Bot のみ（TUI なし）
uv run dlfm --discord --mcp               # Discord Bot + ローカル MCP サーバー
uv run dlfm --setup                       # 自動セットアップウィザード
uv run dlfm --update [--apply]            # 更新確認（--apply で適用）
uv run dlfm --library                     # 過去曲一覧を表示
uv run dlfm --standalone --play-track 1   # 指定した過去曲から再生開始
uv run dlfm --check                       # 設定・DJ プリセットの検証
```

### PC 内の既存モデル・エンジンを使う

[config.example.toml](config.example.toml) を `config.toml` にコピーするか `dlfm --setup` で生成し、既存パスを指定してください（既存のモデルや設定は移動・上書きしません）。  
参照音声を差し替える場合は [config/djs.example.toml](config/djs.example.toml) を `config/djs.toml` にコピーし、`ref_wav_path` を設定します。

### テスト・Lint

```powershell
uv run pytest
uv run ruff check src tests
```

</details>

---

## クレジット・ライセンス

- 参考・関連 OSS: [AceRadio](https://github.com/old-pgmrs-will/AceRadio) (MIT) / [ACE-Music-V1-Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash) / [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) (MIT) / [PolyStrata](https://github.com/simplexai-labs/PolyStrata) (MIT) / [RustXNG](https://github.com/RustXNG/RustXNG) (AGPL-3.0-or-later) / [Lightpanda](https://lightpanda.io/)
- 本リポジトリのソースコードは **MIT License**（[LICENSE](LICENSE)）です。  
  ※ 各 AI モデルの重み・音声コーパス・外部ツールの利用はそれぞれのライセンスおよび利用規約に従ってください。
