# Discord Local FM: Windows実機テストの引き継ぎ

対象は `jakymiku/Discord-Local-FM` の `main`。Windows 11、RTX 4070 Ti 12 GB、RAM 32 GBを想定。
この文書はAntigravityまたはCodexに渡すチェックリストです。実機で合格と書くのは、実測または生成物を確認してから。

> **実機検証ステータス（2026-12-18 更新）**:
> Windows 11 / RTX 4070 Ti (12 GB VRAM) / 32 GB RAM 実機にて、以下まで疎通・音声確認済みです。
> - Native `am-server.exe` (`CUDA0`) + `yue-server.exe` (`Vulkan0` / 交互＋歌詞あり優先) + `PolyStrata` (`Qwen4-35B-A3B`) + `Irodori-TTS v5`（実在クリーン参照音声）の直列実行と VRAM 解放
> - 約2分間の記事本文要約ニュース＆主要5都市（東京・大阪・名古屋・札幌・福岡）＋地名オンデマンド天気コーナー
> - Discord VC 実配信（DAVE E2EE 互換のため `davey>=0.1.6,<0.2.0` 固定、`/radio volume`・`/radio save`・無人VC自動退出・ホスト管理者ID対応）
> - Windows `winmm.dll` によるスタンドアロン PC スピーカー再生（`--standalone`）および開局ランチャー（`--launcher` / `scripts/start_radio.bat`）・自動セットアップ（`--setup` / `--update`）
> - 自動テスト 403 passed / Ruff 全パス

以下は新規環境・クリーン再検証時に使うチェックリスト原本です。

音楽・読み上げ改善の調査と次の実機比較は [AUDIO_ENGINE_FOLLOWUP.md](AUDIO_ENGINE_FOLLOWUP.md) を参照。

## 作業の依頼文

> Discord Local FMの `docs/WINDOWS_HANDOFF.md` を読み、Windows実機でエンジンを準備して、PCにあるモデルを元の場所のまま参照し、「インスト曲1曲＋日本語DJトーク1本」を生成・ミックスするところまで検証して。既存のモデルやアプリ設定を移動・上書きしないで。先に既存環境を確認して、エンジンだけが不足しているなら公式配布元から準備していい。モデル不足や互換性の問題は、勝手にダウンロード・置換せず報告して。Discordで実際に流すのは、使うテストサーバーとVCを私が指定してから。

## 1. 環境を確認

1. `git status --short --branch` と `git rev-parse HEAD` を確認。未コミットの作業は残す。見慣れない差分があれば、セットアップ前にソースと自動実行されるフックを読む。
2. Python 3.12、`uv`、`nvidia-smi` の有無を確認。CUDAドライバー、Windowsの保護機能、既存アプリのGPU設定は変えない。
3. 必要なのはACE Music FlashのCLI・対応ランタイム、Irodori-TTS v5の `infer.py` と対応するPython環境、PolyStrataかllama-server、ffmpeg。既に使えるものを優先する。入れる場合も公式リリース、チェックサム、バージョンを記録。未確認のスクリプトをダウンロードして即実行しない。
4. 既存のモデルはACE Musicのモデルルート、Irodoriのフル／ターボのチェックポイントとキャッシュ、LLMのGGUF（分割なら先頭と全シャード）を確認。実ファイルはコピー・移動・更新しない。新規に置きたい場合だけ `models/ace`、`models/tts`、`models/llm` を使う。

## 2. ローカル設定だけ編集

既存の `config.toml` がなければ `config.example.toml` をコピー。既にある場合は上書きせず追記。
下はキーとパスの形の例。手元と同じモデルだと決めつけず、実在するパスに差し替える。
相対パスは `config.toml` の場所が基準。

```toml
[gpu]
acemusic_bin = 'D:/Engines/ACE Music/acemusic.exe'
acemusic_models_dir = 'E:/Models/ACE Music'

[llm]
backend = 'polystrata' # llama-serverを使う場合は llama_server
base_url = 'http://127.0.0.1:8080/v1'
model = 'ローカルサーバーと一致するモデル名'
model_path = 'E:/Models/LLM/model-00001-of-00002.gguf'

[tts]
full_checkpoint_path = 'E:/Models/Irodori/full.safetensors'
turbo_checkpoint_path = 'E:/Models/Irodori/turbo.safetensors'
```

Irodoriのトークナイザー・コーデック等は、既存のローカルキャッシュを再利用。
複数の推論エンジンを同時にGPUへ常駐させない。既存サーバーを勝手に止めず、空きGPUとポートを確認する。
トークン、`.env`、個人用設定、音源、ログ、モデルはコミットしない。

## 3. エンジンの参照を設定

エンジンも既存の場所を直接参照できます。まとまった配布フォルダを使うなら、
`DLFM_ENGINES_DIR` に信頼済みの `engines` ディレクトリの絶対パスを設定します。
標準レイアウトは `acemusic/acemusic.exe`、`irodori/infer.py`、
`irodori/.venv/Scripts/python.exe`、`llm/llama-server.exe`、`ffmpeg/ffmpeg.exe`。
エンジンのバイナリや仮想環境はこのGitリポジトリには含まれていません。

個別パスを使う場合のPowerShell例（存在する実際の絶対パスに変更）:

```powershell
$env:DLFM_ACEMUSIC_BIN = 'D:/Engines/ACE Music/acemusic.exe'
$env:IRODORI_INFER_PY = 'D:/Engines/Irodori-TTS/infer.py'
$env:IRODORI_PYTHON = 'D:/Engines/Irodori-TTS/.venv/Scripts/python.exe'
$env:DLFM_LLM_SERVER_BIN = 'D:/Engines/llama.cpp/llama-server.exe'
$env:DLFM_FFMPEG_BIN = 'D:/Engines/FFmpeg/bin/ffmpeg.exe'
```

`llama-server.exe` を指定する場合は `backend = 'llama_server'` にする。対応するGGUFであることを確認。
既存のPolyStrata専用形式を汎用llama-serverで読めるとは限りません。
管理起動は対応する前面実行のバイナリだけ。通常のPolyStrataの起動スクリプトを
互換とみなして実行しない。前面動作、コマンドライン引数・ヘルス確認・終了連携が
検証済みの橋渡し実装がある場合だけ、`DLFM_POLYSTRATA_BRIDGE=1` を使います。
既存のループバックLLMを使う代替手段は、CPU専用と確認できる場合のみ
`DLFM_LLM_EXTERNAL_CPU=1` を設定し、管理用のバイナリ指定と `model_path` を外すこと。
この経路ではラジオはそのサーバーを起動・終了しません。

## 4. 短い順に試す

```powershell
uv sync --locked --extra dev
uv run pytest -q
uv run ruff check src tests
uv run dlfm --check
uv run dlfm --check-models
uv run dlfm --check-engines
uv run dlfm --smoke
```

- `--smoke` は、DiscordにもMCPにもつながず、ローカルに短いテスト番組を生成する。成功したらJSONの各工程秒数・RTFと、`data/cache/smoke/` 以下の曲、DJ音声、ミックスを確認。失敗したら、以降の工程を無理に動かさず、該当エンジンを単体で切り分ける。
- 設定・ファイルが見えるだけでは推論成功ではない。各工程を順に判定する。
  1. LLM：短い日本語から英語のインスト曲キャプションを1件生成。形式が正しく、予備の定型文ではないことを確認。終了・解放を確認。
  2. ACE Music：既存重みで30秒のインスト曲を1曲。非空だけでなくデコードできる音声を確認。生成後に自分が起動した処理だけ終了。
  3. Irodori：フルモデルで短い日本語DJトークを1本。WAVの長さ・音声、起動と生成の時間を確認。ターボも対応する基準音声で別に検証。初回は基準音声生成の時間と分けて記録。
  4. ffmpeg：DJの間だけBGMが下がり、音が途切れないことを確認。次に作り置き番組でゲームモード中に新しいGPUジョブが走らないか確認。
- `nvidia-smi` で開始前、各工程ピーク、各工程終了後、ゲームモード中のVRAMを記録。「アプリの生成処理が解放した」と「PC全体が0 MB」は区別する。
- Discordは `uv run dlfm --discord --headless` で明示起動し、許可されたテストサーバーのVCで別途確認。知らないサーバーやチャンネルに接続・同期・投稿しない。MCPのHTTPはループバックに限定し、認証なしで待ち受けない。
- 報告欄：コミットSHA／OS・GPU／エンジンとモデルの版／各工程の実測秒数とVRAM／生成音声の保存先／成功・失敗・未実施。秘密値と個人のファイル一覧は添付しない。

## 短いFMニュース枠

- 最初の曲＋DJテストでは `[intel] enabled = false` のまま。情報源を試すときだけ有効にする。
- 既定ニュースは総合・テック・ゲーム・AI。気象庁の天気、鉄道・高速道路の主要な乱れは別枠。
  RustXNGは `rustxng_url` のループバックで別途起動。Lightpandaを使うときは
  `lightpanda_enabled = true` と `lightpanda_bin` に信頼済み実行ファイルの絶対パスを指定。
- 確認済みのテストVCで `/radio news` を選び、約30秒を目安に、各分野の要点だけを読むことを確認。
  `/radio news weather` のような指定はその分野に絞る。未取得項目を「平常」と言わないことも確認。
  曲の残りに余裕がある場合だけLLMで候補を選び、間に合わなければ短い定型原稿で続ける。

## 作り置き番組・スペクトラム・連続放送

- `uv run dlfm --discord` でTUIを出し、指定済みのテストVCで `/radio join`。
  `p` → 矢印＋Enterで60／120／180分の作り置き、`l` → 番組を選ぶとゲームモードに切り替わる。
  最初の実機チェックは既存の短い作り置き番組があればそれを使い、長い新規生成は不要。
- `s` でスペクトラム表示を切り替える。曲とDJトークで反応し、停止中は待機表示になることを確認。
  Botの送信前のミックスを分析する表示で、追加のエンジンやモデルの準備は不要。
- [放送の耐久チェック](PLAYOUT_SOAK.md) で仮想60分の回帰テストを実行できる。
  実際にVCで1時間再生して音切れとVRAMを測る試験とは別。

## 公式参照

- [ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash)
- [Irodori-TTS](https://github.com/Aratako/Irodori-TTS)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [FFmpeg](https://ffmpeg.org/download.html)
