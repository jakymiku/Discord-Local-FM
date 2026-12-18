# Discord Local FM (`dlfm`)

ローカルAI（音楽生成・LLM・日本語TTS）とリアルタイム情報取得を組み合わせた、24時間自律稼働型の Discord FMラジオ局システム。

> 通常起動はオフライン。Discord・MCP・実モデルのテストは明示的に起動します。
> Windowsでエンジンを準備するときは [実機テストの引き継ぎ](docs/WINDOWS_HANDOFF.md) を参照してください。
> 設計とロードマップは [PLAN.md](PLAN.md) にあります。

## 目標とする機能

- **無限音楽生成（ACE Music v1 Flash）**: `old-pgmrs-will/AceRadio` のヘッドレス生成ループをベースに、インスト曲・おまかせ歌詞（LLM自動作詞）・任意歌詞の3モードに対応
- **AI DJトーク（PolyStrata + Irodori-TTS v5）**: `Qwen4-35B-A3B-Enpitsu-JA-v2.1` がDJペルソナ・話し方・Irodoriタグ付き台本を生成。残り再生時間と実測RTFに応じて **フルモデル（voice_caption）** と **ターボモデル（MeanFlow + ref.wav）** を自動切替
- **現実情報の定期放送**: `curl`（気象庁JSON / RSS）・`RustXNG`・`Lightpanda` の3段構成で、全国の天気・新幹線/在来線遅延・高速道路渋滞/通行止め・総合/ゲーム/テック/AIニュースを自動取得
- **12GB VRAM 排他制御 & バッチ粒度調整**: `ComfyImaGen` の Strata ⇄ 外部GPUワーカー交互実行パターンを移植し、1バッチの曲数・アナウンス数で「PC負荷軽減」と「コマンド即応性」を自在に調整可能
- **プリベイク（作り置き）＆ゲームモード**: 指定分数分の番組を一括生成して保存し、PCゲーム中は **GPU使用率0%・VRAM 0MB** で完成済み番組を連続配信
- **3系統の操作インターフェース**: 矢印キー操作のCLI（Textual TUI / `--headless` 対応）、Discordスラッシュコマンド（＋長文歌詞用Modal）、MCPサーバー（`stdio` / `Streamable HTTP`）が共通の `RadioController` を操作

## ローカルで試す

Python 3.12+ と `uv` を使います。設定ファイルが未作成でもサンプルを読み込みます。
この段階の起動・テストにDiscordトークンやモデルのダウンロードは不要です。

```powershell
uv sync --locked --extra dev
uv run dlfm --check    # 設定とDJプリセットの読み込みだけ確認
uv run dlfm            # ローカル操作画面（Discord未接続）
uv run pytest
uv run ruff check src tests
```

`--headless` だけなら設定確認のみ。サービスを明示した場合は画面を出さずに動きます。
本番に使うトークン、`.env`、個人の音源や設定はコミットしないでください。

## 自動セットアップ・更新

```powershell
uv run dlfm --setup --headless  # PC の診断と推奨設定を JSON で表示
uv run dlfm --setup             # ↑↓ と Enter で選択、Esc で戻る
uv run dlfm --update            # 配布元にバージョンを問い合わせる
uv run dlfm --update --apply    # update_available の管理対象を更新
```

開局メニュー（`--launcher`）からも利用できます。設定保存だけなら通信は発生しません。
Discord 設定は省略でき、入力したトークンだけを設定ファイル隣の `.env` に保存します。
ニュース・天気・交通は放送画面の `c` から再設定できます。OFF 中も日時は台本に渡ります。

不足分の取得にはウィザードのダウンロードを選びます。YuE2 は選択時だけ対象になります。
設定ファイルと同じ階層の `engines/` と `models/` に新規配置し、`data/setup_manifest.json`
に導入記録を保存します。更新前のファイルも残るため、空き容量に注意してください。
既存資産のバージョンが不明な場合や配布元に接続できない場合は `unknown` と表示されます。
許可外の CDN への転送や対応する Windows ZIP のない配布は取得できません。
その場合は既存の展開先を設定に指定してください。

Irodori のソース取得には Git が必要です。Python 依存環境、CUDA DLL、PolyStrata の
terminal・venv・モデル用 pack は自動構築しません。導入後は `--check-engines` と
`--check-models` で参照先を確認してください。ACE と YuE2 の実測には
[am-server と yue-server](docs/AUDIO_ENGINE_FOLLOWUP.md) が必要です。
30 秒の比較生成に成功すると、選択した曲尺に換算した時間予算を保存します。

## この段階で確認できること

- ローカル操作画面：曲のリクエスト登録、DJ・バッチ設定・ゲームモードの切り替え。設定変更とキューは終了時に消えます。
- 生成の土台：音楽・読み上げ・台本生成のアダプターと、ジョブを同時にGPUへ投入しない制御。ゲームモードは新規生成を止めます。
- 配信：編成、作り置き、ローカル音源のミックス。DiscordとMCPは同じコントローラーを使い、明示起動時のみ有効になります。

Linux上のオフラインテストは、外部モデル・ニュース源・Discordをモックまたは未接続のまま実行します。
GPU使用量の「ゼロ」は、Discord Local FMが管理する生成プロセスが停止した状態を指す目標です。
OSや他アプリのGPU使用量までゼロにするものではありません。
Windows実機でのCLI互換性・モデルのアンロード・長時間運転は未検証です。

## PC内にあるモデルを使う

`config.example.toml` を同じ場所の `config.toml` にコピーし、下記のキーだけ必要に応じて有効にします。
相対パスは設定ファイルの場所が基準です。別ドライブの既存ファイルには絶対パスを指定します。
Windowsでパスを書くなら `'D:/AI Models/…'` のように書けます。

| 設定 | 新規の置き場所の例 | 指定するもの |
| --- | --- | --- |
| `gpu.acemusic_models_dir` | `models/ace` | ACE Music Flash用の一式があるモデルルート。サブフォルダ構造は元のまま |
| `llm.model_path` | `models/llm/model.gguf` | 対応するエンジンに渡すGGUF。分割版は先頭ファイルを指定し、残りは同じ場所に置く |
| `tts.full_checkpoint_path` | `models/tts/full.safetensors` | Irodoriのフル版チェックポイント |
| `tts.turbo_checkpoint_path` | `models/tts/turbo.safetensors` | Irodoriのターボ版チェックポイント |

`uv run dlfm --check-models` で、指定先の存在をロード・通信なしで確認できます。
指定したパスが見つからない場合は停止し、別のモデルへの切り替えはしません。
Radio側でモデルをコピーせず、`models/` はエンジンの置き場所とは別です。重みはGitに含めません。

すでにPolyStrata/llama-server等をローカルで起動している場合は、`llm.base_url` と
`llm.model` を指定します。この経路ではサーバー側の読み込み済みモデルを使用します。
`llm.model_path` は明示的に許可した管理ランチャーに渡します。
Irodoriのトークナイザーやコーデック等は別途、
既存のローカルキャッシュに揃っている必要があります。

## 明示的に実機で動かす

- `uv run dlfm --check-engines`: 実行せずパスを確認。
- `uv run dlfm --smoke`: 実モデルで短い曲とDJトークを作って混ぜる。Discordには接続しない。
- `dlfm --standalone`（または `uv run dlfm --standalone`）で PC スピーカーから直接再生。ランチャー（`--launcher`）の「スタンドアロン再生」からも起動できます。Discord トークン・サーバー ID は不要です。ffmpeg が必要です。
  - `m` で曲調変更、`f` でお気に入り保存、`w` で地名を指定して天気を予約、`n` でスキップ、`+/-` で音量調整、`q` で終了。
- `uv run dlfm --discord`: 設定した単一サーバーのDiscord Botと操作画面を起動。
  `p` で60／120／180分の番組を作り、`l` で保存済み番組を選ぶとゲームモードに切り替わる。
  VCへの接続は許可された管理者が `/radio join` で行う。
- `s` でAceRadio風スペクトラムの表示切替。VCに送る実際のミックスだけを表示し、
  マイク・追加の音声デコード・GPUは使わない。
- `uv run dlfm --discord --headless`: 操作画面・スペクトラムなしでDiscord Botを起動。
- `uv run dlfm --mcp --headless`: MCPを起動。HTTPはループバック＋トークン必須。stdioは同時起動不可。
- `uv run dlfm --discord --mcp`: HTTPを設定済みの場合に、Bot・MCP・TUIが同じ状態を共有。

各サービスの組み合わせと音声品質、12 GB機での実際の速度・VRAM解放は
[実機テスト手順](docs/WINDOWS_HANDOFF.md) に従って確認してください。
公開情報の取得は `intel.enabled = true` を設定した場合だけ動きます。
短いFMニュース枠では、全国の天気・主要交通・ニュースを各最大1件、計150字以内で読み上げます。
ニュースの既定は総合・テック・ゲーム・AI。ローカルLLMは候補を選び、本文は確認済みの資料から組み立てます。
情報が取れなかった項目は省き、LLMの準備が間に合わなければ定型の短い原稿に切り替わります。
RustXNGはローカルで起動したものを利用。Lightpandaは `lightpanda_enabled = true` と
信頼済み実行ファイルの絶対パスを指定した場合だけ、交通ページの取得に利用します。
[放送の耐久チェック](docs/PLAYOUT_SOAK.md) はDiscordに接続せずに仮想60分を検証します。

## クレジット・関連OSS

- [old-pgmrs-will/AceRadio](https://github.com/old-pgmrs-will/AceRadio) (MIT)
- [ACE-Music/ACE-Music-V1-Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash)
- [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS) (MIT)
- [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata) (MIT)
- [RustXNG](https://github.com/RustXNG/RustXNG) (AGPL-3.0-or-later)
- [Lightpanda](https://lightpanda.io/)

## ライセンス

MIT License — 詳細は [LICENSE](LICENSE) を参照してください。
※ 各AIモデルの重み・外部ツールの利用はそれぞれのライセンスに従います。
