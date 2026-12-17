# Discord Local FM (`dlfm`)

ローカルAI（音楽生成・LLM・日本語TTS）とリアルタイム情報取得を組み合わせた、24時間自律稼働型の Discord FMラジオ局システム。

> 現在開発初期フェーズです。詳細な設計・Phase別ロードマップは [PLAN.md](PLAN.md) を参照してください。

## 主な特徴

- **無限音楽生成（ACE Music v1 Flash）**: `old-pgmrs-will/AceRadio` のヘッドレス生成ループをベースに、インスト曲・おまかせ歌詞（LLM自動作詞）・任意歌詞の3モードに対応
- **AI DJトーク（PolyStrata + Irodori-TTS v5）**: `Qwen4-35B-A3B-Enpitsu-JA-v2.1` がDJペルソナ・話し方・Irodoriタグ付き台本を生成。残り再生時間と実測RTFに応じて **フルモデル（voice_caption）** と **ターボモデル（MeanFlow + ref.wav）** を自動切替
- **現実情報の定期放送**: `curl`（気象庁JSON / RSS）・`RustXNG`・`Lightpanda` の3段構成で、全国の天気・新幹線/在来線遅延・高速道路渋滞/通行止め・総合/ゲーム/テック/AIニュースを自動取得
- **12GB VRAM 排他制御 & バッチ粒度調整**: `ComfyImaGen` の Strata ⇄ 外部GPUワーカー交互実行パターンを移植し、1バッチの曲数・アナウンス数で「PC負荷軽減」と「コマンド即応性」を自在に調整可能
- **プリベイク（作り置き）＆ゲームモード**: 指定分数分の番組を一括生成して保存し、PCゲーム中は **GPU使用率0%・VRAM 0MB** で完成済み番組を連続配信
- **3系統の操作インターフェース**: 矢印キー操作のCLI（Textual TUI / `--headless` 対応）、Discordスラッシュコマンド（＋長文歌詞用Modal）、MCPサーバー（`stdio` / `Streamable HTTP`）が共通の `RadioController` を操作

## クイックスタート（準備）

1. 設定テンプレートをコピーして編集:
   ```powershell
   copy .env.example .env
   copy config.example.toml config.toml
   copy config\djs.example.toml config\djs.toml
   ```
2. 依存パッケージを同期（Python 3.12+ / `uv`）:
   ```powershell
   uv sync
   ```
3. 起動（実装完了後）:
   ```powershell
   uv run dlfm
   # ヘッドレス起動の場合
   uv run dlfm --headless
   ```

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
