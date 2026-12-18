# AGENTS.md — Discord Local FM

このリポジトリは Antigravity（**Neon** オーケストレーター / **Astra** 実装・Windows検証）および **Codex**（並列モジュール・テスト実装）による協調開発を前提としています。

## 必読ドキュメント
- 全体設計・モジュール仕様・Phase別完了条件（DoD）: `PLAN.md`

## ターゲット環境
- OS: Windows 11 x64
- CPU / RAM: Intel Core i7-13700K / 32 GB RAM
- GPU: NVIDIA GeForce RTX 4070 Ti（**12 GB VRAM**）
- Runtime: Python 3.12+ (`uv`)

## 絶対ルール（アーキテクチャ制約）
1. **単一コントローラー原則**: TUI (`tui/app.py`, `tui/setup_ui.py`)・Discord Bot (`bot/`)・スタンドアロンプレイヤー (`core/local_player.py`)・MCPサーバー (`mcp/server.py`) は必ず共通の `core/controller.py` (`RadioController`) を経由すること。ロジックをUI層へ二重実装しない。
2. **12GB VRAM 排他制御**: `PolyStrata / llama-server`・`acemusic`・`YuE2`・`Irodori-TTS` を同時常駐させない。すべてのGPUジョブは `core/gpu_arbiter.py` の単一ロック配下で直列実行し、完了後に確実にVRAMを解放する。
3. **ゲームモード時のGPU完全遮断**: `gamemode_enabled=True` の間はGPUジョブを一切起動せず、`ffmpeg` による完成済み音声再生のみ行う（VRAM 0MB）。
4. **適応型TTSフォールバック**: リアルタイムモードでは残り再生時間と実測RTFからフルモデル（`Irodori-TTS-v5-Small`）とターボモデル（`Irodori-TTS-v5-Small-MF` + `data/refs/ref_<dj_id>.wav`）を自動切替する。プリベイク時は100%フルモデルを使用する。
5. **共通データ契約**: モジュール間のデータ受け渡しは `src/discord_local_fm/core/models.py` の Pydantic モデルを正とする。

## テスト・Lint コマンド
```bash
uv run pytest
uv run ruff check src tests
```
