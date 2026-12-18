# DLFM 音楽・読み上げ改善メモ（2026-12-18）

調査時の基準: `main` の `dfbfbbc`。これは Antigravity / Codex 向けの構成・実機検証メモ。既存の初回セットアップとスモーク手順は [WINDOWS_HANDOFF.md](WINDOWS_HANDOFF.md) を参照。

> 作業を頼まれたら最新の main とローカル差分を先に確認。ComfyUIは追加せず、既存のYuE2 Studioのエンジンとモデルを元の場所から使う方針で、下記の短い比較を試す。既存設定・モデル・通常放送を維持し、自動ダウンロードやDiscord VCへの送信はしない。

### 先にStudioの既存インストールを確認

YuE2 Studioに [Serveurperso · acemusic.cpp のFlashプロファイル](https://github.com/timoncool/YuE2-Studio/blob/main/guides/en/models-and-runtimes.md#ace-music-v1-flash) も入れてあるなら、YuE2側だけでなくACE側の `am-server.exe` とLM・DiT・decoder用GGUFも、そのまま参照できる候補。HOT-Stepやaudio.cppのFlashプロファイルはこの経路とは別。Studioが[配布したネイティブ版](https://github.com/timoncool/YuE2-Studio/releases/tag/music-runtime-8f5717dc)の[ソース](https://github.com/ServeurpersoCom/acemusic.cpp/blob/8f5717dcf6bf5ed5412c89505e5933802a1e57da/tools/am-server.cpp#L634-L643)では、生成した音楽コードを再生成用JSONに含めている。

現行DLFMの `acemusic_models_dir` は、同じディレクトリに各役割のGGUFが1つずつある構成。別々の場所にある、または同じ役割の量子化版が複数ある場合は、重みをコピー・移動せず、不足しているのが設定だけかを切り分ける。必要なら役割ごとのパス指定を追加する。最初の比較はYuE2の基本構成で行い、Studioで普段聴いている音と差がある場合は、使用モデル・VAEに加えてLoRAやdecoder companionの有無も確認する。

## 実機で試す入口

1. `config.example.toml` を見ながら既存の `config.toml` に、ネイティブ `am-server` の設定と
   `gpu.yue2_enabled = true`、`yue2_bin`、`yue2_model_path`、`yue2_vae_path` を設定する。
   Windowsでは使っているCUDAプロファイルに合わせて `yue2_device = "CUDA0"` を指定できる。
2. 通常放送、Studioでの生成、ほかのGPUジョブを止めて `uv run dlfm --compare-music`。
   `data/cache/music-ab-…/cache/comparison` に同じ曲の `ace.mp3` と `yue2.mp3`、
   起動・終了を含む各処理の時間 `timings.json` が出る。YuE2に失敗したときはACEの音源だけを残し、
   コマンドは成功扱いにしない。モデルやDJ設定の変更、外部への送信はない。
3. 曲に差があれば `gpu.yue2_prebake = true` で作り置きから試す。
   放送で使いたいときだけ `gpu.yue2_live = true`。別々に切り替えられ、どちらも既定はオフ。
   ライブでは現在の再生に推定余裕がある場合だけ完成トラックを先読みする。ストリーミング合成ではない。
   `yue2_live_reserve_sec`（既定25秒）を残すようにし、期限・失敗・起動直後など余裕が分からない場合はACE版を使う。
   比較はYuE2単体でなく、ACEから含めた総時間と音を基準にする。
4. DJトークの比較は [TTS_COMPARE.md](TTS_COMPARE.md) のローカルコマンドへ。通常の読み上げは現行のまま。

## 1. ACE Flashで作曲し、YuE2 Studioの同梱エンジンで音にする

**方針:** Studio本体の画面やMCPを経由せず、同梱の `yue-server.exe` をDLFMがローカルで起動する。モデル本体とVAEはStudioに導入済みのGGUFをパスで参照する。コピーも新しいComfyUIも不要。

- DLFMの [music_worker.py](../src/discord_local_fm/core/music_worker.py) には、`am-server` を起動して完成MP3を取る経路がある。[上流のAPI](https://github.com/ServeurpersoCom/acemusic.cpp#server-options)では、ジョブ完了後の `GET /job?id=…&result=1` が再生成用JSONと潜在データを返す。JSONの `music_tokens` を抽出する。音楽コードは元の生成結果を使い、MP3を再解析しない。
- [Studioの配布構成](https://github.com/timoncool/YuE2-Studio/blob/main/guides/en/models-and-runtimes.md#the-engine-and-the-dlls-it-needs)では、Windowsの `resources\yue2-cpp\` に `yue-server.exe` とDLLがある。実機では導入先、Studioで使っているGGUFとVAE、CUDA用DLLを確認し、設定で既存パスを指定する。Studioフォルダの書き換えやモデルの移動はしない。
- [yue2.cppのAPI](https://github.com/ServeurpersoCom/yue2.cpp/blob/master/docs/ARCHITECTURE.md#endpoints)の `POST /synth` に、`semantic_tokens` としてACEのコード列を、必要な `style` / `lyrics` とともに渡す。YuE2側では音楽コードの作り直しを飛ばせる。コードの受け渡し自体は[ComfyUI公式の実装](https://github.com/Comfy-Org/ComfyUI/pull/18535)でも確認できるが、DLFMの依存にはしない。
- 既定は通常ACEのまま。まずは**作り置きのオプション**。ACE完了後にそのプロセスを終了し、同じGPU制御の下でYuE2を起動・終了する。Studio側で別の生成を走らせながら試さない。まずは30秒のインストを同じコードから両方で出し、音量をそろえて比較。生成時間、ピークVRAM、プロセス終了後のVRAMも記録する。YuE2が失敗しても、取れているACE音源で続けられる設計にする。
- 注意: 少なくとも最初の経路はACEがコードだけでなく音声も生成する。A/Bには好都合だが、高音質モードの所要時間には両方の処理が入る。コードが取れない版ならACE版を維持し、対応版や生成時点でのコード出力を調べる。

発端: [まぷてさんのX投稿](https://x.com/mapte_fireball/status/2133496752712061144?a=myCAAN8Gvs26wMWrSVo&s=19)。

## 2. DJ読み上げ：現行のMFとPDD4を比較する

- すでに [DJ設定](../config/djs.example.toml) と [TTS実装](../src/discord_local_fm/core/tts_engine.py) で、声質、通常トーク／ニュースの話し方、台本、参照WAVを分けている。[現在のサンプル設定](../config.example.toml)はフルがv5-Small、ターボがv5-Small-MF。この分離は作り直さない。
- [DeNAのv5-Small PDD4](https://engineering.dena.com/blog/2026/12/irodori-tts-pdd-distillation/) をターボの比較候補にする。現行 `infer.py` に重みだけ差し替える前提にはせず、[PDD4対応を明記したspeech.cpp](https://github.com/nyosegawa/speech.cpp/blob/main/docs/models/irodori-tts.md)などで、現行エンジンを残したまま選べる経路を検討。同じ参照WAV（必要なら比較エンジン用の参照形式に変換）、台本、話し方で、曲紹介・ニュース・固有名詞の例を試す。声の一貫性、読み間違い、自然な間、初回ロード込みの待ち時間を比べる。
- [noteの実験記録](https://note.com/sutoh_robot/n/nb083a377bc5f?sub_rt=share_pb)の要点は「タグの位置と参照音声で演技が変わる」。一方、日本語の演技タグが本文として読まれた例もある。普段のDJトークは既存のStyle captionを基本とし、必要なら[Irodori v5公式のタグ](https://github.com/Aratako/Irodori-TTS)を短い台詞でタグなしと比較する。記事の日本語タグを一律挿入したりLoRAを追加したりしない。

## 作業後に残すもの

使ったエンジンの版、モデルのファイル名／量子化、テスト入力、生成音源、待ち時間とVRAM、聴き比べの結果。ローカルの絶対パス・トークン・モデル本体はGitに入れない。どちらの経路も既定に切り替えるのは比較してから。
