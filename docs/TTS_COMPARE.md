# DJ読み上げの聞き比べ: Irodori v5 MF / PDD4

普段のDLFM設定・放送は変更しない。両方を同じ speech.cpp 実行ファイルで順番に生成し、
同じUTF-8台本、話し方、参照WAV、seed、デバイスで比較する。
比較側のMFは **speech.cppのGGUF版** であり、普段のPython版MFの速度を示すものではない。
モデル差を見やすくするには、両方とも同じ量子化（例: Q8_0）、既定デコーダーで始める。

Windows PowerShellの例（既にある実ファイルにパスを置換し、出力先は新規フォルダにする）:

```powershell
uv run --offline --no-sync python -m discord_local_fm.tts_compare `
  --speech-bin 'D:/Engines/speech/speech.exe' `
  --mf-gguf 'D:/Models/Irodori-TTS-1.3B-MF-v5-Q8_0.gguf' `
  --pdd4-gguf 'D:/Models/Irodori-TTS-1.3B-PDD-4step-v5-Q8_0.gguf' `
  --reference-wav 'data/refs/ref_default.wav' `
  --text-file 'dj-test.txt' --style '落ち着いて明瞭に' `
  --output-dir 'data/cache/tts-ab-01'
```

- 事前に通常のDLFMセットアップを済ませ、PDD4対応のspeech.cppと既存GGUFを明示する。
  モデル名での自動取得は使わない。同じ参照WAVを両エンジン呼び出しに直接渡せる。
  参照には自分の声など、利用する権利のある音源を使う。
- 普段の放送・ゲーム・別のGPU生成を止めてから実行する。コマンド単体で動くため、
  別プロセスで動作中のDLFMとはGPUロックを共有しない。
- `mf.wav` と `pdd4.wav` を同じ音量で聞き、固有名詞、間、声の一貫性を比べる。
  `comparison.json` はモデルのファイル名と音声尺・生成時間・RTFを記録する。
  時間には新規プロセスの起動、モデル読み込み、参照音声の処理も含む。
- PDD4の音が良ければ、別の出力先で `--pdd4-decoder w768-48k` も比較する。
  GPUメモリを測る場合は実機の `nvidia-smi` などで別途記録する。

仕様: [speech.cppのCLI](https://github.com/nyosegawa/speech.cpp/blob/main/docs/cli.md) /
[Irodori-TTSの参照音声とデコーダー](https://github.com/nyosegawa/speech.cpp/blob/main/docs/models/irodori-tts.md)
