# audio-spectrum-cli

WAVファイルを読み込み、時間波形とFFT周波数スペクトルまたはSTFTスペクトログラムを1枚のPNGに描画するPython CLIです。モノラル・マルチチャンネルのPCM/float WAVに対応し、マルチチャンネル音声は解析前にモノラルへミックスします。

## セットアップ

Python 3.11以降を用意し、依存ライブラリをインストールします。

```bash
python -m pip install -r requirements.txt
```

## テスト音源の生成

440 Hzと1000 Hzのサイン波に微弱なホワイトノイズを加えた、48 kHz・16-bit・2秒のWAVを生成します。乱数シードを固定しているため、生成結果を再現できます。

```bash
python generate_test_wav.py
```

出力先を変える場合:

```bash
python generate_test_wav.py --output sample.wav
```

対数スイープ（20 Hzから20 kHzへ2秒で上昇するチャープ）を作る場合:

```bash
python generate_test_wav.py --type chirp --output chirp.wav
```

## 解析

従来の静止スペクトルは、`--mode spectrum`（既定値）で出力します。

```bash
python analyze.py sample.wav --mode spectrum --output result.png --n-fft 2048
```

時間とともに変化する周波数成分を調べるには、スペクトログラムを使います。

```bash
python analyze.py chirp.wav --mode spectrogram --output spec.png --n-fft 1024
```

- どちらのモードも上段は時間 [s] と振幅 [-1, 1] です。
- `spectrum` の下段は20 Hz〜20 kHzの対数周波数軸と振幅 [dBFS] です。FFT前にHann窓を適用し、50%オーバーラップのフレームの振幅スペクトルを平均します。
- `--n-fft` は窓長とFFTサイズです。大きくすると周波数分解能が上がり、時間方向の平均回数は少なくなります。
- `--mode spectrogram` では上段に時間波形、下段にSTFTスペクトログラムを描画します。周波数軸は既定で対数、`--frequency-scale linear` で線形に変更できます。
- `--db-range 80` はスペクトログラムのカラーマップをピークから80 dB下までに固定します。
- 入力ファイルが見つからない場合や、不正なWAVの場合はエラー内容を表示して終了します。

## IIRフィルタ設計

ButterworthフィルタをSOS（2次セクション）形式で設計し、振幅・位相のボード線図を出力します。カットオフ周波数はナイキスト周波数未満で指定してください。

```bash
python filter_cli.py --type lowpass --cutoff 1000 --order 4 --fs 48000 --plot lowpass.png
python filter_cli.py --type bandpass --cutoff 300 3000 --order 4
```

`--type` は `lowpass`、`highpass`、`bandpass` を指定できます。バターワースは既定で4次、サンプルレートは48 kHzです。`--design biquad --order 2` を選ぶと2次biquadを使い、`--q` でQ値を指定できます。Qを省略したLPF/HPFはButterworth相当（Q=1/√2）になり、BPFは指定した帯域幅からQを求めます。プロットは20 Hz〜20 kHz（ナイキスト周波数まで）で、上段がゲイン[dB]、下段がunwrap済み位相[deg]です。

WAVをフィルタリングする場合は、`--input` と `--out-wav` を両方指定します。WAVのサンプルレートは `--fs` と一致させてください。マルチチャンネルはチャンネルを保ったままSOSフィルタを適用し、ピークが1を超える場合はクリッピングを避けるために全体を減衰して書き出します。

```bash
python filter_cli.py --type lowpass --cutoff 1000 --order 4 \
  --input sample.wav --out-wav filtered.wav --plot response.png
```

テストは `python -m pytest` で実行できます。

## 出力例

下図は同梱の `sample.wav` を `--n-fft 2048` で解析した画像です。

![440 Hzと1000 Hzのピークを含む時間波形と周波数スペクトル](docs/result.png)

対数チャープをスペクトログラムで表示すると、20 Hzから20 kHzへ上昇する軌跡を確認できます。

![20 Hzから20 kHzへ上昇するチャープの時間波形とスペクトログラム](docs/chirp-spectrogram.png)

