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

## ルームインパルス応答と畳み込み

実測データを使わずに、初期反射音とRT60に沿って指数減衰するノイズテイルを含むテスト用RIRを生成できます。ノイズは白色（既定）またはピンク色を選べ、seedを指定すると再現できます。

```bash
python generate_ir.py --output room_ir.wav --sample-rate 48000 --rt60 0.8 --duration 1.2
python generate_ir.py --noise pink --seed 12 --output room_ir_pink.wav
```

ドライ音源をRIRと畳み込むには、直接畳み込みまたはFFT畳み込みを選択します。両入力のサンプルレートが一致しない場合はエラーにして停止します。ステレオ音源では各チャンネルに同じモノラルIRを適用し、出力ピークを既定の-1 dBFSに正規化します。

```bash
python convolve_cli.py --input sample.wav --ir room_ir.wav --output reverberant.wav --method fft
python convolve_cli.py --input sample.wav --ir room_ir.wav --output reverberant.wav \
  --method direct --benchmark
```

`--benchmark` は両方式の計算時間と、正規化前の結果間の最大絶対誤差を表示します。目標ピークは `--target-peak-dbfs -3` のように変更できます（0 dBFS以下）。

## ESSによるスピーカー測定

20 Hz〜20 kHzの対数スイープと対応する逆フィルタを生成し、スイープ再生音を録音してIRを抽出します。スイープ生成時の周波数範囲・フェード設定は測定時も同じにしてください。

```bash
python generate_sweep.py --sweep sweep.wav --inverse inverse.wav
python measure_ir.py --recorded recorded.wav --inverse inverse.wav \
  --out-ir ir.wav --out-plot measurement.png
```

実機がない場合は `--simulate` で100 Hz HPF、5 kHz LPF、微弱なノイズを含む録音を生成して処理できます。

```bash
python measure_ir.py --simulate --out-ir simulated-ir.wav --out-plot measurement.png
```

ピーク位置の自動検出、抽出IRの時間波形、FFT周波数特性を含む画像を出力します。理論背景と対数スイープを使う理由は[ESS測定の記事](articles/ess-speaker-measurement.md)を参照してください。

テストと静的チェックは次のコマンドで実行できます。GitHub Actionsでも同じチェックがpushとpull requestごとに実行されます。

```bash
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

## 出力例

下図は同梱の `sample.wav` を `--n-fft 2048` で解析した画像です。

![440 Hzと1000 Hzのピークを含む時間波形と周波数スペクトル](docs/result.png)

対数チャープをスペクトログラムで表示すると、20 Hzから20 kHzへ上昇する軌跡を確認できます。

![20 Hzから20 kHzへ上昇するチャープの時間波形とスペクトログラム](docs/chirp-spectrogram.png)

