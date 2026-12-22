# 八咫丸のためのヘッドレス運用ガイド

リポジトリのルートで実行する。Python 3.11 以降、NumPy、SciPy、Pillow、GNU Make、C++17 と OpenMP を使う。動画の書き出しだけに libx264 を有効にした ffmpeg が必要。GPU や画面、ネットワーク接続は実行時には不要。

```sh
python -m pip install -r requirements.txt
python -m forge build
python -m forge --help
python -m forge render --help
make test
```

初回の描画でも自動ビルドする。標準の並列数は最大4スレッド。複数のジョブを走らせるときは `OMP_NUM_THREADS=2 python -m forge …` のようにジョブごとに割り当てる。大きなジョブを同じ出力先で同時実行しないこと。

## 最初の一巡

```sh
python -m forge render --config config/woman.json --yaw 37 --size 640x960 --out runs/look.png
python -m forge face_audit --out runs/portrait-test
python -m forge audit --out runs/body-test
python -m forge score --config config/woman.json --out runs/trial-01 --ss 3 --require 98
python tools/review.py runs/trial-01 --out runs/trial-01/review.webp --source .
```

`score` は全身と頭部を一度に再描画する。事前の `audit` や `face_audit` は省略可能。標準カメラは固定で、レシピの `camera` は採点に使わない。監査は `subject=woman`、`stage=paper`。判定方法は [測定仕様 v1](SCORING.md) を参照。

| コマンド | 主な用途 | 出力 |
|---|---|---|
| `build` | ネイティブ描画部のビルドとロード | `build/forge.so` |
| `render` | 自由視点の静止画 | `--out FILE.png` |
| `hero` | 番傘を持つ姿の静止画。既定は `config/hero.json` | `--out FILE.png` |
| `audit` | 全身の正面、左向きの側面、背面 | `--out DIR` に各面280×544の4パス、比較シート、JSON |
| `face_audit` | 正面、左向きの側面、後頭部の斜め後方 | `--out DIR` に各面444×444の4パス、比較シート、JSON |
| `score` | 上の両方と6面の平均 | `--out DIR` に `body/`、`face/`、`score.json` |
| `batch MANIFEST` | 差分を一括実行し、採点時には順位を付ける | `--out DIR` に各候補のレシピ、成果物、一覧 `index.json` |
| `export` | 形状と標準マテリアルを書き出す | `--out DIR` に OBJ、glTF または両方 |
| `verify PATH …` | 本ツールの出力を読み戻す。各形式1点まで | 検証結果のJSON |
| `turntable` | 始点を重複させずに360度回る | `--out FILE.mp4`、任意で代表フレームのシート |

成功時と閾値未達時は標準出力にJSONを1件書く。進捗とエラーは標準エラー出力。ヘルプと引数の構文エラーは argparse のテキスト。

| 終了コード | 処理 |
|---|---|
| 0 | 成功。成果物を読み、監査時は目視確認も行う |
| 2 | 設定、入力、ビルド、I/Oなどのエラーを修正して再試行 |
| 3 | 監査完了、`--require` の未丸め値が未達。スコアとシートは保存済み |

## レシピ

`--config FILE.json` を省略すると女性の標準体。オブジェクトの重複キー、未知のフィールドや素材名、範囲外の値はエラーにする。基本例は [標準体](../config/woman.json)、[藍染め](../config/indigo.json)、[番傘](../config/wagasa.json)、[傘を持つ女性](../config/hero.json)。

```json
{
  "version": 1,
  "subject": "woman",
  "stage": "floor",
  "pose": {"nod": 7, "turn": 27, "twist": -8, "blink": 0.2, "gaze": [-0.3, 0.2]},
  "shape": {"width": 0.98, "stature": 1.01, "head": 1.02, "pins": true},
  "camera": {"width": 800, "height": 1200, "yaw": 12, "pitch": -3},
  "light": [-0.09, -0.46, 0.91],
  "ink": 1.0,
  "palette": {
    "haori": {"base": [58, 42, 39], "dye": [123, 87, 73], "pattern": "asanoha", "repeat": 28}
  }
}
```

- `version` は整数の1。女性本体は `woman`、番傘を持つ場合は `hero`、番傘単独は `wagasa`。後者には人物の姿勢や舞台を適用しない。コマンド `hero` は専用レシピに設定ファイルを重ね、被写体を `hero` に固定する。
- 舞台は和紙色の `paper`、床の墨を足す `floor`、さらに日輪と衝立を置く `sun`。衝立は固定され、裏へ回ると被写体を遮る。
- 女性の `pose` は度。顔を上げる `nod` は −12〜32、首を回す `turn` は ±85、両足を残して体をひねる `twist` は ±40。正の回転で画面右を向く。`blink` は0で開眼、1で閉眼。`gaze` は顔に対する左右と上下の2成分で各 ±1、正が右と下。極端な組合せでは髪と襟の接触を確認する。
- `shape.width` は幅・奥行きの倍率 0.85〜1.2、`stature` は足元基準の高さ倍率 0.88〜1.15、`head` は頭全体の倍率 0.92〜1.1。`pins` は左右の玉簪を付ける真偽値。
- `light` は物体から光源に向かうベクトル。各 ±10。垂直方向だけの設定は不可。`ink` は境界の筆幅倍率 0〜3。0でも睫毛、眉、織り柄などの立体筆や素材は残る。
- `palette` のキーは [材料表](../forge/materials.py)。各素材で `base`、`shade` は sRGB 3成分、各0〜255。`line` は線の強さ0〜1.2。布地はさらに `dye`、`repeat`（周期3〜250単位）、`pattern`（無地 `plain`、青海波 `seigaiha`、麻の葉 `asanoha`）を受け取る。前立て `lapel` は羽織 `haori` とは別に設定できる。

## カメラと画質

正投影。原点は頭の少し上、+X が正面画像の右、+Y が下、+Z が鼻先方向。シーン1単位は書き出し時に3.2 mm。静止画は既定で800×1200。CLI が設定ファイルの同じ項目に優先する。

| JSON | CLI | 意味 |
|---|---|---|
| `width`, `height` | `--size 800x1200` | 各1〜16384。動画は偶数 |
| `yaw`, `pitch`, `roll` | `--yaw 90 --pitch -3 --roll 0` | 度。正面0、左向き横顔90、背面180。正の pitch で見上げる |
| `center` | `--center 0 65 -8` | カメラの注視点 XYZ |
| `scale` | `--scale 6` | 1単位あたりの画素数、0.01〜200。省略で被写体に合わせる |
| `shift` | JSONのみ | 画面上の微調整 [右, 下]、単位は画素 |

`--ss N` は1辺のサンプル数1〜8。既定は動画2、他3。1回の描画は幅×高さ×N²が6千万以下。`--shadow N` は2枚の正方形の影地図の一辺、既定1536、上限8192。動画の試作では画面を小さくして `--ss 1 --shadow 768`、採点では必ず SS3 を使う。

```sh
python -m forge render --config config/indigo.json --pass all --out runs/indigo
python -m forge render --config config/wagasa.json --out runs/wagasa.png
python -m forge render --center 0 63 -6 --scale 7 --size 960x960 --yaw -21 --out runs/head.png
python -m forge hero --size 1600x2400 --ss 3 --shadow 3072 --out runs/hero.png
```

自由視点は `--pass Beauty`、`InkLineOnly`、`Normal`、`Mask`（被覆率）から選ぶ。`all` の出力先だけはディレクトリ。監査の4枚目 `SilhouetteDiff` は対応する参照画がある固定カメラで出る。赤は生成側の余分な面積、青は不足、灰色は採点外。

## 候補を作って絞り込む

```sh
python -m forge batch config/variants.json --ss 2 --out runs/colors --sheet runs/colors.png
python -m forge batch config/portraits.json --out runs/poses --sheet runs/poses.png --columns 3
python -m forge batch config/competition.json --ss 3 --out runs/comparison
```

マニフェストの `base` はレシピ本体か、そのマニフェストからの相対パス。`variants` は英数字・下線・ハイフンの候補名から設定差分への対応。オブジェクトは再帰的に上書きし、配列は全体を置換する。`task` は `render`、`audit`、`face_audit`、`score`。描画バッチの `--sheet` は同じ寸法の各画像を原寸のまま配置する。採点バッチの `results` は主指標の降順、同点なら厳格値の降順。上位から目視確認する。

以下で首位のレシピを新しいジョブとして監査できる。

```python
import json
from pathlib import Path
import subprocess
import sys

base = Path("runs/comparison")
winner = json.loads((base / "index.json").read_text())["results"][0]
recipe = base / winner["id"] / "recipe.json"
job = subprocess.run(
    [sys.executable, "-m", "forge", "score", "--config", str(recipe),
     "--out", "runs/winner", "--require", "98", "--ss", "3"],
    text=True, stdout=subprocess.PIPE,
)
if job.returncode not in (0, 3):
    job.check_returncode()
report = json.loads(job.stdout)
print(report["passed"], report["score"], report["strict"])
```

1. まず標準体で `make audit` を通し、基準値と実行環境を残す。候補を区別できる名前で出力する。
2. 各回に `score` を実行する。全身と頭部の比較シート、各Beautyの目・手・裾、斜め方向での貫通を目視する。厳格値と各方向の後退も確認する。
3. `python tools/review.py runs/winner --out runs/winner.webp --source .` は4パス×6面の存在、画像の寸法とCRC、指標の平均を検査し、縮小シートとソースの識別値を含むJSONを保存する。コードと設定を変える前に実行する。元の `recipe.json` も保管する。
4. [監査ログ](../AUDIT_LOG.md) に変更点、実測値、目視で分かった差、次に直す部位を記す。色の調整だけで解消できない差には形状、光源、墨線処理を変更する。採点の許容幅を変えたり、カメラごとに物体を置き換えたりしない。

## 動画、モデル、検証

```sh
python -m forge turntable --config config/woman.json --duo --size 1920x1080 --seconds 8 --fps 30 --ss 2 --shadow 2048 --sheet runs/orbit.png --out runs/turntable.mp4
python -m forge export --config config/woman.json --format both --name woman --out runs/model --check
python -m forge verify runs/model/woman.obj runs/model/woman.gltf runs/turntable.mp4
```

- 動画は H.264、YUV420p、音声なし。フレーム数は秒数×fpsを最寄りの整数に丸め、4〜36000枚。fpsは1〜120、秒数は0.1〜600。角度は開始角＋360°×フレーム番号÷総枚数。最終フレームと冒頭が連続する。`--sheet` はエンコードに渡した代表フレーム。進捗は標準エラー出力に流れる。
- ターンテーブルの舞台は床の墨だけ。通常は1080×1440、`--duo` は全身と顔の2台構成で1920×1080。後者は幅が高さの1.4倍以上の人物用。全身カメラに `--center` 等を適用し、顔は人物寸法から独立に設定する。
- `export` の形式は `obj`、`gltf`、`both`。1ポーズの静的三角形メッシュを書き出す。舞台込みのレシピでは舞台も書き出す。OBJ と MTL、glTF と BIN、布地の PNG は同じディレクトリに保つ。OBJ では両面表示が必要な薄い布や顔料がある。
- `verify` は本ツールの簡易検証器。面積、法線、頂点と面の個数、境界、参照先、バッファ長、OBJとglTFの座標・三角形列の一致、MP4の時刻表・サンプルサイズ・寸法・長さを検査する。MP4の全画素の復号は行わない。書き出した静的素材に本ツールの墨線、落ち影、髪の異方性などのレンダラー固有の効果は含まれない。

## Milestone A をまとめて作り直す

`make milestone-a` は SS3 で6面を再採点し、98点以上ならモデル、番傘の絵、表情シート、回転動画を順に作って照合する。出力先は `runs/milestone-a/`。変更する場合は `make milestone-a A_OUT=runs/new-take` を使う。過去の監査記録と制作推移は変更しない。

## 汎用シーン・アニメーション・LOD・ビューア（Phase 1〜7）

| コマンド | 主な用途 | 出力 |
|---|---|---|
| `qa --config FILE [--silhouette]` | 参照画像なしの幾何・非多様体・浮遊パーツ・シルエット監査 | 監査JSON（任意で `--out qa.json`） |
| `animate --config FILE --out FILE.mp4` | 宣言的 `animation` クリップ（IK・バネ物理含む）の動画／シート書き出し | MP4（任意で `--sheet PNG`） |
| `lod --config FILE --ratio 0.5 --out DIR` | QEMエッジ崩壊によるメッシュ削減と OBJ / glTF 2.0 書き出し | 削減済みモデル＋統計JSON |
| `viewer --config FILE --out FILE.html` | 完全オフライン動作のインタラクティブ HTML5/WebGL ビューア生成 | 単一HTML（QA HUD・ワイヤー・法線・骨格・再生バー付き） |

- `render` / `turntable` / `animate` では `--fov`、`--distance`、`--near` で透視投影カメラを指定可能。
- `export --format gltf --check` は静的メッシュに加え、スキン（`skins`）、モーフターゲット、アニメーション（`animations`）を含めて書き出し・検証する。
