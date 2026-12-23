# asset-forge

江戸の人物、和装、小道具を立体で組み、墨線と段階的な陰影で描くヘッドレスツール。Python でパラメトリック曲面を作り、自作の C++17 CPU ラスタライザーで描画する。Blender、外部レンダラー、画像生成モデルは使わない。参照画を読むのは比較監査だけ。動画のエンコードに ffmpeg を使う。

[八咫丸向けCLI](docs/CLI.md) · [顔・髪・衿の再現と hm08 実測](docs/ANIME_FACE_MODELING.md) · [設計と拡張](docs/ARCHITECTURE.md) · [制作監査ログ](AUDIT_LOG.md) · [採点方法](docs/SCORING.md)

## すぐに試す

Linux、Python 3.11以降、GNU Make、C++17・OpenMP 対応の g++ が必要。動画には libx264 対応の ffmpeg も用意する。

```sh
python -m pip install -r requirements.txt
python -m forge build
python -m forge render --config config/woman.json --yaw 32 --out runs/woman.png
python -m forge hero --out runs/hero.png
python -m forge score --config config/woman.json --out runs/audit --ss 3 --require 98
make test
```

初回描画でも自動ビルドする。画像、動画、モデルの出力場所は `--out` で選ぶ。コマンドの標準出力はJSON。ログや動画の進捗は標準エラー出力。既定レシピから配色・体格・表情・画角を変え、複数候補を比較できる。

```sh
python -m forge batch config/portraits.json --out runs/poses --sheet runs/poses.png
python -m forge batch config/competition.json --out runs/comparison
python -m forge export --out runs/model --name woman --format both --check
python -m forge turntable --duo --size 1920x1080 --fps 30 --seconds 8 --out runs/orbit.mp4
```

## Milestone A　黒羽織と閉じた番傘

<a href="artifacts/milestone-a/hero.png"><img src="artifacts/milestone-a/hero.png" width="310" alt="赤い日輪を背に、閉じた番傘を持つ女性"></a>
<a href="artifacts/milestone-a/expressions.png"><img src="artifacts/milestone-a/expressions.png" width="500" alt="同一の三次元モデルによる六つの表情と視点"></a>

**6面の総合は98.254 / 100**。第30回に初めて98点を超え、第62回の再ビルドで下表の値を確認した。独自の[測定仕様 v1](docs/SCORING.md) は輪郭や色、墨線の描画位置に許容幅を設ける。98%の画素一致を表す値ではない。全身と顔を同じ重みで評価する。顔の側面の顎下、髪飾りの重なり、帯・袂の境界には差が残る。

| 比較 | 正面 | 側面 | 背面・斜め後方 | 平均 | 厳格値 |
|---|---:|---:|---:|---:|---:|
| [全身 280×544](artifacts/milestone-a/audit/body/sheet.png) | 99.513 | 98.432 | 99.340 | 99.095 | 84.467 |
| [頭部 444×444](artifacts/milestone-a/audit/face/sheet.png) | 98.187 | 97.000 | 97.050 | 97.412 | 77.948 |
| [総合の実測JSON](artifacts/milestone-a/audit/score.json) | | | | **98.254** | **81.208** |

- [360°ターンテーブル](artifacts/milestone-a/turntable.mp4) と [8方向一覧](artifacts/milestone-a/orbit.png)
- [番傘のヒーローショット](artifacts/milestone-a/hero.png) と [表情一覧](artifacts/milestone-a/expressions.png)
- [モデル一式](artifacts/milestone-a/model/) は [OBJ](artifacts/milestone-a/model/woman.obj) と [glTF 2.0](artifacts/milestone-a/model/woman.gltf) に MTL、BIN、4種の布のPNGが付く。利用時は同じフォルダーに保つ。
- [改善の推移](artifacts/milestone-a/progress.png) と [各回のスコア・比較・ソース](docs/history/)

## 作業領域

| 場所 | 役割 |
|---|---|
| [config/](config/) | CLI用のレシピとバッチ |
| [forge/](forge/) | 形状、衣装、表情、カメラ、検証、動画と標準形式 |
| [native/](native/) | 影、筆圧、和柄、髪艶、比較指標のC++実装 |
| [tests/](tests/) | 回帰テストと出力検証 |
| [artifacts/](artifacts/) | レビュー用の本番成果物 |
| `runs/`、`build/` | Git 対象外の作業出力とビルド結果 |
| [ref/](ref/)、[ref/crops/](ref/crops/) | 提供された見本・比較用クロップ |

制作条件は [AGENTS.md](AGENTS.md)、[企画書](docs/PROJECT_BRIEF.md)、[実測メモ](docs/REFERENCE_MEASUREMENTS.md) にある。

## 汎用3Dモデリング・アニメーション・NPR機能（Phase 1〜7）

Milestone A との完全後方互換（6面 **98.254 / 100**）を維持したまま、AIエージェント駆動の汎用3Dエンジンへ拡張済み。

- **宣言的シーンDSL & 透視投影・インポート（Phase 1）**: `subject: "scene"` による階層ノード、透視カメラ（`fov`/`distance`/`near`）、OBJ / glTF 2.0 / GLB インポート。
- **CAD演算・SDF・リギング（Phase 2）**: `extrude` / `lathe` / `subdivide` / `mirror` / `array`、SDFメッシング、LBS / DQS スキニング、モーフターゲット、スキン付き glTF 2.0 書き出し。
- **データ駆動マテリアル・霧・参照なしQA（Phase 3）**: 画像テクスチャ、自己発光 `emissive`、距離フォグ、`qa --silhouette` による非多様体・浮遊パーツ・シルエット自動監査。
- **アニメーション・2ボーンIK・揺れもの物理（Phase 4）**: `STEP`/`LINEAR`/`CUBIC`・クォータニオンSLERP、2ボーンIK、バネ減衰チェーン、glTF 2.0 `animations` 書き出し・検証、`animate` CLI。
- **局所光源・半透明・水面反射・ポストプロセス（Phase 5）**: 最大32灯の点光源／スポットライト、マテリアル別 `alpha` 半透明、平面水面反射＋波紋、CPU決定論的ブルーム／墨滲み／和紙グレイン／ビネット。
- **自動UV・QEM LOD・Dual Contouring（Phase 6）**: ボックス投影／スマートアイランドUV展開、`lod` CLI／モディファイア（Garland–Heckbert QEM）、シャープエッジ保持 Dual Contouring SDF、クリース対応 Loop Subdivision。
- **手続きアセットライブラリ・オフラインビューア（Phase 7）**: `forge/library/`（`arch_building`, `tiled_roof`, `shoji_wall`, `lantern`, `wooden_bridge`, `stylized_humanoid`, `stylized_tree`, `rock_cluster`）、完全オフライン動作の `viewer` HTML/WebGL 出力、統合ショーケース `examples/showcase_edo_pier.json`。

```sh
python -m forge render --config examples/showcase_edo_pier.json --out runs/showcase.png --ss 2
python -m forge viewer --config examples/showcase_edo_pier.json --out runs/showcase.html
python -m forge animate --config examples/showcase_edo_pier.json --out runs/showcase.mp4
python -m forge lod --config config/phase6_demo.json --ratio 0.5 --format gltf --check --out runs/lod
python -m forge qa --config examples/showcase_edo_pier.json --silhouette
```
