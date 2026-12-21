# asset-forge

江戸浮世絵・劇画調 3DCG を外部3Dソフト（Blender等）に頼らずゼロから造形・レンダリングするための自作ヘッドレス 3D/NPR ツール＆アセット制作リポジトリです。

将来的に AI エージェント（八咫丸 / Yatamaru）が CLI や設定ファイル経由で自律的にキャラクター・着物・小道具・江戸背景・ターンテーブル・動画を量産・改善できる基盤ツールを目指しています。

## ディレクトリ構成

- `ref/` — マスターリファレンス画像（`5737.png`, `5738.png`, `5753.png`, `5725.png`, `5724.png`）
- `ref/crops/` — `5737.png` から切り出した定量監査用の標準化クロップ
  - 全身三面図（280×544）: `front.png`, `side.png`, `back.png`
  - 顔拡大監査用（444×444）: `face_front_hi.png`, `face_side_hi.png`, `face_back_hi.png`（および `face.png`, `face_side.png`, `face_circle.png`）
- `docs/PROJECT_BRIEF.md` — やりたいことの詳細、マイルストーン（A/B/C）、厳守ルール、98/100 品質基準
- `docs/REFERENCE_MEASUREMENTS.md` — `ref/5737.png` の背景・肌・着物・羽織・帯・髪飾り等の実測RGB値、座標・比率、顔・髪・衣装の観察メモ
- `AGENTS.md` — Codex Cloud 向け自律開発・監査・Persistent 運用ガイドライン