# Base Meshes (CC0 1.0)

`asset-forge` で人物アセットを制作する際の基準素体（Base Mesh）を同梱しています。外部ネットワークアクセスなしでそのまま読み込めます。

## `makehuman_hm08_base.obj`

- **出典**: MakeHuman / MPFB2 コア素体 `hm08` (`makehumancommunity/mpfb2` `src/mpfb/data/3dobjs/base.obj`)
- **ライセンス**: **CC0 1.0 Universal（パブリックドメイン相当）**
  - MakeHuman 本体のソースコード（AGPL）とは分離されており、`hm08` 素体を含むコアアセットは CC0 1.0 として公開されています。商用利用・改変・再配布・クレジット表記不要で利用可能です。
- **収録グループ**:
  - `body`: 人体メッシュ（約 14.7k 頂点 / 27k 三角形・UV 完備・Aポーズ）
  - `helper-skirt` / `helper-tights`: 袴・着物裾・密着衣装用のフィットガイド
  - `helper-l-eye` / `helper-r-eye`: 実3D眼窩に収まる眼球メッシュ
  - `joint-*`（125個）: スケルトン自動構築用の関節ランドマークキューブ
- **使い方・座標変換の注意点**: 詳細は `docs/ASSET_CREATION_PLAYBOOK.md` のセクション3を参照してください（`+Y up` → Forge `+Y down` 変換時の巻き順反転など）。
