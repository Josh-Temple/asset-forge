# 自作3Dエンジンの構成

## データの流れ

```text
JSON → Recipe → Scene（曲面の集合）→ 頂点・三角形・素材
                                   ├→ C++17 → 深度・陰影・墨線 → Frame → PNG
                                   │                            └→ RGB列 → ffmpeg
                                   └→ export → OBJ + MTL / glTF + BIN + 布の色タイル

原寸クロップ → 前景抽出と輪郭抽出 ─┐
固定視点の Frame と被覆マスク ────┴→ 監査と score.json
```

造形・描画・書き出しの経路は `ref/` を開かない。検証でのみ `forge/metrics.py` が比較対象を読む。Pillow はファイルの入出力、検証用の文字組みと一覧の作成に使う。全身、頭部、小道具、髪、顔料、背景は空間の座標を持つ。原画の投影や撮影方向ごとの差し替えは行わない。

## 立体を作る

- [geometry.py](../forge/geometry.py) の `Scene` が曲面を管理する。長手と幅方向の節点から四辺形格子を作り、三角形へ分割する。断面は円形、楕円形、冪を変えた角丸、任意の格子。開閉の指定で袖口や筒、輪を表す。制御点間は Catmull–Rom 補間。法線は接線の外積から作り、緯度の端は隣接する輪の法線を平均する。
- [face.py](../forge/face.py) の頭部は通常の3倍のローカル単位で設計する。頭蓋・鼻梁の断面を形状保存三次式で補間し、眼窩、頬、唇を隆起・陥没で成形する。瞼、虹彩、眉、唇などは同じ曲面上の隆起や先細りの筆の立体で構成。表情は虹彩の中心と上下の瞼の開きで決まる。
- [hair.py](../forge/hair.py) は分け目から髷へ走る断面、髱、遊び毛、絞り布、歯付きの湾曲した櫛、玉簪を生成する。持ち上げた頭に追従する毛は根元と毛先の変位を分けて設定する。
- [costume.py](../forge/costume.py) の布は前身頃、重ね襟、袖、裏地、帯、お太鼓、裾を別々の曲面に分ける。左右で異なる袂や襟、足元の重なりも形状として作る。布の距離に応じて UV を割り当て、周方向の継ぎ目の頂点は法線を共有して複製する。
- [extremities.py](../forge/extremities.py) は手のひら、各指、爪、足、鼻緒と二枚歯の下駄を担当。[props.py](../forge/props.py) は番傘の柄を共通軸として各32本の骨と受け、紙の山谷、巻き紐、石突きを構築する。上体をひねる場合も傘と指に同じ剛体変換をかける。
- [stage.py](../forge/stage.py) は床の墨、日輪、衝立、金霞の立体を置く。和紙色は背景と空気の表現。身体のねじりなど連続した変形に対しては接線と法線も更新する。

造形例は以下のように Python からも呼べる。

```python
from PIL import Image
from forge.geometry import Scene
from forge.props import wagasa
from forge.render import Camera, Renderer

scene = Scene()
wagasa(scene, ribs=40)
camera = Camera(540, 810, scale=2.6, yaw=21, pitch=-7, center=(0, 108, 0))
frame = Renderer(scene).draw(camera, ss=2)
Image.fromarray(frame.beauty).save("umbrella.png")
```

## 描画する

Python は NumPy と SciPy を使って形状と微分を計算し、連続メモリの配列を ctypes で渡す。1頂点は位置3、法線3、UV2、濃淡1と接線3の float32。1面は頂点番号3つと素材番号の int32。解像度、形状、有限値、インデックスを検証した後でネイティブ処理に入る。

1. [render.cpp](../native/render.cpp) で全三角形を32×32ピクセルのタイルに振り分ける。タイル内部の面の順序を保ち、OpenMP でタイルごとに処理する。奥行き、面番号、重心座標を記録する。
2. カメラと独立した主光・反対側の補助光の2視点で奥行きを計算する。受け面の傾きに応じて比較値を補正し、肌の影は三角形状の重みで平滑化する。姿勢と光源が変わらない回転表示では前フレームと影地図を共有できる。
3. [shading.h](../native/shading.h) は法線と落ち影から色の段を作る。髪は繊維方向と反射方向、毛束内の位相を使い、細筋と帯状の艶を重ねる。布の青海波は半円の反復、麻の葉は三角格子内の重心座標で生成する。布の粒子と和紙の色むらも数式で生成する。
4. 被覆境界、遮蔽による奥行き差、素材グループの境目で墨線の起点を決める。三次元位置に結びつけた筆圧で半径を変え、細い毛やすでに立体で作った筆に二重線を引かないよう抑える。最後にサブサンプルを平均する。Normal はカメラ空間の法線（右、上、手前）を RGB へ変換した値。
5. [movie.py](../forge/movie.py) がRGB列を ffmpeg の標準入力へ渡す。H.264 のエンコードだけを委ねる。出力を ISO BMFF のボックスごとに読み、サンプル数、時刻、寸法、ペイロード長を調べ、成功時に完成ファイルへ置換する。

## 別のツールで扱う

[export.py](../forge/export.py) は原点を足元へ移し、右手系の Y 上、メートルへ変換する。変換で反転する面の向きを補正し、極などで面積のない三角形を除去する。布地はレンダラーと共通の関数を [tiles.cpp](../native/tiles.cpp) から呼んで512角の色タイルを得る。glTF 2.0 では頂点の濃淡と PBR 素材、OBJ では MTL 素材を使う。インターチェンジの目的は形状と素材の受け渡し。複数の開いた曲面を持ち、閉じたソリッド、骨格やリグ付きの配布モデルではない。

スコアの数式と比較対象は [SCORING.md](SCORING.md)、実行手順は [CLI.md](CLI.md) にまとめた。標準体と自由な表情を区別した上で、正面で見えない側頭部、袂の裏、手と道具の接触を必ず中間角でも見る。

## 拡張モジュール構成（Phase 1〜7）

- [dsl.py](../forge/dsl.py)・[io.py](../forge/io.py): 宣言的シーンDSL、OBJ / glTF / GLB インポート、ジェネレータ登録機構。
- [ops.py](../forge/ops.py)・[sdf.py](../forge/sdf.py): `extrude`/`lathe`/`mirror`/`array`、クリース対応 Loop Subdivision、Surface Nets およびシャープエッジ保持 QEF Dual Contouring SDF。
- [rig.py](../forge/rig.py)・[anim.py](../forge/anim.py): 骨格・LBS/DQS スキニング・モーフ・キーフレームタイムライン・2ボーンIK・バネ減衰チェーン・glTF 2.0 アニメーション書き出し。
- [uv.py](../forge/uv.py)・[lod.py](../forge/lod.py): 自動UV展開（ボックス投影／スマートアイランドパッキング）と Garland–Heckbert QEM メッシュ削減。
- [post.py](../forge/post.py)・[qa.py](../forge/qa.py): CPU決定論的NPRポストプロセス（ブルーム・墨滲み・和紙グレイン・色調補正・ビネット）と参照なしジオメトリQA。
- [library/](../forge/library/)・[viewer.py](../forge/viewer.py): 建築・人型・植生／岩の手続きアセットライブラリと、外部CDN不要の単一HTML WebGL ビューア生成。
