# 黒羽織の女性

- [顔と手元の表情](expressions.png) は [6つの構図](../../config/portraits.json) から一括生成。
- [番傘を持った姿](hero.png) は [専用レシピ](../../config/hero.json) を使い、1600×2400、SS3、影地図3072で描画。
- [ターンテーブル](turntable.mp4) と [8方向一覧](orbit.png) は同じフレーム列から書き出し。人物と頭部の2台が同じ角度で回転。
- [全身シート](audit/body/sheet.png) と [顔拡大シート](audit/face/sheet.png) には左から参照、Beauty、InkLineOnly、Normal、SilhouetteDiff が並ぶ。参照画像を取り扱うのは監査のみ。
- [指標の内訳](audit/score.json)、[改善の経過](progress.png)、[制作時の記録](../../AUDIT_LOG.md)。
- [モデル](model/) はメートル、右手系、Y上向き。OBJはMTL、glTFはBINと組で、両方とも布地PNGと同じ場所に置く。[再読み込み結果](model/verification.json) に頂点数、三角形数、外接箱、座標と三角形の照合値を記録。
