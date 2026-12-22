# 各回の監査資料

[制作監査ログ](../../AUDIT_LOG.md) の番号ごとに、`NN.json` は6方向の未丸め点、`NN.webp` はその回の全身と顔の比較シートを並べた縮小版。原寸の最終版は [artifacts/milestone-a/audit/](../../artifacts/milestone-a/audit/) にある。圧縮した比較画像は採点に使わない。

`source` は各回に使用した `forge/*.py`、`native/*.cpp`、`native/*.h`、`config/*.json` を相対パスの昇順に連結した内容の SHA-256。[review.py](../../tools/review.py) の `fingerprint` と同じ規則。採点後の整理や追加の題材によって、現行コードの指紋は変わり得る。

[各回のソース控え](sources.tar.xz) は当時のパラメーター・プログラムだけを番号別に保存したもの。参照画、実行ファイル、外部パッケージは含まない。展開先には作業用の空ディレクトリを指定し、現行コードを上書きしない。初期にはCLIがなく、制作時の監査は `Renderer(woman())` を `forge.audit.both` に渡して実施した。現在のレシピにおける再測定方法は [CLIガイド](../CLI.md) を参照。
