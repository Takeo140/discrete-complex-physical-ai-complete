# Discrete Complex Physical AI

離散型複素数線形代数型の物理AIモデルの参照実装および学習・検証・通信・複数ユニット拡張を含む初期版パッケージです。

学習は外で行い、規格化されたパラメータ（DCP1形式・約16KB）を標準ユニットへ載せて、整数演算のみで決定的に推論します。

## 仕様の核

| 項目 | 規格 |
|---|---:|
| 位相 | 16段階、4ビット |
| 振幅 | 4段階、2ビット |
| 状態 | 256要素 |
| 接続 | 1要素あたり32本 |
| 入力 / 出力 | 各32チャンネル |
| 重み | 1接続1バイト（遅延1bit / 振幅3bit / 位相4bit） |
| パラメータ | 16,532バイト（CRC32検証付き） |

推論（`use_int_quantizer=True`）は64通りI/Q表引き（`IQ_LUT`）、整数加算、固定小数点接線閾値による位相判定だけで完結します。浮動小数点・`atan2`・除算は推論時に不要です。

## 実行

- 推論・通信・検証・クラスタ：標準ライブラリのみ（Python 3.9+）
- 学習（`train.py`）：NumPy を使用

```bash
python3 train.py          # 結合波動予測タスクを外部学習し params/trained.dcp を生成
python3 verify.py params/example.dcp --vectors test_vectors.json
python3 verify.py params/trained.dcp --vectors test_vectors_trained.json
python3 demo.py           # 例示モデル・学習済みモデル・2ユニットクラスタのデモ
python3 -m unittest -v    # 全ユニットテスト実行
```

## ファイル構成

- `model.py`: 参照実装（`IQ_LUT`、純整数 `quantize_vector_int`、DCP1形式、DP状態フレーム）
- `quantize.py`: 連続複素数行列 → 稀疏32接続量子化（`build_parameters_from_matrices`, `auto_gain_shift`）
- `train.py`: 外部学習パイプライン（複素リッジ回帰 + 量子化 + 出力整合 + 離散局所探索）
- `codec.py`: スカラー/I-Qセンサー符号化・復号（SPEC §7）、差分状態フレーム `DD`（SPEC §9）
- `cluster.py`: CRC16保護DPフレームで複数256要素ユニットを接続するクラスタ実行（SPEC §3）
- `verify.py`: CRC・テストベクター・有界性・摂動応答・整数一致性の検証スイート（SPEC §10, §12）
- `demo.py`: 例示モデル・学習済みモデル・2ユニット接続の動作デモ
- `make_example_params.py`: 例示用オーダーパラメータとテストベクター生成
- `test_model.py`: 包括ユニットテスト
- `SPEC.md`: 仕様書 v0.1
- `params/example.dcp`, `params/example.json`, `test_vectors.json`: 例示モデル
- `params/trained.dcp`, `params/trained.json`, `test_vectors_trained.json`: 学習済みモデル

## License

Apache-2.0
