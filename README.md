# pusht-compass

机の上で T を押す手本から学んだ方策を、学習し直さずに別の場所と別の体で働かせる。

- **応用1**: ゴールを基準にした座標系（コンパス）を渡し、別のゴールへ T を運ばせる。タグ `oyo1` がその時点のコード。
- **応用2**: 同じ方策を四足ロボットに載せ、大きな T を運ばせる。立ちすくんだ犬の背中を押すと、また動き出すかを測る。

方策は [lerobot/diffusion_pusht_keypoints](https://huggingface.co/lerobot/diffusion_pusht_keypoints) で、推論だけに使う。

## 応用2：立ちすくんだ犬の背中を押す

机の世界を 1 px = 2.4 cm に広げ、方策の時間を5倍に延ばすと、机の上の指が犬の体に、T が 2.9 m 角の荷物に置き換わる。

| 測ったもの | 結果 |
| --- | --- |
| 犬が T をゴールまで運ぶ（重なり 90%） | 20 回中 16 回。転倒 0 |
| コンパスで別のゴールへ運ぶ | 20 回中 12 回。転倒 0 |
| 途中で立ちすくむ | 370 回中 49 回 |
| 立ちすくんだあと、120秒で運び切る | 触らない 18%、60 N で1秒押す 46% |
| 押す時機 | 犬だけを動かす押し方は、方策が見直す3秒前だと効かない。T ごと動かす押し方は、いつでも効く。予想は外れ |

予想は測る前にコミットした。予想、結果、外れた案（押し相撲）の記録は [predictions/oyo2.md](predictions/oyo2.md) にある。
main は1つのコミットにまとめてある。予想と結果をどの順でコミットしたかは、枝 [history](https://github.com/higa4yama3/pusht-compass/commits/history) で確かめられる。

```sh
uv sync
uv run python scripts/inu_wall.py                                  # 壁を押す力と転倒
uv run python scripts/inu_carry.py --device mps                    # T を運ぶ
uv run python scripts/inu_carry.py --moved --device mps            # コンパスで別のゴールへ
uv run python scripts/inu_stalls.py 3001 3050 --output results/oyo2/inu/nudge/stalls --device mps  # 立ちすくみを集める
uv run python scripts/inu_nudge.py run --device mps                # 触らない枝と、押す枝
uv run python scripts/inu_nudge.py judge                           # 予想との照合
uv run python scripts/inu_timing.py run --device mps               # 押す時機（judge で照合）
uv run python scripts/inu_takes.py nudge 0 1 --device mps          # 動画の素材（carry 1007、carry 1010 --moved、desk 1007 も要る）
uv run python scripts/inu_movie.py scene 1                         # 場面 1〜9 を描く（macOS の書体と ffmpeg が要る）
uv run python scripts/inu_movie.py join                            # 1本につなぐ
```

立ちすくみは 3001 から 3400 まで50ずつ集めた。同じ seed でも、まとめて計算する数が違うと結果は少し変わる。

| 場所 | 中身 |
| --- | --- |
| `src/compass/dog.py` | 速度の指令で歩く Go1。胴に付けた摩擦のない円板で押す |
| `src/compass/yard.py` | 机の世界と犬の世界の変換、大きな T、押し返された分だけ指令を強める踏ん張り |
| `src/compass/stall.py` | 立ちすくみと、動き出しの定義 |
| `src/compass/gym.py` | 動画の見た目。動きには影響しない |
| `src/compass/duel2d.py`、`match2d.py` | 押し相撲（2D）。決着がつかず、採らなかった案 |
| `assets/go1/` | 犬のモデルと歩く方策。出典とライセンスはこの中の README |

## 応用1：コンパス

### 準備と実行

```sh
uv sync
uv run python scripts/check_baseline.py --device mps   # 読み込みの確認（公開値 71% と比べる）
uv run python scripts/predict_grid.py                  # 格子の予想（方策は動かさない）
uv run python scripts/prediction_intervals.py          # 予想の範囲
uv run python scripts/run_conditions.py --device mps   # 条件の表
uv run python scripts/run_grid.py --device mps         # 格子（約 20 分）
uv run python scripts/judge.py                         # 予想との照合
```

`--device cpu` でも動く。
seed と乱数の種は固定している。

### 中身

| 場所 | 中身 |
| --- | --- |
| `src/compass/policy_loader.py` | 2024 年形式の重みを LeRobot 0.6.1 に読み込み、重みの中の統計で正規化する |
| `src/compass/se2.py`、`agent.py` | コンパス（ゴールを学習時の位置に重ねる剛体変換）と、それを挟んで方策を動かすエージェント |
| `src/compass/rollout.py` | seed を束ねて同時に回す。ゴールの移動、T の移動、観測の雑音を扱う |
| `src/compass/support.py`、`geometry.py` | 初期配置が学習データの範囲に収まるか、ゴールの T が壁の内側に収まるか |
| `scripts/` | 実験、予想、判定 |

## ライセンスと出典

コードは Apache-2.0。  
LeRobot、gym-pusht、学習済みの方策も Apache-2.0。  
犬のモデルは BSD-3-Clause、歩く方策は Apache-2.0（[assets/go1/README.md](assets/go1/README.md)）。  
動画の蜂の場面は、作者の別の自作シミュレーション（非公開）から書き出した。  
コードと文章の下書きには AI のコーディング支援を使い、問いの設定、予想の確認、採否は人が判断した。
