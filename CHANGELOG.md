# Changelog

## [Unreleased]

### Fixed
- `train-qat-qwen35`: 崩壊 (loss が NaN / Inf、または step 200 より後で 15 を超える) の判定を重みの書き込みより先に行う 以前は蓄積が満ちた sample で FP32 キャッシュに重みを書き戻した後に step 単位の判定が走り、崩壊した step の更新が disk に残った (「書き戻しません」の表示と食い違っていた) 蓄積窓の loss を `collapse_guard::commit_flush` が先に判定し、崩壊なら SGD もキャッシュ書き込みもしない preload の 2.5 h checkpoint と終了時の書き戻しも崩壊後は書かない 閾値は `collapse_guard::loss_collapse` の 1 箇所で、step 単位の判定も同じ関数を呼ぶ (値は変えていない) **Behavior change:** 判定は step 末の平均だけでなく蓄積窓ごとの平均にも掛かる 1 つの窓の平均が 15 を超えると (step の平均が 15 以下でも) その flush で run を止める 以前はその窓の更新は書き込まれた NaN / Inf は以前も step の平均を NaN にしたので止まる step は変わらない token の無い窓は崩壊ではなく、何も書かない
- `train-qat-qwen35`: 崩壊した step を `resume_state.json` に書かない 以前は崩壊した step 番号を書き、再起動はそこから続いた 崩壊は `collapse_state.json` に記録し、`resume_state.json` は最後の正常な step のまま 起動時に `collapse_state.json` が `resume_state.json` より新しければその旨を表示する 試験 `tests/collapse_guard_order.rs`

### Security
- `.pth` は `alice_zip::pkzip` (上限付きの PKZIP reader) で読む: 格納 (stored) の entry は archive の内に在ることと CRC-32 を検査して複製せずに読み、圧縮された entry は 1 本 256 MiB、archive の圧縮 entry の宣言長の和は 1 GiB まで (和は開く時に判定) 宣言長より伸びる・足りない entry、2 つの entry が同じ byte を覆う archive、同名の entry、暗号化は拒む 自前の上限付き読み (`read_entry_bounded`) と依存 `zip` を外した (`zip` は試験の archive を書く dev-dependency に残す)
- `.pth` の ZIP の entry は上限までしか読まない: 格納 (stored、`torch.save` の形) は格納された長さ、圧縮された entry は 256 MiB まで archive が宣言する長さは信じず、上限を超える宣言は読む前に拒み、読み取りも上限 + 1 byte で止める (宣言の長さで確保しない) 以前は宣言の長さで確保して上限なしに読んだ (小さな `.pth` が任意の大きさに伸びた) 試験 `tests/pth_expansion_limits.rs`

### Removed
- **破壊的変更: TTS の音響 model (FastSpeech2) とその学習を外した** `tts::fastspeech2` / `tts::tts_trainer` / `tts::loss` (`ProsodyLoss`) / `tts::primitives` (Conv1d / LayerNorm / MultiHeadAttention / Linear / 位置符号 / WeightNorm) と、その re-export (`FastSpeech2` / `TtsTrainer` / `ProsodyLoss` ほか) を削除 example `fs2_train` / `fs2_synthesize`、`configs/fs2_jsut.json`、`docs/fastspeech2_training.md`、学習の運用 script (`run_fastspeech2_train.sh` / `quick_restart.sh` / `box_watcher.sh`) も削除 `tts` に残るのは data 側 (`AudioFeatureExtractor` と `F0Extractor`、`TtsDataset`、`TtsBatch`) で、`tts` feature は `safetensors` / `bytemuck` を引かなくなった

### Changed
- **破壊的変更 (0.3.0): F0 抽出を差し込み口にし、`tts` feature が `alice-world` に依存しなくなった** `F0Algorithm` (`Yin` / `AliceWorldDioStoneMask`) と `extract_f0_with_algorithm` を外し、依存の無い trait `alice_train::F0Extractor` と `AudioFeatureExtractor::extract_f0_with(&wav, &dyn F0Extractor)` に置き換えた 組み込みは `tts::Yin` (`extract_f0` と同じ YIN の経路、bit 単位で一致を試験で固定) DIO + StoneMask を使う側は、その実装を持つ crate の抽出器を差し込む (この crate は依存しない) 差し込まない限り F0 は YIN `tts` の試験は CI と preflight で走るようになった (以前は依存を外す step で `tts` ごと消していた) `tests/q1_speech_like_ab.rs` と YIN / DIO を比べる 2 本の試験は、DIO の実装を持つ側に移した
- 依存: `zip` を `2` から `9` に上げた (`default-features = false`、`deflate`) 1.x から 9.0.2 までが crates.io で yank され、lock の 2.4.2 も yank 済みだった 使っている API (`ZipArchive::new` / `by_name` / `read_to_end`) は変わらず、source の変更は無い `tests/pth_zip_corpus.rs` の corpus は 2.4.2 と 9.0.4 で同じ結果 (全 tensor の dtype・shape・byte の SHA-256 が生成 script の期待値と一致)
- **License: `AGPL-3.0` → `AGPL-3.0 OR LicenseRef-Commercial` (dual-licensed、2026-09-27)** AGPL 側の条件は変更なし (既存 AGPL 利用者への影響ゼロ)、商用という選択肢が追加されただけ SPDX が AGPL 単独だと cargo-deny / FOSSA / SBOM に「商用オプションなし」と見えるため宣言を dual に 変更点: SPDX / `LICENSE` → `LICENSE-AGPL` / `LICENSE-COMMERCIAL.md` (商用トリガー 6 条件 = クローズド製品・商用 SaaS・エッジ / ファームウェア配布・plugin 再配布・プラットフォーム NDA・保証、社内利用は AGPL 側で無償と明記) / README の選択肢表 商用窓口は法人 `contact@extoria.co.jp`
- **Behavior change:** `scripts/quick_restart.sh` と `scripts/box_watcher.sh`: Box への接続情報を環境変数 `BOX_SFTP_PASS` (box_watcher は `SSHPASS` も可) から受け取り、`sshpass -e` で渡すようにした 未設定なら接続の前に exit 1 で止まる 他の Box 用 script (`upload_box.sh` / `tts_upload_box.sh`) と同じ受け取り方
- `scripts/upload_box.sh` / `scripts/tts_upload_box.sh` / `scripts/tts_generate.py`: `sshpass` への接続情報の渡し方を引数 (`-p`) から環境変数 `SSHPASS` (`-e`) に変えた 受け取る環境変数 `BOX_SFTP_PASS` は変わらない
- **Behavior change:** `scripts/create_pod.py` / `scripts/create_runpod_qat.py`: Hugging Face の user と token を環境変数 `HF_USER` / `HF_TOKEN` で受け取り (未設定なら exit 1)、Pod には env として渡す clone の URL と起動引数には入れず、git は `GIT_CONFIG_*` の env で認証 header を受け取る 取得元の repo は `$HF_USER/alice-ml` と `$HF_USER/alice-train` RunPod への送信は urllib で行い、API key と Pod の env を process の引数に載せない
- **Behavior change:** Box 用 script (`quick_restart.sh` / `box_watcher.sh` / `upload_box.sh` / `tts_upload_box.sh` / `tts_generate.py`): Box の user を環境変数 `BOX_USER` で受け取る 未設定なら exit 1

### Added
- `tests/pth_zip_corpus.rs` と `scripts/gen_pth_zip_corpus.py`: `PthLoader` が `.pth` の ZIP を書かれたとおりに読むことを確かめる試験 corpus は PyTorch の layout (`archive/data.pkl` と `archive/data/<key>`) の 7 つの archive で、stored / deflate、64 byte に揃える extra field、複数の deflate block にまたがる storage、1 つの storage を offset で共有する 2 つの tensor、storage が data.pkl より前・directory entry・archive comment、ZIP64 を含む 期待値 (`tests/fixtures/pth_zip/expected.tsv` の dtype・shape・tensor の byte の SHA-256) は生成 script が自分の書いた byte から計算し、Rust の読み込みとは独立 `--check` で fixture と生成結果の byte 一致を確かめる 途中で切れた archive は panic せず error になることも確かめる
- `tests/cuda_layer_oracle.rs` に 2 本追加 (GPU 必須、`--features cuda` 単独で実行): **実 shape** (hidden 2048 / heads 16/2 / head_dim 128 / seq 466) の中心差分 oracle と、同じ `CudaLayerWorkspace` で forward→backward を **2 組連続** 回した時の 2 組目を検査する oracle 小 shape 1 組だけの検査では下の `rmsnorm_backward` の使い回しバグが見えなかった
- `tests/layer_backward_oracle.rs` に CPU 版の実 shape 中心差分 oracle (`#[ignore]`、`-- --ignored` で実行、Mac 実測 86s)
- `tests/analytic_oracle.rs` — 閉形式 / f64 参照との突合 oracle 10 本: activation backward の解析微分 / 数値微分、ternary linear の dx = γ·Wᵀg と dW = g·xᵀ (STE)、pre-norm BitLinear の有限差分、BitNet b1.58 ternary / int8 / int4 (tensor-wise + group-wise) の量子化閉形式と Δ/2 再構成 bound、bf16 round-to-nearest-even、dynamic loss scaling の閉形式 schedule、BLAS 3 variant の f64 参照 + rmsnorm、warmup-cosine LR
- CI `test` job (default features、alice-ml sibling checkout) — それまで fmt + actionlint のみで test が CI で走っていなかった

### Fixed (2026-09-25、CUDA layer path の勾配)
- **`rmsnorm_backward` の `d_input` が累積 (`+=`) で、使い回し buffer では前の層の勾配が積み上がっていた**: `cuda_layer_backward_ws[_vram]` は `CudaLayerWorkspace` の `d_input` / `d_pre_ffn_residual` を層をまたいで使い回すが zero 化しておらず (同じ箇所で norm weight 側だけは zero 化していた)、backward を 41 → 0 と回すと **最初の 1 層だけ正しく、2 層目以降が壊れる** 42 層で累積して logits が NaN になり学習が 4 sample 目で停止していた `d_input` を上書き semantics に変更 (全 caller が fresh buffer 渡しで累積に依存していないことを確認)、`d_weight` は従来どおり累積 実測: A6000 / MiniCPM5-2B / seq 466 の 2 組連続 oracle が 許容比 8.36 → 0.00
- `layer_backward` の `d_o_proj` が o_proj 適用**後**の `attn_out` を使っていた (正しくは適用前の `attn_out_raw`): `LayerCache` に `attn_out_raw` を追加 中心差分 oracle (`tests/layer_backward_oracle.rs`) が検出、符号ごと誤っていたが loss は下がっていた
- `cuda_matmul` の SwiGLU / softmax 系 9 箇所を `fast_sigmoid` (相対誤差 < 5%) から `exact_sigmoid` に: `silu'(x) = sig(1 + x(1−sig))` は零点付近で 5% 誤差が符号を反転させる elementwise は backward 175ms 中 5.5ms なので速度影響なし
- cross-entropy が NaN を隠していた: `probs[target].max(1e-10)` は `f32::max` が NaN で他方を返すため、logits が NaN でも loss が `-ln(1e-10) = 23.0259` という妥当な数字に化けていた logits の finite を assert で先に落とす

### Fixed (oracle 先行 red 2 → 修正)
- **`ternary_matvec_backward` が kernel の scale γ を落としていた**: forward は `y = γ·W·x` (alice-ml `ternary_matvec_kernel`) なのに backward は `Wᵀ·dy` → `from_ternary_scaled` の kernel で dx が 1/γ 倍 (γ ≈ 0.01〜0.5 の実 layer で 2〜100 倍過大)、`bitlinear_backward` も経由で同じ → `γ·Wᵀ·dy` に
- **tensor-wise int8 / int4 `calibrate_scale` が mean(|W|) を range にしていた**: `|w| > mean|w|` (layer の約半分) が ±mean に clip、実測 worst 再構成誤差 2.26 (正しい step 0.024 の Δ/2 = 0.012 のはず) → absmax (`max|W|`、group-wise 経路と同じ法則) に ternary は BitNet b1.58 の mean|W| のまま

## [0.2.0] - 2026-06-23

### Added
- Qwen3.5-9B QAT with CUDA DeltaNet (Gated DeltaNet hybrid Config)
- CUDA backward: atomicAdd 排除、warp shuffle reduction 修正
- Fused SwiGLU FFN — GPU 完結 (input H2D 1 回 + gemm×3 + GPU SiLU + D2H 1 回)
- FullAttention GQA CUDA 化 (50s/層 → 数 ms/層、~10000x 高速化)
- FullAttention backward CUDA 化 (GQA attention backward GPU 実行)
- Ternary export (.alice 形式) — マイルストーン 6 完了
- 推論エンジン + トークナイザー + CLI (.alice モデルでテキスト生成)
- Gradient Checkpointing (preload モードの活性化メモリ 27GB → 150MB)
- DeltaNet GPU fused GC — forward (VRAM state 保持) + backward (VRAM 直接参照)
- チェックポイント 15 分間隔の時間ベース保存 + 2-10 世代保持
- 崩壊検知強化
- RunPod QAT ラッパー (学習完了 / 崩壊時に Pod 自動停止)
- ボトルネック計測プロファイリング
- 実行環境自動記録 (run_record.json)

### Changed
- モデル名を `ALICE-Cognitive-9B-Ternary` に統一
- GPU 内完結 gemm + SwiGLU VRAM Zero-Copy パス
- All CPU bottleneck GPU 化 (RMSNorm / conv1d / L2norm / gates / gated-rmsnorm / conv1d-bwd)
- authors メールアドレスを `sakamoro@alicelaw.net` に統一

### Fixed
- resume 修正: preload モードでチェックポイント時に FP32 キャッシュ書き戻し
- runpod_qat.sh コンフリクトマーカー解消
- config 自動選択 + symlink フォールバック
- blockDim 超過修正 (RMSNorm / conv1d は CPU 版に戻し、小次元カーネルのみ GPU)

## [0.1.0] - 2026-03-06

### Added
- `activation` module: `relu_backward`, `silu_backward`, `gelu_backward`
- `backward` module: `ternary_matvec_backward`, `bitlinear_backward`, `ste_weight_grad`
- `trainer` module: `TrainableNetwork` trait, `Trainer`, `TrainConfig`, `EpochResult`
- Full numerical gradient verification for all backward functions
- 100+ tests covering happy path, boundary, error, and convergence
