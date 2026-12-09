# Thử nghiệm attention heads

Các cấu hình trong `configs/cv/explore/` và `configs/mimic9/explore/` có ghi chú
`EXPLORE` và không dùng cho kết quả luận văn đã khóa.

## Hai thay đổi tùy chọn

- `model.fusion: token_attention`: thay GAP/mean pooling và Linear của K0 bằng
  attention lớp học được trên các token DenseNet và token MedCPT đã che padding.
  Query lớp độc lập với toàn bộ proposition/KB.
- `model.evidence_kv: joint`: trong M1, chiếu token ảnh và văn bản riêng rồi gộp
  chúng thành một chuỗi K/V. Một softmax duy nhất so sánh tất cả token cho mỗi
  proposition query cố định.

Giá trị mặc định vẫn là `fusion: concat_pool` và `evidence_kv: separate`.
Các checkpoint cũ được migration sang hai giá trị này khi resume hoặc predict.
Với MIMIC9, `m1a` và `m1b` kế thừa `aux_image_only: true` từ protocol chính
thức: các mệnh đề CheXpert/case chỉ được chấm điểm từ token ảnh, giống M1
MIMIC9, dù K/V chung vẫn được dựng theo kiến trúc `joint`.

## Chạy MIMIC9 fold 0 trong Colab

Ví dụ dưới đây chỉ mô tả vị trí asset bằng biến shell; toàn bộ đường dẫn thực tế
được truyền qua `--set`. Thay các giá trị trong `MIMIC_ASSETS` và `OUTPUT_ROOT`.
`paths.splits_csv` của fold 0 phải trỏ đúng file split mà notebook MIMIC9 hiện
tại sinh cho fold 0 (cùng file `cv_folds_mimic9_grouped.csv`); không tạo một file
split MIMIC9 mới chỉ cho thử nghiệm này.

```bash
export MIMIC_ASSETS="/content/drive/MyDrive/Cao học/<thư-mục-MIMIC9>"
export OUTPUT_ROOT="/content/drive/MyDrive/Cao học/K34_EXPLORE/attn_heads"
export PYTHONUNBUFFERED=1

python scripts/train.py \
  --config configs/mimic9/explore/k0a_densenet169_attnhead.yaml \
  --set train.epochs=30 train.step_size=8 text.max_length=256 \
    paths.image_dir="$MIMIC_ASSETS/images" \
    paths.splits_csv="$MIMIC_ASSETS/splits_fold0.csv" \
    paths.text_csv="$MIMIC_ASSETS/text.csv" \
    paths.text_token_cache="$MIMIC_ASSETS/text_tokens_256.pt" \
    paths.output_dir="$OUTPUT_ROOT" \
    run.name=k0a_densenet169_attnhead_fold0

python scripts/train.py \
  --config configs/mimic9/explore/m1a_densenet169_kbmt_attn.yaml \
  --set train.epochs=30 train.step_size=8 text.max_length=256 \
    paths.image_dir="$MIMIC_ASSETS/images" \
    paths.splits_csv="$MIMIC_ASSETS/splits_fold0.csv" \
    paths.text_csv="$MIMIC_ASSETS/text.csv" \
    paths.text_token_cache="$MIMIC_ASSETS/text_tokens_256.pt" \
    paths.kb_json="$MIMIC_ASSETS/kb.json" \
    paths.text_embedding_cache="$MIMIC_ASSETS/text_embeddings.pt" \
    paths.location_csv="$MIMIC_ASSETS/location_propositions.csv" \
    paths.location_labels_csv="$MIMIC_ASSETS/location_labels.csv" \
    knowledge.location_query_cache="$MIMIC_ASSETS/location_queries.pt" \
    paths.output_dir="$OUTPUT_ROOT" \
    run.name=m1a_densenet169_kbmt_attn_fold0

python scripts/train.py \
  --config configs/mimic9/explore/m1b_densenet169_kbmt_jointkv.yaml \
  --set train.epochs=30 train.step_size=8 text.max_length=256 \
    paths.image_dir="$MIMIC_ASSETS/images" \
    paths.splits_csv="$MIMIC_ASSETS/splits_fold0.csv" \
    paths.text_csv="$MIMIC_ASSETS/text.csv" \
    paths.text_token_cache="$MIMIC_ASSETS/text_tokens_256.pt" \
    paths.kb_json="$MIMIC_ASSETS/kb.json" \
    paths.text_embedding_cache="$MIMIC_ASSETS/text_embeddings.pt" \
    paths.location_csv="$MIMIC_ASSETS/location_propositions.csv" \
    paths.location_labels_csv="$MIMIC_ASSETS/location_labels.csv" \
    knowledge.location_query_cache="$MIMIC_ASSETS/location_queries.pt" \
    paths.output_dir="$OUTPUT_ROOT" \
    run.name=m1b_densenet169_kbmt_jointkv_fold0
```

Output lần lượt nằm tại:

- `MyDrive/Cao học/K34_EXPLORE/attn_heads/k0a_densenet169_attnhead_fold0/`
- `MyDrive/Cao học/K34_EXPLORE/attn_heads/m1a_densenet169_kbmt_attn_fold0/`
- `MyDrive/Cao học/K34_EXPLORE/attn_heads/m1b_densenet169_kbmt_jointkv_fold0/`

## Evaluate `best.pt` trên test

Chọn `CONFIG` và `RUN` tương ứng với một trong ba lần chạy:

```bash
CONFIG=k0a_densenet169_attnhead
RUN=k0a_densenet169_attnhead_fold0

python scripts/evaluate.py \
  --config "configs/mimic9/explore/$CONFIG.yaml" \
  --checkpoint "$OUTPUT_ROOT/$RUN/best.pt" \
  --split test \
  --out "$OUTPUT_ROOT/$RUN/eval_test" \
  --set text.max_length=256 \
    paths.image_dir="$MIMIC_ASSETS/images" \
    paths.splits_csv="$MIMIC_ASSETS/splits_fold0.csv" \
    paths.text_csv="$MIMIC_ASSETS/text.csv" \
    paths.text_token_cache="$MIMIC_ASSETS/text_tokens_256.pt" \
    paths.kb_json="$MIMIC_ASSETS/kb.json" \
    paths.text_embedding_cache="$MIMIC_ASSETS/text_embeddings.pt" \
    paths.location_csv="$MIMIC_ASSETS/location_propositions.csv" \
    paths.location_labels_csv="$MIMIC_ASSETS/location_labels.csv" \
    knowledge.location_query_cache="$MIMIC_ASSETS/location_queries.pt" \
    paths.output_dir="$OUTPUT_ROOT" \
    run.name="$RUN"
```

Đổi biến `CONFIG`/`RUN` sang tên M1a hoặc M1b để evaluate hai cấu hình còn lại.
K0 không sử dụng các asset KB, nhưng truyền chúng giúp tái sử dụng cùng một bộ
override và không cần hardcode đường dẫn trong code.

## Số tham số

Giá trị dưới đây được in bởi `test_explore_parameter_counts` với encoder
DenseNet-169 thật (`pretrained=False`); nhánh/đầu được khởi tạo từ từng config.

| Dataset | Config | Encoder | Đầu chẩn đoán | Nhánh mệnh đề |
|---|---|---:|---:|---:|
| BTXRD | k0a_densenet169_attnhead | 12,484,480 | 4,244,737 | 0 |
| BTXRD | m1a_densenet169_kbmt_attn | 12,484,480 | 4,244,737 | 4,527,873 |
| BTXRD | m1b_densenet169_kbmt_jointkv | 12,484,480 | 212,744 | 4,527,873 |
| MIMIC9 | k0a_densenet169_attnhead | 12,484,480 | 4,245,505 | 0 |
| MIMIC9 | m1a_densenet169_kbmt_attn | 12,484,480 | 4,245,505 | 4,724,994 |
| MIMIC9 | m1b_densenet169_kbmt_jointkv | 12,484,480 | 214,665 | 4,724,994 |

MIMIC9 có thêm một lớp, nên đầu chẩn đoán tăng đúng 768 tham số lớp query và
một bias Linear của classifier dùng chung (hoặc số khác biệt tương ứng ở đầu
cũ). Nhánh MIMIC9 M1a/M1b có thêm `aux_scorer` 197,121 tham số vì giữ
`aux_image_only: true`. Query nhánh mệnh đề lưu dưới dạng buffer, không tính

## Explore heads (vòng thử nghiệm 1)

Ba cờ mới đều mặc định tắt để không ảnh hưởng B0, K0, M1–M4, các cấu hình
`k0a/m1a/m1b` và MIMIC9:

- `model.fusion: csra`: attention residual theo lớp trên token ảnh, giữ nguyên
  đầu concat và nhánh proposition. Điều chỉnh bằng `model.csra.lam` và
  `model.csra.temperature`; không thêm tham số học được.
- `model.fusion: eca_gap`: ECA một chiều trước head concat. Với cổng hằng số
  theo kênh, thao tác tương đương áp dụng ECA sau GAP; chỉ thêm 5 trọng số
  kernel.
- `train.ema.enabled: true`: theo dõi EMA của các parameter và `running_mean`,
  `running_var` của BatchNorm; sao chép trực tiếp các buffer khác. Thêm
  `best_ema.pt` và cột `val_ema_*` nhưng không đổi tối ưu hoặc `best.pt`.

Sáu config trong `configs/cv/explore/`:

| Config | Thay đổi |
|---|---|
| `k0c_densenet169_csra.yaml` | K0 + CSRA |
| `m1c_densenet169_kbmt_csra.yaml` | M1 + CSRA |
| `k0e_densenet169_eca.yaml` | K0 + ECA-GAP |
| `m1e_densenet169_kbmt_eca.yaml` | M1 + ECA-GAP |
| `k0r_densenet169_r384.yaml` | K0 ở 384, batch 16, accum 2 |
| `m1r_densenet169_kbmt_r384.yaml` | M1 ở 384, batch 16, accum 2 |

Tất cả sáu config bật EMA. Hai config `r384` giữ nguyên đầu concat. Query nhánh mệnh đề lưu dưới dạng buffer, không tính
trong bảng tham số huấn luyện được.

## Knowledge-guided CSRA (M1k)

`configs/cv/explore/m1k_densenet169_kbmt_kcsra.yaml` bật
`model.fusion: kcsra` và EMA cho M1; không dùng cho kết quả luận văn đã khóa.
Tùy chọn này chỉ hỗ trợ `kb_multitask` với DenseNet-169, mặc định tắt.

Mỗi query lớp là trung bình các embedding mệnh đề văn liệu thuộc lớp đó từ
`proposition_branch.Q`, lưu dưới dạng buffer cố định. Do dùng cùng Q với
nhánh mệnh đề, query cũng thay đổi khi đặt `knowledge.embedding_permutation_seed`.
Với EMA, các buffer query của mọi mô hình được sao chép chính xác để giữ cố
định và bảo đảm checkpoint tải lại được. Checkpoint EMA đã lưu trước bản sửa
có thể vẫn chứa query bị lệch; bản sửa không tự thay đổi các file cũ.
Một Linear học được chiếu query từ 768 sang 1664 chiều để xác định attention
trên token ảnh; trọng số ảnh của classifier concat chấm điểm các token đó.
Logit cuối là logit concat cộng attention residual, điều chỉnh bởi
`model.csra.lam` (mặc định 0.1) và `model.csra.temperature` (mặc định 1.0).
Đầu xuất thêm `diag_attn` có kích thước batch × lớp × số token ảnh.
So với M1, đầu này thêm đúng 1.279.616 tham số học được.
