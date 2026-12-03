# BundleNAT, bản triển khai dễ đọc

Dựa trên **Non-autoregressive Personalized Bundle Generation**, arXiv:2406.06925v1.
Đây là bản triển khai phương pháp với một số diễn giải được ghi rõ bên dưới;
không phải code chính thức hay bản tái lập các con số trong paper.

## Chạy

```bash
cd code
python -m pip install -r requirements.txt
python run.py --dataset dummy
```

Chạy nhanh để kiểm tra toàn bộ procedure:

```bash
python run.py -dataset dummy --pretrain-epochs 2 --epochs 3
```

Tự chọn `cuda` nếu có, ngược lại dùng CPU. Không dùng DataParallel.
Dummy có 24 users, 120 items và các bundle theo 6 nhóm sở thích.
Dummy chỉ phục vụ kiểm tra luồng chạy; metric của nó không đại diện cho dữ liệu thật.

## Đọc code theo thứ tự

- `dataset.py`: đọc/sinh dữ liệu, sample target K items + M-K distractors,
  chia train/validation/test, negative sampling cho BPR, dựng graph.
- `model.py`: MF-BPR, GCN tương thích, Transformer encoder và decoder một token.
- `run.py`: chuẩn bị dữ liệu → pretrain BPR → đóng băng preference → train BundleNAT
  → chọn checkpoint theo validation Recall@K → đánh giá test → sinh một bundle ví dụ.

Output mặc định nằm tại `code/outputs/`: `best.pt` gồm trọng số, graph, config và
mapping ID; `metrics.json` gồm loss từng epoch và metric validation/test.
Dùng `--output-dir` khác nhau để giữ nhiều lần chạy. `python run.py --help` liệt kê tham số.

## Dữ liệu thật

Chuẩn bị ba file không có header, mỗi dòng là **hai integer IDs**, cách nhau bằng
space, tab hoặc dấu phẩy. ID không cần liên tục; code tự mapping lại.

```text
data/youshu/user_item.txt     # user_id item_id: lịch sử quan sát cho pretrain
data/youshu/user_bundle.txt   # user_id bundle_id
data/youshu/bundle_item.txt   # bundle_id item_id
```

```bash
python run.py --dataset youshu --data-dir data/youshu --bundle-size 5 --candidate-size 100
python run.py --dataset netease --data-dir data/netease --bundle-size 5 --candidate-size 100
python run.py --dataset custom --data-dir data/my_data --bundle-size 20 --candidate-size 200
```

Các tên `youshu`, `netease`, `custom` dùng chung loader; code không tự tải hay filter
dữ liệu Netease theo ngưỡng của paper. Người dùng cần chuẩn bị dữ liệu đã lọc.
Bundle ít hơn K items bị bỏ qua. Mỗi user-bundle tạo một ví dụ, target K items được
sample một lần và candidate được shuffle, không để lộ target qua vị trí đầu vào.
Code loại target trùng của cùng user, chia ngẫu nhiên 80/20 train/test rồi giữ 10%
của phần train làm validation (khoảng 72/8/20). Split theo ví dụ tương tác: các user
khác nhau có thể tương tác cùng bundle ở các split khác nhau.

Graph chỉ dùng affiliation của những bundle xuất hiện trong train. Bundle đã thấy
trong train vẫn có thể xuất hiện ở validation/test qua user khác; đây không phải
đánh giá cold-bundle. `user_item.txt` phải là lịch sử sẵn có, không thêm target
validation/test vào file này. Candidate/target được giữ cố định giữa các epoch.

## Những điểm giữ theo paper và cách diễn giải

1. MF tối ưu BPR trên user-item; concat item/user embedding. Mặc định mỗi embedding
   64 chiều, concat thành 128, bằng đầu ra GCN. Đóng băng MF sau pretrain; paper không
   nói rõ freeze hay finetune. Không làm leave-one-out riêng cho MF vì không báo metric
   của tác vụ item recommendation; dùng toàn bộ lịch sử đầu vào cho pretrain.
2. Graph `D^-1/2 (F F^T) D^-1/2` từ bundle-item (Eq. 5), giữ diagonal tự nhiên.
   Hai tầng `ReLU(Linear(x + G @ x))` theo Eq. 7. Dùng SciPy sparse để dựng graph,
   `torch.sparse.mm` để propagate; không cần cài thêm framework GNN.
3. Input encoder = preference + compatibility, không thêm sequence positional encoding.
   Dùng Transformer có sẵn của PyTorch (kèm residual, LayerNorm và dropout chuẩn).
4. Mean-pool encoder thành **một token**, đưa qua Transformer decoder rồi MLP
   `128 → 128 → num_items`. Score toàn catalog, chọn top-K trong candidate set.
   Mọi item được chọn cùng một lần và không trùng nhau.
5. Eq. 12 đặt encoder làm query nhưng cho kết quả `1 × d`, không khớp kích thước.
   Code dùng cross-attention chuẩn: pooled token là query, encoder là key/value,
   nên giữ đúng output một token như mô tả và Figure 2. Eq. 14 cũng ghi kích thước
   projection không khớp; code project từ hidden dimension sang toàn bộ item IDs.
6. Eq. 15-16 đề cập Hungarian matching nhưng không định nghĩa rõ cost matrix cho
   output một vector score toàn item IDs. Code dùng **multi-hot BCEWithLogitsLoss**
   trên toàn catalog: label của mỗi item được định danh sẵn nên loss bất biến khi
   đảo thứ tự target; không cần matching các slot. Đây là diễn giải đơn giản của
   bài toán set prediction, **không triển khai nguyên văn Hungarian loss của paper**.

## Metrics

- `precision@k = |prediction ∩ target| / K`, lấy trung bình các ví dụ.
- `recall@k = |prediction ∩ target| / |target|`. Do target và prediction cùng K,
  Recall@K bằng Precision@K trong code.
- `hit@k`: tỷ lệ ví dụ có ít nhất một item đúng.
- `exact_match`: tỷ lệ khôi phục đúng cả bundle (bỏ qua thứ tự).

Đây là các metric set đơn giản theo yêu cầu, không dùng định nghĩa Precision@K
so sánh item đầu tiên của paper. Loss được báo cho cả train, validation và test.
Không viết test suite; dùng lệnh dummy bên trên để kiểm tra end-to-end.
