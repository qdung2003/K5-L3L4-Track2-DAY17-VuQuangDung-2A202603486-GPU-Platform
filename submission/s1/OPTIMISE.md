# S1 · Tối ưu pipeline ResNet-18 trên Tesla T4

Phân tích dựa trên benchmark, profile baseline và code tại từng commit đã có trong repo. Nguyên nhân được suy ra từ số đo và thay đổi code; chưa có profile sau từng lượt để tách riêng mức đóng góp của mỗi kernel.

## 1. Baseline và cách đọc phép đo

Môi trường: Google Colab, Tesla T4 15.360 MiB, 2 vCPU, Python 3.13.16, PyTorch 2.14.1+cu130; chi tiết ở [env.json](../../results/env.json) và [STACK.md](STACK.md). Workload là ResNet-18, một epoch trên 10.000 ảnh train và inference trên 2.000 ảnh test từ tập con CIFAR-10. Đây là workload đại diện cho bài lab, chưa phải dữ liệu kiện hàng thực tế.

[Baseline](../../results/s1/bench_baseline.json) đạt **776,45 img/s train**, epoch 12,879 s, 625 bước, `loss_tail_mean = 1,89219`; inference **1.896,54 img/s**, batch 16, p50 3,31 ms, p95 3,73 ms và cold start 0,193 s.

[Profile baseline](../../results/s1/profile_baseline_summary.json) ghi median chờ dữ liệu **6,276 ms/bước**, chuyển dữ liệu và tính toán **17,658 ms/bước**. Chờ dữ liệu chiếm khoảng 26% tổng hai median. Phần 17,658 ms bao gồm chuyển dữ liệu và đồng bộ, không phải thời gian kernel GPU thuần. Không dùng tổng hai median để thay thế thời gian trung bình của benchmark: profiler có overhead và dùng vòng lặp riêng.

Inference baseline mất `2.000 / 1.896,54 ≈ 1,055 s`. Tổng thời gian `per_batch_ms` xấp xỉ 0,421 s, tức 40% thời gian toàn lượt; gần **60% ở ngoài vùng đo infer_step**. Phần ngoài gồm loader, chuyển dữ liệu, lấy dự đoán về CPU và điều phối vòng lặp. Không thể quy hết phần này cho PCIe hoặc tiền xử lý. Loader baseline resize/normalize từng ảnh trên 2 vCPU, nên đường cấp dữ liệu là ứng viên tối ưu rõ ràng bên cạnh batch nhỏ.

Harness đo throughput trên toàn vòng lặp, nhưng đo latency batch sau khi copy input và đồng bộ GPU. Do đó **p95 batch không phải p95 request qua mạng**. Với batch 256 chỉ có 8 batch test; harness lấy giá trị lớn nhất làm p95 khi dưới 20 batch. Các số 8–26 ms cần được hiểu theo quy ước đó.

## 2. Kết quả và truy vết

Các lượt kế thừa thay đổi của lượt trước. Mỗi commit ứng với một nhóm tối ưu: `batch` đổi cả train/infer batch, `gpuprep` đổi loader và tiền xử lý; chưa tách tác động của từng thay đổi nhỏ trong nhóm.

| Tag / commit | Train img/s | × baseline | Infer img/s | × baseline | p95 batch ms | Loss tail | Agreement |
|---|---:|---:|---:|---:|---:|---:|---:|
| [baseline](../../results/s1/bench_baseline.json) / `0e3f49c` | 776,45 | 1,00 | 1.896,54 | 1,00 | 3,73 | 1,89219 | 1,0000 |
| [batch](../../results/s1/bench_batch.json) / `8c1e252` | 1.453,51 | 1,87 | 2.389,35 | 1,26 | 25,36 | 1,63430 | 1,0000 |
| [gpuprep](../../results/s1/bench_gpuprep.json) / `c05dab5` | 2.371,09 | 3,05 | 9.423,06 | 4,97 | 26,53 | 1,67874 | 1,0000 |
| [amp](../../results/s1/bench_amp.json) / `2e73ec0` | 3.176,37 | 4,09 | 21.127,70 | 11,14 | 11,20 | 1,64177 | **0,9995** |
| [chlast](../../results/s1/bench_chlast.json) / `cc12dd7` | 3.601,74 | 4,64 | 26.869,97 | 14,17 | 8,86 | 1,71905 | 1,0000 |
| [pin](../../results/s1/bench_pin.json) / `9a16d30` | 3.642,78 | 4,69 | 26.755,10 | 14,11 | 8,77 | 1,71905 | 1,0000 |
| [sync](../../results/s1/bench_sync.json) / `570e755` | 3.319,73 | 4,28 | 26.944,07 | 14,21 | 8,75 | 1,71905 | 1,0000 |

SHA-256 rút gọn của `lab/s1/pipeline.py` tại từng commit khớp `config.pipeline_sha` trong raw benchmark tương ứng. Baseline được lưu ở commit `6a153f1`; code gốc dùng để đo thuộc `0e3f49c`.

## 3. Tag batch: tăng lượng việc mỗi lần gọi GPU

**Chẩn đoán trước thay đổi:** batch 16 tạo 625 bước train và 125 batch infer, lặp lại nhiều lần chi phí gọi kernel, cấp batch và điều phối. Batch nhỏ có thể chưa tận dụng tốt GPU, nhưng profile hiện có chưa cho biết chính xác GPU utilization hoặc VRAM còn trống.

**Thay đổi:** `BATCH_SIZE` 16 → 64, `INFER_BATCH` 16 → 256. Train còn **157 bước/epoch**, gồm batch cuối 16 ảnh. Batch train 64 giữ guard loss đạt yêu cầu và còn nhiều lần cập nhật hơn khi tiếp tục tăng batch. Repo không có benchmark batch 128, nên không kết luận batch 128 đã thất bại.

**Kết quả:** train tăng 1,87×, inference tăng 1,26× so với baseline. Batch lớn phân bổ overhead trên nhiều ảnh. Inference tăng ít vì tiền xử lý từng ảnh chưa thay đổi. p95 batch tăng 3,73 → 25,36 ms vì batch chứa nhiều ảnh hơn: tăng throughput có thể đi kèm tăng thời gian hoàn tất batch.

Loss tail 1,63430 thấp hơn guard `1,15 × 1,89219 ≈ 2,17602`. Đổi batch cũng đổi số bước và quỹ đạo SGD, nên không dùng loss của một epoch để khẳng định chất lượng model tốt hơn.

## 4. Tag gpuprep: bỏ tiền xử lý từng ảnh trên CPU

**Chẩn đoán trước thay đổi:** tăng batch chưa loại được resize PIL, chuyển tensor và normalize từng ảnh trên CPU. Dấu hiệu 60% thời gian baseline ở ngoài `infer_step` gợi ý cần xử lý đường dữ liệu.

**Thay đổi:** giữ ảnh thành tensor uint8 `N×3×32×32`, lấy cả batch bằng slicing/indexing; chuyển resize 64×64 và normalize sang GPU. Một ảnh raw cần `3×32×32 = 3.072 byte`; ảnh float32 64×64 cần `3×64×64×4 = 49.152 byte`: lượng byte input qua host–device giảm **16 lần**, không có nghĩa toàn pipeline nhanh hơn 16 lần.

Để giữ tương thích PIL, `prep()` resize ngang rồi dọc, làm tròn `floor(x + 0,5)` về miền uint8 sau mỗi lượt. Bilinear float một lượt có thể khác do bỏ lượng tử hóa trung gian. Đây là phần bảo toàn đầu ra khi chuyển tiền xử lý sang GPU.

**Kết quả:** train 1.453,51 → 2.371,09 img/s (**1,63×**); infer 2.389,35 → 9.423,06 img/s (**3,94×**), agreement 1,0000. Train còn backward/optimizer nên lợi ích tương đối nhỏ hơn. p95 25,36 → 26,53 ms không mâu thuẫn với throughput tăng: `infer_step` nay chứa cả `prep()` vốn nằm ngoài vùng đo trước đó. Hai p95 không đo cùng một tập công việc.

## 5. Tag amp: giảm độ chính xác tính toán có kiểm tra đầu ra

**Chẩn đoán trước thay đổi:** sau khi cấp dữ liệu nhanh hơn, tính toán fp32 trở thành ứng viên tiếp theo; cần kiểm tra khả năng hưởng lợi từ fp16 trên T4.

**Thay đổi:** train dùng `autocast` fp16 và `GradScaler`, tham số/optimizer vẫn fp32. GradScaler giảm nguy cơ gradient nhỏ bị underflow trong fp16. Inference dùng `model.half()` và input tương ứng.

**Kết quả:** train tăng **1,34×**, infer **2,24×** so với gpuprep; p95 26,53 → 11,20 ms. Kết quả phù hợp với giảm chi phí convolution và khai thác tensor core; chưa có profile riêng để định lượng từng cơ chế. Train có backward, optimizer và quản lý scale nên mức tăng không nhất thiết bằng infer.

Agreement thực tế **0,9995 = 99,95%**, tương ứng 1/2.000 nhãn khác reference fp32, vẫn trên guard 98%. Các tag còn lại là 1,0000. Agreement so với reference cùng trọng số kiểm tra việc giữ đầu ra khi tối ưu; **không phải accuracy so với nhãn thật**, cũng không chứng minh chất lượng trên kiện hàng.

## 6. Tag chlast: bố trí bộ nhớ cho convolution fp16

**Chẩn đoán trước thay đổi:** model đã dùng fp16 nhưng layout còn có thể làm tăng chi phí truy cập/chuyển đổi dữ liệu cho convolution.

**Thay đổi:** model và input dùng `torch.channels_last`. Shape logic vẫn NCHW; stride thay đổi để kênh liền nhau trong bộ nhớ. NHWC ở đây mô tả layout, không phải đổi shape input của model.

**Kết quả:** train 3.176,37 → 3.601,74 img/s (**1,13×**), infer 21.127,70 → 26.869,97 img/s (**1,27×**); p95 11,20 → 8,86 ms. Không suy ra channels_last chỉ hữu ích khi fp16 hoặc làm trước amp chắc chắn không tăng tốc; trường hợp đó chưa đo.

## 7. Tag pin: chưa chứng minh được lợi ích

**Giả thuyết trước thay đổi:** khi model nhanh hơn, copy CPU→GPU có thể lộ thành nút thắt. Pinned memory và `non_blocking=True` có thể giảm việc CPU chờ truyền dữ liệu.

**Kết quả:** train tăng **1,14%**, infer giảm **0,43%** so với chlast. Batch train raw chỉ 192 KiB, batch infer đầy 768 KiB. Dữ liệu đã nhỏ sau gpuprep nên khó có mức tăng lớn từ copy. Code còn gọi `pin_memory()` từng batch; việc cấp/copy host cũng có chi phí. `non_blocking=True` không tự bảo đảm copy và compute chồng lấp nếu thiếu pipeline/stream phù hợp.

Mỗi tag chỉ có một lượt benchmark, chưa có khoảng tin cậy để tách thay đổi khoảng 1% khỏi dao động máy. Kết luận là **chưa chứng minh lợi ích**, không phải pinned memory luôn vô ích. Cần đo xen kẽ hai phiên bản, thử buffer pin tái sử dụng và xem trace copy/compute để kiểm chứng; repo chưa có phép đo đó.

## 8. Tag sync: bỏ đồng bộ từng bước nhưng train chậm hơn

**Giả thuyết trước thay đổi:** `.item()` từng bước buộc CPU chờ GPU. Với 157 bước, giảm điểm đồng bộ có thể giúp CPU xếp lệnh trước.

**Thay đổi:** lưu `loss.detach()` trên GPU, chỉ lấy scalar khi log khoảng 100 bước/lần và chuyển cả danh sách về CPU cuối epoch. Vẫn giữ đủ loss để harness kiểm tra.

**Kết quả:** train 3.642,78 → 3.319,73 img/s (**giảm 8,87%**), epoch 2,745 → 3,012 s; infer tăng 0,71% dù không sửa đường inference. Không gọi sync là tối ưu train thành công. Có thể chi phí stack/lưu loss hoặc lịch thực thi đã bù phần giảm đồng bộ, hoặc máy dao động; chưa có profile/lượt lặp để xác định nguyên nhân. Giữ nguyên kết quả giảm tốc trong bảng.

Muốn quyết định giữ hay bỏ cần đo lặp xen kẽ pin/sync trên cùng GPU, báo median/độ phân tán và profile điểm đồng bộ. Đây là bước kiểm chứng tiếp theo, chưa phải kết quả đã thực hiện.

## 9. Export và bài học cho S3

[s1.json](../../results/s1.json) export tag **sync**: `X_gpu_img_s = 26.944,0717`, batch 256, p95 8,7504 ms, `T_cold_s = 0,207139`. Throughput infer cao nhất đã lưu là **14,21× baseline**. Chênh infer sync/chlast/pin dưới 1% nên chưa chứng minh sync tốt hơn có ý nghĩa thống kê. Train nhanh nhất là **pin, 4,69×**; riêng sync là **4,28×** baseline.

Nếu chỉ chọn một nhóm thay đổi cho inference, chọn **gpuprep**: tăng 3,94× so với lượt liền trước và xử lý đường dữ liệu đã lộ ở baseline. Chỉ nâng GPU chưa chắc giải quyết được CPU/loader chậm.

Cold start 0,207 s được harness đo từ dựng model, nạp state đã đọc sẵn, chuẩn bị inference và batch đầu trong process đã có môi trường GPU. Nó không gồm khởi động node, tải container, đọc checkpoint từ storage từ xa hay toàn bộ vòng đời CUDA của pod mới. S3 dùng **90 s/pod GPU như giả định vận hành**, phải đo lại khi triển khai.

S3 không dùng 26.944 img/s để cam kết cùng số request/s: benchmark offline có sẵn batch lớn, không có mạng. Online cần giới hạn thời gian gom batch, đo batch nhỏ, thêm overhead server và kiểm p95 end-to-end.

## 10. Nguồn

- Định nghĩa phép đo: [lab/s1/bench.py](../../lab/s1/bench.py); code hiện tại: [pipeline.py](../../lab/s1/pipeline.py).
- Raw benchmark, profile và commit: các link ở mục 1–2.
- Tài liệu chính thức tham khảo: [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html), [channels_last](https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html).
