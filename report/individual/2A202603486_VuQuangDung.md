# Báo cáo cá nhân · Lab 17 · GPU Platform

## 1. Thông tin và phạm vi

- Họ tên: **Vũ Quang Dũng**; MSSV: **2A202603486**.
- Bài học: K5 · L3/L4 · Track 2 · Day17.
- Repo bài nộp: [K5-L3L4-Track2-DAY17-VuQuangDung-2A202603486-GPU-Platform](https://github.com/qdung2003/K5-L3L4-Track2-DAY17-VuQuangDung-2A202603486-GPU-Platform).
- S1: Google Colab, Tesla T4 15.360 MiB, compute capability 7.5, driver 580.82.07, Python 3.13.16, PyTorch 2.14.1+cu130, CUDA runtime 13.0, cuDNN 92800, 2 vCPU: [env.json](../../results/env.json).
- S2: Windows 11, Python 3.13.15, 12 CPU logic, PyTorch 2.15.0+cpu: [local.json](../../results/local.json). Nhật ký ban đầu ghi laptop HP ProBook 440 G9, i7-1255U, RAM 16 GB; các thông tin tên máy/CPU/RAM không được JSON thu thập đầy đủ.
- Nguồn S1: raw benchmark được lưu với GPU Tesla T4, `valid = true`, không dùng fixture. Phần soạn báo cáo hiện tại không chạy lại GPU.

Email, lớp hành chính cụ thể và ngày học theo LMS chưa có trong dữ liệu repo nên không suy đoán. Ngày hoàn thiện tài liệu **02/12/2026 (GMT+7)** không thay thế ngày học Day17 hoặc deadline theo lịch lớp.

## 2. Tóm tắt cách làm và checkpoint

Bài làm bắt đầu bằng profile baseline để xác định chi phí cấp dữ liệu và thực thi GPU. Sáu nhóm thay đổi được lưu thành commit và raw benchmark riêng: batch, gpuprep, amp, chlast, pin, sync. S2 giữ nguyên dự đoán trước matrix, so sánh Python thuần, C nhả GIL và IO qua threads/processes/async, rồi kiểm shard và hai policy scale. S3 dùng số đo làm tham chiếu để thiết kế LogiX-VN cho 100 trạm, với sizing, HA, manifest và chi phí. Điểm còn thiếu là benchmark serving thực tế, đo lặp các chênh lệch nhỏ và kiểm chứng p95/cold start của thiết kế trên cluster.

| Checkpoint | Bằng chứng chính | Trạng thái |
|---|---|---|
| CP1 · môi trường | student.txt, env.json, local.json | Đã có fingerprint GPU/laptop, spawn và IO local đạt |
| CP2 · GPU | Baseline, profile, 6 lượt tối ưu, STACK, OPTIMISE, s1.json | Đã có số đo và phân tích; chưa có đo lặp thống kê |
| CP3 · concurrency | Dự đoán, matrix 12/12, spawn, scaling W1 | Đã có; W2 async bất thường chưa đo lại |
| CP4 · cluster | Shard, policy_queue, hai replay, FINDINGS, s2.json | Đã có; kết luận policy giới hạn trong mô phỏng/seed đã chạy |
| CP5 · thiết kế | design.yaml, DESIGN, 3 manifest | Đã viết đủ 8 câu hỏi; chưa triển khai/load test thật |

## 3. Kết quả S1 và bằng chứng

[STACK.md](../../submission/s1/STACK.md) · [OPTIMISE.md](../../submission/s1/OPTIMISE.md) · [s1.json](../../results/s1.json) · [profile baseline](../../results/s1/profile_baseline_summary.json).

| Tag | Commit code | Train img/s | Infer img/s | Agreement | Raw benchmark |
|---|---|---:|---:|---:|---|
| baseline | `0e3f49c` | 776,45 | 1.896,54 | 1,0000 | [baseline](../../results/s1/bench_baseline.json) |
| batch | `8c1e252` | 1.453,51 | 2.389,35 | 1,0000 | [batch](../../results/s1/bench_batch.json) |
| gpuprep | `c05dab5` | 2.371,09 | 9.423,06 | 1,0000 | [gpuprep](../../results/s1/bench_gpuprep.json) |
| amp | `2e73ec0` | 3.176,37 | 21.127,70 | **0,9995** | [amp](../../results/s1/bench_amp.json) |
| chlast | `cc12dd7` | 3.601,74 | 26.869,97 | 1,0000 | [chlast](../../results/s1/bench_chlast.json) |
| pin | `9a16d30` | 3.642,78 | 26.755,10 | 1,0000 | [pin](../../results/s1/bench_pin.json) |
| sync | `570e755` | 3.319,73 | 26.944,07 | 1,0000 | [sync](../../results/s1/bench_sync.json) |

Baseline/profile được lưu ở `6a153f1`; toàn bộ benchmark và export nằm ở `be5ea02`. Đối chiếu SHA-256 rút gọn code tại từng commit với `pipeline_sha` cho kết quả khớp cả 7 lượt.

Tag export **sync** có inference **14,21×** baseline, p95 batch **8,75 ms**, cold start model **0,207 s**; train riêng tag này **4,28×**. Train nhanh nhất là **pin, 4,69×**. Không gộp tốc độ train tốt nhất với inference tốt nhất rồi coi đó là một cấu hình có cùng kết quả đo.

Hai thay đổi chưa thể coi là thành công: pin chỉ tăng train khoảng 1,14%, giảm infer 0,43%; sync giảm train 8,87%. Các chênh lệch nhỏ cần đo lặp, còn sync có kết quả giảm tốc cần giữ nguyên và giải thích giới hạn. Phân tích chi tiết ở mục 7–8 của OPTIMISE.

Agreement amp 99,95% vẫn trên guard 98%, nhưng khác nhận định 100% ở bản nháp ban đầu. Agreement là độ khớp với reference cùng trọng số, không phải accuracy trên nhãn thật. S1 dùng CIFAR-10 đại diện cho bài lab, chưa chứng minh model phân loại kiện hàng thực tế.

## 4. Kết quả S2 và bằng chứng

[Dự đoán](../../submission/s2/predictions.yaml) · [FINDINGS.md](../../submission/s2/FINDINGS.md) · [s2.json](../../results/s2.json).

Dự đoán commit `65091fb` trước kết quả `8d888a5`; hash hiện tại khớp `predictions_sha = acbab655ef40f6f2` trong matrix. Dự đoán được giữ nguyên, kể cả các ô sai.

- [Matrix](../../results/s2/matrix.json) đủ **12/12 ô**, n = 8. W1 threads/processes/async lần lượt **1,02× / 1,67× / 0,99×**; W2 **3,71× / 2,84× / 0,54×**; W3 **7,67× / 4,79× / 5,01×**. Kết quả ủng hộ việc chọn executor theo GIL và thời gian chờ, nhưng W2 async còn bất thường chưa xác định nguyên nhân.
- [Scaling W1](../../results/s2/scale_w1_processes.json): S(2) = 1,67, S(4) = 1,86, S(8) = 1,78. Fit bình phương sai số speed-up cho Amdahl có **s ≈ 0,44189**, trần mô hình khoảng **2,26×**. Đây là s hiệu dụng có cả overhead/hardware, không phải phần trăm code tuần tự cố hữu.
- [Spawn](../../lab/s2/demo_spawn.py): main guard tránh tạo pool đệ quy; [executors](../../lab/s2/executors.py) dùng hàm module scope để pickle được. Public grader kiểm spawn đạt.
- [Shard](../../results/s2/shard.json): **6.000/6.000** kiện xử lý đúng một lần, **0 mất, 0 trùng**, imbalance **1,0233×** theo max/trung bình số kiện. Code dùng CRC32 trên toàn parcel_id để ổn định giữa process và giảm skew.
- [CPU replay](../../results/s2/autoscale_cpu_sim.json): p95 chờ **185 s**, cost **40.143,2**, 94,67% vi phạm SLO 2 s. [Queue replay](../../results/s2/autoscale_queue_sim.json): p95 chờ **1 s**, cost **410**, 0% vi phạm trên trace đó. Cùng seed 1143, 2.159 task và cold start lấy từ S1.

Policy queue tăng worker-giây 271 → 410 nhưng giảm cost khoảng **97,9 lần** vì tránh phạt trễ. Đây là worker-giây quy đổi của simulator, không phải tiền cloud. Replay công khai thêm cold start 10/40 s đều đạt tiêu chí script; chưa thay thế kết quả seed ẩn hoặc thử nghiệm production.

## 5. Thiết kế S3

Ứng dụng: **LogiX-VN phân loại ảnh kiện hàng cho 100 trạm**, tải giả định trung bình 200 rps, peak 600 rps, SLO AI p95 200 ms.

[design.yaml](../../submission/s3/design.yaml) · [DESIGN.md](../../submission/s3/DESIGN.md) · [classifier.yaml](../../submission/s3/manifests/classifier.yaml) · [classifier-scaling.yaml](../../submission/s3/manifests/classifier-scaling.yaml) · [ingest.yaml](../../submission/s3/manifests/ingest.yaml).

Thiết kế gồm ingest CPU, classifier GPU và result-sink IO ngoài đường chờ PLC. Với ρ = 0,6 và X giả định 160/800/800 rps mỗi pod, replica peak lần lượt **7/2/2**, replica min **3/2/2**. Hai GPU ấm trên hai node giảm tác động cold start và lỗi node; GPU online X = 800 rps chưa load test, không lấy thẳng X offline 26.944 img/s.

Chi phí compute theo đơn giá giả định khoảng **$34,41/ngày**, tương đương **$0,002/1.000 request** ở tải trung bình đã chọn. Số này chưa gồm control plane, DB/broker, LB, network, storage và phần dự phòng hệ thống. DESIGN nêu điều kiện hòa vốn CPU/GPU, chế độ giảm một GPU, kịch bản 1.800 rps và giới hạn burst không báo trước.

Ba manifest là mẫu thiết kế, còn image registry minh họa và các thành phần hạ tầng chưa triển khai. Rollout `maxSurge: 1` cần GPU/node thứ ba tạm thời; PDB không ngăn được node chết. Không tuyên bố SLO đã được chứng minh chỉ vì checker đạt 22/22.

## 6. Các quyết định kỹ thuật chính

**Batch và đường dữ liệu trước khi đổi GPU:** batch (`8c1e252`) tăng train 1,87× nhưng infer chỉ 1,26×. Gpuprep (`c05dab5`) tăng infer thêm 3,94×, phù hợp dấu hiệu baseline có khoảng 60% thời gian ngoài infer_step. Chuyển uint8 32×32 thay float32 64×64 giảm 16 lần byte input, nhưng vẫn phải mô phỏng resize PIL để giữ reference.

**Giữ kiểm tra đúng đắn khi dùng fp16:** amp (`2e73ec0`) tăng infer thêm 2,24×, agreement 99,95%. Các loss tail đều dưới guard 2,17602 của baseline; điều này xác nhận guard bài lab, chưa phải đánh giá accuracy triển khai. Batch train 64 tạo 157 bước, không lấy số bước 156 đã làm tròn trong ghi chú cũ.

**Scale theo việc đang chờ:** policy queue tính cả worker ready và starting để tránh tạo thêm lặp lại trong cold start. S2 cho thấy CPU không phản ánh tải IO; S3 vì vậy dùng in-flight/queue cho classifier và sink, CPU chỉ dùng khi ingest thực sự CPU-bound. Cấu hình 5 s scale-down của simulator không chuyển nguyên sang GPU pod 90 s.

**Giữ HA nhưng ghi rõ điều kiện failover:** classifier min 2, anti-affinity hai node. Mất một pod ở 600 rps làm utilization dự kiến tăng lên 75%, dù vẫn dưới X giả định 800. Không mặc định p95 giữ nguyên; cần test failover và có làn thủ công khi quá deadline.

**Con số dùng để giải thích khi vấn đáp:** `54.000 = 600 request/s × 90 s`. Đây là số request đến trong thời gian một GPU pod khởi động, không phải throughput, VRAM hoặc backlog chắc chắn. Nếu còn capacity ready phục vụ được tải thì không tích cả 54.000 request; gần đúng backlog tăng theo phần thiếu capacity. Nếu cold start tăng gấp đôi, số đến trong khoảng đó cũng gấp đôi. Con số giải thích vì sao cần replica ấm, không chứng minh queue lớn sẽ giữ SLO 200 ms.

## 7. Khó khăn, cách xử lý và giới hạn bằng chứng

Nhật ký của bản nháp ghi việc tải dữ liệu Colab mất khoảng 21 phút ở khoảng 132 kB/s và kết nối VS Code dừng ở “Assigning server…”. Repo không giữ log đầy đủ các bước khắc phục, nên báo cáo không gán thêm thao tác restart/reconnect chưa có bằng chứng. Việc này nhắc cần chuẩn bị dữ liệu/môi trường trước khi bắt đầu đo và tách thời gian setup khỏi benchmark.

Raw kết quả Colab được nhật ký ghi là đóng gói tar.gz/base64 rồi giải nén nguyên byte về laptop. Bằng chứng hiện kiểm tra được là fingerprint, cấu trúc JSON và pipeline SHA khớp commit; không nhập lại hoặc điều chỉnh số đo bằng tay khi soạn tài liệu.

Nhật ký cũng ghi resize GPU ban đầu lệch PIL khoảng một mức ở một phần pixel. Code hiện tại đã thực hiện hai lượt resize và làm tròn sau mỗi lượt; raw benchmark ghi agreement hợp lệ. Repo chưa lưu riêng phép so pixel ban đầu, nên các tỉ lệ pixel trong nhật ký không được dùng như benchmark tái lập độc lập.

Notebook hiện có thay đổi chưa commit; bản nháp ghi việc VS Code lưu lại làm hai test notebook của coach lỗi. Lượt hoàn thiện bốn tài liệu không sửa notebook hoặc chạy lại bộ test đó. Không coi kết quả status/grade là bằng chứng hai test notebook đã được sửa.

W2 async 0,54× và sync train giảm 8,87% được giữ lại. Chưa có log nhiệt/xung hoặc đo lặp để quy nguyên nhân cho máy hay implementation. Bước tiếp theo là đo riêng các cặp tương ứng, đảo thứ tự và lưu telemetry, không viết lại dự đoán hoặc bỏ lượt đo bất lợi.

Khi tự kiểm trong terminal hiện tại, Python mặc định cp932 gặp lỗi in ký tự Unicode. Chạy với `python -X utf8` khắc phục phần encoding mà không sửa CLI hoặc file FROZEN.

## 8. Tự kiểm và tự đánh giá

Ngày 02/12/2026 (GMT+7), các lệnh sau được chạy trên repo hiện tại:

```powershell
python -X utf8 run.py status
python -X utf8 run.py s3 check
python -X utf8 run.py grade
```

Kết quả: **status 14/14**, **S3 22/22**, **public scripted 67/67**, không có mục vi phạm FROZEN trong output grader. [score_public.json](../../results/score_public.json) lưu kết quả phần script. Grader nhắc **ngưỡng speed-up GPU là mục tiêu tạm thời, chưa được hiệu chuẩn cho chấm chính thức**; 33 điểm TA, vấn đáp và seed ẩn chưa được đánh giá. Bonus YOLOX/gloo/Ray/free-threaded/local driver không thực hiện.

Điểm mạnh là có đường truy vết từ commit → raw benchmark → export → lập luận và sizing; các kết quả không giúp ích vẫn được phân tích. Hạn chế chính là mỗi tag S1 một lượt, chỉ profile baseline, một số giả thuyết concurrency chưa được telemetry xác nhận và toàn bộ capacity/SLO online của S3 còn là giả định. Do đó có thể kết luận hoàn thành bằng chứng lab và thiết kế trên giấy, chưa kết luận hệ thống production đã đạt SLO hay chi phí đầy đủ.

## 9. Công cụ AI và nguồn đóng góp

Theo nhật ký đã có, giai đoạn trước dùng **Claude Code** trong VS Code để giải thích khái niệm, hỗ trợ dự đoán/code, chạy harness, nhập kết quả và tạo khung tài liệu. Tên model được bản nháp ghi là Claude Opus 5.5; repo không có metadata độc lập để xác nhận phiên bản đó. Lượt hoàn thiện này dùng **Codex** để đối chiếu bằng chứng và viết đầy đủ bốn tài liệu theo yêu cầu, gồm phần phân tích và thiết kế; không mô tả chúng là toàn bộ nội dung do học viên tự viết.

| Hạng mục | Hỗ trợ AI theo nhật ký / lượt hiện tại | Kiểm chứng có trong repo |
|---|---|---|
| Khái niệm GIL, spawn, Amdahl | Giải thích, đề xuất công thức và cách đọc kết quả | Source workload/harness, matrix và phép fit tính lại từ JSON |
| Dự đoán S2 | Nhật ký ghi AI đưa phương án/công thức; học viên chọn ô và lý do | Commit `65091fb`, timestamp và hash trong matrix; lượt này giữ nguyên dự đoán |
| Code S1/S2 | Nhật ký ghi AI hỗ trợ viết thay đổi và chạy/smoke test | Commit code, raw bench, matrix, shard, replay và public grader; không suy ra từng thao tác học viên tự chạy |
| STACK, design.yaml, manifest | Nhật ký ghi AI hỗ trợ soạn từ số đo/giả định | File hiện có và checker 22/22; chưa có triển khai cluster |
| OPTIMISE, FINDINGS, DESIGN, báo cáo | Codex hoàn thiện nội dung, sửa nhận định sai và dẫn nguồn | Đối chiếu JSON, hash code theo commit, công thức sizing/cost, kiểm link tài liệu |

Không tạo số đo GPU mới, sửa raw benchmark hoặc sửa dự đoán để phù hợp kết quả trong lượt soạn tài liệu. Các bước tự kiểm nêu trên là kiểm chứng bằng công cụ; báo cáo không gán cho học viên việc tự chạy hoặc tự giải thích những nội dung chưa được xác nhận trong phiên làm việc.

## 10. Tài liệu tham khảo

Nguồn chính là code và kết quả local đã dẫn tại từng phần. Các đường dẫn chính thức dưới đây hỗ trợ tra cứu khái niệm; lượt này không xác minh được nội dung web trực tiếp do công cụ web trả lỗi dịch vụ, nên số đo/đơn giá không được lấy từ kết quả tra cứu mới.

- [Đề bài/rubric](../../RUBRIC.md), [hướng dẫn S1](../../docs/s1-gpu.md), [S2](../../docs/s2-cluster.md), [S3](../../docs/s3-design.md).
- Python: [hashlib](https://docs.python.org/3/library/hashlib.html), [multiprocessing](https://docs.python.org/3/library/multiprocessing.html), [asyncio](https://docs.python.org/3/library/asyncio-task.html).
- PyTorch: [AMP](https://docs.pytorch.org/docs/stable/amp.html), [channels_last](https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html).
- Kubernetes: [HPA](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/), [probes](https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/), [disruptions/PDB](https://kubernetes.io/docs/concepts/workloads/pods/disruptions/).
- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), dữ liệu qua torchvision; không coi là dữ liệu kiện hàng đã được gán nhãn.
- [AWS EC2 On-Demand](https://aws.amazon.com/ec2/pricing/on-demand/): cần tra lại khi triển khai; giá trong DESIGN là giả định tính toán, không phải báo giá hiện hành.
