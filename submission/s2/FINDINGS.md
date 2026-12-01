# S2 · Chạy song song, chia shard và autoscaling

Bằng chứng: [predictions.yaml](predictions.yaml), [matrix.json](../../results/s2/matrix.json), [scaling W1](../../results/s2/scale_w1_processes.json), [shard.json](../../results/s2/shard.json) và [s2.json](../../results/s2.json). Môi trường Windows 11, Python 3.13.15, 12 CPU logic theo [local.json](../../results/local.json). Nhật ký ban đầu ghi máy HP ProBook 440 G9, i7-1255U, 2 P-core + 8 E-core, RAM 16 GB; JSON không thu thập đầy đủ tên CPU/RAM.

## 1. Dự đoán được giữ nguyên trước khi đo

Dự đoán n = 8 được commit tại `65091fb`, trước commit kết quả `8d888a5`. Matrix ghi `predictions_sha = acbab655ef40f6f2`, khớp SHA-256 rút gọn của file hiện tại. Thời điểm lưu dự đoán sớm hơn thời điểm matrix khoảng 61,3 s. Hash, timestamp và lịch sử commit cùng là bằng chứng về phiên bản dự đoán; không sửa dự đoán sau khi thấy kết quả.

Các đầu vào đã ghi trong file dự đoán: một task W1 khoảng 0,14 s, W2 khoảng 0,445 s, W3 khoảng 0,076 s; pool 8 process spawn khoảng 0,30 s. CPU bận được ghi lần lượt 98%, 97%, 6%. Đây là đầu vào trong nhật ký dự đoán, không phải các phép đo mới của báo cáo.

Speed-up tính bằng `T_sequential / T_mode` cho cùng workload. Cột cuối là speed-up đo chia speed-up dự đoán, không phải hiệu suất trên 8 worker.

| Ô | Dự đoán | Đo | Thời gian đo / tuần tự | Đo / dự đoán |
|---|---:|---:|---|---:|
| W1 threads | 1,0 | 1,02 | 2,111 / 2,145 s | 1,02 |
| W1 processes | 3,0 | 1,67 | 1,285 / 2,145 s | 0,56 |
| W1 async | 1,0 | 0,99 | 2,177 / 2,145 s | 0,99 |
| W2 threads | 5,3 | 3,71 | 1,954 / 7,259 s | 0,70 |
| W2 processes | 4,3 | 2,84 | 2,552 / 7,259 s | 0,66 |
| W2 async | 1,0 | 0,54 | 13,347 / 7,259 s | 0,54 |
| W3 threads | 8,0 | 7,67 | 1,033 / 7,922 s | 0,96 |
| W3 processes | 6,0 | 4,79 | 1,653 / 7,922 s | 0,80 |
| W3 async | 8,0 | 5,01 | 1,580 / 7,922 s | 0,63 |

Matrix đủ 12/12 ô khi tính cả ba ô sequential. Ba dự đoán lệch dưới 20% là **W1 threads, W1 async, W3 threads**. W3 processes lệch khoảng 20,12%, nên giá trị 0,80 làm tròn trong bảng không đủ để xếp vào nhóm dưới 20%.

### W1: Python thuần cần process để chạy CPU song song

W1 là vòng lặp số học Python. Threads 1,02× và async 0,99× phù hợp với việc không có CPU parallelism hữu ích trong interpreter có GIL. Coroutine W1 không có điểm nhường trong phần tính toán, nên event loop vẫn xử lý từng task.

Processes đạt **1,67×**, thấp hơn dự đoán 3×. Ước lượng ban đầu dùng hệ số chậm đa nhân f = 1,5 và startup pool 0,3 s, nhưng đã đơn giản hóa chi phí import, khởi động và sự khác nhau giữa các nhân CPU. Chỉ 16 task nên overhead không được phân bổ trên nhiều công việc. Đường scaling độc lập cũng chỉ đạt S(8) = 1,78, cho thấy giả định gần 3× quá lạc quan trên cấu hình/lượt đo này. Không có log xung/nhiệt để khẳng định thermal throttling là nguyên nhân.

### W2: C nhả GIL làm threads có ích

W2 gọi `hashlib.sha256.update()` trên block 1 MiB. Tài liệu Python nêu hàm băm nhả GIL khi nhận trên 2.047 byte trong một lần gọi; vì vậy threads có thể chạy phần C đồng thời, dù công việc vẫn CPU-bound.

Threads đạt **3,71×**, thấp hơn dự đoán 5,3×. Với 16 task và 8 worker, thời gian lý tưởng từ đầu vào một task là `2 × 0,445 = 0,89 s`; thực đo 1,954 s, hệ số chậm hiệu dụng khoảng **2,20**, thay vì 1,5. Hệ số này gộp tranh chấp tài nguyên, scheduling và overhead; không phải phép đo xung CPU. Lập luận nhả GIL đúng, giả định hiệu suất đa nhân quá cao.

Processes đạt **2,84×** và chậm hơn threads khoảng 0,598 s. Process mới phải spawn, import module, dựng lại `_BLOCK` và truyền task/kết quả qua IPC, trong khi threads dùng chung bộ nhớ. Khi C đã nhả GIL, process thêm overhead mà không tạo lợi thế vượt GIL như W1. Một lượt đo chưa tách được bao nhiêu thời gian thuộc từng khoản.

Async đạt **0,54×**, bất thường so với dự đoán gần 1×. Trong [measure.py](../../lab/s2/measure.py), `_cpu_in_loop` gọi W2 trực tiếp trong coroutine, không chuyển sang thread/process và không có `await` bên trong hàm băm. Vì vậy W2 vẫn tuần tự, dù C có nhả GIL: event loop không tự chạy coroutine khác khi thread của nó đang ở lời gọi C đồng bộ.

Chênh 13,347 s so với 7,259 s chưa được giải thích bằng bằng chứng hiện có. Tải nền, power mode, nhiệt độ hoặc thứ tự chạy là các giả thuyết; không khẳng định overhead asyncio đơn thuần gây mức chậm 1,84×. Cần đo lặp riêng sequential/async, đảo thứ tự và ghi tải/xung/nhiệt. Báo cáo giữ nguyên ô bất thường, chưa có kết quả đo lại.

### W3: chồng lấp thời gian chờ IO

W3 threads đạt **7,67×**, gần dự đoán 8×: nhiều request chờ socket cùng lúc, CPU không phải tài nguyên giới hạn chính. Processes đạt **4,79×** thay vì 6×. Nếu lấy 12 lượt của 96 task/8 worker với 0,076 s/task, phần chờ lý tưởng khoảng 0,912 s; thực đo 1,653 s còn khoảng **0,741 s** cho overhead và khác biệt so với mô hình lý tưởng. Không quy toàn bộ 0,741 s cho spawn, vì nó còn gồm kết nối, scheduling và thời gian service biến động.

W3 async đạt **5,01×**, thấp hơn threads dù cùng giới hạn 8 request đồng thời. [run_async](../../lab/s2/executors.py) dùng semaphore và `gather`; mỗi task mở kết nối mới rồi đóng sau khi đọc. Chi phí event loop, tạo/đóng kết nối và scheduling của client/server có thể ảnh hưởng. Không có trace để xác nhận nguyên nhân cụ thể. Đặc biệt client không gọi `asyncio.sleep`, nên không thể quy trực tiếp chênh lệch cho timer Windows 15 ms. Bài học là async phù hợp IO nhưng không mặc nhiên nhanh hơn threads trong mọi phép đo nhỏ.

## 2. Spawn, pickle và tính đúng của shard

[demo_spawn.py](../../lab/s2/demo_spawn.py) đặt việc tạo pool trong `main()` và chỉ gọi khi `__name__ == "__main__"`. Interpreter con dưới spawn import lại module, nhưng không tạo pool đệ quy. Hàm `square` nằm ở module scope để con có thể import.

[executors.py](../../lab/s2/executors.py) dùng wrapper `_star` ở module scope thay lambda khi gửi việc cho ProcessPoolExecutor, và giữ `mp.get_context("spawn")`. Pickle tham chiếu hàm theo module/tên; lambda cục bộ không đáp ứng điều đó. `Executor.map` và `asyncio.gather` giữ thứ tự kết quả theo input, dù task hoàn thành khác thứ tự.

[shard.py](../../lab/s2/shard.py) sửa hai vấn đề độc lập: thay `hash(str)` có salt theo interpreter bằng **CRC32 xác định**, và dùng **toàn bộ parcel_id** thay chỉ depot để tránh dồn dữ liệu về một số ít key lớn. CRC32 phục vụ phân phối, không dùng làm hash bảo mật. Đổi key làm mất locality theo depot/route; nếu workload cần gom tuyến, phải thêm bước nhóm dữ liệu hoặc thiết kế partition khác.

| Chỉ số shard | Kết quả |
|---|---:|
| Tổng / xử lý đúng một lần | 6.000 / 6.000 |
| Trùng / mất | 0 / 0 |
| Số kiện rank 0 / 1 / 2 / 3 | 1.535 / 1.474 / 1.464 / 1.527 |
| Trung bình mỗi rank | 1.500 |
| Imbalance, max / trung bình | **1,0233×** |

Imbalance trên là cân bằng theo số kiện, không bảo đảm cân bằng thời gian nếu chi phí mỗi kiện khác nhau. Khi đổi số worker, `crc32(key) % n` cũng ánh xạ lại nhiều key; hệ thống thực cần xử lý chuyển partition và tính idempotent. Kết quả lab chỉ chứng minh mỗi kiện đúng một lần trong lượt shard đã lưu.

## 3. Scaling W1 và Amdahl

Nguồn: [scale_w1_processes.json](../../results/s2/scale_w1_processes.json). Baseline ở đây là **pool 1 process**, không phải sequential của matrix.

| n process | Thời gian s | S(n) = T(1)/T(n) | Hiệu suất S/n | s suy từ từng điểm |
|---|---:|---:|---:|---:|
| 1 | 2,451 | 1,00 | 100% | — |
| 2 | 1,470 | 1,67 | 83,3% | 0,20 |
| 4 | 1,315 | 1,86 | 46,6% | 0,38 |
| 8 | 1,377 | 1,78 | 22,2% | 0,50 |

Dùng `S(n) = 1 / (s + (1-s)/n)`; suy từ từng điểm bằng `s = (1/S - 1/n)/(1 - 1/n)`. Fit bình phương sai số **trên speed-up**, ba điểm n = 2, 4, 8 cho **s = 0,44189 ≈ 0,44**, suy ra trần mô hình `1/s ≈ 2,26×`.

Đây là **tỉ lệ tuần tự hiệu dụng** của workload, harness và máy trong lượt đo, không khẳng định 44% dòng code W1 vốn không song song được. Pool một process mất 2,451 s so với sequential matrix 2,145 s; chênh khoảng 0,306 s phù hợp với chi phí process nhưng là hai lượt đo riêng, chưa phải phép tách overhead chính xác.

s suy từng điểm tăng 0,20 → 0,38 → 0,50, nên mô hình s cố định không khớp hoàn toàn. Spawn/import lớn hơn khi thêm worker, scheduling và giới hạn tài nguyên CPU làm chi phí thay đổi theo n; nhân không đồng nhất cũng là yếu tố có thể góp phần. Không có CPU affinity/telemetry để xác nhận từng yếu tố. Bốn process nhanh nhất trong đường đo; tám process không giúp thêm.

Hệ quả cho S3: bắt đầu ingest bằng 2 process/pod, tận dụng điểm có hiệu suất khoảng 83%, rồi scale số pod. Không mặc định nhét 8 process vào pod nhỏ sẽ nhanh gấp 8. Hệ số 1,67 trên laptop chỉ là tham chiếu, cần đo lại với CPU cloud và code giải mã/crop thực tế.

## 4. Policy A theo CPU và policy B theo queue

Cùng seed **1143**, 2.159 task, trace đến trong 90 s, capacity 8 task/s/worker, cold start **0,207139 s** từ [s1.json](../../results/s1.json). Đây là mô phỏng với bước thời gian 1 s, quyết định mỗi 5 s; không phải p95 của dịch vụ GPU production.

| Chỉ số | A · CPU | B · Queue |
|---|---:|---:|
| p95 chờ | **185 s** | **1 s** |
| Tỉ lệ chờ quá SLO 2 s | 94,67% | 0% |
| Worker-giây | 271 | 410 |
| Task-giây trễ SLO | 199.361 | 0 |
| Cost | **40.143,2** | **410** |
| Lần đổi quy mô | 0 | 7 |
| Worker tối đa, gồm đang khởi động | 1 | 14 |
| Độ dài timeline đến khi phục vụ hết | 271 s | 90 s |

Nguồn: [CPU replay](../../results/s2/autoscale_cpu_sim.json), [queue replay](../../results/s2/autoscale_queue_sim.json), định nghĩa cost trong [sim.py](../../lab/s2/sim.py).

A dùng target CPU 60%; worker IO-bound bận hoàn toàn chỉ dùng tối đa **15% CPU** theo `CPU_PER_BUSY`. Ở một worker, `ceil(1 × 0,15/0,60) = 1`, nên không scale dù queue tăng. Busy với công việc không đồng nghĩa CPU busy.

B tăng worker-giây khoảng 51,3% nhưng giảm cost **97,9 lần**. A chịu `0,2 × 199.361 = 39.872,2` đơn vị phạt, khoảng 99,3% tổng cost; B không có phần phạt trong trace này. Đơn vị cost là worker-giây quy đổi, **không phải USD**. Trọng số 0,2 nghĩa là 5 task-giây trễ được coi đắt bằng 1 worker-giây.

### B tính số worker như thế nào

Theo [policy_queue](../../lab/s2/policy.py), tại mỗi lần quyết định:

1. Ước lượng tốc độ đến `lam = max(0, running + (waiting - waiting_prev)/dt)`. Trong simulator, `running` là số task đã phục vụ ở giây hiện tại; đây là ước lượng gần đúng, không phải bộ đếm chính xác số task đến cả cửa sổ 5 s.
2. Dự báo tốc độ lúc worker sẵn sàng: `lam_future = lam + 1,5 × max(0, slope) × cold_s`. Không ngoại suy xu hướng giảm để tránh thiếu năng lực quá sớm.
3. Tính nhu cầu `ceil(1,2 × lam_future/capacity + waiting/(capacity × 3))`: hệ số 1,2 giữ dư năng lực, phần thứ hai nhằm rút backlog trong khoảng 3 s theo mô hình.
4. So số worker mong muốn với **ready + starting**, để không gọi thêm lặp lại chỉ vì worker đã đặt chưa sẵn sàng. Hysteresis giữ khuyến nghị cao nhất trong 5 s khi giảm; controller chặn kết quả trong [1,16].

Với cold start 0,207 s, phần dự báo nhỏ và simulator 1 s không phân giải được startup dưới giây thật chính xác. Với 40 s, thành phần slope có ảnh hưởng lớn, giúp đón tải nhưng cũng dễ cấp dư nếu burst ngắn. Cửa sổ giảm 5 s chỉ là cấu hình của bài mô phỏng, không chuyển nguyên sang pod GPU khởi động 90 s.

Grader công khai replay các seed 11, 12, 13 với cold start 10/40 s. Theo [score_public.json](../../results/score_public.json), cost B/reference lần lượt **0,77; 0,32; 0,60; 0,42; 0,84; 0,42**. Kết quả này chưa bảo đảm seed ẩn hay workload khác.

### Đánh đổi và bài học thiết kế

B có thể cấp dư khi burst kết thúc trước cold start, phản ứng chậm với burst không báo trước, hoặc dao động do ước lượng tốc độ đến nhiễu. Scale-down quá nhanh còn trả lại worker vừa khởi động rồi phải tạo lại. Khi áp dụng cho S3 cần giữ replica ấm, tăng thời gian ổn định và theo dõi cả queue age, thời gian xử lý lẫn p95 end-to-end.

Tín hiệu scale phải theo tài nguyên giới hạn: CPU cho đoạn Python CPU-bound; queue/in-flight cho GPU hoặc IO khi CPU không phản ánh backlog. W2 cho thấy không thể chọn executor chỉ dựa trên nhãn CPU-bound: cần biết đoạn C có nhả GIL hay không.

## 5. Nguồn

- Workload/harness: [workloads.py](../../lab/s2/workloads.py), [measure.py](../../lab/s2/measure.py), [sim.py](../../lab/s2/sim.py).
- Code đã sửa và raw JSON: các link tại từng mục.
- Tài liệu chính thức: [Python hashlib](https://docs.python.org/3/library/hashlib.html), [multiprocessing và spawn](https://docs.python.org/3/library/multiprocessing.html#the-spawn-and-forkserver-start-methods), [asyncio task](https://docs.python.org/3/library/asyncio-task.html).
