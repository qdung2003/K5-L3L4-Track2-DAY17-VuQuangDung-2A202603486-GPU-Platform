# LogiX-VN · Phân loại ảnh kiện hàng cho 100 trạm

Thiết kế dùng workload ResNet-18 của S1 và bài học concurrency/autoscaling của S2. LogiX-VN là bối cảnh giả định; repo chưa có server phân loại, dữ liệu kiện hàng hoặc triển khai Kubernetes thật. Số máy đọc được ở [design.yaml](design.yaml); số đo và giả định được phân biệt dưới đây.

## 1. Ứng dụng, tải và SLO

Điểm xuất phát của kịch bản là một trạm có camera, một máy chạy model và PLC điều khiển cần gạt. Nhân viên trạm xử lý kiện mà hệ thống không đủ tự tin. Mục tiêu là mở rộng cùng luồng xử lý lên 100 trạm.

Mỗi request: camera chụp → ingest giải mã JPEG/cắt ảnh về 32×32 uint8 → classifier resize/normalize và chạy ResNet-18 fp16 → trả nhãn cho PLC. Một bản ghi kết quả được chuyển bất đồng bộ sang result-sink để lưu và đối soát. Mỗi kiện có `station_id`, `parcel_id`, thời điểm chụp và deadline để tránh dùng nhãn đến muộn cho kiện khác.

**Giả định tải:** băng chuyền 0,5 m/s, khoảng cách kiện 0,25 m cho khoảng 2 kiện/s/trạm. Với 100 trạm, tải trung bình **200 rps**; peak **600 rps**, hệ số 3 khi đầu ca/dỡ xe hoặc mùa cao điểm. Đây là giả định thiết kế, chưa có arrival log để xác nhận.

**SLO đề xuất:** p95 của đường AI, từ ingest nhận ảnh đến trả nhãn, **≤ 200 ms**. Cần gạt cách camera 0,3 m tạo khoảng 600 ms theo tốc độ giả định, dành phần thời gian còn lại cho chụp/truyền ảnh và PLC/cơ khí. SLO AI không thay thế kiểm tra deadline vật lý toàn tuyến; mất mạng hoặc nhãn đến muộn phải chuyển làn thủ công. Result-sink nằm ngoài đường chờ trả nhãn.

Kịch bản sai số: nếu peak là **1.800 rps**, tính lại với cùng X và ρ cho **19 ingest, 4 classifier, 4 sink**. Ingest HPA hiện giới hạn 10, không đáp ứng kịch bản này; phải tăng giới hạn và node pool trước. Classifier max 4 chỉ đủ khi giả định X vẫn đúng và có GPU/node để đặt pod. Khi chưa có năng lực, giảm nhịp băng chuyền hoặc chuyển một phần kiện sang làn thủ công thay vì giữ request quá deadline.

## 2. Nút thắt và bằng chứng

| Tầng | Phân loại dự kiến | Bằng chứng và giới hạn |
|---|---|---|
| ingest | CPU-bound nếu phần điều phối/biến đổi Python chi phối | S2 W1 threads 1,02×, processes 1,67× ở matrix; S(2)=1,67 ở đường scaling. JPEG/OpenCV có thể chạy C và nhả GIL, nên cần profile ingest thật để xác định executor. |
| classifier | Có GPU, nhưng server/batch nhỏ có thể giới hạn trước GPU | S1 sync đạt **26.944,07 img/s**, batch 256, p95 batch 8,75 ms. Đây là throughput offline, không phải capacity HTTP. |
| result-sink | IO-bound với DB/queue | S2 W3 threads 7,67×, async 5,01×; CPU policy có p95 chờ 185 s, queue policy 1 s trong simulator. |

Nguồn: [OPTIMISE](../s1/OPTIMISE.md), [FINDINGS](../s2/FINDINGS.md), [s1.json](../../results/s1.json), [s2.json](../../results/s2.json).

Throughput GPU offline gấp khoảng **44,9 lần** peak toàn hệ thống, nên chưa có lý do mua GPU lớn chỉ để tăng FLOPS. Tuy nhiên tải thấp tạo batch nhỏ, làm throughput khác benchmark. Server Python còn nhận/trả request, gom batch và quản lý bộ nhớ; nếu một thread Python làm phần lớn công việc thì thêm vCPU không tự vượt được GIL.

Baseline S1 có khoảng 60% thời gian infer ngoài `infer_step`. Vì vậy tối ưu từng tầng và đo end-to-end quan trọng hơn chỉ nhìn thời gian GPU. Với giả định sizing hiện tại, **ingest là tầng cần tăng replica mạnh nhất** từ tải trung bình lên peak; chưa có số đo ứng dụng thật để khẳng định đó là nút thắt cuối cùng.

## 3. Sizing, Little và cold start

Tính `replicas = ceil(λ × load_share / (X × ρ))`, λ peak = 600 rps, share = 1, ρ = 0,6. Little dùng **thời gian trung bình giả định W**, không dùng p95: `L = λW`. L là tổng in-flight trung bình của tầng.

| Tầng | X rps/pod | ρ | N peak | N min | W s | L peak | T_cold s | λ × T_cold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ingest | 160 | 0,6 | ceil(600/96) = **7** | **3** | 0,02 | **12** | 5 | **3.000** |
| classifier | 800 | 0,6 | ceil(600/480) = **2** | **2** | 0,02 | **12** | 90 | **54.000** |
| result-sink | 800 | 0,6 | ceil(600/480) = **2** | **2** | 0,03 | **18** | 5 | **3.000** |

X, W và cold start pod trong bảng đều là **giả định**, trừ phần cold start model S1 được đối chiếu riêng. Công thức sizing kiểm tra capacity trung bình có headroom, chưa chứng minh p95 ≤ 200 ms. Tổng hai W trên đường AI là 40 ms trung bình; không được cộng/trừ chúng như thể đó là ngân sách p95 đã đo.

**Ingest X = 160:** giả định 10 ms CPU/ảnh/process cho 100 rps một process; hai process với hiệu suất tham chiếu S2 khoảng 0,83 cho `2 × 100 × 0,83 ≈ 166 rps`, làm tròn bảo thủ thành 160. CPU cloud, JPEG và crop thật chưa được benchmark. Ba pod min cho capacity mục tiêu 288 rps, đủ tải trung bình 200.

**Classifier X = 800:** là mức dự kiến cho server ở batch nhỏ, nhận/trả request và gom batch trên node T4; không suy ra bằng một hệ số quy đổi đã đo từ 26.944 img/s. Manifest đặt max batch 64, max wait 5 ms. Với 600 rps chia đều hai pod, chỉ khoảng `300 × 0,005 = 1,5` request đến mỗi pod trong một cửa sổ 5 ms; thường không gom đầy batch 64. Vì vậy không dùng latency batch 256 để dự đoán latency batch nhỏ.

**Sink X = 800:** giả định mỗi ghi mất 30 ms, tối đa 32 ghi đồng thời cho trần lý tưởng `32/0,03 ≈ 1.067 rps`; chọn 800 để có phần dư. Đây là ước lượng theo concurrency, không phải benchmark DB. DB chậm hoặc giới hạn connection có thể làm X thấp hơn.

**Cold start:** S1 đo `T_cold = 0,207139 s` trong process benchmark. Con số 90 s giả định cho pod GPU trên node đã có gồm vòng đời container, CUDA, model và warm-up; nếu phải tạo node mới có thể lâu hơn. `600 × 90 = 54.000` là số request **đến trong khoảng startup**, không mặc định là backlog. Backlog gần đúng là `max(0, λ - capacity_ready) × T_cold`, còn phụ thuộc phân bố tải và thời gian từng bước. Queue chứa được 54.000 request cũng không giúp giữ deadline 200 ms.

**Giới hạn burst:** ba ingest ấm có capacity mục tiêu 288 rps; burst lên 600 tạo thiếu hụt 312 rps theo mức ρ mục tiêu. Chỉ tính 5 s startup đã có thể tích khoảng 1.560 request, chưa kể thời gian HPA quan sát. Do đó cần tăng trước lên 7 pod khi biết lịch đầu ca; burst bất ngờ có thể vi phạm SLO. Không cam kết autoscaling phản ứng sẽ bảo vệ mọi burst.

**Kế hoạch xác nhận:** load test pipeline với JPEG thực, batch nhỏ và mạng giống triển khai, tại 200/600/1.800 rps; đo throughput bền vững, queue age, p50/p95/p99 và CPU/GPU/DB. Đo cold start khi cache ấm/lạnh và khi phải thêm node. Thử mất một node GPU và burst đột ngột. Chỉ chốt X, W, ρ và SLO sau các phép đo này; repo chưa có kết quả triển khai đó.

## 4. Kiến trúc và tín hiệu scale

```mermaid
flowchart LR
  CAM["Camera tại 100 trạm"] --> ING
  subgraph AI["Đường AI: mục tiêu p95 ≤ 200 ms"]
    ING["ingest Deployment · CPU<br/>3 pod ấm, 7 pod tại peak<br/>2 process/pod"] --> CLS["classifier Deployment · T4<br/>2 pod ấm trên 2 node<br/>batch tối đa 64, chờ tối đa 5 ms"]
  end
  CLS --> PLC["PLC / cần gạt"]
  CLS --> OUT["Outbox / queue bền vững<br/>parcel_id để chống ghi trùng"]
  OUT --> SNK["result-sink Deployment · IO<br/>2 pod · async ghi DB"]
  SNK --> DB["DB đối soát"]
  CPU["CPU 60% + lịch đầu ca"] -. "scale" .-> ING
  INF["In-flight mỗi pod + queue age"] -. "scale" .-> CLS
  Q["Queue depth / oldest age"] -. "scale" .-> SNK
  ING -->|"quá deadline / ảnh lỗi"| MAN["Làn kiểm tra thủ công"]
  PLC -->|"không có nhãn hợp lệ đúng hạn"| MAN
```

Ba tầng là **Deployment** vì xử lý liên tục, cần replica ấm, quản lý process và rollout rõ ràng. Job phù hợp xử lý hữu hạn/batch; serverless với scale-to-zero làm tăng rủi ro cold start. InferenceService có thể thêm khả năng serving nhưng chưa cần cho phạm vi thiết kế này; chỉ thay loại resource sau khi xác nhận lợi ích và chi phí vận hành.

Ingest dùng HPA CPU 60% vì giả định CPU là tài nguyên giới hạn. Classifier dùng **in-flight trên mỗi pod** làm đại diện áp lực hàng đợi; `design.yaml` gọi nhóm tín hiệu này là `queue_depth`. Hai metric không hoàn toàn đồng nhất: in-flight gồm cả request đang xử lý. Cần bổ sung oldest queue age và p95 để nhận ra nghẽn trước khi chạm deadline. Sink dùng depth/age của queue, không dùng CPU làm tín hiệu chính. S2 cho thấy worker IO bận vẫn chỉ đạt 15% CPU và policy CPU không scale.

Queue của đường đồng bộ phải nhỏ, có deadline và giới hạn admission. Queue bền vững sau classifier tách DB khỏi thời gian chờ PLC. Để vừa trả nhãn nhanh vừa không mất log, server cần append kết quả vào outbox/WAL bền vững trước khi xác nhận, sau đó relay sang broker; phần append phải nằm trong load test SLO. Đây là thành phần kiến trúc đề xuất, chưa được cài trong repo. Nếu lưu bền vững lỗi, phải báo trạng thái và áp dụng quy tắc làn thủ công/đối soát; không ngầm coi trả HTTP thành công là đã lưu DB.

Sink xử lý ít nhất một lần và deduplicate theo parcel_id; khi DB chậm, queue tích lại nhưng PLC không chờ DB. Cần theo dõi dung lượng, tuổi bản ghi và dead-letter queue, tránh để backlog tăng vô hạn.

## 5. GPU và chia sẻ giữa các team

Chọn **T4, 1 GPU nguyên/pod, 2 pod trên hai node g4dn.xlarge** ở trạng thái bình thường. T4 là GPU đã có số đo; tăng lên GPU lớn hơn chưa giải quyết được ingress, server Python hoặc gom batch nhỏ. Chưa có so sánh giá/hiệu năng trên GPU khác để kết luận T4 tối ưu chi phí tuyệt đối.

Chọn dedicated cho đường điều khiển cần gạt để hạn chế tranh chấp latency. T4 không có MIG; time-slicing/MPS có thể tăng utilization nhưng cần benchmark isolation và tail latency khi chạy cùng workload khác. Chưa có bằng chứng để bảo đảm p95 200 ms khi chia sẻ.

Cụm nhiều team nên tách node pool serving và batch; đặt ResourceQuota theo namespace. Quota classifier cho phép tối đa **4 GPU** theo HPA; cần tính thêm GPU tạm thời khi rollout. Hai GPU cho replica ấm không được batch job chiếm. Kueue phù hợp quản lý admission/quota của batch training/offline; không giả định Kueue sẽ tự điều khiển HTTP Deployment. Nếu node pool thật chỉ có hai GPU, HPA max 4 và rollout có surge sẽ không tạo được năng lực mới.

## 6. Manifest và điều kiện vận hành

| File | Nội dung đã có |
|---|---|
| [classifier.yaml](manifests/classifier.yaml) | Deployment 2 replica; mỗi pod request 3 CPU, 8 GiB RAM và 1 GPU; giới hạn 12 GiB; anti-affinity theo node; Service; startup/readiness/liveness probes. |
| [classifier-scaling.yaml](manifests/classifier-scaling.yaml) | HPA in-flight target 10, min 2/max 4; giảm có cửa sổ ổn định 600 s; PDB minAvailable 1. |
| [ingest.yaml](manifests/ingest.yaml) | Deployment 3 replica ban đầu, 2 process và 2 CPU/pod; HPA CPU 60%, min 3/max 10. |

`/ready` chỉ trả thành công sau khi nạp trọng số lên GPU và hoàn tất warm-up; nếu chỉ kiểm process HTTP còn sống, traffic sẽ đến pod chưa phục vụ được. startupProbe cho app khoảng 180 s sau khi container bắt đầu chạy; **không đo hoặc giới hạn thời gian image pull**, vì probe chưa chạy khi image còn đang tải. Liveness kiểm process riêng để không restart pod chỉ vì một request chậm.

Target in-flight xấp xỉ `ρ × X × W = 0,6 × 800 × 0,02 = 9,6`, làm tròn 10/pod. Đây là phép nối Little với giả định trung bình, chưa phải ngưỡng bảo đảm tail latency. HPA cũng cần metric adapter thu thập đúng, không tự có chỉ nhờ tên metric. Cửa sổ giảm 600 s giảm việc trả GPU rồi lại chịu cold start 90 s, đánh đổi bằng tiền giữ replica lâu hơn.

PDB chỉ hạn chế **gián đoạn chủ động** như drain, không bảo vệ khỏi node chết. Anti-affinity giữ replica khác node. Khi mất một GPU, pod còn lại phải gánh 600 rps, dưới X giả định 800 nhưng utilization tăng lên **75%**, cao hơn target 60%; phải kiểm nghiệm p95 khi failover. Nếu X online thấp hơn hoặc SLO xấu đi, giảm tải/chuyển làn.

Rollout classifier đặt `maxUnavailable: 0`, `maxSurge: 1`. Do mỗi node có một GPU và anti-affinity bắt buộc, cần **GPU trên node thứ ba tạm thời** để tạo pod mới; chỉ hai node sẽ làm rollout chờ. Cluster autoscaler/node pool phải có room và quota, hoặc lên lịch rollout khi đã dự phòng tài nguyên.

Các manifest là mẫu thiết kế: `registry.example.com`, image và đường weights chưa là artifact triển khai thật. Namespace, device plugin/GPU driver, adapter metric, ingest Service, queue/outbox, DB, Deployment/HPA của sink và hạ tầng mạng chưa được cung cấp đầy đủ. Checker 22/22 kiểm sự nhất quán số/YAML, không xác nhận rollout hay SLO trên cluster.

## 7. Khi hệ thống hỏng

| Tình huống | Phát hiện | Phản ứng | Phát hiện sớm / giảm tác động |
|---|---|---|---|
| Camera mờ/ngược sáng tại một trạm | Độ sáng/độ nét và tỉ lệ max softmax < 0,5 theo station_id; ngưỡng 0,5 là điểm xuất phát cần hiệu chuẩn | Chuyển kiện tại trạm sang làn kiểm thủ công, báo kỹ thuật, giữ các trạm khác chạy | Ảnh kiểm đầu ca, theo dõi phân bố chất lượng; confidence cao không loại trừ dự đoán sai |
| Đầu ca/dỡ xe tạo peak 3× | Queue age ingest, CPU, arrival rps; cảnh báo p95 AI > 150 ms | Tăng trước ingest lên 7, giữ 2 GPU ấm; burst bất ngờ thì giới hạn admission/giảm nhịp chuyền | Lịch ca và load test burst; không đợi HPA cứu backlog đã quá deadline |
| Một node GPU lỗi driver/Xid hoặc mất node | Readiness, Node Ready, DCGM Xid và 5xx | Chuyển traffic sang replica còn lại, bổ sung node; nếu quá deadline hoặc mất cả hai thì chuyển làn thủ công | Anti-affinity và thử failover; PDB cho maintenance, không thay thế HA khi node chết |
| Bao bì mới làm model giảm chất lượng | Kiểm thủ công mẫu 1% kiện/ngày, phân tích accuracy theo loại kiện/trạm và drift ảnh | Thu thập ảnh sai, kiểm model mới; rollback nếu có model cũ đã được chứng minh tốt hơn | Canary theo trạm và phiên bản; đổi dữ liệu có thể làm cả model cũ/mới cùng sai |
| DB/broker chậm hoặc mất kết nối | Queue depth/oldest age, lỗi append outbox, retry và dung lượng đĩa | Retry có giới hạn/backoff, sink idempotent; dùng outbox và đối soát khi phục hồi | Cảnh báo trước khi đầy đĩa/queue, thử khôi phục và kiểm mất/trùng bản ghi |

Bốn tình huống đầu khớp [failure_modes trong design.yaml](design.yaml); tình huống DB bổ sung điểm hỏng của luồng bất đồng bộ. Các metric/ngưỡng đề xuất cần triển khai và hiệu chuẩn bằng dữ liệu thực.

## 8. Chi phí và phương án rẻ hơn

Dùng **đơn giá giả định của bài thiết kế**, không coi là báo giá AWS cập nhật: g4dn.xlarge $0,526/node-giờ, c6i.large $0,085/node-giờ, t3.small $0,0208/node-giờ. Giá g4dn bao gồm cả node CPU/RAM và T4, không chỉ card GPU. Tất cả dùng USD.

| Khoản | Phép tính | USD/ngày |
|---|---|---:|
| Classifier, 2 node T4 | 2 × 24 × 0,526 | 25,2480 |
| Ingest, giả định bình quân 4 node c6i.large | 4 × 24 × 0,085 | 8,1600 |
| Sink, 2 node t3.small | 2 × 24 × 0,0208 | 0,9984 |
| **Tổng compute ước tính** | | **34,4064 ≈ 34,41** |

GPU-giờ/ngày min và tại peak thiết kế đều **48**. Tổng request/ngày theo tải trung bình là `200 × 86.400 = 17.280.000`. Chi phí compute mỗi 1.000 request là `34,4064 / 17.280 ≈ $0,001991`, làm tròn **$0,002**, khớp design.yaml. Riêng node GPU khoảng **$0,001461/1.000 request**. Nếu chạy HPA classifier lên 4 replica cả ngày thì thành 96 GPU-giờ, ngoài peak 600 rps ban đầu.

Đây là ước tính compute, **chưa gồm** control plane Kubernetes, LB, DB/broker, storage, mạng, telemetry, GPU surge khi rollout và node dự phòng. Bình quân 4 ingest node là giả định thời lượng tải, chưa suy được từ peak/avg đơn thuần. Pod yêu cầu đủ 2 CPU còn node c6i.large danh nghĩa 2 vCPU có phần dành cho hệ thống; cần node lớn hơn hoặc kế hoạch đóng gói theo allocatable thực tế. Vì vậy $34,41 chưa phải hóa đơn vận hành đầy đủ hay cam kết chi phí tối đa.

### Phương án A: classifier chạy CPU

Đặt x là throughput đã đo trên **một node CPU tương đương** và giữ ρ = 0,6, ít nhất 2 node để có HA. Khi đó `N_cpu = max(2, ceil(λ/(0,6x)))`, chi phí classifier CPU là `0,085 × N_cpu USD/giờ`; hai node GPU là **$1,052/giờ**. CPU rẻ hơn khi **N_cpu ≤ 12** ($1,020/giờ); từ 13 node ($1,105/giờ) thì đắt hơn.

Ở peak 600 rps, muốn nằm trong 12 node cần **x ≥ 83,33 rps/node**. Ví dụ minh họa, nếu load test CPU đạt x = 100 rps/node thì cần 10 node ở peak, $0,85/giờ, và bước lên 13 node xảy ra khi λ > 720 rps. Đây là phép tính điều kiện, **không phải throughput CPU đã đo**. Chỉ chọn CPU nếu p95 end-to-end và failover vẫn đạt; còn phải tính thêm node HA dự phòng nếu 12 node đã sát tải.

### Phương án B: giảm một GPU lúc thấp điểm

Giảm từ hai xuống một node T4 trong 12 giờ tiết kiệm `12 × 0,526 = $6,312/ngày` compute. Đổi lại mất dự phòng GPU khi node đó lỗi, phải chờ cold start khi tăng lại và cần sửa minReplicas hiện là 2. Spot hoặc chia GPU với team khác còn tăng biến động/gián đoạn; chưa có giá và phép đo để định lượng lợi ích. Với đường điều khiển cần gạt, phương án cơ sở vẫn giữ hai replica ấm cho đến khi chứng minh được chế độ tiết kiệm đáp ứng yêu cầu.

## Nguồn

- Bằng chứng local: [design.yaml](design.yaml), [s1.json](../../results/s1.json), [s2.json](../../results/s2.json), OPTIMISE/FINDINGS và ba manifest đã dẫn.
- Tài liệu chính thức tham khảo: [HPA](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/), [probes](https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/), [disruptions/PDB](https://kubernetes.io/docs/concepts/workloads/pods/disruptions/), [NVIDIA MIG](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-gpus.html), [Kueue](https://kueue.sigs.k8s.io/docs/overview/).
- Tra cứu lại giá khi triển khai tại [AWS EC2 On-Demand](https://aws.amazon.com/ec2/pricing/on-demand/); các đơn giá trong bài chỉ là đầu vào tính toán đã chọn.
