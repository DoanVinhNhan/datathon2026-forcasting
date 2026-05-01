# Two-Phase Hierarchical Revenue Forecasting

## Cấu trúc thư mục

```
Forecasting/
├── config/
│   └── settings.py          # Hằng số toàn cục: đường dẫn, ngày, hyper-params
├── data/
│   └── loader.py            # Nạp và kiểm tra tính toàn vẹn dữ liệu đầu vào
├── features/
│   ├── daily.py             # Features cấp ngày, Payday flags, March window
│   ├── monthly.py           # Features cấp tháng & Recovery growth (myoy_12_24)
│   ├── encoding.py          # Target Mean Encoding (TME)
│   └── cogs.py              # Feature engineering cho mô hình COGS margin
├── models/
│   └── trainer.py           # Huấn luyện LightGBM và hiệu chỉnh smearing
├── post_processing/
│   └── processor.py         # Recovery scaling dựa trên momentum lịch sử
├── evaluation/
│   ├── cross_validation.py  # Walk-forward CV & tích hợp Post-processing
│   ├── optimize_parameters.py# Tối ưu hóa tham số (Optuna)
│   └── baseline.py          # So sánh với kết quả cơ sở
├── pipeline/
│   └── run.py               # Điểm vào chính — chạy toàn bộ pipeline
├── requirements.txt
└── README.md
```

## Chạy pipeline

```bash
pip install -r requirements.txt
python pipeline/run.py
```

## Kiến trúc mô hình

### Phân cấp theo tháng và ngày

Mô hình tiếp cận bài toán dự báo bằng phương pháp phân cấp từ trên xuống (Top-down approach):
- **Cấp độ Tháng (Macro-level)**: Dự báo tổng doanh thu theo từng tháng. Mức độ này giúp mô hình nắm bắt tốt các xu hướng dài hạn (trend), tính mùa vụ (seasonality) và các chu kỳ kinh doanh lớn (ví dụ: chu kỳ 2 năm chẵn/lẻ) mà không bị nhiễu bởi các biến động nhỏ.
- **Cấp độ Ngày (Micro-level)**: Dự báo doanh thu chi tiết cho từng ngày, tận dụng các đặc trưng vi mô như ngày trong tuần (day of week), các ngày sự kiện, ngày lễ.
- **Đối chiếu (Reconciliation)**: Kết quả dự báo cấp ngày sau đó sẽ được scale (điều chỉnh tỷ lệ) để tổng doanh thu các ngày trong một tháng khớp hoàn toàn với dự báo tổng tháng tương ứng. Việc này đảm bảo tính nhất quán của mô hình và kết hợp được độ tin cậy của dự báo dài hạn với sự chi tiết của dự báo ngắn hạn.

### Quy trình dự báo

| Giai đoạn | Mục tiêu | Phương pháp |
|-----|-----------|-------------|
| **Phase 1** | Doanh thu tháng 1–12/2023 | LightGBM trên chuỗi tháng; lag ≥ 12 tháng |
| **Phase 2** | Doanh thu 1/1–1/7/2024 | Tái sử dụng dự báo Phase-1 làm lag đầu vào (autoregressive) |
| **Reconciliation** | Đối chiếu phân cấp | Scale dự báo ngày để khớp với tổng tháng (Top-down) |
| **Post-Processing** | Hiệu chỉnh hồi phục | **Momentum-driven scaling**: Tự động bù đắp sai số dựa trên năng lực lịch sử. |

### Đảm bảo không có look-ahead bias

- Tất cả lag feature cấp ngày sử dụng offset tối thiểu **365 ngày**.
- Tất cả lag feature cấp tháng sử dụng offset tối thiểu **12 tháng**.
- TME map được tính **chỉ trên tập huấn luyện** trước khi áp dụng lên tập validation.
- Walk-forward CV tái hiện đúng cấu trúc hai pha của inference.

### Đối chiếu phân cấp (Hierarchical Reconciliation)

Dự báo ngày được scale tỷ lệ để khớp với tổng tháng theo phương pháp top-down MinTrace đơn giản hóa, loại bỏ sai số tích lũy qua 18 tháng dự báo.

### Hiệu chỉnh log-normal (Duan Smearing)

Mô hình dự báo `log(Revenue)`. Để loại bỏ bias do bất đẳng thức Jensen khi back-transform:

```
Revenue_pred = exp(ŷ + σ²/2)
```

trong đó `σ²` là phương sai residual trên tập huấn luyện.

### Xử lý sau dự báo (Recovery Scaling)

Do dữ liệu 2020-2021 bị hồi phục. Hệ thống áp dụng một **Recovery Factor** được tính toán tự động: ảnh hưởng bởi giai đoạn suy giảm, các mô hình autoregressive thường dự báo thấp hơn thực tế ở giai đoạn hồi phục
- Chỉ kích hoạt khi phát hiện **Momentum dương** trong 2 năm gần nhất.
- Scale dự báo hướng về mức **Historical Mean** (năng lực trung bình dài hạn của doanh nghiệp).

### File submission:

- output/submission_baseline_anchoryear.csv
- output/submission.csv